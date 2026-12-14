"""70B Dense training, full Megatron-Core forward, backward and AdamW. Synthetic tokens."""
from datetime import timedelta
import json
import math
import os
PP=int(os.environ["DENSE_PP"])
import socket
import time

import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig


VOCAB = 128256
WIDTH = int(os.environ.get("MODEL_WIDTH", "768"))
HEADS = int(os.environ.get("MODEL_HEADS", "12"))
LAYERS = int(os.environ.get("MODEL_LAYERS", "8"))
SEQ = int(os.environ.get("MODEL_SEQ", "512"))
MICROBATCHES = int(os.environ.get("MICROBATCHES", "4"))


# Split Q by balanced context blocks. Attention reads K/V from both hosts.
import copy
from megatron.core.transformer.dot_product_attention import DotProductAttention
CP=int(os.environ["DENSE_CP"])
class ShardedKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx,kv,group):
        ctx.group=group
        out=kv.new_empty((kv.shape[0]*CP,*kv.shape[1:]))
        dist.all_gather_into_tensor(out,kv.contiguous(),group=group)
        return out
    @staticmethod
    def backward(ctx,grad):
        part=grad.new_empty((grad.shape[0]//CP,*grad.shape[1:]))
        dist.reduce_scatter_tensor(part,grad.contiguous(),group=ctx.group)
        return part,None

class ContextAttention(DotProductAttention):
    """MCore's local dot-product consumes the already exchanged KV."""
    def __init__(self,config,**kwargs):
        local=copy.copy(config)
        local.context_parallel_size=1
        local.cp_comm_type=None
        super().__init__(config=local,**kwargs)
        self.context_group=mpu.get_context_parallel_group()
        assert dist.get_world_size(group=self.context_group)==CP
    def forward(self,query,key,value,attention_mask,**kwargs):
        if query.shape[0]*CP!=SEQ or key.shape!=value.shape:raise ValueError('unexpected KV shape')
        kv=ShardedKV.apply(torch.cat((key,value),dim=-1),self.context_group)
        k,v=kv.chunk(2,dim=-1)
        assert attention_mask.shape[-2:]==(query.shape[0],kv.shape[0])
        return super().forward(query,k.contiguous(),v.contiguous(),attention_mask,**kwargs)

def indices(length,rank,world,device):
    assert length%(2*world)==0
    block=torch.arange(length,device=device).view(2*world,-1)
    return torch.cat((block[rank],block[2*world-rank-1]))

class LocalRMSNorm(torch.nn.RMSNorm):
    def __init__(self, config, hidden_size, eps):
        super().__init__(hidden_size, eps=eps, dtype=config.params_dtype)
        self.weight.sequence_parallel = config.sequence_parallel


def build_model():
    config = TransformerConfig(
        num_layers=LAYERS, hidden_size=WIDTH, num_attention_heads=HEADS, ffn_hidden_size=28672,
        num_query_groups=8, kv_channels=128, layernorm_epsilon=1.e-5,
        gated_linear_unit=True, activation_func=torch.nn.functional.silu, bias_activation_fusion=False,
        tensor_model_parallel_size=8, pipeline_model_parallel_size=PP, context_parallel_size=CP, sequence_parallel=False,
        normalization="RMSNorm", add_bias_linear=False, hidden_dropout=0., attention_dropout=0.,
        bf16=True, params_dtype=torch.bfloat16, pipeline_dtype=torch.bfloat16,
        masked_softmax_fusion=False, bias_dropout_fusion=False, gradient_accumulation_fusion=False,
        attention_softmax_in_fp32=True,
    )
    layer = get_gpt_layer_local_spec(normalization="RMSNorm")
    layer.submodules.input_layernorm = LocalRMSNorm
    layer.submodules.pre_mlp_layernorm = LocalRMSNorm
    layer.submodules.self_attention.submodules.core_attention = ContextAttention
    block = TransformerBlockSubmodules(layer_specs=[layer] * (LAYERS // PP), layer_norm=LocalRMSNorm)
    decoder = GPTModel(config, block, vocab_size=VOCAB, max_sequence_length=SEQ,
                       pre_process=mpu.is_pipeline_first_stage(), post_process=mpu.is_pipeline_last_stage(),
                       position_embedding_type="rope", rotary_base=500000, share_embeddings_and_output_weights=False).to(device="cuda", dtype=torch.bfloat16)
    # MCore caps the first stage at 40M elements by default. The single
    # BF16 parameter buffer has no optimizer padding, so covering the local
    # trainable parameter count keeps one native FP32 DP bucket at any width.
    bucket_size = 1 + sum(param.numel() for param in decoder.parameters() if param.requires_grad)
    ddp = DistributedDataParallel(config, DistributedDataParallelConfig(
        grad_reduce_in_fp32=True, overlap_grad_reduce=True, use_distributed_optimizer=False,
        bucket_size=bucket_size), decoder)
    config.no_sync_func = ddp.no_sync
    config.finalize_model_grads_func = finalize_model_grads
    return ddp


def loss_function(output):
    loss = output.float().mean()
    return loss, {"loss": loss.detach()}


def training(warmup, measured, rank, device, control):
    with open('/proc/self/maps') as mapped:
        print("loaded-libraries", sorted({l.split()[-1] for l in mapped if 'librccl.so' in l or 'libccld_passive' in l}),flush=True)
    model = build_model()
    layouts = {axis: dist.get_process_group_ranks(group) for axis, group in {
        "tp": mpu.get_tensor_model_parallel_group(),
        "pp": mpu.get_pipeline_model_parallel_group(),
        "dp": mpu.get_data_parallel_group(with_context_parallel=True),
    }.items()}
    assert {axis: len(group) for axis, group in layouts.items()} == {"tp":8,"pp":PP,"dp":int(os.environ["WORLD_SIZE"])//(PP*8)}
    layouts["cp"]=dist.get_process_group_ranks(mpu.get_context_parallel_group())
    layouts["dp_only"]=dist.get_process_group_ranks(mpu.get_data_parallel_group(with_context_parallel=False))
    gradients = [bucket.grad_data for group in model.bucket_groups for bucket in group.buckets]
    sizes = [gradient.numel() for gradient in gradients]
    if len(gradients) != 1 or gradients[0].dtype != torch.float32 or sizes[0] <= 1_000_000:
        raise RuntimeError(f"expected one FP32 gradient bucket above 1M elements, got {sizes}")
    print("model-layout", json.dumps(dict(rank=rank, pid=os.getpid(), host=socket.gethostname(),
          groups=layouts, gradients=sizes, params=sum(p.numel() for p in model.parameters()),
          torch=torch.__version__, model="Megatron-Core 70B",ffn_hidden_size=28672,kv_groups=8, layers=LAYERS, width=WIDTH, heads=HEADS,
          vocab=VOCAB, seq=SEQ, microbatches=MICROBATCHES)), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=False, foreach=False)
    schedule = get_forward_backward_func()
    dp_rank = mpu.get_data_parallel_rank()
    ids_here=indices(SEQ,mpu.get_context_parallel_rank(),CP,device)
    ids_kv=torch.cat([indices(SEQ,c,CP,device)for c in range(CP)])
    positions=ids_here.view(1,-1)
    mask=(ids_kv[None,:]>ids_here[:,None]).view(1,1,SEQ//CP,SEQ)
    assert torch.equal(torch.sort(ids_kv).values,torch.arange(SEQ,device=device))
    def step_forward(iterator, chunk):
        tokens, labels = next(iterator)
        return chunk(tokens, positions, mask, labels=labels), loss_function

    for step in range(warmup + measured):
        model.zero_grad_buffer()
        optimizer.zero_grad(set_to_none=True)
        rng = torch.Generator(device=device).manual_seed(20261212 + 97 * step + dp_rank)
        batches = []
        for _ in range(MICROBATCHES):
            ids = torch.randint(VOCAB, (1, SEQ + 1), generator=rng, device=device)
            batches.append((ids.index_select(1,ids_here),ids.index_select(1,ids_here+1)))
        torch.cuda.synchronize(device)
        dist.barrier(group=control)
        start = time.monotonic_ns()
        losses = schedule(forward_step_func=step_forward, data_iterator=iter(batches), model=model,
                          num_microbatches=MICROBATCHES, seq_length=SEQ, micro_batch_size=1, forward_only=False)
        for parameter in model.parameters():
            parameter.grad = parameter.main_grad.to(dtype=parameter.dtype)
        optimizer.step()
        torch.cuda.synchronize(device)
        end = time.monotonic_ns()
        loss = float(torch.stack([item["loss"] for item in losses]).mean()) if losses else None
        if loss is not None and (not math.isfinite(loss) or not 0. < loss < 100.):
            raise RuntimeError(f"invalid loss {loss} at step {step}")
        print("model-step", step, rank, (end - start) / 1e6, loss, flush=True)
        print("model-window", step, rank, start, end, flush=True)
    dist.barrier(group=control)
    print("model-peak-memory", rank, torch.cuda.max_memory_allocated(device),
          torch.cuda.max_memory_reserved(device), flush=True)
    print("model-end", rank, flush=True)


def main():
    if min(WIDTH, HEADS, LAYERS, SEQ, MICROBATCHES) <= 0 or WIDTH % HEADS or HEADS % 8 or LAYERS % PP:
        raise ValueError("model needs positive dimensions, integral head width, TP8 heads and two equal pipeline stages")
    warmup, measured = map(int, input().split())
    torch.set_num_threads(1)
    local = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local if torch.cuda.device_count() > 1 else 0)
    torch.cuda.set_device(device)
    # Prime the caching allocator before the first TP, PP, or DP communicator.
    # Activations can then reuse the same allocation when communication buffers are live.
    free, total = torch.cuda.mem_get_info(device)
    print("model-device-memory", os.environ["RANK"], free, total, flush=True)
    arena = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    del arena
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        assert dist.get_world_size() == int(os.environ["WORLD_SIZE"])
        # Default NCCL WORLD stays lazy. The training loop synchronizes over Gloo.
        control = dist.new_group(backend="gloo", timeout=timedelta(seconds=90))
        mpu.initialize_model_parallel(tensor_model_parallel_size=8, pipeline_model_parallel_size=PP, context_parallel_size=CP,
                                      order="tp-cp-ep-pp-dp", create_gloo_process_groups=False,
                                      distributed_timeout_minutes=2)
        torch.manual_seed(1729)
        model_parallel_cuda_manual_seed(1729)
        training(warmup, measured, dist.get_rank(), device, control)
    finally:
        if mpu.model_parallel_is_initialized():
            mpu.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
