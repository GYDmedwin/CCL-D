"""Train a dense Megatron-Core GPT with TP4, PP4, and DP4."""
from datetime import timedelta
import json
import math, hashlib
import os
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


VOCAB = 8192
SEQ = 512
LAYERS = 88
MICROBATCHES = 4


class LocalRMSNorm(torch.nn.RMSNorm):
    def __init__(self, config, hidden_size, eps):
        super().__init__(hidden_size, eps=eps, dtype=config.params_dtype)
        self.weight.sequence_parallel = config.sequence_parallel


def build_model():
    config = TransformerConfig(
        num_layers=LAYERS, hidden_size=8192, num_attention_heads=64, ffn_hidden_size=32256,
        tensor_model_parallel_size=4, pipeline_model_parallel_size=4, sequence_parallel=False,
        normalization="RMSNorm", add_bias_linear=False, hidden_dropout=0., attention_dropout=0.,
        bf16=True, params_dtype=torch.bfloat16, pipeline_dtype=torch.bfloat16,
        masked_softmax_fusion=False, bias_dropout_fusion=False, gradient_accumulation_fusion=False,
        attention_softmax_in_fp32=True,
    )
    assert config.num_query_groups==64 and not config.gated_linear_unit and config.activation_func is torch.nn.functional.gelu
    layer = get_gpt_layer_local_spec(normalization="RMSNorm")
    layer.submodules.input_layernorm = LocalRMSNorm
    layer.submodules.pre_mlp_layernorm = LocalRMSNorm
    block = TransformerBlockSubmodules(layer_specs=[layer] * (LAYERS // 4), layer_norm=LocalRMSNorm)
    decoder = GPTModel(config, block, vocab_size=VOCAB, max_sequence_length=SEQ,
                       pre_process=mpu.is_pipeline_first_stage(), post_process=mpu.is_pipeline_last_stage(),
                       share_embeddings_and_output_weights=False).to(device="cuda", dtype=torch.bfloat16)
    ddp = DistributedDataParallel(config, DistributedDataParallelConfig(
        grad_reduce_in_fp32=True, overlap_grad_reduce=True), decoder)
    config.no_sync_func = ddp.no_sync
    config.finalize_model_grads_func = finalize_model_grads
    return ddp


def loss_function(output):
    loss = output.float().mean()
    return loss, {"loss": loss.detach()}


def training(warmup, measured, rank, device, control):
    model = build_model()
    layouts = {axis: dist.get_process_group_ranks(group) for axis, group in {
        "tp": mpu.get_tensor_model_parallel_group(),
        "pp": mpu.get_pipeline_model_parallel_group(),
        "dp": mpu.get_data_parallel_group(with_context_parallel=True),
    }.items()}
    assert {axis: len(group) for axis, group in layouts.items()} == {"tp":4,"pp":4,"dp":dist.get_world_size()//16}
    sizes = [int(bucket.grad_data.numel()) for group in model.bucket_groups for bucket in group.buckets]
    if not sizes:
        raise RuntimeError(f"expected a BF16-model FP32 gradient bucket per rank, got {sizes}")
    def fingerprint(label):
        w=next(model.parameters()).detach().reshape(-1)
        print("model-probe",label,hashlib.sha256(w[::997].float().cpu().numpy().tobytes()).hexdigest(),flush=True)
    fingerprint("before")
    print("model-layout", json.dumps(dict(rank=rank, pid=os.getpid(), host=socket.gethostname(),
          groups=layouts, gradients=sizes, params=sum(p.numel() for p in model.parameters()),
          torch=torch.__version__, model="Dense GPT 70B / Megatron-Core", layers=LAYERS, width=8192, heads=64, ffn=32256, activation="GELU", kv_groups=64, tied=False, bias=False, learned_absolute=True, corpus_sha256="synthetic-seed-20261212",
          vocab=VOCAB, seq=SEQ, microbatches=MICROBATCHES)), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, fused=False, foreach=False)
    schedule = get_forward_backward_func()
    dp_rank = mpu.get_data_parallel_rank()
    positions = torch.arange(SEQ, device=device).view(1, SEQ)
    mask = torch.ones((1, 1, SEQ, SEQ), device=device, dtype=torch.bool).triu(1)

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
            batches.append((ids[:, :-1].contiguous(), ids[:, 1:].contiguous()))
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
    fingerprint("after")
    print("model-peak",torch.cuda.max_memory_allocated(device),flush=True)
    print("model-end", rank, flush=True)


def main():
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
        assert dist.get_world_size() == int(os.environ["CAD_NODES"])*8
        # Default NCCL WORLD stays lazy. The training loop synchronizes over Gloo.
        control = dist.new_group(backend="gloo", timeout=timedelta(seconds=90))
        mpu.initialize_model_parallel(tensor_model_parallel_size=4, pipeline_model_parallel_size=4,
                                      order="tp-cp-ep-pp-dp", create_gloo_process_groups=False,
                                      distributed_timeout_minutes=2)
        torch.manual_seed(1729)
        model_parallel_cuda_manual_seed(1729)
        with open('/proc/self/maps') as f:
            paths={line.split()[-1] for line in f if '/librccl.so' in line}
        assert paths=={os.environ['ACTUAL_LIB']},paths
        print("model-library", *paths, flush=True)
        training(warmup, measured, dist.get_rank(), device, control)
    finally:
        if mpu.model_parallel_is_initialized():
            mpu.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
