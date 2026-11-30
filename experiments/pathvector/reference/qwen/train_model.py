"""Timed BF16 decoder steps for FSDP and TP2 x PP2 x DP2 on BW1000."""

from datetime import timedelta
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

import torch
import forward_marks as marks
from host_step_probe import StepHostProbe
from host_stall_trigger import StallTrigger
from slow_window_trial import publish_registry
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision

from overhead_cpu import CPUSnapshot, cpu_delta, cpu_snapshot, process_cpu
from h100_3d_affinity import capture_affinity
from fsdp_train import Decoder, DecoderBlock
from qwen3_train_model import QWEN3_8B, Qwen3Decoder
from qwen3_3d import Qwen3PipelineStage, partition, pipeline_step
from tpdp_components import ColumnParallelLinear, Group, RowParallelLinear, reduce_gradients
from train import deltas, threads, usage, verify_collective_library


PROFILES = {
    '117m': dict(vocab=8192, width=1024, heads=16, layers=8),
    '1280m': dict(vocab=16384, width=2048, heads=16, layers=24),
}
PROFILES['qwen3-8b'] = QWEN3_8B
WARMUP, SEQUENCE = 6, 1024
MEASURED = int(os.environ.get('CCLD_COMPARISON_STEPS', '24'))
PRECISION = torch.bfloat16


class ShardedBlock(nn.Module):
    def __init__(self, width, heads, tp):
        super().__init__()
        full = DecoderBlock(width, heads)
        self.heads = heads // tp.size
        self.head_width = width // heads
        self.norm1, self.norm2 = full.norm1, full.norm2
        with torch.no_grad():
            # The column split must contain a slice of Q, K and V on each rank.
            by_lane = full.qkv.weight.view(3, tp.size, width // tp.size, width).transpose(0, 1)
            full.qkv.weight.copy_(by_lane.contiguous().view(3 * width, width))
        self.qkv = ColumnParallelLinear(full.qkv, tp)
        self.proj = RowParallelLinear(full.proj, tp)
        self.fc1 = ColumnParallelLinear(full.fc1, tp)
        self.fc2 = RowParallelLinear(full.fc2, tp)

    def forward(self, x):
        batch, sequence, width = x.shape
        qkv = self.qkv(self.norm1(x)).view(batch, sequence, 3, self.heads, self.head_width)
        q, k, v = (part.transpose(1, 2) for part in qkv.unbind(2))
        value = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(value.transpose(1, 2).reshape(batch, sequence, width // 2))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class PipelineStage(nn.Module):
    def __init__(self, config, stage, tp):
        super().__init__()
        width, vocab = config['width'], config['vocab']
        self.start = nn.Embedding(vocab, width) if stage == 0 else nn.Identity()
        self.blocks = nn.Sequential(*(ShardedBlock(width, config['heads'], tp)
                                      for _ in range(config['layers'] // 2)))
        self.end = nn.Identity() if stage == 0 else nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, vocab, bias=False))

    def forward(self, value):
        return self.end(self.blocks(self.start(value).to(PRECISION)))


def select_group(rank, groups):
    match = None
    for ranks in groups:
        group = dist.new_group(ranks)
        if rank in ranks:
            match = Group(group, ranks.index(rank), len(ranks))
    return match


def build_fsdp(config, device):
    mixed = MixedPrecision(param_dtype=PRECISION, reduce_dtype=PRECISION, buffer_dtype=PRECISION)
    arguments = dict(device_id=device, mixed_precision=mixed, use_orig_params=True, limit_all_gathers=True)
    if config.get('architecture') == 'Qwen3-8B':
        model = Qwen3Decoder(config, torch.device('cpu'), lambda block: FSDP(block, **arguments))
        return FSDP(model, **arguments)
    model = Decoder(**config)
    model.blocks = nn.ModuleList(FSDP(block, **arguments) for block in model.blocks)
    return FSDP(model, **arguments)


def cross_entropy(logits, target):
    return F.cross_entropy(logits.float().flatten(0, 1), target.flatten())


def gradient_buckets(model):
    """Cap the common flat gradient buffers at about 32 MiB."""
    buckets, current, bytes_used = [], [], 0
    for parameter in model.parameters():
        nbytes = parameter.numel() * parameter.element_size()
        if current and bytes_used + nbytes > 32 << 20:
            buckets.append(current)
            current, bytes_used = [], 0
        current.append(parameter)
        bytes_used += nbytes
    if current:
        buckets.append(current)
    return buckets


def main():
    output = Path(sys.argv[1])
    rank, local, world = (int(os.environ[k]) for k in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'))
    workload = os.environ['CCLD_COMPARISON_WORKLOAD']
    profile = os.environ['CCLD_COMPARISON_PROFILE']
    config = PROFILES[profile]
    if (world, torch.cuda.device_count()) != (int(os.environ['CCLD_SCOPE_WORLD']), int(os.environ['CCLD_TEST_GPUS'])):
        raise ValueError('rank geometry or Slurm device mask does not match the requested allocation')
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    torch.set_num_threads(1)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    dist.init_process_group('nccl', timeout=timedelta(seconds=130))
    libraries, runtime = verify_collective_library('rccl')
    if runtime != 22203:
        raise ValueError(f'unexpected RCCL runtime {runtime}')
    if profile != 'qwen3-8b':
        with torch.device('meta'):
            parameters = sum(p.numel() for p in Decoder(**config).parameters())

    if workload == 'fsdp':
        torch.manual_seed(24016)
        model = build_fsdp(config, device)
        if profile == 'qwen3-8b':
            parameters = model.module.parameter_count
            if rank == 0:
                print(f'BW8B_INIT parameters={parameters}', flush=True)
        data_rank, microbatches, batch = rank, 1, 1
        topology = dict(dp=world, tp=1, pp=1)
    elif workload == '3d':
        tp, pp, dp = [select_group(rank, groups) for groups in partition(world)]
        stage, peer = pp.rank, rank ^ 2
        injected = []
        host_injected = []
        armed_step = None
        if rank == 6:
            reduce_tp = tp.reduce
            def delayed_tp_reduce(tensor):
                nonlocal armed_step
                if armed_step is not None:
                    started = time.monotonic_ns()
                    time.sleep(1.0)
                    injected.append(dict(step=armed_step, rank=rank, start_ns=started,
                                         end_ns=time.monotonic_ns(), tp_members=[6,7]))
                    armed_step = None
                return reduce_tp(tensor)
            tp.reduce = delayed_tp_reduce
        torch.manual_seed(24016 + stage)
        model = Qwen3PipelineStage(config, stage, tp, device)
        buckets = gradient_buckets(model)
        data_rank, microbatches, batch = dp.rank, 4, 1
        activation_shape = (batch, SEQUENCE, config['width'])
        topology = dict(dp=dp.size, tp=tp.size, pp=pp.size)
        unique_parameters = model.unique_parameters()
        parameter_total = torch.tensor(unique_parameters, dtype=torch.int64, device=device)
        dist.all_reduce(parameter_total)
        parameters = int(parameter_total.item()) // dp.size
        if rank == 0:
            print(f'BW8B_INIT parameters={parameters} topology={topology}', flush=True)
    else:
        raise ValueError(f'invalid workload {workload}')

    generator = torch.Generator().manual_seed(90000 + data_rank)
    data = torch.randint(config['vocab'], (WARMUP + MEASURED, microbatches, batch, SEQUENCE + 1),
                         generator=generator).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01, fused=False)
    gpu_begin = torch.cuda.Event(enable_timing=True)
    gpu_end = torch.cuda.Event(enable_timing=True)
    agent_pid = int(sys.argv[2]) if local == 0 else 0
    dist.barrier(device_ids=[local])
    wall_ms, gpu_ms, losses, step_spans = [], [], [], []
    if workload == 'fsdp':
        marks.install(host_only=True)
    host_probe = StepHostProbe() if workload == '3d' else None
    stall_trigger = StallTrigger(output, rank) if host_probe else None
    for step, tokens in enumerate(data):
        torch.cuda.synchronize(device)
        if step == 3 and workload == '3d':
            publish_registry(output, rank, stage, len(buckets))
        if step == WARMUP:
            affinity_before = capture_affinity(agent_pid, pin=False)
            affinity_active = capture_affinity(agent_pid, pin=True)
            cpu_start = previous_trainer_cpu = usage()
            first_node_cpu = previous_node_cpu = cpu_snapshot(output, agent_pid)
            initial = threads('self')
            agent_start = threads(agent_pid) if agent_pid else {}
            init_peak_bytes = torch.cuda.max_memory_allocated(device)
            init_reserved_bytes = torch.cuda.max_memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
            if rank == 0:
                print(f'BW8B_WARMUP peak_allocated={init_peak_bytes} peak_reserved={init_reserved_bytes}', flush=True)
        injected_ms = 0
        if host_probe:
            host_probe.begin(step + 1)
        began = time.monotonic_ns()
        if host_probe:
            host_probe.mark('step_enter')
        if workload == 'fsdp':
            marks.begin(step)
        gpu_begin.record()
        if host_probe:
            host_probe.mark('gpu_begin_recorded')
        optimizer.zero_grad(set_to_none=True)
        if workload == 'fsdp':
            x, target = tokens[0, :, :-1], tokens[0, :, 1:]
            with torch.autocast('cuda', dtype=PRECISION):
                loss = cross_entropy(model(x), target)
            marks.mark('backward_call')
            loss.backward()
        else:
            if rank == 6 and step + 1 in (32, 52):
                armed_step = step + 1
            if rank in (0, 1) and step + 1 in (64, 72):
                source_ns = time.monotonic_ns()
                time.sleep(0.75)
                host_injected.append(dict(step=step+1, rank=rank, start_ns=source_ns, end_ns=time.monotonic_ns()))
            host_probe.mark('pipeline_begin')
            loss = pipeline_step(model, tokens, peer, pp, activation_shape, device, host_probe)
            host_probe.mark('pipeline_end')
            model.reduce_head_norm_gradients()
            if step + 1 == 58 and rank in (0, 1):
                from bw1000_controls import device_delay
                device_delay(torch.cuda, output, rank, step + 1)
            host_probe.mark('tp_head_norm_end')
            for bucket in buckets:
                reduce_gradients(bucket, dp)
        if host_probe:
            host_probe.mark('dp_end')
        optimizer.step()
        if host_probe:
            host_probe.mark('optimizer_end')
        gpu_end.record()
        if host_probe:
            host_probe.mark('gpu_end_recorded')
        torch.cuda.synchronize(device)
        ended = time.monotonic_ns()
        if host_probe:
            host_probe.mark('final_sync_end')
            host_probe.end(began, ended)
        if workload == 'fsdp':
            marks.finish()
        step_spans.append(dict(step=step + 1, start_mono_ns=began, end_mono_ns=ended,
                               injection_ms=injected_ms))
        if step >= WARMUP:
            current_trainer_cpu = usage()
            step_spans[-1]["trainer_cpu_s"] = current_trainer_cpu - previous_trainer_cpu
            previous_trainer_cpu = current_trainer_cpu
            if agent_pid:
                # The warm-up boundary resolved worker identity once. Each
                # subsequent sample reads two local /proc files after timing.
                current_node_cpu = CPUSnapshot(time.monotonic_ns(), process_cpu(agent_pid),
                                               process_cpu(previous_node_cpu.worker.pid))
                step_spans[-1]["node_cpu"] = cpu_delta(previous_node_cpu, current_node_cpu)
                previous_node_cpu = current_node_cpu
            wall_ms.append((ended - began) / 1e6)
            gpu_ms.append(gpu_begin.elapsed_time(gpu_end))
            if stall_trigger:
                stall_trigger.check(host_probe, wall_ms[-1], gpu_ms[-1])
        value = None if loss is None else float(loss.detach())
        if value is not None and not math.isfinite(value):
            raise RuntimeError(f'nonfinite loss on rank {rank} at step {step}')
        losses.append(value)
        if rank == 2 and (step == 0 or (step + 1) % 8 == 0 or step + 1 == len(data)):
            print(f'BW8B_STEP {step+1}/{len(data)} loss={value:.8g}', flush=True)

    cpu_s = usage() - cpu_start
    affinity_after = capture_affinity(agent_pid, pin=False)
    if affinity_after != affinity_active:
        raise RuntimeError('CPU placement changed during timing')
    agent_cpu = deltas(agent_start, threads(agent_pid)) if agent_pid else {}
    param = next(p for p in model.parameters() if p.numel())
    sample = [float(v) for v in param.detach().flatten()[:16].cpu()]
    row = dict(rank=rank, local_rank=local, world=world, host=socket.gethostname().split('.')[0],
               mapped_library=libraries[0], runtime=runtime, torch_version=torch.__version__,
               workload=workload, profile=profile, config=config, topology=topology,
               parameters=parameters, warmup=WARMUP, sequence=SEQUENCE, global_batch=world,
               wall_ms=wall_ms, gpu_ms=gpu_ms, losses=losses, parameter_sample=sample,
               peak_gpu_bytes=torch.cuda.max_memory_allocated(device), rank_cpu_s=cpu_s,
               peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),
               init_peak_gpu_bytes=init_peak_bytes, init_peak_gpu_reserved_bytes=init_reserved_bytes,
               pv_cpu=cpu_delta(first_node_cpu, previous_node_cpu),
               worker_cpu=deltas(initial, threads('self')), agent_cpu=agent_cpu,
               cpu_affinity=affinity_active['train'], cpu_placement=affinity_active,
               placement_before=affinity_before, placement_after=affinity_after,
               diagnostic_config={key: os.environ.get(key) for key in (
                   'NCCL_ALGO', 'NCCL_PROTO', 'NCCL_CCLD_ENABLE', 'NCCL_CCLD_MODE',
                   'NCCL_CCLD_POLL_US', 'NCCL_CCLD_COMPLETION', 'NCCL_CCLD_WAIT_ENABLE',
                   'NCCL_CCLD_TREE_WAIT_ENABLE')})
    row['diagnostic_config']['bw_retire_reset'] = os.environ.get('NCCL_CCLD_BW_RETIRE_RESET') == '1'
    if workload == '3d':
        row['partition'] = dict(stage=stage, tensor_rank=tp.rank, data_rank=dp.rank,
                                microbatches=microbatches, dp_buckets=len(buckets),
                                unique_parameters=unique_parameters)
    row['step_spans'] = step_spans
    if workload == 'fsdp':
        marks.write(output / f'forward-marks-rank-{rank}.json')
    if host_probe:
        host_probe.write(output / f'host-steps-rank-{rank}.json')
    if workload == '3d' and rank == 6:
        if [row['step'] for row in injected] != [32, 52]:
            raise ValueError('controlled TP delays did not both run')
        (output/'controlled-s1.json').write_text(json.dumps(injected) + '\n')
    if workload == '3d' and rank in (0, 1):
        if [row['step'] for row in host_injected] != [64, 72]:
            raise ValueError('both host stalls must reach the injector')
        (output/f'controlled-host-rank-{rank}.json').write_text(json.dumps(host_injected) + '\n')
    dist.destroy_process_group()
    (output / f'rank-{rank}.json').write_text(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
