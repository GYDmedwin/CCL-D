"""Run the sealed Qwen3 model on the site-native RCCL runtime."""
from datetime import timedelta
import ctypes
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

import torch
import torch.distributed as dist

from qwen3_3d import Qwen3PipelineStage, partition, pipeline_step
from qwen3_train_model import QWEN3_8B
from slow_window_trial import publish_registry
from tpdp_components import reduce_gradients
from train import verify_collective_library
from train_model import build_fsdp, cross_entropy, gradient_buckets, select_group


WARMUP = 6
PARAMETERS = 8_190_735_360


def wait_for_layout(path):
    deadline = time.monotonic() + 90
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("node worker did not install communicator layout")
        time.sleep(.05)


def pci_id(device):
    pci = ctypes.create_string_buffer(32)
    fn = ctypes.CDLL(None).hipDeviceGetPCIBusId
    if fn(pci, len(pci), device):
        raise RuntimeError("could not identify HIP device")
    return pci.value.decode("ascii")


def main(run, workload, measured):
    rank, local, world, cards = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"))
    if torch.cuda.device_count() != cards:
        raise ValueError(f"rank {rank} sees {torch.cuda.device_count()} DCUs, expected {cards}")
    torch.set_num_threads(1)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    timeout = timedelta(seconds=150)
    store = dist.TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]), timeout=timeout)
    dist.init_process_group("nccl", store=store, rank=rank, world_size=world, timeout=timeout)
    libraries, runtime = verify_collective_library("rccl")
    if runtime != 22203:
        raise RuntimeError(f"unexpected RCCL runtime {runtime}")

    config = QWEN3_8B
    sequence = config["sequence"]
    enabled = os.environ["NCCL_CCLD_ENABLE"] == "1"
    if workload == "3d":
        tp, pp, dp = (select_group(rank, groups) for groups in partition(world))
        stage, peer = pp.rank, rank ^ 2
        torch.manual_seed(24016 + stage)
        model = Qwen3PipelineStage(config, stage, tp, device)
        buckets = gradient_buckets(model)
        microbatches, data_rank = 4, dp.rank
        activation_shape = (1, sequence, config["width"])
        topology = dict(dp=dp.size, tp=tp.size, pp=pp.size)
        total = torch.tensor(model.unique_parameters(), dtype=torch.int64, device=device)
        dist.all_reduce(total)
        parameters = int(total.item()) // dp.size
    elif workload == "fsdp":
        torch.manual_seed(24016)
        model = build_fsdp(config, device)
        parameters = model.module.parameter_count
        topology = dict(dp=world, tp=1, pp=1)
        microbatches, data_rank = 1, rank
    else:
        raise ValueError(f"unsupported Qwen workload: {workload}")
    interventions = None
    if enabled and (plan := os.environ.get("CCLD_QWEN_PHASE_PLAN")):
        if workload != "3d":
            raise ValueError("the gradient-bucket interventions require the 3D workload")
        from phase_controls import Controls
        config_control = json.loads(Path(plan).read_text())
        for case in config_control["cases"]:
            if case.get("bucket") == "last":
                case["bucket"] = len(buckets)
            if not 0 <= case["source"] < world or not WARMUP < case["step"] <= WARMUP + measured:
                raise ValueError(f"control is outside the allocation or scored steps: {case}")
        interventions = Controls(run, rank, dp, config_control)
    if parameters != PARAMETERS:
        raise ValueError(f"unexpected parameter count {parameters}")
    if rank == 0:
        print(f"QWEN_INIT params={parameters} topology={topology}", flush=True)
    generator = torch.Generator().manual_seed(90000 + data_rank)
    inputs = torch.randint(config["vocab"], (WARMUP + measured, microbatches, 1, sequence + 1),
                           generator=generator).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01, fused=False)
    gpu_begin, gpu_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    dist.barrier(device_ids=[local])
    wall, gpu, losses = [], [], []
    for index, tokens in enumerate(inputs):
        torch.cuda.synchronize(device)
        if index == 4 and enabled:
            if workload == "3d":
                publish_registry(run, rank, stage, len(buckets))
            else:
                publish_registry(run, rank, 0, 110, tp_period=0)
            wait_for_layout(Path(os.environ["CCLD_QWEN_LAYOUT_READY"]))
        if index == WARMUP:
            cpu_start = time.process_time_ns()
            host_start = time.monotonic_ns()
            torch.cuda.reset_peak_memory_stats(device)
        begin = time.monotonic_ns()
        gpu_begin.record()
        optimizer.zero_grad(set_to_none=True)
        if workload == "3d":
            loss = pipeline_step(model, tokens, peer, pp, activation_shape, device)
            model.reduce_head_norm_gradients()
            if interventions is not None:
                interventions.start_step(index + 1)
            for bucket in buckets:
                reduce_gradients(bucket, dp)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = cross_entropy(model(tokens[0, :, :-1]), tokens[0, :, 1:])
            loss.backward()
        optimizer.step()
        gpu_end.record()
        torch.cuda.synchronize(device)
        end = time.monotonic_ns()
        value = None if loss is None else float(loss.detach())
        if value is not None and not math.isfinite(value):
            raise RuntimeError(f"nonfinite loss on rank {rank}, step {index + 1}")
        losses.append(value)
        if index >= WARMUP:
            wall.append((end - begin) / 1e6)
            gpu.append(gpu_begin.elapsed_time(gpu_end))
        if rank == (2 if workload == "3d" else 0) and (index == 0 or (index + 1) % 8 == 0 or index + 1 == len(inputs)):
            print(f"QWEN_STEP {index + 1}/{len(inputs)} loss={value:.8g}", flush=True)

    if interventions is not None:
        interventions.flush()
    cpu_ns = time.process_time_ns() - cpu_start
    elapsed_ns = time.monotonic_ns() - host_start
    param = next(p for p in model.parameters() if p.numel())
    sample = param.detach().flatten()[:16].float().cpu().tolist()
    row = dict(rank=rank, local=local, host=socket.gethostname(), pci=pci_id(local), world=world,
               model=config["architecture"], parameters=parameters, topology=topology,
               sequence=sequence, microbatches=microbatches, warmup=WARMUP, workload=workload,
               enabled=enabled, wall_ms=wall, gpu_ms=gpu, losses=losses, parameter_sample=sample,
               cpu_ns=cpu_ns, elapsed_ns=elapsed_ns, affinity=sorted(os.sched_getaffinity(0)),
               peak_gpu_bytes=torch.cuda.max_memory_allocated(device),
               peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),
               library=libraries[0], runtime=runtime, torch=str(torch.__version__), hip=torch.version.hip)
    dist.destroy_process_group()
    target = run / f"rank-{rank}.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(row) + "\n")
    temp.replace(target)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
