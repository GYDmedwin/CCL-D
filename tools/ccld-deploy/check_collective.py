"""Run only in a new torchrun smoke test, with the same allocation and network as training."""

import os
import torch
import torch.distributed as dist

local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
try:
    with open("/proc/self/maps", encoding="utf8") as f:
        libs = sorted({line.split()[-1] for line in f if "librccl.so" in line})
    if not any(os.path.samefile(lib, os.environ["LD_PRELOAD"].split(":")[0]) for lib in libs):
        raise RuntimeError(f"Rank {rank} did not load the specified RCCL: {libs}")
    # Megatron synchronizes its start time in FP64 even with BF16 weights.
    stamp = torch.tensor([float(world-rank)], device="cuda", dtype=torch.float64)
    dist.all_reduce(stamp, op=dist.ReduceOp.MIN)
    if stamp.item() != 1.0:
        raise RuntimeError("FP64 AllReduce MIN mismatch")
    x = torch.empty(131072, device="cuda", dtype=torch.float32)
    for i in range(128):
        x.fill_(1)
        dist.all_reduce(x)
    torch.cuda.synchronize()
    if not torch.all(x == world).item():
        raise RuntimeError("FP32 AllReduce SUM mismatch")
    print(f"CCLD_CHECK_OK rank={rank} world={world} libraries={libs}", flush=True)
finally:
    dist.destroy_process_group()
