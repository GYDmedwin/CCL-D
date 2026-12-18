"""Hardware test of RCCL 2.27.7 entry points. Use 4 local torchrun workers."""
import ctypes as ct
from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

device = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(device)
dist.init_process_group("gloo", timeout=timedelta(seconds=60))
rank, world = dist.get_rank(), dist.get_world_size()
assert world == 4
lib = os.environ["TEST_RCCL"]
loaded = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
          if "librccl.so" in line}
assert len(loaded) == 1 and os.path.samefile(lib, loaded.pop())
native = ct.CDLL(lib)
P, I, N, ref = ct.c_void_p, ct.c_int, ct.c_size_t, ct.byref

def checked(name, types, *args):
    fn = getattr(native, name)
    fn.restype, fn.argtypes = I, types
    rc = fn(*args)
    if rc != 0:
        raise RuntimeError(f"{name} returned {rc} on rank {rank}")

def reduce_check(comm, expected):
    size = I()
    checked("ncclCommCount", [P, P], comm, ref(size))
    assert size.value == expected
    x = torch.full((131072,), rank+1, dtype=torch.float32, device="cuda")
    checked("ncclAllReduce", [P,P,N,I,I,P,P], x.data_ptr(), x.data_ptr(), x.numel(),
            7, 0, comm, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert x.eq(expected*(expected+1)//2).all().item()

version = I()
checked("ncclGetVersion", [P], ref(version))
assert version.value == 22707
ident = ct.create_string_buffer(128)
if rank == 0:
    checked("ncclGetUniqueId", [P], ident)
wire = torch.tensor(list(ident.raw), dtype=torch.uint8)
dist.broadcast(wire, src=0)
ident.raw = bytes(wire.tolist())
comm, child = P(), P()
checked("ncclCommInitRankScalable", [P,I,I,I,P,P], ref(comm), world, rank, 1, ident, None)
reduce_check(comm, world)
buf, win = P(), P()
checked("ncclMemAlloc", [P,N], ref(buf), 4<<20)
checked("ncclCommWindowRegister", [P,P,N,P,I], comm, buf, 4<<20, ref(win), 1)
registered = bool(win.value)
if registered:
    checked("ncclCommWindowDeregister", [P,P], comm, win)
checked("ncclMemFree", [P], buf)
dist.barrier()
excluded = I(world-1)
if rank != world-1:
    checked("ncclCommShrink", [P,P,I,P,P,I], comm, ref(excluded), 1, ref(child), None, 0)
    reduce_check(child, world-1)
    checked("ncclCommDestroy", [P], child)
dist.barrier()
reduce_check(comm, world)
checked("ncclCommDestroy", [P], comm)
dist.destroy_process_group()
print("API_PASS", json.dumps(dict(rank=rank, version=version.value, parent=world,
      child=world-1 if rank != world-1 else None, window=registered)), flush=True)
