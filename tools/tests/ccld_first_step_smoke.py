"""Launch with torchrun on a homogeneous set of nodes before testing a training stack.

Exercise lazy TP, PP and DP communicators with the library and sink chosen by
the caller. Use two or more nodes with even LOCAL_WORLD_SIZE. No training
faults or artificial sleeps. The last flushed stage identifies a stalled group.
"""
import hashlib
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


def main():
    size = int(os.environ["WORLD_SIZE"])
    n = int(os.environ["LOCAL_WORLD_SIZE"])
    g = int(os.environ["RANK"])
    if n < 2 or n % 2 or size < n * 2 or size % n:
        raise ValueError("Use at least two full nodes and even LOCAL_WORLD_SIZE")
    if os.getenv("NCCL_CCLD_ENABLE") == "1" and not any(
        os.getenv(k) for k in ("NCCL_CCLD_OUT_DIR", "NCCL_CCLD_NODE_SOCKET")
    ):
        raise ValueError("Choose a writable trace directory or start your per-rank agent")
    print("init", g, "device", flush=True)
    device = int(os.environ["LOCAL_RANK"]) if torch.cuda.device_count() > 1 else 0
    torch.cuda.set_device(device)
    deadline = timedelta(seconds=120)
    print("init", g, "gloo", flush=True)
    dist.init_process_group("gloo", timeout=deadline)
    try:
        half = n // 2
        tp = [list(range(i, i + half)) for i in range(0, size, half)]
        pp = [[i + j, i + j + half] for i in range(0, size, n) for j in range(half)]
        dp = [list(range(i, size, n)) for i in range(n)]
        mine = {}
        for axis, groups in (("tp", tp), ("pp", pp), ("dp", dp)):
            for ranks in groups:
                if g in ranks:
                    print("init", g, axis, ranks, flush=True)
                pg = dist.new_group(ranks=ranks, backend="nccl", timeout=deadline)
                if g in ranks:
                    mine[axis] = pg, ranks
        libs = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                if "/librccl.so" in line}
        if len(libs) != 1:
            raise RuntimeError(f"Expected one mapped RCCL library, found {libs}")
        lib = Path(libs.pop())
        digest = hashlib.sha256(lib.read_bytes()).hexdigest()
        cfg = {k: os.environ.get(k) for k in ("NCCL_ALGO", "NCCL_PROTO",
               "NCCL_CCLD_ENABLE", "NCCL_CCLD_COMPLETION", "NCCL_CCLD_FUSED_END_EVENT",
               "NCCL_CCLD_PP_FUSED_END_EVENT", "NCCL_CCLD_P2P_ENABLE")}
        print(json.dumps(dict(rank=g, library=str(lib), sha256=digest, options=cfg)), flush=True)
        gathered = [None] * size
        dist.all_gather_object(gathered, (digest, cfg))
        if any(s != (digest, cfg) for s in gathered):
            raise ValueError("Ranks loaded different libraries or launch options")
        for step in range(3):
            for axis in ("tp", "pp", "dp", "tp"):
                pg, ranks = mine[axis]
                print("begin", step, g, axis, ranks, flush=True)
                buf = torch.full((2048 if axis=="tp" else 1048576,), float(g + 1),
                                 device="cuda", dtype=torch.float32)
                if axis == "pp":
                    peer = ranks[1 - ranks.index(g)]
                    dst = torch.empty_like(buf)
                    req = dist.batch_isend_irecv([dist.P2POp(dist.isend, buf, peer, pg),
                                                  dist.P2POp(dist.irecv, dst, peer, pg)])
                    for work in req:
                        work.wait()
                    buf, expected = dst, float(peer + 1)
                else:
                    op = dist.ReduceOp.MAX if axis == "tp" else dist.ReduceOp.SUM
                    dist.all_reduce(buf, op=op, group=pg)
                    expected = float(max(ranks) + 1 if axis == "tp" else sum(ranks) + len(ranks))
                torch.cuda.synchronize()
                if not torch.all(buf == expected).item():
                    raise RuntimeError((step, g, axis, expected))
                print("end", step, g, axis, flush=True)
        dist.monitored_barrier(timeout=deadline)
        print("PASS", g, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
