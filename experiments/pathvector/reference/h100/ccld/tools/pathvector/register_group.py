"""Add an in-flight process group to a shared registry, using ordered global training ranks."""

import argparse
import fcntl
import json
from pathlib import Path

try:
    from .agent import atomic_json
    from .evidence import Registry
except ImportError:
    from agent import atomic_json
    from evidence import Registry


def register_group(run, comm, ranks, *, first=1, period=1):
    """The framework supplies the NCCL hash and communicator-local to global rank mapping."""
    path = Path(run) / "scope-layout.json"
    with (path.parent / "pv-registration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        layout = json.loads(path.read_text())
        registry = Registry(layout)
        row = dict(ranks=list(ranks), first=first, period=period)
        if comm in registry.domains:
            existing = registry.domains[comm]
            if (existing.ranks, existing.first, existing.period) != (tuple(ranks), first, period):
                raise ValueError("conflicting registration for an active communicator")
            return
        layout["communicators"][f"{comm:016x}"] = row
        Registry(layout)
        atomic_json(path, layout)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("comm_hash", type=lambda s: int(s, 16))
    p.add_argument("ranks", nargs="+", type=int, help="global ranks in communicator-local order")
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--period", type=int, default=1)
    args = p.parse_args()
    register_group(args.run, args.comm_hash, args.ranks, first=args.first, period=args.period)
