"""Controlled alternative source combinations. Imported by the launcher only."""

import json, os, sys, hashlib
from pathlib import Path

p = int(os.environ["DENSE_PP"])
other = 8 * (p - 1)
rows = []


def add(step, control, axis, rank, kind="host", ordinal=1, delay=1200, **options):
    rows.append(
        dict(
            step=step,
            control=control,
            axis=axis,
            rank=rank,
            kind=kind,
            ordinal=ordinal,
            delay_ms=delay,
            **options
        )
    )


for i, o in enumerate((0, 14)):
    r = 1 + 2 * i
    add(5 + o, "C1h", "tp", r, ordinal=-1)
    add(7 + o, "C1d", "tp", r, kind="gpu", ordinal=-1)
    add(9 + o, "C2", "pp", 8 + r, ordinal=6, direction="send", peer=r)
    add(11 + o, "C3", "dp", r, kind=("gpu" if i else "host"))
    add(13 + o, "C4", "tp", r, ordinal=-1)
    add(13 + o, "C4", "dp", 4 + ((r + 1) % 4), kind="host")
    add(15 + o, "C5", "gemm", r, kind="compute", delay=700)
root = Path(sys.argv[1])
actual = rows if sys.argv[2] == "controls" else []
file = root / "truth" / "plans.json"
file.write_text(json.dumps(actual, indent=2))
(root / "plan.sha256").write_text(hashlib.sha256(file.read_bytes()).hexdigest() + "  truth/plans.json\n")
