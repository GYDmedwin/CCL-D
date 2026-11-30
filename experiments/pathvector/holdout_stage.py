"""Make private execution staging from a recorded package before adding controls."""
import argparse
from pathlib import Path
import shutil

from holdout_run import file_sha


PV = Path(__file__).resolve().parent
OBSERVER_FILES = ("agent.py", "cascade.py", "evidence.py", "notices.py", "passive_decision.py")


def write_inputs(root):
    seal = root / "inputs.sha256"
    if seal.exists():
        raise ValueError("execution stage is already sealed")
    included = sorted(p for p in root.rglob("*") if p.is_file())
    with seal.open("x") as out:
        for p in included:
            out.write(f"{file_sha(p)}  ./{p.relative_to(root)}\n")


def h100(reference, target):
    target.mkdir(mode=0o700)
    candidate = target / "candidate"
    candidate.mkdir(mode=0o700)
    for row in (reference / "inputs.sha256").read_text().splitlines():
        digest, name = row.split(maxsplit=1)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("invalid installation manifest path")
        src = reference / relative
        if file_sha(src) != digest:
            raise ValueError(f"changed H100 transport input {name}")
        dest = candidate / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    for name in OBSERVER_FILES:
        shutil.copy2(PV / name, candidate / "ccld/tools/pathvector" / name)
    write_inputs(candidate)
    stage = target / "trial"
    stage.mkdir(mode=0o700)
    for name in ("common.py", "duration_only.py", "native_start.py", "node.py",
                 "observer.py", "progress.py", "run.sbatch", "train.py"):
        shutil.copy2(PV / "flight_baseline" / name, stage / name)
    shutil.copy2(PV / "holdout_contract.py", stage)
    write_inputs(stage)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arena", choices=("qwen", "h100"))
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.arena == "qwen":
        from scnet_qwen.stage_rc1 import prepare
        prepare(args.reference, args.output)
        write_inputs(args.output)
    else:
        h100(args.reference, args.output)
