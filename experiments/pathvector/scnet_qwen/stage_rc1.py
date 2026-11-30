"""Prepare RC1 against the verified Zhengzhou Qwen training and codec inputs."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
PV = ROOT.parent


def digest(path):
    signature = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(1024*1024), b""):
            signature.update(block)
    return signature.hexdigest()


def replace(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"unknown source anchor in {path}: {old}")
    path.write_text(source.replace(old, new))


def prepare(reference, output):
    output.mkdir(mode=0o700)
    for row in (reference/"inputs.sha256").read_text().splitlines():
        sha, name = row.split(maxsplit=1)
        path = reference / name
        if digest(path) != sha:
            raise ValueError(f"changed reference input: {name}")
        if Path(name) == Path("library.sha256"):
            continue  # The launcher writes the separate RC1 runtime manifest.
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    for name in ("node.py", "session.py", "train_qwen.py", "job.sbatch", "launch_rc1.sbatch", "score_rc1.py"):
        shutil.copy2(ROOT / name, output / name)
    shutil.copy2(PV / "training_phase_controls/phase_controls.py", output / "phase_controls.py")
    module = output / "ccld/tools/pathvector"
    for name in ("agent.py","cascade.py","evidence.py","notices.py","passive_decision.py"):
        shutil.copy2(PV / name, module / name)
    shutil.copy2(PV/"passive_training/passive_relay.py", module/"passive_relay.py")
    subprocess.run([sys.executable, PV/"scnet_online/instrument_startup.py", module/"agent.py"], check=True)
    worker = module / "worker.py"
    replace(worker, "    async def authenticate_and_serve(reader, writer):",
            "    from . import passive_relay\n\n    async def authenticate_and_serve(reader, writer):")
    anchor = "            elif (cursor := subscription(header, token)) is not None:"
    replace(worker, anchor, "            elif passive_relay.authenticated(header, token):\n"
            "                await passive_relay.serve(header, reader, writer, agent,\n"
            "                    lambda: passive_relay.consume_prefix(ring, observe_backlog, drain_batch, stop.is_set))\n" + anchor)
    trainer = output / "train.py"
    replace(trainer, "Path(os.environ['LD_PRELOAD'])", "Path(os.environ['CCLD_EXPECT_COLLECTIVE'])")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    prepare(a.reference, a.output)
