"""Build a CPU-only copy of the checked-out runtime for the wire stress test."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def build(output):
    source = Path(__file__).resolve().parents[2] / "ccld"
    output.mkdir(parents=True, exist_ok=False)
    target = output / "ccld"
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.so"))
    subprocess.run([sys.executable, str(target / "analyzer/scope/build.py")], check=True)
    files = sorted(p for p in target.rglob("*") if p.suffix in {".py", ".cc", ".so"})
    manifest = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output.resolve())
