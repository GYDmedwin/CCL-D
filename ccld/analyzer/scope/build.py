"""Build the host-only scope encoder and optional native scorer."""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile


def build(source, name):
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler:
        raise ValueError("CXX is empty")
    with tempfile.TemporaryDirectory(dir=source.parent) as directory:
        artifact = Path(directory) / name
        subprocess.run([*compiler, "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(source), "-o", str(artifact)], check=True)
        artifact.replace(source.with_name(name))


if __name__ == "__main__":
    module = Path(__file__).resolve().parent
    build(module.parents[1] / "tools" / "compact_codec.cc", "_compact_codec_native.so")
    build(module / "scope_hotpath.cc", "_scope_hotpath.so")
