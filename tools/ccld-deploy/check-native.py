"""Run with the training interpreter in the DTK 26.10 image. No distributed job."""
import json
import os
from pathlib import Path
import subprocess
import sys
from importlib.util import find_spec

def require(condition, message):
    if not condition:
        raise SystemExit(message)

def names(path, flag):
    entries = subprocess.check_output(["nm", "-D", flag, path], text=True)
    return {symbol for entry in entries.splitlines() if entry.split()
            if (symbol := entry.split()[-1].split("@")[0]).startswith(("nccl", "rccl"))}

def check():
    require(len(sys.argv) == 3, "Usage: check-native.py CANDIDATE STOCK")
    new, stock = [Path(p).resolve(strict=True) for p in sys.argv[1:]]
    require(not stock.samefile(new), "Candidate resolves to the stock RCCL")
    require("librccl" not in os.getenv("LD_PRELOAD", ""), "Clear the old RCCL preload first")
    symbols = names(new, "--defined-only")
    exports = names(stock, "--defined-only")
    spec = find_spec("torch")
    require(spec and spec.origin, "Use the PyTorch training environment")
    torch = Path(spec.origin).parent / "lib" / "libtorch_hip.so"
    client = names(torch, "--undefined-only")
    require(client and exports, "No HIP client or stock symbols")
    missing = (client | exports) - symbols
    require(not missing, f"Missing symbols: {sorted(missing)}")
    deps = subprocess.check_output(["ldd", new], text=True)
    require("not found" not in deps, deps)
    env = os.environ.copy()
    env["LD_PRELOAD"] = str(new) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    subprocess.run([sys.executable, "-c", """
import os, sys, torch
from pathlib import Path
loaded = {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
          if '/librccl.so' in line}
version = tuple(torch.cuda.nccl.version())
if len(loaded) != 1 or not os.path.samefile(sys.argv[1], next(iter(loaded))) or version != (2,27,7):
    raise SystemExit(f'unexpected RCCL: {loaded}, version={version}')
print(torch.__version__, torch.version.hip, version, loaded)
""", str(new)], check=True, env=env)
    print(json.dumps(dict(stock=len(exports), client=len(client), missing=sorted(missing))))

if __name__ == "__main__":
    check()
