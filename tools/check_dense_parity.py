"""Compare a local RCCL source tree with the HPDC lock and shared Dense modules."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hpdc.rccl_base import verify

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rccl", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(ROOT, args.rccl.resolve()), sort_keys=True, indent=2))
