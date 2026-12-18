"""Optional torchrun script entry for jobs that omit process-group shutdown.

Run inside each training worker. No PyTorch internals, import hooks, model
changes or barrier. Do not use when the application reuses groups after return.
"""
from pathlib import Path
import runpy
import sys


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Expected a Python training script followed by its arguments")
    path = Path(sys.argv[1]).resolve(strict=True)
    if not path.is_file() or path == Path(__file__).resolve():
        raise SystemExit("Expected a Python training script")
    sys.argv[:] = [str(path), *sys.argv[2:]]
    sys.path[0] = str(path.parent)
    try:
        runpy.run_path(str(path), run_name="__main__")
    except SystemExit as done:
        if done.code is not None and done.code != 0:
            raise
    # Only a normal script return permits cleanup. Never mask failures, infer
    # success from a closed socket or turn an exit with missing data into a pass.
    dist = sys.modules.get("torch.distributed")
    if dist is not None and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
