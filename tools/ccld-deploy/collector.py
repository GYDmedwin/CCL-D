"""Internal node-local collector started by the instrumented RCCL library."""

import os
import sys
from pathlib import Path


def main():
    import resource

    # Older libc versions lack posix_spawn_file_actions_addclosefrom_np.
    high = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    os.closerange(3, high if high > 0 else 1 << 20)
    os.umask(0o077)
    import fcntl
    import json
    import stat
    import tempfile
    import time

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import rolling

    run, address, index, nodes, seconds, mib, ops = sys.argv[1:]
    base, sock = Path(run), Path(address)
    index, nodes = int(index), int(nodes)
    rolling.require(0 <= index < nodes, "invalid node index")
    os.environ.update(CCLD_OFFLINE_KEEP_SECONDS=seconds, CCLD_OFFLINE_MAX_MIB=mib,
                      CCLD_OFFLINE_KEEP_OPS=ops)
    cfg = rolling.settings()
    rolling.require(cfg, "empty rolling policy")
    base.mkdir(mode=0o700, exist_ok=True)
    st = base.lstat()
    rolling.require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077,
                    "use a private rolling job directory")

    def publish(name, value):
        # Nodes can start in either order. Never expose half-written metadata
        # or overwrite an incompatible run or another node's settings.
        with tempfile.NamedTemporaryFile("w", dir=base) as tmp:
            json.dump(value, tmp)
            tmp.flush()
            try:
                os.link(tmp.name, base / name)
            except FileExistsError:
                rolling.require(json.loads((base / name).read_text()) == value,
                                "conflicting job metadata or retention settings")

    job = {"mode": "offline", "nodes": nodes}
    publish("job.json", job)
    publish("auto.json", dict(job, rolling=cfg, watch=False, analyzer_args=[], preload=True))

    folder = base / "rolling" / f"node-{index}"
    if folder.exists():
        raise ValueError("existing capture found, use a fresh NCCL_CCLD_OUT_DIR")
    with (sock.parent / "users").open("r+b") as users:
        next_check = 0

        def released():
            nonlocal next_check
            now = time.monotonic()
            if now < next_check:
                return False
            next_check = now + 0.05
            try:
                fcntl.lockf(users, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

        rolling.serve(base, index, sock, released)


if __name__ == "__main__":
    import re
    import stat

    sock = Path(sys.argv[2])
    st = sock.parent.lstat()
    if not (len(sys.argv) == 8 and stat.S_ISDIR(st.st_mode)
            and st.st_uid == os.getuid() and not st.st_mode & 0o077
            and re.fullmatch(r"/tmp/ccld-%d-[0-9a-f]{16}/s[0-9a-f]{16}" % os.getuid(), str(sock))):
        raise SystemExit("CCL-D: invalid collector rendezvous")
    try:
        main()
    except Exception as exc:
        print(f"CCL-D ERROR: node collector failed, capture incomplete: {exc}",
              file=sys.stderr, flush=True)
        raise SystemExit(1)
    finally:
        try:
            sock.unlink(missing_ok=True)
            (sock.parent / "users").unlink(missing_ok=True)
            sock.parent.rmdir()
        except OSError:
            pass
