"""Read a closed network archive once, without skipping any SQLite checks."""
import contextlib
import errno
import hashlib
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import rolling
from rolling import require

GiB = 1024**3
NETWORK = {"nfs", "nfs4", "lustre", "gpfs", "ceph", "beegfs", "cifs", "panfs"}
LOCAL = {"ext2", "ext3", "ext4", "btrfs", "xfs", "zfs", "overlay", "f2fs", "apfs"}


def filesystem(path):
    """Find the innermost Linux mount. An unknown mount disables auto staging."""
    path = path.resolve()
    size, found = -1, None
    try:
        with open("/proc/self/mountinfo") as mounts:
            for line in mounts:
                prefix, kind = line.split(" - ", 1)
                mount = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), prefix.split()[4])
                if len(mount) >= size and path.is_relative_to(mount):
                    size, found = len(mount), kind.split()[0]
    except (OSError, IndexError, ValueError):
        return None
    return found


def stamp(path):
    st = os.fstat(path) if isinstance(path, int) else path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def files(source, nodes):
    return [source / "rolling" / f"node-{i}" / "recent.sqlite" for i in range(nodes)]


def identity(path):
    require(not any(Path(str(path) + ext).exists() for ext in ("-wal", "-shm", "-journal")),
            "Offline store has an active or unresolved journal")
    status = path.with_name("status.json")
    try:
        sidecar = stamp(status)
    except FileNotFoundError:
        require(not status.is_symlink(), "Invalid status.json link")
        sidecar = None
    return stamp(path), sidecar


def copy_one(argument):
    src, dst, original = argument
    dst.parent.mkdir(mode=0o700, parents=True)
    # Closing any fd for the inode may release POSIX SQLite locks. Open
    # the sequential reader first so that it closes after the transaction.
    with rolling.transaction_slot(src), src.open("rb") as inp, contextlib.closing(sqlite3.connect(
            src.as_uri() + "?mode=ro", uri=True, timeout=0.5)) as guard:
        guard.execute("BEGIN")
        require(guard.execute("SELECT sealed FROM pulse").fetchall() == [(1,)], "Expected sealed stores")
        require(guard.execute("PRAGMA journal_mode").fetchone() == ("delete",),
                "Only DELETE journals can be staged")
        require(original == identity(src), "Sealed store changed before replay")
        digest = hashlib.sha256()
        require(stamp(inp.fileno()) == original[0], "Database changed before sequential read")
        with dst.open("xb") as out:
            os.fchmod(out.fileno(), 0o600)
            while chunk := inp.read(2 * 1024**2):
                digest.update(chunk)
                out.write(chunk)
        status = None
        if original[1] is not None:
            status = src.with_name("status.json").read_bytes()
            dst.with_name("status.json").write_bytes(status)
        local = identity(dst)
        require(original == identity(src), "Sealed store changed during copy")
    with dst.open("rb") as inp:
        check = hashlib.sha256()
        while chunk := inp.read(2 * 1024**2):
            check.update(chunk)
    require(check.digest() == digest.digest(), "Replay scratch copy differs from source")
    require(local == identity(dst) and
            (status is None or dst.with_name("status.json").read_bytes() == status),
            "Changed replay scratch manifest")
    dst.with_suffix(".txn").touch(mode=0o600, exist_ok=False)
    return local


class Archive:
    """Optional bounded scratch space for a single full replay, never a watcher."""

    def __init__(self, source, nodes, stack):
        self.source = self.base = source
        paths = files(source, nodes)
        self.original = {p: identity(p) for p in paths}
        self.local = {}
        self.stats = dict(mode="direct", staged_bytes=0)
        begin = time.monotonic()
        value = os.getenv("CCLD_REPLAY_SCRATCH", "auto")
        if value == "off" or nodes <= 0:
            return
        scratch = Path(tempfile.gettempdir() if value == "auto" else value)
        require(scratch.is_absolute() and scratch.is_dir(), "Set CCLD_REPLAY_SCRATCH to an existing absolute directory")
        if value == "auto" and (filesystem(source / "rolling") not in NETWORK or filesystem(scratch) not in LOCAL):
            return
        require(not scratch.resolve().is_relative_to(source.resolve()), "Keep replay scratch outside archive")
        total = sum(item[0][2] for item in self.original.values())
        # Avoid turning a large job into unbounded storage or memory pressure.
        try:
            if total > min(16 * GiB, (shutil.disk_usage(scratch).free - GiB) // 2):
                self.stats["fallback"] = "space"
                return
            with contextlib.ExitStack() as temp:
                folder = Path(temp.enter_context(tempfile.TemporaryDirectory(prefix="ccld-read-", dir=scratch)))
                jobs = zip(paths, files(folder, nodes), self.original.values())
                with ThreadPoolExecutor(max_workers=min(8, nodes) if sqlite3.threadsafety else 1) as pool:
                    checked = list(pool.map(copy_one, jobs))
                stack.enter_context(temp.pop_all())
        except OSError as err:
            if err.errno not in (errno.EDQUOT, errno.ENOSPC, errno.EROFS, errno.EACCES):
                raise
            self.stats["fallback"] = "scratch_unavailable"
            return
        self.base = folder
        self.local = dict(zip(files(folder, nodes), checked))
        self.stats.update(mode="local_verified", staged_bytes=total, stage_s=time.monotonic() - begin)

    def verify(self):
        for path, expected in self.local.items():
            require(identity(path) == expected, "Replay scratch changed during analysis")
        for i, (path, expected) in enumerate(self.original.items()):
            require(identity(path) == expected and not (self.source / f"collector-failed-{i}").exists(),
                    "Sealed source changed during replay")
