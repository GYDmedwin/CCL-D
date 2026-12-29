"""Job-local bounded RCCL offline capture, optional clock observations, no changes to the library ABI."""

from __future__ import annotations
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import contextlib
import json
import hashlib
import math
import os
from pathlib import Path
import selectors
import queue
import threading
import signal
import socket
import sqlite3
import struct
import sys
import time
import zlib
import functools
import tempfile
import fcntl
import faulthandler

SIZE = 2088
HEAD = struct.Struct("<III4xQQQ32xII")
IDENTITY = struct.Struct(f"<8xI4xQQ40xII{SIZE - HEAD.size}x")
BATCH = 1024  # maximum number of records in one compressed stream part
COMMIT_RECORDS = 4 * BATCH
COMMIT_NS = 500_000_000
PAGE_BYTES = 4096
MAX_SEQ = (1 << 63) - 1
AUX_STREAMS = ("/p2p", "/a2a", "/mesh", "/a2agap")


def stream_suffix(kind, seq, raw):
    if kind == 15:
        if seq >> 63 or not seq or raw[12:16] != b"A2A1" or raw[96:100] not in (
                b"\1\0\0\0", b"\2\0\0\0", b"\3\0\0\0", b"\4\0\0\0"):
            raise ValueError("Invalid exchange namespace")
        return {1:"/a2a", 2:"/a2a", 3:"/mesh", 4:"/a2agap"}[raw[96]]
    return "/p2p" if seq >> 63 else ""
PREFACE = b"CCLDMS01"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def place_observer(role, workers=0):
    """An opt-in launcher plan may leave whole spare cores in the job mask.

    Only run inside a new collector or Watch process, before spawning threads.
    Neither the training mask nor the polling cores are available to us.
    """
    plan_text = os.getenv("CCLD_EP_CPU_PLAN")
    if not plan_text or os.getenv("CCLD_OBSERVER_PLACEMENT") != "1":
        return
    try:
        from ccld.tools.affinity import physical
        from ccld.tools.ep_launch import validate
        allowed = os.sched_getaffinity(0)
        cores = {cpu for group in physical(allowed).values() for cpu in group}
        plan = json.loads(plan_text)
        validate(plan, int(os.getenv("CCLD_TRAIN_RANKS_PER_NODE", "0")), cores)
        spare = cores - {cpu for train, probe in plan for cpu in (*train, probe)}
        # The local collector and the coordinator also need CPU time.
        if len(spare) < workers + 2:
            return
        os.sched_setaffinity(0, spare)
        print("CCLD_AUX_PLACEMENT", role, sorted(spare), flush=True)
    except (AttributeError, ImportError, OSError, TypeError, ValueError, OverflowError) as exc:
        print("CCLD_AUX_PLACEMENT unavailable", role, exc, file=sys.stderr, flush=True)


def settings():
    n = int(os.getenv("CCLD_OFFLINE_KEEP_OPS", "0"))
    t = float(os.getenv("CCLD_OFFLINE_KEEP_SECONDS", "0"))
    cap = int(os.getenv("CCLD_OFFLINE_MAX_MIB", "256"))
    require(
        0 <= n <= MAX_SEQ and math.isfinite(t) and 0 <= t < 1e10 and 8 <= cap < 1 << 20,
        "Invalid rolling settings. KEEP_OPS and KEEP_SECONDS must be nonnegative; MAX_MIB >= 8.",
    )
    return {"ops": n, "seconds": t, "mib": cap} if (n or t) else None


def post(p, item):
    # Concurrent read-only replays may publish independent reports. Do not
    # share or truncate another process's temporary file.
    fd, name = tempfile.mkstemp(dir=p.parent, prefix=p.name + ".", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(item, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(name, p)
    finally:
        Path(name).unlink(missing_ok=True)


# Single watcher, fixed inode: readers never need a lease on an inode
# concurrently being renamed/unlinked on a remote filesystem. This is a
# disposable hint, not a recovery checkpoint. A torn slot has no authority.
_ACK = struct.Struct("<16sQQ")
_SLOT = _ACK.size + 16


def _slot(epoch, index, position):
    body = _ACK.pack(bytes.fromhex(epoch), index, position)
    return body + hashlib.blake2s(body, digest_size=16).digest()


def checkpoint(path, item):
    """Publish a retention hint only after the output and recovery checkpoint."""
    post(path, item)
    if item.get("error"):
        return
    try:
        payload = b"".join(_slot(epoch, i, pos)
                           for i, (epoch, pos) in enumerate(zip(item["epoch"], item["cursor"]))
                           if type(pos) is int and 0 <= pos <= MAX_SEQ)
        if len(payload) != len(item["epoch"]) * _SLOT:
            return
        fd = os.open(path.with_name("watch.ack"), os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        try:
            # Short writes are safe. Only intact records can advance retention.
            os.pwrite(fd, payload, 0)
        finally:
            os.close(fd)
    except (OSError, ValueError, TypeError, KeyError, struct.error):
        # A missing hint pins more history. Do not acknowledge ahead of output.
        return


def read_ack(path, index, epoch):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            data = os.pread(fd, _SLOT, index * _SLOT)
        finally:
            os.close(fd)
        if len(data) == _SLOT:
            pos = _ACK.unpack_from(data)[2]
            if data == _slot(epoch, index, pos):
                return pos
    except (OSError, ValueError, struct.error):
        pass
    return 0


class AckPoller:
    """At most one in-flight filesystem read per node, outside the collector."""
    def __init__(self, path, index, epoch):
        self.latest = 0
        self.stop = threading.Event()

        def update():
            while not self.stop.is_set():
                self.latest = read_ack(path, index, epoch)
                self.stop.wait(0.25)

        self.thread = threading.Thread(target=update, name="ccld-ack", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(0.25)


LENGTH = struct.Struct("<H")


# One speculative padding length per wire kind. This is only a cost hint:
# compare the entire omitted suffix on EVERY frame, including unfamiliar ABIs.
# bytes.endswith compares long runs in bulk; rstrip then handles the boundary.
_TAILS = [(SIZE, b"")] * 256


def compact(raw):
    if len(raw) == SIZE:
        kind = raw[8]
        end, zeros = _TAILS[kind]
        data = (raw[:end] if raw.endswith(zeros) else raw).rstrip(b"\0")
        if not end - 128 < len(data) <= end:
            width = min(SIZE, (len(data) + 127) & ~127)
            _TAILS[kind] = width, bytes(SIZE - width)
    else:
        data = raw.rstrip(b"\0")
    return LENGTH.pack(len(data)) + data


def unpack(blob):
    yield from unpack_data(inflate(blob))


def inflate(blob):
    stream = zlib.decompressobj()
    data = stream.decompress(blob, BATCH * (SIZE + 2) + 1)
    require(
        stream.eof and not stream.unused_data and 0 < len(data) <= BATCH * (SIZE + 2),
        "Invalid, damaged or oversized retention block",
    )
    return data


def unpack_data(data):
    off, limit = 0, len(data)
    length = LENGTH.unpack_from
    while off < limit:
        if off + 2 > limit:
            raise ValueError("Truncated retention record")
        (n,) = length(data, off)
        off += 2
        end = off + n
        if not 0 < n <= SIZE or end > limit:
            raise ValueError("Invalid retention row size")
        yield data[off:end].ljust(SIZE, b"\0")
        off = end


@functools.lru_cache(maxsize=4096)
def tag_for(comm, rank):
    return f"{comm:016x}/{rank}"


class TransactionSlotBusy(TimeoutError):
    """Only contention on the sidecar read lock. No SQLite snapshot has started."""

    def __init__(self, node):
        self.node = node
        super().__init__(f"{node}: rolling transaction slot busy")


@contextlib.contextmanager
def transaction_slot(path, writer=False, *, timeout=5.0):
    """Serialize short read snapshots with commits before acquiring SQLite locks.

    Avoid cross-client shared-to-exclusive upgrades on network filesystems.
    Do not hold this lock during compression, decoding, or waiting for ACKs.
    SQLite itself stays locked normally, even if a client ignores this guard.
    """
    with path.with_suffix(".txn").open("r+b" if writer else "rb") as guard:
        until = time.monotonic() + timeout
        while True:
            try:
                mode = fcntl.LOCK_EX if writer else fcntl.LOCK_SH
                fcntl.flock(guard, mode | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    if not writer:
                        raise TransactionSlotBusy(path.parent.name) from None
                    raise TimeoutError("No progress acquiring rolling transaction slot")
                time.sleep(0.003 if writer else 0.01)
        yield


class Window:
    """Rows are whole-operation parts. Every transaction commits data and cutoffs together."""

    def __init__(self, path, cfg, clock=time.monotonic_ns):
        self.cfg, self.clock = cfg, clock
        self.path = Path(path)
        self.path.touch(mode=0o600, exist_ok=False)
        self.path.with_suffix(".txn").touch(mode=0o600, exist_ok=False)
        self.db = sqlite3.connect(str(path))
        # Large training blocks otherwise churn thousands of 4 KiB
        # overflow pages at each rotation. Keep small files fine-grained;
        # target at least 4096 pages when increasing the allocation unit.
        budget = int(cfg["mib"] * (1 << 20) * 0.47)
        self.page_bytes = PAGE_BYTES
        while self.page_bytes < 32768 and 2 * self.page_bytes * 4096 <= budget:
            self.page_bytes *= 2
        # SQLite allocates this on demand. Fit the reclaim transaction and
        # its indexes, without letting the cache grow with an unbounded TTL.
        self.cache_kib = max(4096, min(131072, budget // 4096))
        self.db.execute("PRAGMA page_size=" + str(self.page_bytes))
        self.db.execute("PRAGMA cache_size=-" + str(self.cache_kib))
        self.db.executescript(
            """
            PRAGMA journal_mode=DELETE;
            PRAGMA synchronous=NORMAL;
            PRAGMA temp_store=MEMORY;
            CREATE TABLE meta(k TEXT,kind INTEGER,raw BLOB,part INTEGER,PRIMARY KEY(k,kind)) WITHOUT ROWID;
            CREATE TABLE cuts(k TEXT PRIMARY KEY,cut INTEGER) WITHOUT ROWID;
            CREATE TABLE parts(k TEXT,op INTEGER,lo INTEGER,part INTEGER,stamp INTEGER,body BLOB,
              UNIQUE(k,op,part));
            -- A reader can advance by committed part, without scanning retained payloads.
            -- Cover reader pinning without fetching every large payload.
            CREATE INDEX by_part ON parts(part,k,lo,op);
            CREATE INDEX by_stamp ON parts(k,stamp,lo);
            CREATE INDEX meta_by_part ON meta(part);
            CREATE TABLE pulse(epoch TEXT,head INTEGER,evicted INTEGER,unsafe INTEGER,drops INTEGER,sealed INTEGER);
            INSERT INTO pulse VALUES(lower(hex(randomblob(16))),0,0,0,0,0);
            CREATE TRIGGER retire AFTER DELETE ON parts BEGIN
                UPDATE pulse SET evicted=OLD.part WHERE evicted < OLD.part;
            END;
            CREATE TABLE anchors(comm TEXT PRIMARY KEY,seq INTEGER,ts INTEGER) WITHOUT ROWID;
        """
        )
        # Reserve half for a transient rollback journal and leave headroom for filesystem blocks.
        self.page_bytes = self.db.execute("PRAGMA page_size").fetchone()[0]
        self.limit = budget // self.page_bytes
        self.db.execute("PRAGMA max_page_count=" + str(self.limit))
        self.open = collections.defaultdict(set)
        self.high = {}
        self.drop_through = collections.defaultdict(int)
        self.starts = set()
        self.ended = set()
        self.stream_losses = 0
        self.received_heartbeats = 0
        self.terminations = dict(comm_end=0, owner_exit=0, unverified_eof=0,
                                 truncated_streams=0, lost_with_open_ops=0)
        self.blocks = {}
        self.staged = []
        self.staged_lo = {}
        self.group_commits = False
        self.grouped_parts = 0
        self.meta = {}
        self.clock_log = None
        self.part = 0
        self.count = self.used = self.dropped = self.pressure = self.late = 0
        self.gaps = set()
        self.last = self.clock()
        self.ttl = int(cfg["seconds"] * 1e9)
        self.origin = {}
        self.anchor_changes = {}
        self.first_possible_expiry = self.last + self.ttl
        self.last_expire = self.last
        self.commit_records = min(COMMIT_RECORDS, max(1, self.limit * self.page_bytes // (4 * SIZE)))
        self.next_pressure_check = self.last
        self.max_flush_ns = self.flush_ns = self.flush_count = 0
        self.largest_commit = self.catchup_commits = 0
        self.watch = None
        self.ack = self.next_check = self.blocked = self.first_trim = 0
        self.pinned = {}
        self.unread_evictions = 0
        self.epoch = self.db.execute("SELECT epoch FROM pulse").fetchone()[0]

    def protect_reader(self, base, index, background=False):
        path = Path(base) / "watch.ack"
        self.watch = path, index
        self.poller = AckPoller(path, index, self.epoch) if background else None

    def _advance_reader(self, now, force=False):
        if self.watch is None or (not force and now < self.next_check):
            return
        self.next_check = now + 250_000_000
        pos = self.poller.latest if self.poller else read_ack(*self.watch, self.epoch)
        if not self.ack < pos <= self.part:
            return
        # Hold the full operation if its start straddles the acknowledged batch.
        # Query once per advancing checkpoint, not once per record.
        # No writes or SH->EX upgrades here. Allow the independent
        # Watch snapshot to proceed while refreshing the writer's pins.
        with transaction_slot(self.path):
            self.pinned = dict(self.db.execute(
                "SELECT k,min(lo) FROM parts INDEXED BY by_part WHERE part>? GROUP BY k", (pos,)
            ))
        self.ack = pos

    def ingest(self, raw, decoded=None, packed=None):
        magic, version, kind, comm, seq, _, rank, world = (
            HEAD.unpack_from(raw) if decoded is None else decoded)
        require(
            magic == 0x444C4343
            and version in (1, 2)
            and rank < world
            and kind in (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 15),
            "Bad RCCL record",
        )
        k = tag_for(comm, rank)
        if kind == 1:
            require(
                k not in self.starts, "Duplicate registration or writer reconnected; inspect coverage"
            )
            if self.clock_log:
                self.clock_log.observe_init(raw)
            self.starts.add(k)
        require(k in self.starts and k not in self.ended, "Record outside communicator lifetime")
        self.count += 1
        stream_records = 0
        if kind in (1, 5, 8, 11):
            if kind == 5:
                # The latest liveness state overwrites older heartbeats in
                # meta. Count arrivals before coalescing, even within a cut.
                self.received_heartbeats += 1
            if kind in (8, 11):
                self.ended.add(k)
            if kind == 8:
                self.terminations["comm_end"] += 1
            if kind == 11:
                self.stream_losses += 1
                verified = struct.unpack_from("<I", raw, 12)[0] == 1
                self.terminations["owner_exit" if verified else "unverified_eof"] += 1
                # Stream counts, not PID counts. Auxiliary exchange plans have
                # separate coverage. A zero open count never certifies a clean EOF.
                if raw[232:296].split(b"\0", 1)[0] == b"truncated_rank_record":
                    self.terminations["truncated_streams"] += 1
                if self.open.get(k) or self.open.get(k + "/p2p"):
                    self.terminations["lost_with_open_ops"] += 1
            self.meta[k, kind] = raw
        else:
            if kind == 6:
                self.dropped += 1
            if (
                kind == 7
                and version == 1
                and raw[100:104] == b"\0" * 4
                and struct.unpack_from("<I", raw, 12)[0] not in (3, 4)
            ):
                self.gaps.add(k)
            # Preserve the native slow-window phase even if the first ordinary collective is retired.
            if (
                kind == 4
                and rank == 0
                and not (seq >> 63)
                and (comm not in self.origin or seq < self.origin[comm][0])
            ):
                op = raw[168:184].split(b"\0", 1)[0].lower().replace(b"_", b"")
                size = struct.unpack_from("<Q", raw, 56)[0]
                fence = raw[232:296].split(b"\0", 1)[0] in (b"completion_only", b"plan_completion")
                if not fence and (op != b"allreduce" or size > 4):
                    self.origin[comm] = (seq, struct.unpack_from("<Q", raw, 32)[0])
                    self.anchor_changes[f"{comm:016x}"] = self.origin[comm]
            if kind == 15:
                k += stream_suffix(kind, seq, raw)
            elif seq >> 63:
                require(kind in (2, 4, 6) and raw[99] & 32, "Unknown ordinal namespace")
                k += "/p2p"
                seq &= MAX_SEQ
            if not seq:
                self.gaps.add(k)
            if seq <= self.drop_through[k]:
                self.late += 1
                self.gaps.add(k)
                return
            self.high[k] = max(seq, self.high.get(k, 0))
            if kind == 2:
                self.open[k].add(seq)
            elif kind in (4, 6):
                self.open[k].discard(seq)
            group = self.blocks.get(k)
            if group is None:
                group = self.blocks[k] = [seq, seq, bytearray(), 0]
            if seq < group[0]:
                group[0] = seq
            if seq > group[1]:
                group[1] = seq
            group[2].extend(compact(raw) if packed is None else packed)
            group[3] += 1
            stream_records = group[3]
        self.used += 1
        # Keep each payload readable by older versions while amortizing
        # filesystem transactions across the active rank streams.
        if self.used >= self.commit_records or (stream_records >= BATCH and not self.group_commits):
            self.flush()
        elif stream_records >= BATCH:
            # A full codec block ends a logical part, not necessarily a
            # transaction. Keep original order and metadata. Both the
            # receive-page age guard and the transaction byte budget apply.
            for key, (lo, _, _, _) in self.blocks.items():
                self.staged_lo[key] = min(lo, self.staged_lo.get(key, lo))
            self.staged.append((self.blocks, self.meta, self.clock()))
            self.blocks, self.meta = {}, {}

    def _next_trim(self, k, now):
        # Never cut through an observed, still-running operation.
        high = self.high[k]
        cut = high - self.cfg["ops"] if self.cfg["ops"] else 0
        if self.ttl and now >= self.first_possible_expiry:
            # Completions can arrive out of issue order. Keep the entire prefix
            # needed by the oldest operation with *any* record still in the TTL.
            first = self.db.execute(
                "SELECT min(lo) FROM parts WHERE k=? AND stamp>=?",
                (k, now - self.ttl),
            ).fetchone()
            cut = max(cut, first[0] - 1 if first[0] is not None else high)
        cut = min(cut, min(self.open[k], default=high + 1) - 1)
        if self.watch is not None and k in self.pinned and cut >= self.pinned[k]:
            self.blocked += 1
            cut = self.pinned[k] - 1
        return cut

    def _delete(self, k, cut):
        if not self.first_trim:
            self.first_trim = self.part
        self.db.execute("DELETE FROM parts WHERE k=? AND op<=?", (k, cut))
        self.db.execute("INSERT OR REPLACE INTO cuts VALUES (?,?)", (k, cut))

    def _reclaim(self, *, required=True):
        # At pressure remove only the oldest fully finished prefixes. Keep at least one op per stream.
        changed = {}
        with transaction_slot(self.path, writer=True), self.db:
            # Reclaim acknowledged data first. Only an actual allocation
            # failure may evict unread rows, never speculative maintenance.
            for allow_unread in (False, True):
                if allow_unread and (changed or not required or not self.pinned):
                    break
                # The budget is shared. Select one node-local age boundary
                # over *eligible* blocks, not one fraction of every domain.
                # A recently created stream must not lose its warm-up just
                # because another domain has hours of acknowledged traffic.
                limits = {}
                earliest = latest = None
                for k, high in self.high.items():
                    stop = min(min(self.open[k], default=high), high)
                    # A terminal event in this transaction may refer to an
                    # earlier, already acknowledged entry. It has no durable
                    # part number yet, so no reader could have consumed it.
                    if k in self.blocks:
                        stop = min(stop, self.blocks[k][0])
                    stop = min(stop, self.staged_lo.get(k, stop))
                    if not allow_unread:
                        stop = min(stop, self.pinned.get(k, stop))
                    lo, hi = self.db.execute(
                        "SELECT min(part),max(part) FROM parts WHERE k=? AND op<?", (k, stop)
                    ).fetchone()
                    if lo is not None:
                        limits[k] = stop
                        earliest = lo if earliest is None else min(lo, earliest)
                        latest = hi if latest is None else max(hi, latest)
                if earliest is None:
                    continue
                # A large proactive DELETE can hold the journal for the
                # whole read barrier. Bound its expected transfer size using
                # the live store capacity, retaining one common age cut.
                # Counts and byte density can vary, so this is a target,
                # not a byte limit. Keep emergency reclaim unfragmented.
                slices = 8
                if self.watch is not None and not required:
                    slices = max(slices, self.limit * self.page_bytes // (10 << 20))
                through = earliest + (latest - earliest) // slices
                for k, stop in limits.items():
                    cut, = self.db.execute(
                        "SELECT max(op) FROM parts WHERE k=? AND op<? AND part<=?",
                        (k, stop, through)).fetchone()
                    if cut is not None and cut > self.drop_through[k]:
                        self._delete(k, cut)
                        changed[k] = cut
                if allow_unread and changed:
                    self.unread_evictions += 1
        if changed:
            self.drop_through.update(changed)
            self.pressure += 1
        else:
            require(not required, "Offline budget exhausted by pinned or in-flight evidence")

    def _reserve_pages(self, now):
        # Once per commit interval, reclaim completed prefixes before an
        # insertion can trigger a full transaction rollback on shared storage.
        if now < self.next_pressure_check:
            return
        self.next_pressure_check = now + COMMIT_NS
        pages = self.db.execute("PRAGMA page_count").fetchone()[0]
        free = self.db.execute("PRAGMA freelist_count").fetchone()[0]
        if pages - free >= (self.limit * 15) // 16:
            self._reclaim(required=False)

    def flush(self, final=False):
        now = self.clock()
        expire = self.ttl and (now - self.last_expire >= min(self.ttl, 1_000_000_000) or final)
        if not self.used and not expire and not (final and self.gaps):
            return
        if self.watch is not None:
            self._advance_reader(now)
            for k, lo in self.staged_lo.items():
                self.pinned[k] = min(lo, self.pinned.get(k, lo))
            for k, (lo, _, _, _) in self.blocks.items():
                self.pinned[k] = min(lo, self.pinned.get(k, lo))
        chunks = self.staged
        if self.blocks or self.meta or not chunks:
            chunks.append((self.blocks, self.meta, now))
        self.grouped_parts += len(chunks) - 1
        batch, metadata = [], []
        for blocks, meta, stamp in chunks:
            self.part += 1
            batch.extend((k, hi, lo, self.part, stamp, zlib.compress(b, 1))
                         for k, (lo, hi, b, _) in blocks.items())
            metadata.extend((k, t, zlib.compress(compact(blob), 1), self.part)
                            for (k, t), blob in meta.items())
        clock_rows = self.clock_log.collect(self.part) if self.clock_log else ()
        if self.used:
            self._reserve_pages(now)
        for attempt in range(12):
            changed = {}
            try:
                with transaction_slot(self.path, writer=True), self.db:
                    self.db.execute(
                        "UPDATE pulse SET head=?,unsafe=?,drops=?",
                        (self.part, len(self.gaps), self.dropped),
                    )
                    if clock_rows:
                        self.clock_log.write(self.db, clock_rows)
                    if self.gaps:
                        # Publish the identities with the warning, even when the
                        # offending record itself was older than the cutoff.
                        self.db.execute("CREATE TABLE IF NOT EXISTS unsafe_streams(k TEXT PRIMARY KEY) WITHOUT ROWID")
                        self.db.executemany("INSERT OR IGNORE INTO unsafe_streams VALUES (?)",
                                            ((k,) for k in self.gaps))
                    self.db.executemany(
                        "INSERT OR REPLACE INTO anchors VALUES (?,?,?)",
                        ((k, *v) for k, v in self.anchor_changes.items()),
                    )
                    self.db.executemany("INSERT OR REPLACE INTO meta VALUES (?,?,?,?)", metadata)
                    self.db.executemany(
                        "INSERT INTO parts VALUES (?,?,?,?,?,?)",
                        (r for r in batch if r[1] > self.drop_through[r[0]]),
                    )
                    for k in self.high:
                        if not (self.cfg["ops"] or expire):
                            continue
                        cut = self._next_trim(k, now)
                        if cut > self.drop_through[k]:
                            self._delete(k, cut)
                            changed[k] = cut
                self.drop_through.update(changed)
                break
            except sqlite3.OperationalError as exc:
                if "full" not in str(exc).lower() or attempt == 11:
                    raise
                self._reclaim()
        self.largest_commit = max(self.largest_commit, self.used)
        self.catchup_commits += self.used > 16 * BATCH
        self.used = 0
        # Storage latency belongs to the completed transaction. Charging
        # it to the following batch can force a series of tiny commits.
        self.last = self.clock()
        elapsed = self.last - now
        self.flush_count += 1
        self.flush_ns += elapsed
        self.max_flush_ns = max(self.max_flush_ns, elapsed)
        if expire:
            self.last_expire = now
        self.anchor_changes.clear()
        self.meta.clear()
        self.blocks.clear()
        self.staged.clear()
        self.staged_lo.clear()

    def finish(self, *, publish=None):
        self.flush(True)
        db = self.db
        if self.watch is not None:
            # Training has already closed all streams. Finish pending reads before
            # applying the final retention limit. A missing reader cannot block exit.
            until = time.monotonic() + 7
            while self.ack < self.part:
                self._advance_reader(self.clock(), True)
                if self.ack >= self.part or time.monotonic() >= until:
                    break
                time.sleep(0.15)
            now = self.clock()
            with transaction_slot(self.path, writer=True), db:
                for k in self.high:
                    cut = self._next_trim(k, now)
                    if cut > self.drop_through[k]:
                        self._delete(k, cut)
                        self.drop_through[k] = cut
        result = {
            "version": 2,
            "watch_head": self.part,
            "reader_ack": self.ack if self.watch else None,
            "delayed_trims": self.blocked,
            "first_trim_batch": self.first_trim or None,
            "cfg": self.cfg,
            "received": self.count,
            "received_heartbeats": self.received_heartbeats,
            "streams": len(self.starts),
            "unfinished_streams": len(self.starts - self.ended),
            "rank_stream_losses": self.stream_losses,
            "stream_terminations": dict(self.terminations),
            "source_drops": self.dropped,
            "ambiguous_streams": sorted(self.gaps),
            "late_after_cut": self.late,
            "pressure_evictions": self.pressure,
            "unread_pressure_evictions": self.unread_evictions,
            "db_bytes": self.path.stat().st_size,
            "commit_count": self.flush_count,
            "largest_commit_records": self.largest_commit,
            "catchup_commits": self.catchup_commits,
            "grouped_parts": self.grouped_parts,
            "page_bytes": self.page_bytes,
            "cache_kib": self.cache_kib,
            "commit_total_ms": self.flush_ns / 1e6,
            "commit_max_ms": self.max_flush_ns / 1e6,
            "parts": db.execute("SELECT count(*) FROM parts").fetchone()[0],
            "origin": {f"{k:016x}": v for k, v in self.origin.items()},
            "cuts": dict(db.execute("SELECT k,cut FROM cuts")),
        }
        # A positive seal certifies the final committed prefix. NFS clients may
        # cache a negative lookup for an external status file for many seconds.
        good = bool(self.count and self.starts and self.starts == self.ended and not self.gaps)
        with transaction_slot(self.path, writer=True), db:
            db.execute(
                "UPDATE pulse SET sealed=?,unsafe=?,drops=?",
                (1 if good else -1, len(self.gaps), self.dropped),
            )
            # Publish the immutable manifest before readers can observe
            # the terminal SQL commit. A failed rename rolls the seal back.
            # Full coverage requires both the manifest and the matching DB seal.
            if publish is not None:
                publish(result)
        db.close()
        return result


def _death_notification(selector, process, handles):
    """Wake the receiver on process exit even when no new socket data arrives.

    A descriptor only wakes the selector. Exit still requires the original
    peer identity including its start time, never a readiness indication alone.
    """
    if process is None or not hasattr(os, "pidfd_open"):
        return None
    handle = None
    try:
        handle = handles.enter_context(os.fdopen(os.pidfd_open(process[0]), 'rb', buffering=0))
        selector.register(handle, selectors.EVENT_READ, "exit")
        return handle
    except (OSError, ValueError):
        if handle is not None:
            handle.close()
        return None


def receive_frames(sockpath, stopped, emit, *, publish_ready=False):
    from ccld.tools.live_transport import process_exited, rank_stream_lost_record
    from ccld.tools.wait_observation import peer_process

    # EOF identifies a stream closure. The owning process can still be
    # tearing down. Confirm its identity and exit without stalling other sockets.
    with contextlib.ExitStack() as handles, selectors.DefaultSelector() as sel, \
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
        # Automatic preload clients use the public socket inode as READY.
        # bind() creates that inode before the kernel accepts connections.
        # Publish only after listen(), atomically and without replacing an
        # existing endpoint. Managed clients wait for the explicit message.
        address = sockpath.with_name(".bind-" + sockpath.name) if publish_ready else sockpath
        srv.bind(str(address))
        try:
            srv.listen(256)
            srv.setblocking(False)
            sel.register(srv, selectors.EVENT_READ)
            if publish_ready:
                os.link(address, sockpath)
        finally:
            if publish_ready:
                address.unlink(missing_ok=True)
        print("CCLD_OFFLINE_READY", flush=True)
        active = {}
        closing = []
        # Watch the original SO_PEERCRED owner as soon as the connection is
        # accepted. fork() can keep the socket open after this process exits.
        by_handle, by_peer, polling = {}, {}, set()
        next_poll = 0.0
        host = socket.gethostname().encode()[:63]
        deadline = None
        retry = 0.001

        def disarm(peer):
            polling.discard(peer)
            handle = by_peer.pop(peer, None)
            if handle is not None:
                del by_handle[handle]
                sel.unregister(handle)
                handle.close()

        while True:
            if stopped() and deadline is None:
                deadline = time.monotonic() + 10
            waiting = any(item[-1] is None for item in closing)
            events = sel.select(retry if waiting else 0.05)
            retry = min(0.05, retry * 2) if waiting and not events else 0.001
            now = time.monotonic()
            for peer_state in closing[:]:
                process, ranks, until, partial, handle = peer_state
                exited = process_exited(process)
                if exited or now >= until:
                    emit(b"".join(rank_stream_lost_record(identity, op, exited, host, partial=partial)
                                  for identity, op in ranks.items()))
                    emit(None)
                    if handle is not None:
                        sel.unregister(handle)
                        handle.close()
                    closing.remove(peer_state)
            if stopped() and not events and not active and not closing:
                break
            if deadline and now > deadline:
                raise ValueError("Offline streams did not drain")
            # A pidfd and its socket can be ready in the same poll. Handle
            # each stream once and only mark loss after draining queued bytes.
            dead = set()
            ready = {}
            if polling and now >= next_poll:
                next_poll = now + 0.05
                for peer in polling:
                    if process_exited(active[peer][2]):
                        dead.add(peer)
            for key, _ in events:
                if key.data == "exit":
                    peer = by_handle.get(key.fileobj)
                    if peer is not None:
                        disarm(peer)
                        if process_exited(active[peer][2]):
                            dead.add(peer)
                        else:
                            polling.add(peer)
                    continue
                peer = key.fileobj
                if peer is srv:
                    stream, _ = srv.accept()
                    stream.setblocking(False)
                    process = peer_process(stream)
                    active[stream] = (b"", False, process, {})
                    sel.register(stream, selectors.EVENT_READ)
                    if process is not None:
                        notice = _death_notification(sel, process, handles)
                        if notice is None:
                            polling.add(stream)
                        else:
                            by_handle[notice] = stream
                            by_peer[stream] = notice
                            # The PID might already have been reused between
                            # reading peer credentials and opening the pidfd.
                            if process_exited(process):
                                disarm(stream)
                                dead.add(stream)
                    continue
                ready[peer] = None
            for peer in dead:
                ready[peer] = None
            for peer in ready:
                while True:
                    tail, seen, process, ranks = active[peer]
                    try:
                        block = peer.recv(128 * SIZE)
                    except BlockingIOError:
                        if peer not in dead:
                            break
                        # Owner exit proved independently. No more owner bytes
                        # can arrive, even if idle children retain a descriptor.
                        block = b""
                    if not block:
                        disarm(peer)
                        require(seen and (not tail or ranks), "Interrupted or unregistered socket stream")
                        if ranks:
                            if process is not None and not process_exited(process):
                                notice = _death_notification(sel, process, handles)
                                closing.append((process, ranks, now + 1, bool(tail), notice))
                                retry = 0.001
                            else:
                                # Capture the proven loss now, before waiting for
                                # an unrelated peer to flush its last snapshot.
                                emit(b"".join(rank_stream_lost_record(identity, op, process is not None,
                                                                   host, partial=bool(tail))
                                              for identity, op in ranks.items()))
                                emit(None)
                        sel.unregister(peer)
                        del active[peer]
                        peer.close()
                        break
                    buf = tail + block
                    if not seen and len(buf) >= len(PREFACE):
                        if buf.startswith(PREFACE):
                            buf = buf[len(PREFACE):]
                        seen = True
                    end = len(buf) // SIZE * SIZE
                    for kind, comm, op, rank, world in IDENTITY.iter_unpack(memoryview(buf)[:end]):
                        identity = (comm, rank, world)
                        if kind == 1:
                            ranks[identity] = 0
                        elif kind == 8:
                            ranks.pop(identity, None)
                        elif identity in ranks and not op >> 63:
                            ranks[identity] = max(ranks[identity], op)
                    if end:
                        emit(buf[:end])
                    active[peer] = (buf[end:], seen, process, ranks)
                    if peer not in dead:
                        break
            if not events:
                emit(None)


RECEIVE_BYTES = 128 << 20
RECEIVE_FRAMES = 128
RECEIVE_BLOCKS = 4096
_RECEIVE_MEMBER = struct.Struct("<II")  # Stored bytes, uncompressed bytes.


def _receive_members(page):
    """Stream one logical packet at a time, even on very compressible pages."""
    pos = 0
    view = memoryview(page)
    while pos < len(page):
        require(pos + _RECEIVE_MEMBER.size <= len(page), "Truncated offline receive header")
        length, raw_size = _RECEIVE_MEMBER.unpack_from(view, pos)
        pos += _RECEIVE_MEMBER.size
        require(0 < length <= raw_size <= RECEIVE_FRAMES * SIZE and raw_size % SIZE == 0
                and pos + length <= len(page), "Invalid offline receive length")
        part = view[pos:pos + length]
        pos += length
        if raw_size == length:
            yield part.tobytes()
        else:
            stream = zlib.decompressobj()
            raw = stream.decompress(part, raw_size + 1)
            require(stream.eof and not stream.unused_data and len(raw) == raw_size,
                    "Damaged compressed offline receive packet")
            yield raw


def _prepare(block):
    # No SQLite, per-stream state, or admission decisions in this stage.
    packet = []
    for off in range(0, len(block), SIZE):
        raw = block[off:off + SIZE]
        header = HEAD.unpack_from(raw)
        packed = None if header[2] in (1, 5, 8, 11) else compact(raw)
        packet.append((raw, header, packed))
    return packet


def _prefetch_packets(pages):
    """Overlap packet inflation and exact packing with durable commits.

    Bound the staging area by expanded frames, not compressed pages. A single
    page may hold many packets. The foreground still owns all validation,
    ordering, commit and reader-pin decisions, even on disconnect.
    """
    output = queue.Queue(maxsize=48)  # each packet contains <=128 records
    cancelled = threading.Event()
    def offer(item):
        while not cancelled.is_set():
            try:
                output.put(item, timeout=.1)
                return True
            except queue.Full:
                pass
        return False

    def prepare():
        try:
            for page in pages:
                if page is None:
                    if not offer(()):
                        return
                    continue
                for block in _receive_members(page):
                    if not offer(_prepare(block)):
                        return
        except BaseException as err:
            offer(err)
        else:
            offer(None)

    worker = threading.Thread(target=prepare, name="ccld-pack", daemon=True)
    worker.start()
    try:
        while True:
            item = output.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item, not output.empty()
    finally:
        cancelled.set()
        worker.join()


def _commit_target(streams, room, staged, available):
    """Use existing, unconsumed frames to amortize slow shared-storage I/O.

    Preserve the stream codec limit, deadline and small-store byte guard.
    Count frames rather than compressed bytes: different protocols pack
    very differently. Never wait for a future packet to fill this target.
    """
    normal = max(COMMIT_RECORDS, min(16, streams) * BATCH)
    if available >= normal or staged >= normal:
        return min(room, 4 * normal, staged + available)
    return min(room, normal)


def drain(store, receive):
    # The RCCL writer has a short deadline. Decouple socket drains from
    # filesystem transactions. Only the consumer thread owns SQLite.
    ready = threading.Condition()
    pending = collections.deque()
    used = peak = compressed = merged = peak_pages = submitted = 0
    done = False
    errors = []
    # A slot is a storage page, not a socket read or a compression packet.
    # Fill each page to at least its average byte share before starting
    # another. A short idle flush is readable immediately. Never wait for
    # the page to fill or concatenate expanded pages on the consumer.
    page_target = (RECEIVE_BYTES + RECEIVE_BLOCKS - 1) // RECEIVE_BLOCKS

    def enqueue(block):
        nonlocal peak, used, compressed, merged, peak_pages, submitted
        size = len(block)
        require(size % SIZE == 0, "Partial offline receive record")
        with ready:
            pack = len(pending) >= 8
        if pack:
            encoded = zlib.compress(block, 1)
            if len(encoded) < size:
                block = encoded
                compressed += 1
        total = _RECEIVE_MEMBER.size + len(block)
        with ready:
            append = pending and len(pending[-1]) < page_target
            require(used + total <= RECEIVE_BYTES and (append or len(pending) < RECEIVE_BLOCKS),
                    f"Offline receive queue exhausted with {used} bytes in {len(pending)} blocks; coverage incomplete")
            if append:
                merged += 1
            else:
                pending.append(bytearray())
                peak_pages = max(peak_pages, len(pending))
            pending[-1].extend(_RECEIVE_MEMBER.pack(len(block), size))
            pending[-1].extend(block)
            used += total
            submitted += size // SIZE
            peak = max(peak, used)
            ready.notify()

    def pump():
        buf = bytearray()
        chunk = RECEIVE_FRAMES * SIZE

        def emit(data):
            if data:
                buf.extend(data)
                while len(buf) >= chunk:
                    enqueue(bytes(memoryview(buf)[:chunk]))
                    del buf[:chunk]
            elif buf:
                block = bytes(buf)
                buf.clear()
                enqueue(block)

        nonlocal done
        try:
            receive(emit)
            emit(None)
        except Exception as exc:
            errors.append(exc)
            # A later socket error must not erase earlier complete frames.
            # Do not retry a failed enqueue (its result may be ambiguous).
            if buf and len(buf) < chunk and not len(buf) % SIZE:
                try:
                    emit(None)
                except Exception as secondary:
                    errors.append(secondary)
        finally:
            with ready:
                done = True
                ready.notify()

    def pages():
        nonlocal used
        while True:
            with ready:
                if not pending and not done:
                    ready.wait(0.1)
                if pending:
                    page = pending.popleft()
                    used -= len(page)
                elif done:
                    return
                else:
                    page = None
            yield page

    reader = threading.Thread(target=pump, name="ccld-recv", daemon=True)
    reader.start()
    if isinstance(store, Window):
        room = max(1, store.limit * store.page_bytes // (4 * SIZE))
        consumed = 0
        with contextlib.closing(_prefetch_packets(pages())) as prepared:
            for packet, more in prepared:
                # A stale count only changes batch size, never ordering,
                # acknowledgement or the number of frames we consume.
                available = submitted - consumed
                consumed += len(packet)
                busy = more or available > len(packet)
                streams = len(store.starts) - len(store.ended) if busy else 0
                store.commit_records = _commit_target(streams, room, store.used, available)
                store.group_commits = store.commit_records > BATCH and busy
                before_loss = store.stream_losses
                for raw, header, packed in packet:
                    store.ingest(raw, header, packed)
                if store.stream_losses != before_loss or time.monotonic_ns() - store.last > COMMIT_NS:
                    store.flush()
    else:
        for page in pages():
            before_loss = getattr(store, "stream_losses", 0)
            for block in _receive_members(page) if page else ():
                for off in range(0, len(block), SIZE):
                    store.ingest(block[off : off + SIZE])
            if getattr(store, "stream_losses", 0) != before_loss or time.monotonic_ns() - store.last > COMMIT_NS:
                store.flush()
    reader.join()
    if errors:
        if isinstance(store, Window):
            store.flush()  # a committed prefix only, never a successful seal
        raise errors[0]
    return {"receive_peak_bytes": peak, "receive_compressed_blocks": compressed,
            "receive_peak_blocks": peak_pages, "receive_merged_blocks": merged}


def serve(base, index, sockpath, released=None):
    os.umask(0o077)
    cfg = settings()
    require(cfg, "Set CCLD_OFFLINE_KEEP_OPS or CCLD_OFFLINE_KEEP_SECONDS")
    folder = base / "rolling" / f"node-{index}"
    folder.mkdir(parents=True, exist_ok=False)
    require(
        sockpath.parent.stat().st_uid == os.getuid() and not sockpath.parent.stat().st_mode & 0o077,
        "Socket requires a private directory",
    )
    store = Window(folder / "recent.sqlite", cfg)
    auto = json.loads((base / "auto.json").read_text())
    raw_clock = os.environ.pop("CCLD_CLOCK_CONFIG", None)
    if raw_clock and auto.get("clock_bounds"):
        from rolling_clock import attach
        store.clock_log = attach(store, index, raw_clock, auto.get("clock_session"))
    if auto.get("watch"):
        store.protect_reader(base, index, background=True)
    stop = False

    def close(*_):
        nonlocal stop
        stop = True
        # One local diagnostic on slow shutdown before the launcher timeout.
        faulthandler.dump_traceback_later(15)

    signal.signal(signal.SIGTERM, close)
    signal.signal(signal.SIGINT, close)
    def stopped():
        nonlocal stop
        if not stop and released is not None and released():
            stop = True
        return stop

    try:
        receive_stats = drain(store, lambda emit: receive_frames(
            sockpath, stopped, emit, publish_ready=released is not None))
        sockpath.unlink(missing_ok=True)

        def publish(report):
            if auto.get("clock_bounds"):
                report["clock_samples"] = store.clock_log.total if store.clock_log else 0
            report.update(receive_stats)
            post(folder / "status.json", report)

        report = store.finish(publish=publish)
    except Exception:
        # A different NFS client can cache a negative lookup for the
        # launcher's failure marker. Publish terminal failure locally in
        # SQLite too. Do not mint a seal or modify any committed evidence.
        try:
            store.db.rollback()
            with transaction_slot(store.path, writer=True), store.db:
                store.db.execute("BEGIN")
                if store.db.execute("SELECT sealed FROM pulse").fetchone() == (0,):
                    store.db.execute("CREATE TABLE IF NOT EXISTS collector_interrupted(flag INTEGER)")
        except (OSError, TimeoutError, sqlite3.Error):
            pass  # the supervisor still publishes the separate marker
        raise
    finally:
        if store.clock_log:
            store.clock_log.sensor.close()
        if store.watch and store.poller:
            store.poller.close()
    faulthandler.cancel_dump_traceback_later()
    print("CCLD_OFFLINE_CLOSED", report["received"], flush=True)


def stream_manifest(db):
    """Validate terminal identities independently of the stored coverage flag."""
    streams, ends = {}, {}
    for k, kind, blob in db.execute("SELECT k,kind,raw FROM meta WHERE kind IN (1,8,11) ORDER BY k,kind"):
        (raw,) = unpack(blob)
        magic, version, t, c, _, _, r, nr = HEAD.unpack_from(raw)
        require(magic == 0x444C4343 and version == 1 and t == kind and r < nr
                and k == tag_for(c, r), "Inconsistent stream identity")
        if kind == 1:
            streams[k] = nr
        else:
            require(streams.get(k) == nr and k not in ends, "Unknown or duplicate terminal record")
            ends[k] = kind
    return streams, ends


def unsafe_streams(db, count):
    if not count:
        return set()
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='unsafe_streams'").fetchone():
        return None  # Older files have only an aggregate count.
    keys = {k for k, in db.execute("SELECT k FROM unsafe_streams")}
    require(len(keys) == count, "Ambiguous stream identities incomplete")
    return keys


def _sqlite_evidence(db, node, stopped=False):
    """Read only facts provable from a single committed snapshot.

    Do not manufacture a status file, counts of evicted records, or a
    retention policy. A missing sidecar is permanently a coverage gap.
    """
    pulse, = db.execute("SELECT epoch,head,evicted,unsafe,drops,sealed FROM pulse")
    epoch, head, evicted, unsafe, drops, sealed = pulse
    interrupted = stopped and sealed in (0, -1)
    require((sealed == 1 or interrupted) and epoch and head > 0 and 0 <= evicted <= head
            and unsafe == 0 and drops == 0,
            f"node {node} missing status.json without a clean SQLite seal")
    for table in ("parts", "meta"):
        lo, hi = db.execute(f"SELECT min(part),max(part) FROM {table}").fetchone()
        require(lo is None or 0 < lo <= hi <= head, f"node {node} invalid committed range")
    streams, ends = stream_manifest(db)
    open_keys = streams.keys() - ends.keys()
    require(streams and (not open_keys or interrupted) and (sealed != -1 or open_keys),
            f"node {node} missing status.json with inconsistent stream boundaries")
    origin = {k: (seq, ts) for k, seq, ts in db.execute("SELECT comm,seq,ts FROM anchors")}
    return dict(missing_status_node=node, watch_head=head, source_drops=drops,
                sqlite_seal=sealed, open_keys=sorted(open_keys),
                ambiguous_streams=[], streams=len(streams), unfinished_streams=len(open_keys),
                rank_stream_losses=sum(v == 11 for v in ends.values()),
                cuts=dict(db.execute("SELECT k,cut FROM cuts")), origin=origin)


def status_gap(nodes, interrupted=()):
    return dict(category="coverage_gap", kind="undetermined", roots=[],
                coverage_ok=False, missing_status_nodes=nodes, unsealed_nodes=list(interrupted),
                reason="missing status.json; using verified committed SQLite evidence only")


def readers(base, n, stack, excluded=None, *, workers=1, stopped=False):
    """Check sealed stores in node order. Only explicit replay opts into parallel I/O."""
    require(n > 0, "No registered streams")
    require(type(workers) is int and workers > 0, "Invalid replay worker count")
    width = min(n, workers, 8) if sqlite3.threadsafety else 1
    def check(i, owner):
        folder = base / "rolling" / f"node-{i}"
        path = (folder / "recent.sqlite").absolute()
        status = folder / "status.json"
        try:
            rep = json.loads(status.read_text())
        except FileNotFoundError:
            # Only absence permits recovery. A damaged or contradictory
            # manifest must still fail the existing integrity checks.
            require(not status.is_symlink() and (stopped or not (base / f"collector-failed-{i}").exists())
                    and not any(Path(str(path) + ext).exists() for ext in ("-journal", "-wal", "-shm")),
                    f"node {i} interrupted store; use recover.py on a stopped copy")
            rep = None
        else:
            require(isinstance(rep, dict) and rep["version"] == 2 and rep["received"]
                    and rep["streams"], f"node {i} missing records or different settings")
            if excluded is None:
                require(not rep["ambiguous_streams"] and not rep["unfinished_streams"],
                        f"node {i} interrupted or ambiguous stream, no automatic attribution")
            require(path.stat().st_size == rep["db_bytes"], "Truncated store")
        db = owner.enter_context(contextlib.closing(sqlite3.connect(
            path.as_uri() + "?mode=ro", uri=True, check_same_thread=width == 1)))
        # The caller takes exclusive ownership of this same open snapshot
        # after the future completes. Never re-open between integrity and seal.
        db.execute("BEGIN")
        require(db.execute("PRAGMA quick_check").fetchone() == ("ok",), "Damaged offline store")
        if rep is None:
            return db, _sqlite_evidence(db, i, stopped)
        require(
            db.execute("SELECT count(*) FROM parts").fetchone()[0] == rep["parts"],
            "Segment count changed",
        )
        return db, rep

    def ordered():
        if width == 1:
            for i in range(n):
                yield check(i, owners)
            return
        pending = collections.deque()
        for i in range(n):
            # Each worker owns a different stack. Only this thread changes owners.
            owner = owners.enter_context(contextlib.ExitStack())
            pending.append(pool.submit(check, i, owner))
            if len(pending) == width:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()

    # On any error drain workers before closing even unconsumed snapshots.
    with contextlib.ExitStack() as owners, contextlib.ExitStack() as tasks:
        if width > 1:
            pool = tasks.enter_context(ThreadPoolExecutor(max_workers=width, thread_name_prefix="ccld-seal"))
        result = _merge_readers(ordered(), excluded)
        stack.enter_context(owners.pop_all())
        return result


def _merge_readers(checked, excluded):
    sources = []
    cuts = collections.defaultdict(int)
    world = {}
    registered = collections.defaultdict(set)
    reports = []
    seen = set()
    cfg = None
    for i, (db, rep) in enumerate(checked):
        if "missing_status_node" not in rep:
            if cfg is None:
                cfg = rep["cfg"]
            require(isinstance(cfg, dict) and rep["cfg"] == cfg, f"node {i} missing records or different settings")
        reports.append(rep)
        bound = dict(db.execute("SELECT k,cut FROM cuts"))
        require(bound == rep["cuts"], "Retention boundary mismatch")
        for k, cut in bound.items():
            if k.endswith(AUX_STREAMS):
                cuts[k] = cut
            else:
                comm = k.split("/")[0]
                cuts[comm] = max(cuts[comm], cut)
        streams, ends = stream_manifest(db)
        unfinished = streams.keys() - ends.keys()
        losses = {k for k, kind in ends.items() if kind == 11}
        ambiguous = {k.rsplit("/",1)[0] if k.endswith(AUX_STREAMS) else k for k in rep["ambiguous_streams"]}
        head, unsafe, drops, sealed = db.execute("SELECT head,unsafe,drops,sealed FROM pulse").fetchone()
        unsafe_keys = unsafe_streams(db, unsafe)
        require(head == rep["watch_head"] and drops == rep["source_drops"]
                and unsafe == len(rep["ambiguous_streams"]) and ambiguous <= streams.keys()
                and (unsafe_keys is None or unsafe_keys == set(rep["ambiguous_streams"]))
                and len(streams) == rep["streams"] and len(unfinished) == rep["unfinished_streams"]
                and len(losses) == rep.get("rank_stream_losses", 0)
                and sealed == rep.get("sqlite_seal", -1 if unfinished or ambiguous else 1),
                f"node {i} terminal manifest or seal mismatch")
        if excluded is not None:
            for key in sorted(unfinished | ambiguous | losses):
                c = key.split("/")[0]
                excluded[c] = "missing, lost or ambiguous rank stream"
        for k, nr in streams.items():
            comm, rank = k.split("/")
            require(
                k not in seen and world.setdefault(comm, nr) == nr,
                "Duplicate or inconsistent initialization",
            )
            seen.add(k)
            registered[comm].add(int(rank))
        sources.append(db)
    require(seen, "No registered streams")
    for c, nr in world.items():
        if len(registered[c]) != nr:
            require(excluded is not None, "Missing communicator member")
            excluded[c] = "missing communicator member"
    return sources, cuts, world, reports


def stream(db, c, cuts):
    # Preserve raw wait/snapshot/fragment order within each operation.
    for k, blob in db.execute(
        "SELECT k,raw FROM meta WHERE k>=? AND k<? AND kind=1 ORDER BY k", (c + "/", c + "0")
    ):
        yield from unpack(blob)
    for k, op, body in db.execute(
        "SELECT k,op,body FROM parts WHERE k>=? AND k<? ORDER BY k,part", (c + "/", c + "0")
    ):
        if op <= cuts[c] and not k.endswith(AUX_STREAMS):
            continue
        for raw in unpack(body):
            _, _, kind, comm, seq, _, rank, _ = HEAD.unpack_from(raw)
            tag = f"{comm:016x}/{rank}" + stream_suffix(kind, seq, raw)
            require(k == tag and op >= (seq & MAX_SEQ), "Inconsistent operation key")
            if k.endswith(AUX_STREAMS):
                if (seq & MAX_SEQ) <= cuts[k]:
                    continue
            elif seq <= cuts[c]:
                continue
            yield raw
    for k, blob in db.execute(
        "SELECT k,raw FROM meta WHERE k>=? AND k<? AND kind<>1 ORDER BY k,kind", (c + "/", c + "0")
    ):
        yield from unpack(blob)


def exchange_gap(row):
    """Coverage is distinct from an H2 decision and from Dense sequence gaps."""
    return (row.get("category") == "exchange" and
            (row.get("exchange_status") not in ("consistent", "byte_mismatch", "candidate")
             or row.get("unknown_edges", 0) or row.get("plan_coverage") == "incomplete"))


def coverage_example(row):
    """One small, locatable example per cause, without a peer matrix."""
    return {k: row[k] for k in ("comm_hash", "op", "op_count", "reason",
                                 "exchange_status", "plan_coverage", "peer_coverage",
                                 "observed_directions", "expected_directions")
            if row.get(k) is not None}


def replay_issues(output, reports, excluded):
    issues = {}
    if excluded:
        comm = min(excluded)
        issues["excluded_domain"] = dict(comm_hash=comm, reason=excluded[comm])
    for kind in ("source_drops", "rank_stream_losses"):
        counts = {str(i): r[kind] for i,r in enumerate(reports) if r.get(kind)}
        if counts:
            issues[kind] = dict(by_node=counts)
    for row in output:
        if row.get("category") == "coverage_gap":
            kind = "coverage_gap"
        elif exchange_gap(row):
            kind = "exchange_incomplete"
        else:
            continue
        if kind not in issues:
            issues[kind] = coverage_example(row)
    return issues


def exchange_update(row, pending):
    """Only final, matching evidence may retire a provisional online cut."""
    if row.get("category") != "exchange":
        return False
    comm, op, seq = row.get("comm_hash"), row.get("op"), row.get("op_count")
    valid = (isinstance(comm, str) and bool(comm) and type(seq) is int and seq > 0
             and op in ("AllToAll", "AllToAllv"))
    key = (comm, op, seq)
    if row.get("exchange_status") == "pending":
        if not (valid and row.get("provisional") is True and row.get("kind") in ("H1", "H3")
                and row.get("plan_coverage") == "pending" and row.get("evidence_scope") == "peer_progress"):
            return True
        pending.add(key)
        return False
    if exchange_gap(row):
        return True
    if valid and key in pending:
        expected = row.get("expected_directions")
        if (row.get("exchange_status") != "consistent" or row.get("plan_coverage") != "remote_plans_observed"
                or row.get("peer_coverage") != "complete" or type(expected) is not int or expected <= 0
                or row.get("observed_directions") != expected or row.get("unknown_edges") != 0
                or row.get("mismatch_count") != 0):
            return True
        pending.remove(key)
    return False


def review(base, n, extras, export=None):
    from ccld.tools.decode_async_wait import WaitDecoder
    from ccld.analyzer import ccld_analyze as a
    from ccld.analyzer.results import RankMaps, format_rows, add_output_arguments

    p = argparse.ArgumentParser()
    a.add_decision_arguments(p)
    add_output_arguments(p)
    p.add_argument("--complete-domains", action="store_true",
                   help="replay only verified complete domains of a closed archive; gaps still return 2")
    p.add_argument("--recover-stopped", action="store_true",
                   help="allow committed evidence from a stopped private copy with a missing node manifest")
    args = p.parse_args(["--baseline-ms", "1", "--baseline-scope", "signature", *extras])
    cfg = a.decision_config(p, args, True)
    maps = RankMaps(args.rank_map)
    report = {
        "scope": "retained_suffix",
        "context": "baseline relearned on the retained evidence",
        "communicators": {},
    }
    with contextlib.ExitStack() as stack:
        excluded = {}
        # Never infer a stopped job from a silent writer. A launcher publishes
        # finished.json only after every node stopped its collector. For a
        # killed launcher the operator can explicitly supply a stopped copy.
        stopped = args.recover_stopped
        if (not stopped and not export and (base / "finished.json").is_file()
                and any(not (base / "rolling" / f"node-{i}" / "status.json").exists() for i in range(n))):
            try:
                done = json.loads((base / "finished.json").read_text())
            except (OSError, ValueError):
                done = None
            codes = done.get("training_exit_codes") if isinstance(done, dict) else None
            stopped = isinstance(codes, list) and len(codes) == n and all(type(c) is int for c in codes)
        dbs, cuts, world, reports = readers(base, n, stack, excluded if args.complete_domains else None,
                                           stopped=stopped and not export)
        from rolling_clock import load_history
        clocks = load_history(dbs)
        report["complete_domains_only"] = args.complete_domains
        missing = [x["missing_status_node"] for x in reports if "missing_status_node" in x]
        interrupted = [i for i in missing if reports[i]["sqlite_seal"] != 1]
        open_ranks = collections.defaultdict(set)
        for i in interrupted:
            for key in reports[i]["open_keys"]:
                comm, rank = key.split("/")
                open_ranks[comm].add(int(rank))
        if missing:
            report["unsealed_nodes"] = interrupted
            require(not export, "Missing status.json; refusing full export")
            report["missing_status_nodes"] = missing
        report["pressure_evictions"] = None if missing else sum(x["pressure_evictions"] for x in reports)
        report["source_drops"] = sum(x["source_drops"] for x in reports)
        if export:
            export.mkdir(mode=0o700, parents=True, exist_ok=False)
        anchors = {k: v for row in reports for k, v in row.get("origin", {}).items()}
        total = 0
        output = [status_gap(missing, interrupted)] if missing else []
        for c in sorted(world):
            if c in excluded:
                report["communicators"][c] = {"incomplete": True, "members": world[c]}
                continue
            rows = []
            ops = set()
            exchange_ops = set()
            exchange_records = 0
            full = (1 << world[c]) - 1
            completed_members = {}
            entered_members = {}

            for i, db in enumerate(dbs):
                decoder = WaitDecoder(defer_channels=True)
                out = None
                try:
                    for raw in stream(db, c, cuts):
                        if export:
                            if out is None:
                                out = (export / f"{c}-node{i}.ccldbin").open("xb")
                            out.write(raw)
                        e = decoder.consume(raw)
                        if e is None:
                            continue
                        require(e["comm_hash"] == c and e["world_size"] == world[c],
                                "Inconsistent communicator identity")
                        if args.complete_domains and e["event"] in ("coverage_gap", "dropped"):
                            excluded[c] = "source reported missing evidence"
                        if e["event"] == "exchange":
                            exchange_records += 1
                            if e.get("op") in ("AllToAll", "AllToAllv"):
                                exchange_ops.add(e["op_count"])
                        if not e.get("native_p2p") and e["event"] in (
                            "entered",
                            "complete",
                            "snapshot",
                            "dropped",
                        ):
                            op = e["op_count"]
                            ops.add(op)
                            if e["event"] == "complete" or (args.complete_domains and e["event"] == "entered"):
                                index = entered_members if e["event"] == "entered" else completed_members
                                bit = 1 << e["rank"]
                                if index.get(op, 0) & bit:
                                    excluded[c] = "duplicate member event"
                                index[op] = index.get(op, 0) | bit

                        if clocks is not None and e["event"] == "comm_init":
                            e["host"] = clocks.local_host(i, e.get("host"))
                        rows.append(e)
                    decoder.finish()
                finally:
                    if out:
                        out.close()
            rank0 = [
                e["mono_ns"]
                for e in rows
                if e["rank"] == 0
                and e["event"] in ("entered", "snapshot", "complete")
                and not e.get("native_p2p")
            ]
            by_signature = collections.Counter(
                a.operation_profile(e)
                for e in rows
                if e["rank"] == 0
                and e["event"] == "complete"
                and not e.get("native_p2p")
                and not a.barrier(e)
                and not a.fence_record(e)
            )
            by_signature.pop(None, None)
            item = {
                "expired_through": cuts[c],
                "first": min(ops, default=None),
                "last": max(ops, default=None),
                "operations": len(ops),
                "complete": sum(1 for op in ops if completed_members.get(op) == full),
                "members": world[c],
            }
            item["rank0_span_s"] = round((max(rank0) - min(rank0)) / 1e9, 6) if rank0 else None
            item["fewest_completed_in_profile"] = min(by_signature.values(), default=0)
            if (
                ops
                and cuts[c]
                and (
                    item["fewest_completed_in_profile"] <= cfg.baseline_rounds + cfg.baseline_skip
                    or (item["rank0_span_s"] or 0) < cfg.window_s * cfg.repeats
                )
            ):
                item["baseline_warning"] = (
                    "short suffix: calibration or repetition evidence may be insufficient"
                )
            report["communicators"][c] = item
            # Exchange ordinal 1 can coexist with Dense ordinal 1. Never
            # merge those streams or require a Dense op for an exchange job.
            if exchange_records:
                item["exchange_records"] = exchange_records
                item["exchange_operations"] = len(exchange_ops)
            total += len(ops) + exchange_records
            if args.complete_domains and any(
                    entered_members.get(op) != full or completed_members.get(op) != full for op in ops):
                excluded[c] = "incomplete collective membership in retained suffix"
            if c in excluded:
                item["incomplete"] = True
                continue
            if ops and (len(ops) != max(ops) - min(ops) + 1 or min(ops) != cuts[c] + 1):
                require(not export, "Noncontiguous operation numbers, export refused")
                excluded[c] = "noncontiguous retained operation numbers"
                item["incomplete"] = True
                continue
            # This analyzer runs in a dedicated CLI process. Keep the stock detector and only
            # restore rank-0's window phase. Never reuse an anchor for a different warmup policy.
            first_result = len(output)
            recover_ranks = open_ranks.get(c)
            anchor = anchors.get(c)
            if anchor and cuts[c] and not cfg.slow_warmup_ops:
                stock = a.SlowWindows

                class AnchoredWindows(stock):
                    def __init__(self, comm, config, emit):
                        super().__init__(comm, config, emit)
                        self.first = anchor[1]

                item["origin_op"] = anchor[0]
                a.SlowWindows = AnchoredWindows
                try:
                    output.extend(a.analyze(rows, cfg, rank_maps=maps, clocks=clocks,
                                            interrupted_ranks=recover_ranks))
                finally:
                    a.SlowWindows = stock
            else:
                output.extend(a.analyze(rows, cfg, rank_maps=maps, clocks=clocks,
                                            interrupted_ranks=recover_ranks))
            if recover_ranks:
                # Report diagnosis and the extent of the available evidence
                # independently. An inferred sender does not certify coverage.
                item["incomplete"] = True
                item["unfinished_ranks"] = sorted(recover_ranks)
                for row in output[first_result:]:
                    row["coverage_ok"] = False
                    row["recovered_prefix"] = True
            if exchange_records:
                item["exchange_coverage_ok"] = not any(exchange_gap(x) for x in output[first_result:])
                if not item["exchange_coverage_ok"]:
                    item["incomplete"] = True
            # Valid signatures and rank-exit evidence survive an incomplete
            # tail. Their presence does not certify completion coverage.
            if item["complete"] != len(ops):
                item["incomplete"] = True
                item["first_incomplete"] = min(op for op in ops if completed_members.get(op) != full)
                if not any(r.get("category") in ("coverage_gap", "rank_liveness")
                           for r in output[first_result:]):
                    output.append(dict(comm_hash=c, op_count=item["first_incomplete"],
                                       category="coverage_gap", kind="undetermined", roots=[],
                                       reason="closed rank streams lack complete collective records"))
        require(total or excluded, "No retained collective operation available for replay")
        for c, reason in sorted(excluded.items()):
            report["communicators"][c]["reason"] = reason
            output.append(dict(comm_hash=c, category="coverage_gap", kind="undetermined",
                               roots=[], reason=reason))
        if clocks is not None:
            report["clock_evidence"] = clocks.status()
        issues = replay_issues(output, reports, excluded)
        report["coverage_ok"] = not issues
        if issues:
            report["coverage_issues"] = sorted(issues)
            report["coverage_examples"] = issues
            print("CCLD_REPLAY_COVERAGE", json.dumps(issues, sort_keys=True), file=sys.stderr)
        post(base / ("retention-complete-domains.json" if args.complete_domains else "retention.json"), report)
        for line in format_rows(output, maps, args):
            print(line, flush=True)
        return report["coverage_ok"]


def main():
    base = Path(os.environ["CCLD_RUN"])
    mode = sys.argv[1]
    os.umask(0o077)
    if mode == "serve":
        if os.getenv("CCLD_HOME") and os.getenv("CCLD_EP_CPU_PLAN"):
            sys.path.insert(0, os.environ["CCLD_HOME"])
            place_observer("collector")
        # The launcher owns this child. A Python SIGTERM handler cannot
        # diagnose a main thread blocked inside a filesystem call. Register
        # the native stack dumper before publishing readiness, on local disk.
        path = Path(sys.argv[3])
        if len(sys.argv) == 5 and sys.argv[4] == "--local-stack":
            require(path.parent.stat().st_uid == os.getuid()
                    and not path.parent.stat().st_mode & 0o077, "Private socket directory required")
            with path.with_suffix(".stack").open("xb") as trace:
                faulthandler.register(signal.SIGUSR1, file=trace, all_threads=True)
                serve(base, int(sys.argv[2]), path)
        else:
            serve(base, int(sys.argv[2]), path)
    elif mode in ("replay", "export"):
        sys.path.insert(0, os.environ["CCLD_HOME"])
        n = json.loads((base / "job.json").read_text())["nodes"]
        if mode == "export":
            dest = Path(sys.argv[2]).absolute()
            partial = dest.with_name(dest.name + ".partial")
            require(not dest.exists(), "Export destination exists")
            review(base, n, [], partial)
            partial.rename(dest)
        else:
            if not review(base, n, sys.argv[2:]):
                print("CCL-D replay: incomplete coverage, inspect coverage gaps and retention report",
                      file=sys.stderr)
                raise SystemExit(2)
    else:
        raise ValueError("Use deploy.py replay or rolling.py export NEW_DIRECTORY")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, sqlite3.Error, zlib.error, KeyError) as err:
        print("CCL-D offline coverage incomplete:", err, file=sys.stderr)
        if sys.argv[1] == "replay":
            print("For an interrupted capture, stop all writers and run recover.py CAPTURE "
                  "on a private copy. Recovery never certifies complete coverage.", file=sys.stderr)
            print(
                json.dumps(
                    dict(category="coverage_gap", kind="undetermined", roots=[], reason=str(err))
                )
            )
        sys.exit(2)
