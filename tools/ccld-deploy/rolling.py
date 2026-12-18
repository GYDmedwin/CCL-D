"""Job-local bounded RCCL offline capture, no TCP, no changes to the library ABI."""

from __future__ import annotations
import argparse
import collections
import contextlib
import json
import math
import os
from pathlib import Path
import selectors
import threading
import signal
import socket
import sqlite3
import struct
import sys
import time
import zlib
import functools
import fcntl
import faulthandler

SIZE = 2088
HEAD = struct.Struct("<III4xQQQ32xII")
IDENTITY = struct.Struct(f"<8xI4xQQ40xII{SIZE - HEAD.size}x")
BATCH = 1024
MAX_SEQ = (1 << 63) - 1
PREFACE = b"CCLDMS01"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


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
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(item, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, p)


LENGTH = struct.Struct("<H")


def compact(raw):
    # Keep even unrecognized nonzero fields. Zero tails have a deterministic inverse.
    data = raw.rstrip(b"\0")
    return LENGTH.pack(len(data)) + data


def unpack(blob):
    stream = zlib.decompressobj()
    data = stream.decompress(blob, BATCH * (SIZE + 2) + 1)
    require(
        stream.eof and not stream.unused_data and 0 < len(data) <= BATCH * (SIZE + 2),
        "Invalid, damaged or oversized retention block",
    )
    off = 0
    while off < len(data):
        require(off + 2 <= len(data), "Truncated retention record")
        (n,) = LENGTH.unpack_from(data, off)
        off += 2
        require(0 < n <= SIZE and off + n <= len(data), "Invalid retention row size")
        yield data[off : off + n].ljust(SIZE, b"\0")
        off += n


@functools.lru_cache(maxsize=4096)
def tag_for(comm, rank):
    return f"{comm:016x}/{rank}"


@contextlib.contextmanager
def transaction_slot(path, writer=False):
    """Serialize short read snapshots with commits before acquiring SQLite locks.

    Avoid cross-client shared-to-exclusive upgrades on network filesystems.
    Do not hold this lock during compression, decoding, or waiting for ACKs.
    SQLite itself stays locked normally, even if a client ignores this guard.
    """
    with path.with_suffix(".txn").open("r+b" if writer else "rb") as guard:
        until = time.monotonic() + 5
        while True:
            try:
                mode = fcntl.LOCK_EX if writer else fcntl.LOCK_SH
                fcntl.flock(guard, mode | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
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
        self.db.executescript(
            """
            PRAGMA page_size=4096;
            PRAGMA journal_mode=DELETE;
            PRAGMA synchronous=NORMAL;
            PRAGMA temp_store=MEMORY;
            PRAGMA cache_size=-4096;
            CREATE TABLE meta(k TEXT,kind INTEGER,raw BLOB,part INTEGER,PRIMARY KEY(k,kind)) WITHOUT ROWID;
            CREATE TABLE cuts(k TEXT PRIMARY KEY,cut INTEGER) WITHOUT ROWID;
            CREATE TABLE parts(k TEXT,op INTEGER,lo INTEGER,part INTEGER,stamp INTEGER,body BLOB,
              UNIQUE(k,op,part));
            -- A reader can advance by committed part, without scanning retained payloads.
            CREATE INDEX by_part ON parts(part);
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
        self.limit = int((cfg["mib"] * (1 << 20) * 0.47) // 4096)
        self.db.execute("PRAGMA max_page_count=" + str(self.limit))
        self.open = collections.defaultdict(set)
        self.high = {}
        self.drop_through = collections.defaultdict(int)
        self.starts = set()
        self.ended = set()
        self.stream_losses = 0
        self.blocks = {}
        self.meta = {}
        self.part = 0
        self.count = self.used = self.dropped = self.pressure = self.late = 0
        self.gaps = set()
        self.last = self.clock()
        self.ttl = int(cfg["seconds"] * 1e9)
        self.origin = {}
        self.anchor_changes = {}
        self.last_expire = self.last
        self.watch = None
        self.ack = self.next_check = self.blocked = self.first_trim = 0
        self.pinned = {}
        self.epoch = self.db.execute("SELECT epoch FROM pulse").fetchone()[0]

    def protect_reader(self, base, index):
        # One atomic checkpoint per job. Never wait on the analyzer in the training path.
        self.watch = Path(base) / "watch-status.json", index

    def _advance_reader(self, now, force=False):
        if self.watch is None or (not force and now < self.next_check):
            return
        self.next_check = now + 250_000_000
        path, i = self.watch
        try:
            row = json.loads(path.read_text())
            if row["epoch"][i] != self.epoch:
                return
            pos = row["cursor"][i]
            if type(pos) is not int or not self.ack < pos <= self.part:
                return
        except (IndexError, KeyError, ValueError, TypeError, OSError):
            return
        # Hold the full operation if its start straddles the acknowledged batch.
        # Query once per advancing checkpoint, not once per record.
        with transaction_slot(self.path, writer=True):
            self.pinned = dict(self.db.execute(
                "SELECT k,min(lo) FROM parts INDEXED BY by_part WHERE part>? GROUP BY k", (pos,)
            ))
        self.ack = pos

    def ingest(self, raw):
        magic, version, kind, comm, seq, _, rank, world = HEAD.unpack_from(raw)
        require(
            magic == 0x444C4343
            and version in (1, 2)
            and rank < world
            and kind in (1, 2, 3, 4, 5, 6, 7, 8, 10, 11),
            "Bad RCCL record",
        )
        k = tag_for(comm, rank)
        if kind == 1:
            require(
                k not in self.starts, "Duplicate registration or writer reconnected; inspect coverage"
            )
            self.starts.add(k)
        require(k in self.starts and k not in self.ended, "Record outside communicator lifetime")
        self.count += 1
        if kind in (1, 5, 8, 11):
            if kind in (8, 11):
                self.ended.add(k)
            if kind == 11:
                self.stream_losses += 1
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
            if seq >> 63:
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
                group = self.blocks[k] = [seq, seq, bytearray()]
            if seq < group[0]:
                group[0] = seq
            if seq > group[1]:
                group[1] = seq
            group[2].extend(compact(raw))
        self.used += 1
        if self.used >= BATCH:
            self.flush()

    def _next_trim(self, k, now):
        # Never cut through an observed, still-running operation.
        high = self.high[k]
        cut = high - self.cfg["ops"] if self.cfg["ops"] else 0
        if self.ttl:
            # Use local receipt times only. Stop at the first operation still in the time window.
            first = self.db.execute(
                "SELECT lo FROM parts WHERE k=? AND stamp>=? ORDER BY part LIMIT 1",
                (k, now - self.ttl),
            ).fetchone()
            cut = max(cut, first[0] - 1 if first else high)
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

    def _reclaim(self):
        # At pressure remove only the oldest fully finished prefixes. Keep at least one op per stream.
        changed = {}
        with transaction_slot(self.path, writer=True), self.db:
            for k in self.high:
                stop = min(min(self.open[k], default=self.high[k]), self.high[k])
                row = self.db.execute(
                    "SELECT min(op),max(op) FROM parts WHERE k=? AND op<?", (k, stop)
                ).fetchone()
                if row[0] is None:
                    continue
                cut = row[0] + (row[1] - row[0]) // 8
                self._delete(k, cut)
                changed[k] = cut
        require(changed, "Offline budget exhausted by pinned or in-flight evidence")
        self.drop_through.update(changed)
        self.pressure += 1

    def flush(self, final=False):
        now = self.clock()
        expire = self.ttl and (now - self.last_expire >= min(self.ttl, 1_000_000_000) or final)
        if not self.used and not expire:
            return
        if self.watch is not None:
            self._advance_reader(now)
            for k, (lo, hi, buf) in self.blocks.items():
                self.pinned[k] = min(lo, self.pinned.get(k, lo))
        self.part += 1
        # Group by stream so channel layouts and headers share the same compression dictionary.
        batch = [
            (k, hi, lo, self.part, now, zlib.compress(b, 1)) for k, (lo, hi, b) in self.blocks.items()
        ]
        metadata = [
            (k, t, zlib.compress(compact(blob), 1), self.part) for (k, t), blob in self.meta.items()
        ]
        for attempt in range(12):
            changed = {}
            try:
                with transaction_slot(self.path, writer=True), self.db:
                    self.db.execute(
                        "UPDATE pulse SET head=?,unsafe=?,drops=?",
                        (self.part, len(self.gaps), self.dropped),
                    )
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
        self.used = 0
        self.last = now
        if expire:
            self.last_expire = now
        self.anchor_changes.clear()
        self.meta.clear()
        self.blocks.clear()

    def finish(self):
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
        # A positive seal certifies the final committed prefix. NFS clients may
        # cache a negative lookup for an external status file for many seconds.
        good = bool(self.count and self.starts and self.starts == self.ended and not self.gaps)
        with transaction_slot(self.path, writer=True), db:
            db.execute(
                "UPDATE pulse SET sealed=?,unsafe=?,drops=?",
                (1 if good else -1, len(self.gaps), self.dropped),
            )
        result = {
            "version": 2,
            "watch_head": self.part,
            "reader_ack": self.ack if self.watch else None,
            "delayed_trims": self.blocked,
            "first_trim_batch": self.first_trim or None,
            "cfg": self.cfg,
            "received": self.count,
            "streams": len(self.starts),
            "unfinished_streams": len(self.starts - self.ended),
            "rank_stream_losses": self.stream_losses,
            "source_drops": self.dropped,
            "ambiguous_streams": sorted(self.gaps),
            "late_after_cut": self.late,
            "pressure_evictions": self.pressure,
            "db_bytes": self.path.stat().st_size,
            "parts": db.execute("SELECT count(*) FROM parts").fetchone()[0],
            "origin": {f"{k:016x}": v for k, v in self.origin.items()},
            "cuts": dict(db.execute("SELECT k,cut FROM cuts")),
        }
        db.close()
        return result


def receive_frames(sockpath, stopped, emit):
    from ccld.tools.live_transport import process_exited, rank_stream_lost_record
    from ccld.tools.wait_observation import peer_process

    # EOF identifies a stream closure. The owning process can still be
    # tearing down. Confirm its identity and exit without stalling other sockets.
    with selectors.DefaultSelector() as sel, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
        srv.bind(str(sockpath))
        srv.listen(256)
        srv.setblocking(False)
        sel.register(srv, selectors.EVENT_READ)
        print("CCLD_OFFLINE_READY", flush=True)
        active = {}
        closing = []
        host = socket.gethostname().encode()[:63]
        deadline = None
        while True:
            if stopped() and deadline is None:
                deadline = time.monotonic() + 10
            events = sel.select(0.05)
            now = time.monotonic()
            for peer_state in closing[:]:
                process, ranks, until, partial = peer_state
                exited = process_exited(process)
                if exited or now >= until:
                    emit(b"".join(rank_stream_lost_record(identity, op, exited, host, partial=partial)
                                  for identity, op in ranks.items()))
                    closing.remove(peer_state)
            if stopped() and not events and not active and not closing:
                break
            if deadline and now > deadline:
                raise ValueError("Offline streams did not drain")
            for key, _ in events:
                peer = key.fileobj
                if peer is srv:
                    stream, _ = srv.accept()
                    active[stream] = (b"", False, peer_process(stream), {})
                    sel.register(stream, selectors.EVENT_READ)
                    continue
                block = peer.recv(128 * SIZE)
                tail, seen, process, ranks = active[peer]
                if not block:
                    require(seen and (not tail or ranks), "Interrupted or unregistered socket stream")
                    if ranks:
                        closing.append((process, ranks, now + 1 if process else now, bool(tail)))
                    sel.unregister(peer)
                    del active[peer]
                    peer.close()
                    continue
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
            if not events:
                emit(None)


RECEIVE_BYTES = 128 << 20
RECEIVE_FRAMES = 128
RECEIVE_BLOCKS = 4096


def drain(store, receive):
    # The RCCL writer has a short deadline. Decouple socket drains from
    # filesystem transactions. Only the consumer thread owns SQLite.
    ready = threading.Condition()
    pending = collections.deque()
    used = peak = compressed = 0
    done = False
    errors = []

    def enqueue(block):
        nonlocal peak, used, compressed
        # Coalesce small writes. Compress bursts only when storage falls
        # behind. Bound both resident payload and the total pending work.
        with ready:
            pack = len(pending) >= 8
        if pack:
            block = zlib.compress(block, 1)
            compressed += 1
        with ready:
            require(used + len(block) <= RECEIVE_BYTES and len(pending) < RECEIVE_BLOCKS,
                    "Offline receive queue exhausted; coverage incomplete")
            pending.append((block, pack))
            used += len(block)
            peak = max(peak, used)
            ready.notify()

    def pump():
        buf = bytearray()

        def emit(data):
            if data:
                buf.extend(data)
            if buf and (not data or len(buf) >= RECEIVE_FRAMES * SIZE):
                enqueue(bytes(buf))
                buf.clear()

        nonlocal done
        try:
            receive(emit)
            emit(None)
        except Exception as exc:
            errors.append(exc)
        finally:
            with ready:
                done = True
                ready.notify()

    reader = threading.Thread(target=pump, name="ccld-recv", daemon=True)
    reader.start()
    while True:
        with ready:
            if not pending and not done:
                ready.wait(0.1)
            if errors:
                raise errors[0]
            if pending:
                block, packed = pending.popleft()
                used -= len(block)
            elif done:
                break
            else:
                block, packed = b"", False
        if packed:
            block = zlib.decompress(block)
        for off in range(0, len(block), SIZE):
            store.ingest(block[off : off + SIZE])
        if time.monotonic_ns() - store.last > 500_000_000:
            store.flush()
    reader.join()
    return {"receive_peak_bytes": peak, "receive_compressed_blocks": compressed}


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
    if json.loads((base / "auto.json").read_text()).get("watch"):
        store.protect_reader(base, index)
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

    receive_stats = drain(store, lambda emit: receive_frames(sockpath, stopped, emit))
    sockpath.unlink(missing_ok=True)
    report = store.finish()
    faulthandler.cancel_dump_traceback_later()
    report.update(receive_stats)
    post(folder / "status.json", report)
    print("CCLD_OFFLINE_CLOSED", report["received"], flush=True)


def readers(base, n, stack):
    sources = []
    cuts = collections.defaultdict(int)
    world = {}
    registered = collections.defaultdict(set)
    reports = []
    seen = set()
    for i in range(n):
        folder = base / "rolling" / f"node-{i}"
        rep = json.loads((folder / "status.json").read_text())
        reports.append(rep)
        require(
            rep["version"] == 2
            and rep["cfg"] == reports[0]["cfg"]
            and rep["received"]
            and rep["streams"],
            f"node {i} missing records or different settings",
        )
        require(
            not rep["ambiguous_streams"] and not rep["unfinished_streams"],
            f"node {i} interrupted or ambiguous stream, no automatic attribution",
        )
        path = (folder / "recent.sqlite").absolute()
        require(path.stat().st_size == rep["db_bytes"], "Truncated store")
        db = stack.enter_context(
            contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True))
        )
        require(db.execute("PRAGMA quick_check").fetchone() == ("ok",), "Damaged offline store")
        require(
            db.execute("SELECT count(*) FROM parts").fetchone()[0] == rep["parts"],
            "Segment count changed",
        )
        bound = dict(db.execute("SELECT k,cut FROM cuts"))
        require(bound == rep["cuts"], "Retention boundary mismatch")
        for k, cut in bound.items():
            if k.endswith("/p2p"):
                cuts[k] = cut
            else:
                comm = k.split("/")[0]
                cuts[comm] = max(cuts[comm], cut)
        for k, data in db.execute("SELECT k,raw FROM meta WHERE kind=1"):
            (raw,) = unpack(data)
            _, _, t, c, _, _, r, nr = HEAD.unpack_from(raw)
            comm = f"{c:016x}"
            require(
                k not in seen and k == f"{comm}/{r}" and t == 1 and world.setdefault(comm, nr) == nr,
                "Duplicate or inconsistent initialization",
            )
            seen.add(k)
            registered[comm].add(r)
        sources.append(db)
    require(
        seen and all(len(registered[c]) == nr for c, nr in world.items()),
        "Missing communicator member",
    )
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
        if op <= cuts[c] and not k.endswith("/p2p"):
            continue
        for raw in unpack(body):
            _, _, _, comm, seq, _, rank, _ = HEAD.unpack_from(raw)
            tag = f"{comm:016x}/{rank}" + ("/p2p" if seq >> 63 else "")
            require(k == tag and op >= (seq & MAX_SEQ), "Inconsistent operation key")
            if seq >> 63:
                if (seq & MAX_SEQ) <= cuts[k]:
                    continue
            elif seq <= cuts[c]:
                continue
            yield raw
    for k, blob in db.execute(
        "SELECT k,raw FROM meta WHERE k>=? AND k<? AND kind<>1 ORDER BY k,kind", (c + "/", c + "0")
    ):
        yield from unpack(blob)


def review(base, n, extras, export=None):
    from ccld.tools.decode_async_wait import WaitDecoder
    from ccld.analyzer import ccld_analyze as a
    from ccld.analyzer.results import RankMaps, format_rows, add_output_arguments

    p = argparse.ArgumentParser()
    a.add_decision_arguments(p)
    add_output_arguments(p)
    args = p.parse_args(["--baseline-ms", "1", "--baseline-scope", "signature", *extras])
    cfg = a.decision_config(p, args, True)
    maps = RankMaps(args.rank_map)
    report = {
        "scope": "retained_suffix",
        "context": "baseline relearned on the retained evidence",
        "communicators": {},
    }
    with contextlib.ExitStack() as stack:
        dbs, cuts, world, reports = readers(base, n, stack)
        report["pressure_evictions"] = sum(x["pressure_evictions"] for x in reports)
        report["source_drops"] = sum(x["source_drops"] for x in reports)
        if export:
            export.mkdir(mode=0o700, parents=True, exist_ok=False)
        anchors = {k: v for row in reports for k, v in row.get("origin", {}).items()}
        total = 0
        output = []
        for c in sorted(world):
            rows = []
            ops = set()
            done = collections.Counter()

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
                        if not e.get("native_p2p") and e["event"] in (
                            "entered",
                            "complete",
                            "snapshot",
                            "dropped",
                        ):
                            op = e["op_count"]
                            ops.add(op)
                            if e["event"] == "complete":
                                done[op] += 1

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
                "complete": sum(1 for op in ops if done[op] == world[c]),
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
            total += len(ops)
            if ops and (len(ops) != max(ops) - min(ops) + 1 or min(ops) != cuts[c] + 1):
                output.append(
                    {
                        "comm_hash": c,
                        "category": "coverage_gap",
                        "kind": "undetermined",
                        "roots": [],
                        "reason": "noncontiguous retained operation numbers",
                    }
                )
                item["incomplete"] = True
                continue
            # This analyzer runs in a dedicated CLI process. Keep the stock detector and only
            # restore rank-0's window phase. Never reuse an anchor for a different warmup policy.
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
                    output.extend(a.analyze(rows, cfg, rank_maps=maps))
                finally:
                    a.SlowWindows = stock
            else:
                output.extend(a.analyze(rows, cfg, rank_maps=maps))
        require(total, "No retained collective operation available for replay")
        post(base / "retention.json", report)
        for line in format_rows(output, maps, args):
            print(line, flush=True)


def main():
    base = Path(os.environ["CCLD_RUN"])
    mode = sys.argv[1]
    os.umask(0o077)
    if mode == "serve":
        serve(base, int(sys.argv[2]), Path(sys.argv[3]))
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
            review(base, n, sys.argv[2:])
    else:
        raise ValueError("Use deploy.py replay or rolling.py export NEW_DIRECTORY")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, sqlite3.Error, zlib.error, KeyError) as err:
        print("CCL-D offline coverage incomplete:", err, file=sys.stderr)
        if sys.argv[1] == "replay":
            print(
                json.dumps(
                    dict(category="coverage_gap", kind="undetermined", roots=[], reason=str(err))
                )
            )
        sys.exit(2)
