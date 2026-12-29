#!/usr/bin/env python3
"""One job-level CPU reader for bounded CCL-D rolling databases."""
from __future__ import annotations
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, wait
import contextlib
import copy
import dataclasses
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sqlite3
import sys
import time
import threading

import rolling
import rolling_clock
from rolling import require, unpack, HEAD, MAX_SEQ
from deploy import private, absolute

READ_PARTS = 6  # bound the duration of each shared SQLite read lock


def load(p):
    return json.loads(p.read_text())


def read_busy(exc):
    if isinstance(exc, rolling.TransactionSlotBusy):
        return True
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    code = getattr(exc, "sqlite_errorcode", None)
    if code is not None:
        return (code & 255) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    msg = str(exc).lower().partition(":")[0]
    return msg in ("busy", "locked", "database is locked", "database is busy",
                   "database table is locked", "database schema is locked")


class ReadWait:
    """Retry an entire live read barrier. No partial batch can advance the checkpoint."""

    def __init__(self, stats, stopped, live):
        self.stats, self.stopped, self.live = stats, stopped, live
        self.since = None
        self.stats.update(lock_retries=0, lock_wait_ms=0, lock_reports=0)

    def pause(self, exc, start):
        if not self.live or not read_busy(exc):
            raise exc
        now = time.monotonic()
        if self.since is None:
            self.since = start
            self.next_report = start + 5
        self.stats["lock_retries"] += 1
        delay = now - self.since
        report = now >= self.next_report
        if report:
            self.stats["lock_reports"] += 1
            self.next_report = now + 5
            node = getattr(exc, "node", "sqlite")
            self.stats["waiting_on"] = node
            self.stats["current_wait_ms"] = round(delay * 1000)
            print(f"CCLD_WATCH_WAITING source={node} seconds={delay:.2f} retrying",
                  file=sys.stderr, flush=True)
        if not self.stopped():
            time.sleep(min(0.5, 0.05 + delay / 20))
        return report

    def resumed(self):
        if self.since is None:
            return
        delay = time.monotonic() - self.since
        self.stats["lock_wait_ms"] += round(delay * 1000)
        self.since = None
        if self.stats.pop("waiting_on", None) is not None:
            self.stats.pop("current_wait_ms", None)
            print(f"CCLD_WATCH_RESUMED seconds={delay:.2f}", file=sys.stderr, flush=True)

    def initial(self, action):
        # No checkpoint exists yet. Do not fabricate a cursor to report a wait.
        while True:
            start = time.monotonic()
            try:
                value = action()
            except (rolling.TransactionSlotBusy, sqlite3.OperationalError) as exc:
                self.pause(exc, start)
                if self.stopped():
                    raise StartupStopped from None
            else:
                self.resumed()
                return value


class StartupStopped(Exception):
    pass


def reader_budget(nodes, workers):
    """Bound database descriptors by active transactions under a low soft limit.

    Reserve process pipes, outstanding checkpoint/lock files and per-lane
    transaction slots. Never raise a user or container's resource limits.
    """
    limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    lanes = min(nodes, ReadCut.MAX_LANES)
    if limit == resource.RLIM_INFINITY:
        return False, lanes, limit
    try:
        used = len(os.listdir("/proc/self/fd" if sys.platform == "linux" else "/dev/fd"))
    except OSError:
        used = 16
    available = limit - used - 12 - (4 * workers if workers > 1 else 0)
    # The collector uses rollback journaling. Reserve a transient journal
    # handle and a transaction lock in addition to each active SQLite reader.
    lanes = min(lanes, max(1, available // 3))
    return nodes + 2 * lanes > available, lanes, limit


class Reader:
    def __init__(self, folder, *, transient=False):
        self.folder = folder
        self.file = folder / "recent.sqlite"
        self.failed = folder.parent.parent / ("collector-failed-" + folder.name.removeprefix("node-"))
        self.identity = self.inode()
        self.expected_seal = None
        self.transient = transient
        self.db = None if transient else self.connect()
        self.clock_binding = None
        self.clock_delta = ()

    def connect(self):
        db = sqlite3.connect(
            self.file.as_uri() + "?mode=ro", uri=True, timeout=0.5, isolation_level=None,
            # There is only ever one reader per connection. We submit
            # one transaction per reader and join all tasks before reuse.
            check_same_thread=False
        )
        try:
            db.execute("PRAGMA query_only=1")
            return db
        except BaseException:
            db.close()
            raise

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None

    def inode(self):
        stat = self.file.stat()
        return (stat.st_dev, stat.st_ino)

    def check_source(self):
        require(self.inode() == self.identity, "Rolling store was replaced")
        require(not self.failed.exists(), "Node collector stopped unexpectedly")

    def header(self):
        self.check_source()
        row = self.db.execute(
            "SELECT epoch,head,evicted,unsafe,drops,"
            "EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='collector_interrupted') "
            "FROM pulse").fetchone()
        require(row is not None and not row[-1], "Node collector stopped unexpectedly")
        return row[:-1]

    @contextlib.contextmanager
    def snapshot(self):
        try:
            with rolling.transaction_slot(self.file, timeout=0.5 if self.expected_seal is None else 5):
                if self.transient:
                    self.db = self.connect()
                try:
                    self.db.execute("BEGIN")
                    try:
                        yield
                    finally:
                        self.db.rollback()  # release SQL locks before the transaction slot
                finally:
                    if self.transient:
                        self.close()
        except (rolling.TransactionSlotBusy, sqlite3.OperationalError):
            self.check_source()  # a failed/replaced source must not look like contention
            raise

    def start(self):
        with self.snapshot():
            pulse = self.header()
            self.clock_binding = rolling_clock.binding(self.db)
            self.clock_delta = ()
            cuts = dict(self.db.execute("SELECT k,cut FROM cuts"))
            anchors = dict(self.db.execute("SELECT comm,ts FROM anchors"))
        self.epoch, _, self.retired, _, _ = pulse
        self.pos = self.read_pos = self.evaluated = 0
        self.unfinished = {}
        self.recovery_floors = {}
        self.recovery_head = self.late = None
        self.sealed = self.unsafe = 0
        return pulse, cuts, anchors

    def mixed_loss(self, prior, floors):
        # A block straddling the logical cutoff can remain on disk. The other
        # members' cutoffs also constrain a complete post-restart replay.
        if not floors:
            return False
        with self.snapshot():
            for k, lo in self.db.execute(
                "SELECT k,min(lo) FROM parts INDEXED BY by_part WHERE part>? GROUP BY k", (prior,)
            ):
                if lo <= floors.get(k if k.endswith(rolling.AUX_STREAMS) else k.split("/")[0], 0):
                    return True
        return False

    part_limit = READ_PARTS

    def batch(self, target=None, span=None):
        # Observe finality and payload in one SQLite snapshot. Do not poll a
        # possibly negative-cached directory entry to decide when to exit.
        self.clock_delta = ()
        self.late = None
        with self.snapshot():
            epoch, head, retired, unsafe, drops = self.header()
            (sealed,) = self.db.execute("SELECT sealed FROM pulse").fetchone()
            require(sealed in (-1, 0, 1), "Invalid node seal")
            if self.expected_seal is not None:
                require((epoch, head, sealed) == self.expected_seal, "Sealed store changed during replay")
            require(epoch == self.epoch and head >= self.pos, "Rolling sequence reset")
            require(unsafe >= self.unsafe and (not self.sealed or self.sealed == sealed),
                    "Rolling coverage state moved backwards")
            if unsafe != self.unsafe or (sealed and not self.sealed):
                # Isolate only identifiable gaps. Older collectors never emitted
                # rank_stream_lost. The aggregate unsafe flag alone is insufficient.
                streams, ends = rolling.stream_manifest(self.db)
                keys = rolling.unsafe_streams(self.db, unsafe)
                require(keys is not None and all((k.rsplit("/",1)[0] if k.endswith(rolling.AUX_STREAMS) else k) in streams for k in keys),
                        "Ambiguous source records cannot be localized")
                for k in keys:
                    self.unfinished[k.split("/")[0]] = "ambiguous or late source records"
                if sealed:
                    missing = streams.keys() - ends.keys()
                    require(streams and sealed == (-1 if missing or unsafe else 1),
                            "Missing or inconsistent node streams")
                    for k in missing:
                        self.unfinished[k.split("/")[0]] = "rank stream has no terminal record"
                self.sealed, self.unsafe = sealed, unsafe
            if retired > max(self.pos, self.retired):
                raise Overrun(
                    f"{self.folder.name} reader at {self.pos}, retired through batch {retired}"
                )
            # Jump over expired/idle page ranges on recovery, even for a month-old job.
            first = self.pos + 1
            if head > self.pos + READ_PARTS:
                v = self.db.execute(
                    "SELECT part FROM parts WHERE part>? ORDER BY part LIMIT 1", (self.pos,)
                ).fetchone()
                first = v[0] if v else head
            end = min(head, first + self.part_limit - 1, target if target is not None else head)
            meta = parts = ()
            if end > self.pos:
                # Find the atomic cut using only the covering index. A wide
                # ordinal jump used to read and discard every following BLOB,
                # then read it again on the next pull.
                if span and end > first:
                    bounds = {}
                    rows = self.db.execute(
                        "SELECT part,k,lo,op FROM parts "
                        "WHERE part>? AND part<=? ORDER BY part", (self.pos, end))
                    initial = exchange_part = None
                    for part, k, lo, hi in rows:
                        if initial is None:
                            initial = part
                        # One transaction can contain a full matrix for many
                        # ordinals. Never read several such waves from the
                        # same node before checking the other participants.
                        if k.endswith("/a2a"):
                            if exchange_part is not None and part != exchange_part:
                                end = part - 1
                                break
                            exchange_part = part
                        if k.endswith(rolling.AUX_STREAMS):
                            continue
                        comm = k.partition("/")[0]
                        a, b = bounds.get(comm, (lo, hi))
                        a, b = min(a, lo), max(b, hi)
                        if part > initial and b - a + 1 > span:
                            end = part - 1
                            break
                        bounds[comm] = a, b
                    rows.close()
                blocks = self.db.execute(
                    "SELECT part,k,lo,op,body FROM parts WHERE part>? AND part<=? ORDER BY part",
                    (self.pos, end),
                ).fetchall()
                # At startup mixed_loss checked the unread suffix of the
                # opening snapshot. A rank may publish an older operation
                # *after* that check. Do not silently drop such a record
                # under the common restart floor, even for legacy cursors.
                if self.recovery_floors and end > self.recovery_head:
                    for part, k, lo, _, _ in blocks:
                        if self.recovery_head < part <= end:
                            c = k.partition("/")[0]
                            key = k if k.endswith(rolling.AUX_STREAMS) else c
                            if lo <= self.recovery_floors.get(key, 0):
                                if self.late is None:
                                    self.late = {}
                                self.late[c] = min(self.late.get(c, lo), lo)
                parts = [(k, op, blob) for part, k, _, op, blob in blocks if part <= end]
                params = (self.pos, end)
                meta = self.db.execute(
                    "SELECT kind,raw FROM meta WHERE part>? AND part<=? ORDER BY part,kind", params
                ).fetchall()
                # A span limit or restart cursor may have shortened this cut.
                # Only publish observations from the same committed prefix.
                if self.clock_binding is not None:
                    self.clock_delta = rolling_clock.read_delta(self.db, self.pos, end)
        self.read_pos = end
        return end, head, meta, parts, bool(sealed), drops


class Overrun(Exception):
    pass


class ExchangePace:
    """Schedule already committed work by exchange sequence, not file size.

    Each node packs a different number of ranks/operations per SQLite part.
    Only slow down a leader when a lagging source actually has unread work.
    A caught-up peer is never a reason to suppress pending Hang evidence.
    A node needed by another domain always gets priority. Cursor management
    and recovery stay in the existing all-node barrier.
    """
    def __init__(self):
        self.fronts = {}

    def observe(self, batches):
        for i, (_, _, _, rows, _, _) in enumerate(batches):
            for key, top, _ in rows:
                if key.endswith('/a2a'):
                    comm = key.partition('/')[0]
                    seen = self.fronts.setdefault(comm, {})
                    seen[i] = max(seen.get(i, 0), top)

    def pause(self, readers, heads, blocked):
        unread = {i for i,r in enumerate(readers) if i not in blocked and r.pos < heads[i]}
        if len(unread) < 2:
            return blocked
        ahead, needed = set(), set()
        for seen in self.fronts.values():
            pending = unread.intersection(seen)
            if len(pending) < 2:
                continue
            low = min(seen[i] for i in pending)
            for i in pending:
                (ahead if seen[i] > low else needed).add(i)
        return blocked | (ahead - needed)


def leading_readers(engine, count, exhausted):
    ahead, needed = reader_pressure(engine, count, exhausted)
    return ahead - needed


def reader_pressure(engine, count, exhausted):
    """Leave a fast writer's backlog in SQLite until the next operation can close."""
    if count < 2:
        return set(), set()
    ahead, needed = set(), set()
    for state in engine.comms.values():
        if state.gap or len(state.pending) + len(state.completed_by_time) < state.MAX_PENDING // 2:
            continue
        owners = getattr(state, "rolling_owners", {})
        current = state.pending.get(state.next_op, {})
        done = {rank for rank, event in current.items() if event["event"] == "complete"}
        # A stream with any missing member must remain readable. A source
        # needed in another communicator wins over backpressure here.
        waiting = {node for rank, node in owners.items() if rank not in done}
        if len(owners) < state.world:
            waiting.update(set(range(count)) - set(owners.values()))
        waiting.difference_update(exhausted)
        if waiting:
            needed.update(waiting)
            ahead.update(owners.values())
    return ahead, needed


def _apply(engine, event, source, floors, anchors):
    if event["event"] == "comm_init" and isinstance(getattr(engine, "clocks", None), rolling_clock.History):
        event["host"] = engine.clocks.local_host(source, event.get("host"))
    engine.add(event)
    if event["event"] == "comm_init":
        key = event["comm_hash"]
        state = engine.comms[key]
        if not hasattr(state, "rolling_owners"):
            state.rolling_owners = {}
        state.rolling_owners[event["rank"]] = source
        if len(state.observed) == 1 and floors.get(key):
            state.next_op = floors[key] + 1
            if not engine.cfg.slow_warmup_ops and key in anchors:
                state.window.first = anchors[key]

def _decode(decoder, meta, parts, floors, excluded, emit, templates=None, *, owned_add=None, exchange=None):
    """One decoder owns the partial wait pairs and fragments for one source."""
    from ccld.tools.decode_async_wait import SnapshotTemplate, WaitDecoder, batch_events, batch_index
    count = 0
    can_pair = type(decoder) is WaitDecoder and decoder.defer_channels
    if excluded:
        # The reader has proven the gap belongs to these communicators. A
        # half-pair or fragment left in a previous batch must not fail finish()
        # for intact peers. Each decoder key starts with the communicator ID.
        blocked = {int(c, 16) for c in excluded}
        for pending in (decoder.pending, decoder.fragments):
            for identity in tuple(pending):
                if identity[0] in blocked:
                    del pending[identity]

    def submit(event):
        if event is not None and event.get("event") == "wait_observation":
            raise ValueError("Rolling mode does not support type 9 wait observations")
        if event is None or event["comm_hash"] in excluded:
            return
        emit(event)

    for kind, blob in meta:
        if kind == 1:
            (raw,) = unpack(blob)
            submit(decoder.consume(raw))
            count += 1
    # Interleaved operation sizes defeat a single previous template.
    # The key selects a likely match only. decode() still validates both
    # full static headers and every channel against the stored topology.
    # The cache is local to this read cut and never owns an open pair.
    if templates is None:
        templates = {}
    for k, top, blob in parts:
        floor = floors.get(k if k.endswith(rolling.AUX_STREAMS) else k.split("/")[0], 0)
        if top <= floor:
            continue
        # A block has one stream key. Verify its text once, then compare
        # numeric identities on every subsequent row of the block.
        wait = stream = None
        skip = k.partition("/")[0] in excluded
        data = rolling.inflate(blob)
        if exchange is not None and k.endswith('/a2a') and not skip:
            # Preserve stream identity, retention floor and exact bytes before
            # passing this one stream to the same validator as the live reader.
            records = []
            for raw in rolling.unpack_data(data):
                _, _, kind, comm, seq, _, rank, _ = HEAD.unpack_from(raw)
                require(kind == 15 and rolling.tag_for(comm,rank) + rolling.stream_suffix(kind,seq,raw) == k
                        and seq <= top, "Damaged communication key")
                if seq > floor:
                    records.append(raw)
            if records:
                exchange(b''.join(records))
                count += len(records)
            continue
        batch = batch_index(decoder, data, True) if can_pair and not skip else None
        if batch:
            comm, rank, low, high, nrows, items = batch
            # The scanner checked identity on both sides of every pair.
            # Discard nothing across a retention floor. The scalar path
            # handles mixed cuts, fragments and all non-Ring records.
            if low > floor and high <= top and k == rolling.tag_for(comm, rank):
                # The native scanner admits entered and paired Ring
                # snapshots/completions only. They have no init, type 9
                # or excluded entries. Stream them to their sole owner.
                deliver = owned_add or submit
                for _, event in batch_events(decoder, items, templates):
                    if event is not None:
                        deliver(event)
                count += nrows
                continue
        for raw in rolling.unpack_data(data):
            magic, version, kind, comm, seq, stamp, rank, world = HEAD.unpack_from(raw)
            if stream is None:
                stream = comm, rank, rolling.stream_suffix(kind, seq, raw)
                tag = rolling.tag_for(comm, rank) + rolling.stream_suffix(kind, seq, raw)
                require(k == tag, "Damaged communication key")
            op = seq & MAX_SEQ
            if stream != (comm, rank, rolling.stream_suffix(kind, seq, raw)) or top < op:
                raise ValueError("Damaged communication key")
            if op <= floor:
                continue
            count += 1
            if skip:
                # Verify the storage identity above, but never create new
                # decoder state for a quarantined domain.
                require(kind != 9, "Rolling mode does not support type 9 wait observations")
                require(magic == 0x444C4343 and version in (1, 2) and rank < world
                        and kind in (2, 3, 4, 6, 7, 10, 15), "Damaged excluded stream header")
                continue
            if wait is not None:
                if kind == wait[12] and version == 1 and wait[24:40] == raw[24:40]:
                    key = (raw[16:24], raw[72:76], kind, raw[48:56], raw[99])
                    template = templates.get(key)
                    event = template.decode(wait, raw, seq, stamp) if template else None
                    if event is None:
                        submit(decoder.consume(wait))
                        event = decoder.consume(raw)
                        if event and (event.get("wait_probe") or event.get("tree_wait_probe")):
                            if key not in templates and len(templates) >= 32:
                                del templates[next(iter(templates))]
                            templates[key] = SnapshotTemplate(wait, raw, event)
                    submit(event)
                    wait = None
                    continue
                submit(decoder.consume(wait))
                wait = None
            if (can_pair and version == 1 and kind in (7, 10) and raw[12:16] in (b"\x03\0\0\0", b"\x04\0\0\0")
                    and not decoder.pending and not decoder.fragments):
                wait = raw
            else:
                submit(decoder.consume(raw))
        if wait is not None:
            submit(decoder.consume(wait))
    for kind, blob in meta:
        if kind != 1:
            (raw,) = unpack(blob)
            submit(decoder.consume(raw))
            count += 1
    return count


def consume(engine, decoder, meta, parts, floors, anchors, source=0, excluded=()):
    """Streaming path for small cuts and one-worker mode."""
    add = getattr(engine, 'add_decoded', engine.add)
    def feed(event):
        if event['event'] == 'comm_init':
            _apply(engine, event, source, floors, anchors)
        else:
            add(event)
    batch = None
    if parts and any(k.endswith('/a2a') for k,_,_ in parts) and hasattr(engine, 'exchanges'):
        from ccld.analyzer.exchange_batch import dispatch, native
        if native() is not None:
            def batch(records):
                if not dispatch(engine, decoder, records, engine._ordinary):
                    engine._ordinary(decoder,records)
    return _decode(decoder, meta, parts, floors, excluded, feed, owned_add=add, exchange=batch)


def _decoded_blocks(blocks):
    # A future never spans more than two bounded retention blocks. Do
    # not materialize every expanded event of an entire cut at once.
    for i, (meta, parts) in enumerate(blocks):
        if not parts:
            yield i, meta, ()
            continue
        begin = [r for r in meta if r[0] == 1]
        end = [r for r in meta if r[0] != 1]
        for j in range(0, len(parts), 2):
            lead = begin if j == 0 else []
            yield i, (lead + end if j + 2 >= len(parts) else lead), parts[j:j+2]


def _expand(decoder, meta, parts, floors, excluded, templates=None):
    events = []
    count = _decode(decoder, meta, parts, floors, excluded, events.append, templates)
    return count, events


def consume_ordered(engine, decoders, blocks, floors, anchors, excluded, executor, progress=None):
    """Overlap decoding the next block with updating ordered attribution state.

    Only one producer touches decoders. Only the consumer touches LiveAnalysis.
    Errors anywhere in a cut abort it before any reader cursor is committed.
    """
    # Scheduling two tiny blocks per future can cost more than decoding
    # them, particularly when thousands of nodes report single events.
    # Stream these directly; preserve the same source order and cut.
    parts = sum(len(p) for _, p in blocks)
    if (executor is None or parts < 4 or
            any(k.endswith('/a2a') for _, p in blocks for k,_,_ in p) or
            sum(len(b) for _, rows in blocks for _, _, b in rows) < parts * 1024):
        total = 0
        for i, (m, p) in enumerate(blocks):
            count = consume(engine, decoders[i], m, p, floors, anchors, i, excluded)
            total += count
            if count and progress:
                progress(count)
        return total
    total = 0
    # Keep at most 32 validated layouts for the current source within
    # this cut. There is just one future in flight. Only the producer
    # accesses templates, and the consumer receives independent events.
    # A new source, cut or restart must begin with a cold cache.
    source, templates = None, None
    def submit(part):
        nonlocal source, templates
        i, m, p = part
        if i != source:
            source, templates = i, {}
        return i, executor.submit(_expand, decoders[i], m, p, floors, excluded, templates)
    # Do not schedule empty peer placeholders on a full domain pool.
    # An exclusion can retire an older fragment even without new payload.
    chunks = (chunk for chunk in _decoded_blocks(blocks) if excluded or chunk[1] or chunk[2])
    current = submit(next(chunks))
    while current is not None:
        i, job = current
        count, events = job.result()
        part = next(chunks, None)
        current = submit(part) if part is not None else None
        total += count
        add = getattr(engine, 'add_decoded', engine.add)
        for event in events:
            if event['event'] == 'comm_init':
                _apply(engine, event, i, floors, anchors)
            else:
                add(event)
        if count and progress:
            progress(count)
        del events, job
    return total


def key(row):
    # Stable across a restart, independent of measurement and formatting latency.
    fields = (
        "comm_hash",
        "op_count",
        "category",
        "kind",
        "group",
        "roots",
        "candidate_ranks",
        "missing_ranks",
        "operation_counts",
        "pair_ordinal", "send_local", "recv_local", "chain_id",
        "reason",
        "source",
        "target",
        "producer",
        "consumer",
        "group_kind",
        "status",
        "operation_profile",
    )
    raw = json.dumps({k: row[k] for k in fields if k in row}, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def replay_frontiers(engine, decoders=()):
    """First ordinal still needed to rebuild each active communication group.

    An acknowledged reader cut may contain a member that has finished ahead
    of its peers. Even a complete collective can still be queued behind the
    local completion watermark. Neither can safely vanish on restart.
    """
    frontiers = {}
    for c, state in getattr(engine, "comms", {}).items():
        if not state.gap:
            first = state.next_op
            for _, op, _ in state.completed_by_time:
                first = min(first, op)
            frontiers[c] = first
            if hasattr(state, 'native_pairs'):
                # Producer-local high-bit ordinals have independent retention
                # floors. They must never advance the collective sequence.
                for pair in state.native_pairs.pending.values():
                    for rank, endpoint in pair.items():
                        stream = f'{c}/{rank}/p2p'
                        op = endpoint[1] & MAX_SEQ
                        frontiers[stream] = min(frontiers.get(stream, op), op)
    for decoder in decoders:
        for table in (decoder.pending, decoder.fragments):
            for key in table:
                c, op = f"{key[0]:016x}", key[2]
                frontiers[c] = min(frontiers.get(c, op), op)
    return frontiers


class HangUpdates:
    """Keep distinct H1 notices and completions separate from the evidence log."""
    def __init__(self, old):
        self.pending = dict.fromkeys(tuple(k) for k in old.get("pending", ()))
        self.resolved = old.get("resolved", 0)
        self.retired = old.get("untracked", 0)

    def observe(self, row):
        kind = row.get("kind")
        if row.get("category") != "hang" or kind not in ("H1", "resolved"):
            return
        key = (row.get("comm_hash"), row.get("op_count"))
        if None in key:
            return
        if kind == "resolved":
            if key in self.pending:
                del self.pending[key]
                self.resolved += 1
        elif key not in self.pending:
            if len(self.pending) >= 4096:
                del self.pending[next(iter(self.pending))]
                self.retired += 1
            self.pending[key] = None

    def snapshot(self):
        return dict(pending=list(self.pending), pending_count=len(self.pending),
                    resolved=self.resolved, untracked=self.retired)


class Journal:
    def __init__(self, base, stream, config):
        self.path = base / "watch-status.json"
        self.stream = stream
        self.old = load(self.path) if self.path.is_file() else {}
        self.config = config
        # Per-process high water mark sampled at every evaluated cut, not
        # only on checkpoint writes. It never serves as a writer ACK.
        self.backlog = dict(samples=0, caught_up=0, peak_batches=0, peak_node_batches=0,
                            peak_at_committed=0, last_batches=0)
        require(
            self.old.get("config", config) == config, "Use the original analyzer settings to resume"
        )
        self.ok = self.old.get("prefix_coverage_ok", self.old.get("coverage_ok", True))
        # Sticky, bounded reason codes survive process restart. These are
        # independent of reader progress and of the number of faulty ranks.
        self.issues = set(self.old.get("coverage_issues", ())) - {"watch_not_drained"}
        self.examples = dict(self.old.get("coverage_examples", {}))
        self.drops = dict(self.old.get("source_drops_by_node", {}))
        self.exchange_pending = {tuple(k) for k in self.old.get("exchange_pending", [])}
        self.gapped = set(self.old.get("gapped_domains", ()))
        self.rows = self.old.get("rows", 0)
        self.h1 = HangUpdates(self.old.get("h1_updates", {}))
        self.restarts = self.old.get("restarts", -1) + 1
        self.suffix = self.old.get("baseline_rebuilt_after_trim", False)
        self.skipped = self.old.get("resyncs", 0)
        self.at = 0
        self.chains = None
        self.rebuilding = False
        self.uncommitted = set(self.old.get("pending_ids", []))
        offset = self.old.get("output_bytes", 0)
        stream.seek(0, 2)
        require(stream.tell() >= offset, "watch.jsonl shrank; restore it before resuming")
        stream.seek(offset)
        while True:
            pos = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # Only discard a torn uncommitted line after interruption.
                stream.truncate(pos)
                break
            row = json.loads(line)
            self.uncommitted.add(key(row))
            self.h1.observe(row)
            self.rows += 1
            self.coverage(row)
        stream.seek(0, 2)
        self.durable = offset

    def coverage(self, row):
        if rolling.exchange_update(row, self.exchange_pending):
            self.ok = False
            self.issues.add("exchange_incomplete")
            if "exchange_incomplete" not in self.examples:
                self.examples["exchange_incomplete"] = rolling.coverage_example(row)
        category = row.get("category")
        if category in ("coverage_gap", "rank_liveness"):
            self.ok = False
            self.issues.add(category)
            if category not in self.examples:
                self.examples[category] = rolling.coverage_example(row)
            if row.get("comm_hash"):
                self.gapped.add(row["comm_hash"])

    def emit(self, row):
        if self.chains is not None:
            if row.get("category") == "coverage_gap":
                self.chains.discard(row.get("comm_hash"))
            if "_wait" in row:
                self.chains.observe(row)
        if not self.rebuilding or row.get("category") == "coverage_gap":
            self.coverage(row)
        if self.rebuilding and row.get("category") != "coverage_gap":
            return
        from ccld.analyzer.results import report_roots
        row = report_roots(row)
        if self.uncommitted and key(row) in self.uncommitted:
            self.uncommitted.remove(key(row))
            return
        self.h1.observe(row)
        row = dict(row, watch_time_ns=time.time_ns())
        self.stream.write(
            (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        )
        self.rows += 1

    def gap(self, reason):
        self.emit(dict(category="coverage_gap", kind="undetermined", roots=[], reason=reason))

    def retired_input(self, comm, op, reason):
        if comm not in self.gapped:
            self.emit(dict(category="coverage_gap", kind="undetermined", roots=[],
                           comm_hash=comm, op_count=op, reason=reason))

    def save(self, state, readers, heads, engine, records, force=False, error=None):
        now = time.monotonic()
        if state in ('watching','finished') and not self.rebuilding and not error and heads:
            lag = [max(0, h - r.evaluated) for h, r in zip(heads, readers)]
            b = self.backlog
            b['samples'] += 1
            b['last_batches'] = sum(lag)
            b['caught_up'] += int(not b['last_batches'] and not getattr(engine, "stale_head", False))
            b['peak_node_batches'] = max(b['peak_node_batches'], max(lag, default=0))
            if b['last_batches'] > b['peak_batches']:
                b['peak_batches'] = b['last_batches']
                b['peak_at_committed'] = sum(heads)
        self.stream.flush()
        current = self.stream.tell()
        if (
            not force
            and now - self.at < (0.25 if self.old.get("cursor") != [r.pos for r in readers] else 1)
            and current == self.durable
        ):
            return
        if current != self.durable:
            os.fsync(self.stream.fileno())
            self.durable = current
        item = dict(
            state=state,
            # A stop is a checkpoint of a prefix, never a certificate of
            # complete input. Preserve the prefix result across a resume.
            prefix_coverage_ok=self.ok,
            coverage_ok=self.ok and state not in ("stopped", "draining"),
            exchange_pending=sorted(self.exchange_pending),
            rows=self.rows,
            h1_updates=self.h1.snapshot(),
            output_bytes=current,
            config=self.config,
            epoch=[r.epoch for r in readers],
            # A read can succeed while decode or evaluation fails. Only the
            # checkpoint cursor is an ACK to the writer after output fsync.
            analysis_workers=getattr(engine, "analysis_workers", 1),
            analysis_load=getattr(engine, "analysis_load", None),
            reader_load=getattr(engine, "reader_load", None),
            backlog_this_process=dict(self.backlog),
            read_cursor=[r.read_pos for r in readers],
            evaluated_cursor=[r.evaluated for r in readers],
            cursor=[r.evaluated for r in readers],
            gapped_domains=sorted(self.gapped),
            committed=heads,
            updated_ns=time.time_ns(),
            restarts=self.restarts,
            resyncs=self.skipped,
            baseline_rebuilt_after_trim=self.suffix,
            records_this_process=records,
            events_since_rebuild=dict(engine.events),
            completed_since_rebuild=dict(engine.completed),
        )
        archive = getattr(self, "archive", None)
        if archive is not None:
            if state == "finished":
                archive.verify()
            item["replay_io"] = archive.stats
        clocks = getattr(engine, "clocks", None)
        if isinstance(clocks, rolling_clock.History):
            item["clock_evidence"] = clocks.status()
        if self.rebuilding or error:
            item["cursor"] = self.old.get("cursor", [0] * len(readers))
            item["last_caught_up"] = self.old.get("last_caught_up", False)
            if "replay_frontiers" in self.old:
                item["replay_frontiers"] = self.old["replay_frontiers"]
        else:
            item["last_caught_up"] = item["cursor"] == heads and not getattr(engine, "stale_head", False)
            # Persist frontiers and cursors in the *same* checkpoint. Never
            # advance them independently on a failed or speculative cut.
            frontiers = getattr(engine, "replay_frontiers", None)
            if frontiers is None:
                frontiers = replay_frontiers(engine, getattr(engine, "rolling_decoders", ()))
            item["replay_frontiers"] = dict(frontiers)
        if state == "waiting_for_lock":
            item["last_caught_up"] = False  # heads are the last successfully read values
        if self.uncommitted and not state == "finished":
            # Persist the crash tail until it has been reconciled, even if
            # another interruption occurs during the bounded rebuild.
            item["pending_ids"] = sorted(self.uncommitted)
        if error:
            item["error"] = error
            item["epoch"] = self.old.get("epoch", item["epoch"])
        reasons = self.issues.copy()
        if not self.ok and not reasons:
            reasons.add("prior_incomplete_prefix")
        if state in ("draining", "stopped"):
            reasons.add("watch_not_drained")
        item["coverage_issues"] = sorted(reasons)
        if self.examples:
            item["coverage_examples"] = self.examples
        item["source_drops_by_node"] = self.drops
        item["node_seals"] = [getattr(r, "sealed", 0) for r in readers]
        item["drain_complete"] = bool(
            state == "finished" and not error and item["cursor"] == heads
            and len(heads) == len(readers) and all(item["node_seals"]))
        if state == "stopped":
            item["last_caught_up"] = False
        rolling.checkpoint(self.path, item)
        self.old = item
        self.at = now


class ReadCut:
    """Bounded work-sharing reads. The order of replies is always node order.

    A lane holds at most one SQLite transaction. Never reuse a connection
    until all lanes from the previous read have joined, even on error.
    """
    MAX_LANES = 16

    def __init__(self, readers, *, retry_busy=False):
        self.retry_busy = retry_busy
        self.cached = {}
        self.stale_head = False
        self.readers = tuple(readers)
        n = len(readers)
        limit = getattr(readers[0], "lane_limit", self.MAX_LANES) if n else self.MAX_LANES
        self.capacity = min(n, self.MAX_LANES, limit) if sqlite3.threadsafety else 1
        self.executor = (ThreadPoolExecutor(max_workers=self.capacity, thread_name_prefix="ccld-read")
                         if self.capacity > 1 else None)
        self.width = self.capacity
        self.next_read = None
        self.collecting = threading.Event()
        self.stats = dict(prefetched=0, speculative_retries=0, retried_sources=0, reused_sources=0, discarded=0, parallel=self.executor is not None, cuts=0, read_ms=0,
                          sum_node_ms=0, max_node_ms=0, process_ms=0, checkpoint_ms=0,
                          max_lanes=self.capacity, lanes=self.width, read_tasks=0, cost_samples=0)

    @staticmethod
    def _read(job, replies):
        i, reader, target, span = job
        start = time.monotonic_ns()
        try:
            data = reader.batch(target, span)
        except Exception as exc:
            # Finish the rest of the shard. A transient busy source must
            # not hide a permanent fault in this lane or a different lane.
            replies[i] = exc
        else:
            replies[i] = data, time.monotonic_ns() - start

    @staticmethod
    def _lanes(costs, limit):
        # Estimate concurrency needed to cover blocking from wall time
        # per unit of busy CPU. A median keeps an isolated slow node from
        # forcing every local SQLite read through a contended thread pool.
        ratios = sorted(elapsed / max(cpu, 1) for elapsed, cpu in costs)
        return min(limit, max(1, round(ratios[len(ratios) // 2])))

    def _dispatch(self, jobs, replies, background=False):
        if not jobs:
            return ()
        queue = collections.deque(jobs)
        if self.executor and not background and len(queue) > self.capacity:
            # Sample real requests before launching lanes. Sampling inside
            # the pool would count contention on Python/SQLite as useful I/O.
            # Rotate the sample and never reread a sampled connection.
            queue.rotate(-(self.stats["cuts"] * 3 % len(queue)))
            costs = []
            for _ in range(3):
                job = queue.popleft()
                cpu = time.thread_time_ns()
                self._read(job, replies)
                cpu = time.thread_time_ns() - cpu
                result = replies[job[0]]
                if not isinstance(result, Exception):
                    costs.append((result[1], cpu))
            if costs:
                self.width = self._lanes(costs, self.capacity)
                self.stats["cost_samples"] += len(costs)
                self.stats["lanes"] = self.width

        def drain():
            # The deque hands each connection to exactly one lane. Faster
            # lanes take the remaining work instead of waiting on a slow shard.
            while True:
                try:
                    job = queue.popleft()
                except IndexError:
                    return
                self._read(job, replies)
                if (background and self.retry_busy and not self.collecting.is_set()
                        and isinstance(replies[job[0]], rolling.TransactionSlotBusy)):
                    # This lock failure occurs before BEGIN. The private reader
                    # has not seen a row. Use spare decode time once, instead of
                    # parking the entire next barrier on a stale busy result.
                    # A repeated failure goes through the normal retry path.
                    self.stats["speculative_retries"] += 1
                    self._read(job, replies)

        width = min(len(queue), self.width)
        if self.executor is None or (width == 1 and not background):
            drain()
            return ()
        self.stats["read_tasks"] += width
        return [self.executor.submit(drain) for _ in range(width)]

    @staticmethod
    def _join(tasks):
        if tasks:
            wait(tasks)
            for task in tasks:
                task.result()

    def stage(self, heads, span):
        """At most one private read ahead, restricted to existing backlog."""
        if self.executor is None:
            return
        assert not self.next_read
        jobs = []
        for i, (r, head) in enumerate(zip(self.readers, heads)):
            if head <= r.pos or (not r.sealed and head - r.pos <= READ_PARTS):
                continue
            staged = copy.copy(r)
            staged.unfinished = r.unfinished.copy()
            jobs.append((i, staged, None, span))
        if jobs:
            replies = [None] * len(self.readers)
            self.collecting.clear()
            self.next_read = jobs, replies, self._dispatch(jobs, replies, background=True)

    def budget(self, capacity, batches=None):
        """Bound aggregate fan-in, keeping whole transactions and all readers.

        One transaction per source is the minimum coherent poll. Before
        knowing compressed sizes, start there. Then estimate a simultaneous
        round from the last non-empty poll, even if some sources were idle.
        Never reread payloads to size a cut or change any cursor.
        """
        # If a single full stream part from each reader fits, keep
        # the usual small-cluster startup cadence.
        limit = READ_PARTS if len(self.readers) * rolling.BATCH * rolling.SIZE <= capacity else 1
        if batches is not None:
            amounts = [
                (sum(len(b) for _, _, b in parts) + sum(len(b) for _, b in meta))
                // min(getattr(r, 'part_limit', READ_PARTS), end - r.pos)
                for r, (end, _, meta, parts, _, _) in zip(self.readers, batches)
                if end > r.pos and (parts or meta)]
            if not amounts:
                return
            estimate = max(1, sum(amounts) * len(self.readers) // len(amounts))
            # Under sustained fan-in, a fixed six-part cap charges one
            # cross-node lock barrier per six small blocks forever. Amortize
            # that barrier only on an existing live backlog. Reader.batch
            # still enforces the operation-span and exchange-cut boundaries.
            active = [head - end for end, head, _, _, sealed, _ in batches if not sealed]
            ceiling = READ_PARTS
            if (self.retry_busy and active and min(active) >= 2 * READ_PARTS
                    and self.stats.get('lock_retries', 0)):
                ceiling = 2 * READ_PARTS
            limit = max(1, min(ceiling, capacity // estimate))
            self.stats["estimated_round_bytes"] = estimate
        self.stats["parts_per_node"] = limit
        for reader in self.readers:
            reader.part_limit = limit

    def batch(self, paused, limits, span):
        start = time.monotonic_ns()
        keep = {}
        self.stale_head = False
        if self.next_read:
            jobs, replies, tasks = self.next_read
            self.next_read = None
            self.collecting.set()
            self._join(tasks)
            for i, staged, _, width in jobs:
                r = self.readers[i]
                retry = (i in paused or limits[i] is not None or width != span or staged.pos != r.pos)
                if not retry and not isinstance(replies[i], Exception):
                    data = replies[i][0]
                    # A sparse metadata jump can reach an open head. Use a
                    # fresh poll for partial-Hang decisions in this case.
                    retry = not data[4] and data[0] == data[1]
                if retry:
                    replies[i] = None
                    self.stats["discarded"] += 1
                else:
                    keep[i] = staged
        else:
            replies = [None] * len(self.readers)
        prefetched = len(keep)
        # At most one cut. A node under lock must not force 1,279 peers to
        # repeat SQLite reads. No ACK or decode until all succeed.
        previous, self.cached = self.cached, {}
        for i, (staged, target, width, reply) in previous.items():
            r = self.readers[i]
            if (r.pos != staged.pos or span != width or replies[i] is not None
                    or (r.pos if i in paused else limits[i]) != target):
                continue
            r.check_source()  # a collector failure or replacement invalidates the cut
            keep[i] = staged
            replies[i] = reply
            end, head, _, _, sealed, _ = reply[0]
            self.stale_head |= not sealed and end == head
        if previous:
            self.stats["reused_sources"] += len(keep) - prefetched
            self.stats["retried_sources"] += len(replies) - len(keep)
        jobs = [(i, r, r.pos if i in paused else limits[i], span)
                for i, r in enumerate(self.readers) if replies[i] is None]
        # Preserve all cursor and coverage metadata on a failed read barrier.
        # Reader.batch never changes pos, evaluated or the clock binding.
        undo = [(r, r.clock_delta, r.unsafe, r.sealed, r.unfinished.copy(), r.read_pos, getattr(r, "late", None))
                for _, r, _, _ in jobs if hasattr(r, "unfinished")]
        try:
            self._join(self._dispatch(jobs, replies))
            busy = None
            for reply in replies:
                if isinstance(reply, Exception):
                    if read_busy(reply):
                        busy = reply
                    else:
                        raise reply
            if busy is not None:
                if self.retry_busy:
                    for i, reply in enumerate(replies):
                        if not isinstance(reply, Exception):
                            r = self.readers[i]
                            staged = keep[i] if i in keep else copy.copy(r)
                            target = r.pos if i in paused else limits[i]
                            self.cached[i] = (staged, target, span, reply)
                raise busy
        except BaseException:
            for r, delta, unsafe, sealed, unfinished, pos, late in undo:
                r.clock_delta, r.unsafe, r.sealed = delta, unsafe, sealed
                r.unfinished, r.read_pos, r.late = unfinished, pos, late
            raise
        for i, staged in keep.items():
            r = self.readers[i]
            r.clock_delta = staged.clock_delta
            r.unsafe, r.sealed = staged.unsafe, staged.sealed
            r.unfinished, r.read_pos = staged.unfinished, staged.read_pos
            r.late = getattr(staged, "late", None)
        stats = self.stats
        stats["prefetched"] += prefetched
        stats["cuts"] += 1
        stats["read_ms"] += (time.monotonic_ns() - start) / 1e6
        stats["sum_node_ms"] += sum(r[1] for r in replies) / 1e6
        stats["max_node_ms"] = max(stats["max_node_ms"], max(r[1] for r in replies) / 1e6)
        return [r[0] for r in replies]

    def close(self):
        self.collecting.set()
        if self.executor:
            self.executor.shutdown(wait=True)
        self.next_read = None


def monitor(base, readers, log, cfg, period, stopped):
    from ccld.analyzer.live import LiveAnalysis, Endpoint, Communicator

    from watch_workers import Workers, ReplayWorkers, attach_clocks, workers_for

    count = workers_for(len(readers))
    total = 0
    heads = []
    announced = False
    stop_deadline = None
    attempts = collections.deque()
    while True:
        from ccld.analyzer.rolling_pairs import WaitChains
        log.chains = WaitChains()
        engine = LiveAnalysis(cfg, log.emit)
        engine.rolling_pairs = True
        engine.analysis_workers = count
        endpoints = [Endpoint("rolling", i) for i in range(len(readers))]
        engine.rolling_decoders = tuple(ep.decoder for ep in endpoints)
        pool = None
        reads = ReadCut(readers, retry_busy=getattr(log, "archive", None) is None)
        engine.reader_load = reads.stats
        reads.stats.update(transient_readers=sum(bool(getattr(r, "transient", False)) for r in readers),
                           nofile_soft=resource.getrlimit(resource.RLIMIT_NOFILE)[0],
                           resync_count=log.skipped)
        floors, anchors = {}, {}
        try:
            waits = ReadWait(reads.stats, stopped, getattr(log, "archive", None) is None)
            starts = [waits.initial(r.start) for r in readers]
            heads = [v[0][1] for v in starts]
            epochs = [r.epoch for r in readers]
            prior = log.old.get("cursor", [0] * len(readers))
            require(
                log.old.get("epoch", epochs) == epochs
                and len(prior) == len(readers)
                and all(0 <= v <= h for v, h in zip(prior, heads)),
                "Rolling store or job changed. Refusing to mix runs",
            )
            if log.old.get("state") == "finished":
                require(prior == heads, "A sealed job changed")
                print("CCLD_WATCH_FINISHED already drained", flush=True)
                return 0 if log.ok else 2
            log.rebuilding = any(prior)
            old_caught = log.old.get("last_caught_up", False)
            for i, ((_, _, retired, unsafe, drops), cuts, times) in enumerate(starts):
                anchors.update(times)
                if retired > prior[i] and not attempts:
                    log.gap(f"node-{i}: saved cursor {prior[i]} predates evicted batch {retired}")
                for k, v in cuts.items():
                    c = k if k.endswith(rolling.AUX_STREAMS) else k.split("/")[0]
                    floors[c] = max(v, floors.get(c, 0))
            for comm, op in log.old.get("replay_frontiers", {}).items():
                if floors.get(comm, 0) >= op:
                    log.retired_input(comm.split('/')[0], op, "unfinished analysis crossed common retention boundary")
            for i, r in enumerate(readers):
                r.recovery_floors = floors
                r.recovery_head = heads[i]
                if r.retired <= prior[i] and not attempts and waits.initial(
                        lambda: r.mixed_loss(prior[i], floors)):
                    log.gap(f"node-{i}: unread operations below common retention boundary")
            log.suffix |= bool(floors)
            bindings = tuple(r.clock_binding for r in readers)
            history = attach_clocks(engine, bindings)
            if count > 1:
                factory = ReplayWorkers if all(getattr(r, "expected_seal", None) for r in readers) else Workers
                pool = factory(count, len(readers), cfg, floors, anchors, bindings)
                reads.budget(pool.MAX_QUEUED)
            if not announced:
                log.save(
                    "rebuilding" if log.rebuilding else "watching",
                    readers,
                    heads,
                    engine,
                    total,
                    True,
                )
                print("CCLD_WATCH_READY", base / "watch.jsonl", flush=True)
                announced = True
            exhausted, excluded = set(), set()
            pace = ExchangePace()

            def flush_pending():
                nonlocal total
                if pool and pool.pending:
                    start = time.monotonic_ns()
                    total += pool.drain(log, engine)
                    for reader in readers:
                        reader.evaluated = reader.pos
                    reads.stats["process_ms"] += (time.monotonic_ns() - start) / 1e6

            while True:
                before = time.monotonic()
                if stop_deadline is None and stopped():
                    # A standalone pause preserves the exact checkpoint,
                    # including decoder half-pairs. A supervised termination
                    # needs fresh transactional cuts until all writers seal.
                    flush_pending()
                    if not getattr(log, "drain_budget", 0):
                        log.save("stopped", readers, heads, engine, total, True)
                        return 130
                    stop_deadline = before + log.drain_budget
                    log.save("draining", readers, heads, engine, total, True)
                elif stop_deadline is not None and before >= stop_deadline:
                    flush_pending()
                    log.save("stopped", readers, heads, engine, total, True)
                    return 130
                try:
                    paused = pool.paused if pool else leading_readers(engine, len(readers), exhausted)
                    if pace.fronts:
                        # Recovery targets the saved cut. A reader already at
                        # that cut cannot catch up until the barrier reopens.
                        paused = pace.pause(readers, prior if log.rebuilding else heads, paused)
                    limits = prior if log.rebuilding else [None] * len(readers)
                    if pool and pool.pending:
                        # Keep the last submitted cursor intact if another read
                        # races a live head, a busy writer or an overrun.
                        tentative = [copy.copy(r) for r in readers]
                        for tr in tentative:
                            tr.unfinished = tr.unfinished.copy()
                        reads.readers = tuple(tentative)
                        try:
                            batches = reads.batch(paused, limits, Communicator.MAX_PENDING // 2)
                        finally:
                            reads.readers = tuple(readers)
                        waits.resumed()
                        if all(b[0] == b[1] for b in batches) and not all(b[4] for b in batches):
                            # Preceding work could still be evaluating. Poll
                            # open sources anew before testing partial hangs.
                            flush_pending()
                            log.save("watching", readers, heads, engine, total)
                            continue
                        for r, tr in zip(readers, tentative):
                            r.clock_delta = tr.clock_delta
                            r.unsafe, r.sealed = tr.unsafe, tr.sealed
                            r.unfinished, r.read_pos = tr.unfinished, tr.read_pos
                            r.late = tr.late
                    else:
                        batches = reads.batch(paused, limits, Communicator.MAX_PENDING // 2)
                        waits.resumed()
                    fetched = time.monotonic_ns()
                except (rolling.TransactionSlotBusy, sqlite3.OperationalError) as e:
                    # ReadCut has undone speculative reads on every node. Only a
                    # previously submitted, complete cut may now be acknowledged.
                    if not waits.live or not read_busy(e):
                        raise
                    flush_pending()
                    if stop_deadline is not None:
                        # The data boundary did not advance. Avoid spinning on
                        # the stopped() shortcut inside ReadWait.pause.
                        time.sleep(min(0.1, max(0, stop_deadline - time.monotonic())))
                    if waits.pause(e, before):
                        log.save("waiting_for_lock", readers, heads, engine, total, True)
                    continue
                if pool:
                    reads.budget(pool.MAX_QUEUED, batches)
                pace.observe(batches)
                heads = [b[1] for b in batches]
                # Every communicator owner must see the same evidence from
                # every node before any completion can trigger a decision.
                deltas = ()
                if history is not None:
                    deltas = tuple(r.clock_delta for r in readers)
                    history.extend(deltas)
                moved = False
                exhausted.clear()
                # Do this across all nodes before consuming any new records.
                # A lost stream must never masquerade as an H1 in a peer view.
                lost = {}
                for r in readers:
                    if r.late:
                        for comm, op in r.late.items():
                            log.retired_input(comm.split('/')[0], op, "late source record below common retention boundary")
                    for comm in sorted(r.unfinished.keys() - excluded):
                        excluded.add(comm)
                        if pool:
                            lost[comm] = r.unfinished[comm]
                            continue
                        state = engine.comms.pop(comm, None)
                        if comm not in log.gapped:
                            log.emit(dict(category="coverage_gap", kind="undetermined", roots=[],
                                          comm_hash=comm, op_count=state.next_op if state else None,
                                          reason=r.unfinished[comm]))
                for i, (r, ep, batch) in enumerate(zip(readers, endpoints, batches)):
                    end, head, meta, parts, sealed, drops = batch
                    if not pool:
                        total += consume(engine, ep.decoder, meta, parts, floors, anchors, i, excluded)
                    moved |= r.pos != end
                    r.pos = end
                    if (sealed and end == head) or (log.rebuilding and end == prior[i]):
                        exhausted.add(i)
                    if drops:
                        log.issues.add("source_drops")
                        log.drops[str(i)] = drops
                        log.ok = False
                # Reused open heads cannot justify absence. A fresh poll is
                # necessary before declaring catch-up or a partial hang.
                engine.stale_head = reads.stale_head
                caught = not reads.stale_head and all(r.pos == h for r, h in zip(readers, heads))
                final = caught and all(b[4] for b in batches)
                rebuilt = log.rebuilding and [r.pos for r in readers] == prior
                # A sealed batch can still prove an admission mismatch.
                # Communicator.evaluate rejects missing closed-member evidence
                # without hiding valid all-member signatures in the same cut.
                partial = old_caught if rebuilt else caught and not log.rebuilding
                if pool:
                    backlog = moved and not log.rebuilding and not caught
                    more = pool.submit(batches, lost, partial, exhausted, final and not rebuilt,
                                       deltas, advance=backlog and any(
                                           head - end > READ_PARTS or (sealed and end < head)
                                           for end, head, _, _, sealed, _ in batches))
                    if more:
                        reads.stats["process_ms"] += (time.monotonic_ns() - fetched) / 1e6
                        continue
                    if backlog:
                        reads.stage(heads, Communicator.MAX_PENDING // 2)
                    total += pool.drain(log, engine)
                else:
                    engine.evaluate(allow_partial_hang=partial)
                for r in readers:
                    r.evaluated = r.pos
                reads.stats["process_ms"] += (time.monotonic_ns() - fetched) / 1e6
                if partial or final:
                    for link in log.chains.decisions():
                        log.emit(link)
                if rebuilt:
                    log.rebuilding = False
                    exhausted.clear()
                    continue
                if final:
                    for ep in endpoints:
                        ep.decoder.finish()
                    engine.exchanges.close()
                    # All batches have been examined. A domain-level gap is a
                    # coverage failure, not a failed transaction on every node.
                    for state in engine.comms.values():
                        state.mark_gap(state.next_op, "unclosed or partially registered communicator")
                    if engine.gaps or engine.comms:
                        log.issues.add("coverage_gap")
                        log.ok = False
                    if log.exchange_pending:
                        log.issues.add("exchange_incomplete")
                        log.ok = False
                    log.save("finished", readers, heads, engine, total, True)
                    if not log.ok:
                        print("CCLD_WATCH_COVERAGE", json.dumps(
                            dict(issues=log.old["coverage_issues"], examples=log.examples,
                                 drops=log.drops), sort_keys=True), file=sys.stderr)
                    print("CCLD_WATCH_FINISHED", log.rows, "coverage_ok", log.ok, flush=True)
                    return 0 if log.ok else 2
                saving = time.monotonic_ns()
                log.save(
                    ("draining" if stop_deadline is not None else
                     "rebuilding" if log.rebuilding else "watching"), readers, heads, engine, total
                )
                reads.stats["checkpoint_ms"] += (time.monotonic_ns() - saving) / 1e6
                if caught or not moved:
                    delay = max(0, period - (time.monotonic() - before))
                    if stop_deadline is not None:
                        delay = min(delay, 0.1, max(0, stop_deadline - time.monotonic()))
                    time.sleep(delay)
        except StartupStopped:
            return 130
        except Overrun as exc:
            # Never join pre-gap pending state to records from after the gap.
            log.gap(str(exc))
            log.skipped += 1
            log.save("resyncing", readers, heads, engine, total, True)
            attempts.append(time.monotonic())
            while attempts and attempts[0] < time.monotonic() - 30:
                attempts.popleft()
            # A fast writer can overtake several consecutive rebuilds. Preserve
            # each gap and release the whole old engine before retrying. Never
            # retry corrupt input, epochs or a sealed replay this way.
            if getattr(log, "archive", None) is None and not stopped():
                if len(attempts) > 3:
                    delay = min(2.0, 0.125 * 2 ** min(4, len(attempts) - 4))
                    print(f"CCLD_WATCH_OVERRUN retry_in={delay}s {exc}", file=sys.stderr, flush=True)
                    time.sleep(delay)
                continue
            if stopped():
                return 130
            message = f"Overrun in sealed replay: {exc}"
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
        finally:
            reads.close()
            if pool:
                pool.close()
        log.gap(message)
        if all(hasattr(r, "epoch") for r in readers):
            log.save("error", readers, heads, engine, total, True, message)
        print("CCLD_WATCH_ERROR", message, file=sys.stderr, flush=True)
        return 2


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("run", type=Path)
    p.add_argument("--poll-s", type=float, default=0.2)
    p.add_argument("--replay-to", type=Path, metavar="NEW_DIRECTORY",
                   help="Re-read sealed rolling stores into a fresh directory. Leave the source checkpoint untouched.")
    sys.path.insert(0, str(absolute("CCLD_HOME")))
    from ccld.analyzer import ccld_analyze as a

    a.add_decision_arguments(p)
    if len(sys.argv) < 2 or sys.argv[1] in ("--help", "-h"):
        p.print_help()
        return 0 if len(sys.argv) > 1 else 2
    base = Path(sys.argv[1]).absolute()
    private(base)
    job = load(base / "job.json")
    launcher = load(base / "auto.json")
    require(
        job["mode"] == "offline" and launcher.get("rolling"),
        "Use an offline rolling job created with this kit",
    )
    args = p.parse_args(
        [
            str(base),
            "--baseline-ms=1",
            "--baseline-scope=signature",
            *launcher.get("analyzer_args", []),
            *sys.argv[2:],
        ]
    )
    cfg = a.decision_config(p, args, True)
    require(math.isfinite(args.poll_s) and args.poll_s > 0, "Invalid poll period")
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    with contextlib.ExitStack() as stack:
        source = base
        if args.replay_to is not None:
            # A new checkpoint is mandatory. Never use the training writer's
            # ACK file or a finished watcher's cursor for a fresh analysis.
            target = args.replay_to.absolute()
            require(not target.resolve().is_relative_to(source.resolve()),
                    "Choose a replay directory outside the source job")
            require(not target.exists(), "Replay output already exists")
            # Use the same sealed manifest and SQLite integrity checks as the
            # standalone replay. Release the validation readers before opening
            # analysis lanes, including on machines with low FD limits.
            from replay_io import Archive
            archive = Archive(source, job["nodes"], stack)
            source = archive.base
            started = time.monotonic()
            with contextlib.ExitStack() as validation:
                dbs, _, _, reports = rolling.readers(source, job["nodes"], validation, workers=8)
                missing = [x["missing_status_node"] for x in reports if "missing_status_node" in x]
                seals = [db.execute("SELECT epoch, head, sealed FROM pulse").fetchone() for db in dbs]
                require(all(seal == 1 for _, _, seal in seals), "Expected sealed stores")
            archive.stats["validate_s"] = time.monotonic() - started
            archive.verify()
            target.mkdir(mode=0o700)
            base = target
        lock = stack.enter_context((base / "watch.lock").open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A watcher already owns this job")
        readers = []
        from watch_workers import workers_for
        if args.replay_to is None:
            rolling.place_observer("watch", workers_for(job["nodes"]))
        transient, lanes, limit = reader_budget(job["nodes"], workers_for(job["nodes"]))
        if transient:
            print(f"CCLD_WATCH_BOUNDED_READ nodes={job['nodes']} lanes={lanes} nofile={limit}",
                  file=sys.stderr, flush=True)
        for i in range(job["nodes"]):
            r = Reader(source / "rolling" / f"node-{i}", transient=transient)
            r.lane_limit = lanes
            stack.callback(r.close)
            if args.replay_to is not None:
                with r.snapshot():
                    require(r.db.execute("SELECT epoch, head, sealed FROM pulse").fetchone() == seals[i],
                            "Sealed store changed during replay setup")
                r.expected_seal = seals[i]
            readers.append(r)
        require(readers, "No rolling sources")
        out = stack.enter_context((base / "watch.jsonl").open("a+b"))
        log = Journal(base, out, dataclasses.asdict(cfg))
        if args.replay_to is None and launcher.get("watch"):
            # Bound service shutdown, never use this budget as a fault clock.
            # The collector may drain sockets for 10s and wait 7s for our ACK.
            log.drain_budget = 20.0
        if args.replay_to is not None:
            log.archive = archive
            if missing:
                archive.stats["missing_status_nodes"] = missing
                log.issues.add("missing_status")
                log.emit(rolling.status_gap(missing))
        return monitor(
            base,
            readers,
            log,
            cfg,
            args.poll_s,
            lambda: stopped,
        )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as err:
        print("CCLD_WATCH_ERROR", err, file=sys.stderr, flush=True)
        sys.exit(2)
