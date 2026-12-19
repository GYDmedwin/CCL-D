#!/usr/bin/env python3
"""One job-level CPU reader for bounded CCL-D rolling databases."""
from __future__ import annotations
import argparse
import collections
import contextlib
import dataclasses
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import sys
import time

import rolling
from rolling import require, unpack, HEAD, MAX_SEQ
from deploy import private, absolute

READ_PARTS = 6  # bound the duration of each shared SQLite read lock


def load(p):
    return json.loads(p.read_text())


class Reader:
    def __init__(self, folder):
        self.folder = folder
        self.file = folder / "recent.sqlite"
        self.failed = folder.parent.parent / ("collector-failed-" + folder.name.removeprefix("node-"))
        self.identity = self.inode()
        self.db = sqlite3.connect(
            self.file.as_uri() + "?mode=ro", uri=True, timeout=0.5, isolation_level=None
        )
        self.db.execute("PRAGMA query_only=1")

    def inode(self):
        stat = self.file.stat()
        return (stat.st_dev, stat.st_ino)

    def header(self):
        require(self.inode() == self.identity, "Rolling store was replaced")
        require(not self.failed.exists(), "Node collector stopped unexpectedly")
        return self.db.execute("SELECT epoch,head,evicted,unsafe,drops FROM pulse").fetchone()

    @contextlib.contextmanager
    def snapshot(self):
        with rolling.transaction_slot(self.file):
            self.db.execute("BEGIN")
            try:
                yield
            finally:
                self.db.rollback()  # always release SQL locks before the transaction slot

    def start(self):
        with self.snapshot():
            pulse = self.header()
            cuts = dict(self.db.execute("SELECT k,cut FROM cuts"))
            anchors = dict(self.db.execute("SELECT comm,ts FROM anchors"))
        self.epoch, _, self.retired, _, _ = pulse
        self.pos = self.read_pos = self.evaluated = 0
        self.unfinished = {}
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
                if lo <= floors.get(k if k.endswith("/p2p") else k.split("/")[0], 0):
                    return True
        return False

    def batch(self, target=None, span=None):
        # Observe finality and payload in one SQLite snapshot. Do not poll a
        # possibly negative-cached directory entry to decide when to exit.
        with self.snapshot():
            epoch, head, retired, unsafe, drops = self.header()
            (sealed,) = self.db.execute("SELECT sealed FROM pulse").fetchone()
            require(sealed in (-1, 0, 1), "Invalid node seal")
            require(epoch == self.epoch and head >= self.pos, "Rolling sequence reset")
            require(unsafe >= self.unsafe and (not self.sealed or self.sealed == sealed),
                    "Rolling coverage state moved backwards")
            if unsafe != self.unsafe or (sealed and not self.sealed):
                # Isolate only identifiable gaps. Older collectors never emitted
                # rank_stream_lost. The aggregate unsafe flag alone is insufficient.
                streams, ends = rolling.stream_manifest(self.db)
                keys = rolling.unsafe_streams(self.db, unsafe)
                require(keys is not None and all(k.removesuffix("/p2p") in streams for k in keys),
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
            end = min(head, first + READ_PARTS - 1, target if target is not None else head)
            meta = parts = ()
            if end > self.pos:
                blocks = self.db.execute(
                    "SELECT part,k,lo,op,body FROM parts WHERE part>? AND part<=? ORDER BY part",
                    (self.pos, end),
                ).fetchall()
                # One part is atomic. A batch of several parts from a sparse
                # source can otherwise exhaust the entire reorder buffer in
                # a single pull. Leave the rest and its metadata unacknowledged.
                if span and blocks:
                    bounds = {}
                    for part, k, lo, hi, _ in blocks:
                        if k.endswith("/p2p"):
                            continue
                        comm = k.split("/")[0]
                        a, b = bounds.get(comm, (lo, hi))
                        a, b = min(a, lo), max(b, hi)
                        if part > blocks[0][0] and b - a + 1 > span:
                            end = part - 1
                            break
                        bounds[comm] = a, b
                parts = [(k, op, blob) for part, k, _, op, blob in blocks if part <= end]
                params = (self.pos, end)
                meta = self.db.execute(
                    "SELECT kind,raw FROM meta WHERE part>? AND part<=? ORDER BY part,kind", params
                ).fetchall()
        self.read_pos = end
        return end, head, meta, parts, bool(sealed), drops


class Overrun(Exception):
    pass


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


def consume(engine, decoder, meta, parts, floors, anchors, source=0, excluded=()):
    """Submit every event in order. Reuse only byte-identical snapshot layouts."""
    import struct
    from ccld.tools.decode_async_wait import WaitDecoder
    from ccld.tools.decode_ccld_binary import ChannelMetrics, OBSERVED_PROGRESS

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

    for kind, blob in meta:
        if kind == 1:
            (raw,) = unpack(blob)
            submit(decoder.consume(raw))
            count += 1
    for k, top, blob in parts:
        floor = floors.get(k if k.endswith("/p2p") else k.split("/")[0], 0)
        if top <= floor:
            continue
        # A repeated snapshot pair can differ only in sequence/timestamps
        # and the rate window. Compare BOTH entire channel payloads, including
        # all counters, peers and wait spins. Retain one template per block.
        wait = previous = None
        skip = k.partition("/")[0] in excluded
        for raw in unpack(blob):
            magic, version, kind, comm, seq, stamp, rank, world = HEAD.unpack_from(raw)
            tag = rolling.tag_for(comm, rank) + ("/p2p" if seq >> 63 else "")
            require(k == tag and top >= (seq & MAX_SEQ), "Damaged communication key")
            if (seq & MAX_SEQ) <= floor:
                continue
            count += 1
            if skip:
                # Verify the storage identity above, but never create new
                # decoder state for a quarantined domain.
                require(kind != 9, "Rolling mode does not support type 9 wait observations")
                require(magic == 0x444C4343 and version in (1, 2) and rank < world
                        and kind in (2, 3, 4, 6, 7, 10), "Damaged excluded stream header")
                continue
            if wait is not None:
                if (kind == 3 and version == 1 and wait[24:40] == raw[24:40]
                        and not (raw[99] & (OBSERVED_PROGRESS >> 24))):
                    layout = wait[:24], wait[40:], raw[:24], raw[48:64], raw[72:]
                    if layout == previous:
                        start = struct.unpack_from("<Q", raw, 40)[0]
                        window = struct.unpack_from("<Q", raw, 64)[0]
                        require(window, "invalid channel snapshot dimensions")
                        event = template.copy()
                        event["mono_ns"], event["op_count"] = stamp, seq
                        event["start_mono_ns"], event["duration_ns"] = start, max(0, stamp - start)
                        event["channels"] = ChannelMetrics(payload, window, ring, tree)
                    else:
                        # The standard decoder validates the pair before use.
                        submit(decoder.consume(wait))
                        event = decoder.consume(raw)
                        previous = None
                        if event and (event.get("wait_probe") or event.get("tree_wait_probe")):
                            channels = event["channels"]
                            payload, ring, tree = channels.payload, channels.wait_payload, channels.tree_wait_payload
                            previous, template = layout, event.copy()
                    submit(event)
                    wait = None
                    continue
                submit(decoder.consume(wait))
                wait = None
            if (can_pair and version == 1 and kind in (7, 10) and raw[12:16] == b"\x03\0\0\0"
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


class Journal:
    def __init__(self, base, stream, config):
        self.path = base / "watch-status.json"
        self.stream = stream
        self.old = load(self.path) if self.path.is_file() else {}
        self.config = config
        require(
            self.old.get("config", config) == config, "Use the original analyzer settings to resume"
        )
        self.ok = self.old.get("coverage_ok", True)
        self.gapped = set(self.old.get("gapped_domains", ()))
        self.rows = self.old.get("rows", 0)
        self.restarts = self.old.get("restarts", -1) + 1
        self.suffix = self.old.get("baseline_rebuilt_after_trim", False)
        self.skipped = self.old.get("resyncs", 0)
        self.at = 0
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
            self.rows += 1
            if row.get("category") in ("coverage_gap", "rank_liveness"):
                self.ok = False
                if row.get("comm_hash"):
                    self.gapped.add(row["comm_hash"])
        stream.seek(0, 2)
        self.durable = offset

    def emit(self, row):
        if row.get("category") in ("coverage_gap", "rank_liveness"):
            self.ok = False
            if row.get("comm_hash"):
                self.gapped.add(row["comm_hash"])
        if self.rebuilding and row.get("category") != "coverage_gap":
            return
        if self.uncommitted and key(row) in self.uncommitted:
            self.uncommitted.remove(key(row))
            return
        row = dict(row, watch_time_ns=time.time_ns())
        self.stream.write(
            (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        )
        self.rows += 1

    def gap(self, reason):
        self.emit(dict(category="coverage_gap", kind="undetermined", roots=[], reason=reason))

    def save(self, state, readers, heads, engine, records, force=False, error=None):
        now = time.monotonic()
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
            coverage_ok=self.ok,
            rows=self.rows,
            output_bytes=current,
            config=self.config,
            epoch=[r.epoch for r in readers],
            # A read can succeed while decode or evaluation fails. Only the
            # checkpoint cursor is an ACK to the writer after output fsync.
            analysis_workers=getattr(engine, "analysis_workers", 1),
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
        if self.rebuilding or error:
            item["cursor"] = self.old.get("cursor", [0] * len(readers))
            item["last_caught_up"] = self.old.get("last_caught_up", False)
        else:
            item["last_caught_up"] = item["cursor"] == heads
        if self.uncommitted and not state == "finished":
            # Persist the crash tail until it has been reconciled, even if
            # another interruption occurs during the bounded rebuild.
            item["pending_ids"] = sorted(self.uncommitted)
        if error:
            item["error"] = error
            item["epoch"] = self.old.get("epoch", item["epoch"])
        rolling.checkpoint(self.path, item)
        self.old = item
        self.at = now


def monitor(base, readers, log, cfg, period, stopped):
    from ccld.analyzer.live import LiveAnalysis, Endpoint, Communicator

    from watch_workers import Workers, workers_for

    count = workers_for(len(readers))
    total = 0
    heads = []
    announced = False
    attempts = collections.deque()
    while True:
        engine = LiveAnalysis(cfg, log.emit)
        engine.analysis_workers = count
        endpoints = [Endpoint("rolling", i) for i in range(len(readers))]
        pool = None
        floors, anchors = {}, {}
        try:
            starts = [r.start() for r in readers]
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
                    c = k if k.endswith("/p2p") else k.split("/")[0]
                    floors[c] = max(v, floors.get(c, 0))
            for i, r in enumerate(readers):
                if r.retired <= prior[i] and not attempts and r.mixed_loss(prior[i], floors):
                    log.gap(f"node-{i}: unread operations below common retention boundary")
            log.suffix |= bool(floors)
            if count > 1:
                pool = Workers(count, len(readers), cfg, floors, anchors)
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
            while True:
                before = time.monotonic()
                if stopped():
                    log.save("stopped", readers, heads, engine, total, True)
                    return 130
                try:
                    paused = pool.paused if pool else leading_readers(engine, len(readers), exhausted)
                    limits = prior if log.rebuilding else [None] * len(readers)
                    batches = [
                        r.batch(r.pos if i in paused else limits[i], Communicator.MAX_PENDING // 2)
                        for i, r in enumerate(readers)
                    ]
                except sqlite3.OperationalError as e:
                    if "locked" not in str(e) and "busy" not in str(e):
                        raise
                    time.sleep(min(0.1, period))
                    continue
                heads = [b[1] for b in batches]
                moved = False
                exhausted.clear()
                # Do this across all nodes before consuming any new records.
                # A lost stream must never masquerade as an H1 in a peer view.
                lost = {}
                for r in readers:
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
                        log.ok = False
                caught = all(r.pos == h for r, h in zip(readers, heads))
                final = caught and all(b[4] for b in batches)
                rebuilt = log.rebuilding and [r.pos for r in readers] == prior
                # A sealed batch can still prove an admission mismatch.
                # Communicator.evaluate rejects missing closed-member evidence
                # without hiding valid all-member signatures in the same cut.
                partial = old_caught if rebuilt else caught and not log.rebuilding
                if pool:
                    total += pool.cut(batches, lost, partial, exhausted, final and not rebuilt, log, engine)
                else:
                    engine.evaluate(allow_partial_hang=partial)
                for r in readers:
                    r.evaluated = r.pos
                if rebuilt:
                    log.rebuilding = False
                    exhausted.clear()
                    continue
                if final:
                    for ep in endpoints:
                        ep.decoder.finish()
                    # All batches have been examined. A domain-level gap is a
                    # coverage failure, not a failed transaction on every node.
                    for state in engine.comms.values():
                        state.mark_gap(state.next_op, "unclosed or partially registered communicator")
                    if engine.gaps or engine.comms:
                        log.ok = False
                    log.save("finished", readers, heads, engine, total, True)
                    print("CCLD_WATCH_FINISHED", log.rows, "coverage_ok", log.ok, flush=True)
                    return 0 if log.ok else 2
                log.save(
                    "rebuilding" if log.rebuilding else "watching", readers, heads, engine, total
                )
                if caught or not moved:
                    time.sleep(max(0, period - (time.monotonic() - before)))
        except Overrun as exc:
            # Never join pre-gap pending state to records from after the gap.
            log.gap(str(exc))
            log.skipped += 1
            log.save("resyncing", readers, heads, engine, total, True)
            attempts.append(time.monotonic())
            while attempts and attempts[0] < time.monotonic() - 30:
                attempts.popleft()
            if len(attempts) <= 3:
                continue
            message = "Repeated overruns. Increase rolling retention or analyzer resources."
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
        finally:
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
        lock = stack.enter_context((base / "watch.lock").open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A watcher already owns this job")
        readers = []
        for i in range(job["nodes"]):
            r = Reader(base / "rolling" / f"node-{i}")
            stack.callback(r.db.close)
            readers.append(r)
        require(readers, "No rolling sources")
        out = stack.enter_context((base / "watch.jsonl").open("a+b"))
        return monitor(
            base,
            readers,
            Journal(base, out, dataclasses.asdict(cfg)),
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
