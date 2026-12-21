#!/usr/bin/env python3
"""Read committed liveness evidence from an interrupted rolling archive.

Run on a stopped, private capture. Never repair a seal or turn a missing
record into an H1. Report partial coverage (exit 2) even for a readable DB.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import sys
import tempfile
import zlib

import rolling
from rolling import require
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ccld.analyzer.hang_evidence import exit_witnesses
from ccld.analyzer.results import RankMaps
from ccld.tools.decode_async_wait import WaitDecoder

ERRORS = (OSError, ValueError, TypeError, KeyError, sqlite3.Error, zlib.error, IndexError)


def stamp(path):
    try:
        s = path.lstat()
    except FileNotFoundError:
        return None
    require(stat.S_ISREG(s.st_mode), "Expected a regular capture file")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@contextlib.contextmanager
def copy_store(path):
    # The collector uses DELETE journaling. SQLite may have to roll back
    # a hot journal. Give it a private copy, never write to the original.
    files = [path.with_name(path.name + s) for s in ("", "-journal", "-wal", "-shm")]
    before = [stamp(p) for p in files]
    require(before[0] and before[0][2], "Missing or empty rolling store")
    require(not any(before[2:]), "Unexpected WAL in rolling archive")
    with tempfile.TemporaryDirectory(prefix="ccld-recover-") as tmp:
        for f, info in zip(files, before):
            if info:
                shutil.copyfile(f, Path(tmp) / f.name)
        require(before == [stamp(p) for p in files], "Store changed while copying")
        with contextlib.closing(sqlite3.connect(str(Path(tmp) / path.name))) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)],
                    "Invalid SQLite snapshot")
            db.execute("PRAGMA query_only=ON")
            yield db
    require(before == [stamp(p) for p in files], "Store changed during recovery")


def inspect_db(db, node):
    (pulse,) = db.execute("SELECT head,evicted,unsafe,drops,sealed FROM pulse")
    head, evicted, unsafe, drops, seal = pulse
    require(0 <= evicted <= head and min(unsafe, drops) >= 0 and seal in (-1, 0, 1),
            "Invalid commit boundary")
    streams, ends = rolling.stream_manifest(db)
    bad = rolling.unsafe_streams(db, unsafe)
    cuts = dict(db.execute("SELECT k,cut FROM cuts"))
    init, losses, facts = {}, {}, []
    decoder = WaitDecoder(defer_channels=True)
    for k, kind, part, blob in db.execute("SELECT k,kind,part,raw FROM meta ORDER BY k,kind"):
        require(0 < part <= head and kind in (1, 5, 8, 11), "Invalid metadata position")
        (raw,) = rolling.unpack(blob)
        _, _, t, c, _, _, rank, nr = rolling.HEAD.unpack_from(raw)
        require(t == kind and k == rolling.tag_for(c, rank) and streams.get(k) == nr,
                "Inconsistent record ownership")
        if kind in (1, 11):
            event = decoder.consume(raw)
            (init if kind == 1 else losses)[k] = event
    # Keep only the last state of an unfinished operation per local peer.
    # Complete work and snapshot repetitions do not accumulate in memory.
    affected = {k.split("/")[0] for k in losses}
    open_ops, last_done = {}, {}
    records = 0
    for k, lo, hi, part, blob in db.execute(
            "SELECT k,lo,op,part,body FROM parts INDEXED BY by_part ORDER BY part"):
        require(0 < part <= head and 0 < lo <= hi, "Invalid committed part")
        for raw in rolling.unpack(blob):
            magic, version, t, c, seq, _, rank, nr = rolling.HEAD.unpack_from(raw)
            name = rolling.tag_for(c, rank)
            suffix = rolling.stream_suffix(t, seq, raw)
            require(magic == 0x444C4343 and (version == 1 or (version == 2 and t in (3, 4, 7, 10)))
                    and t in (2, 3, 4, 6, 7, 10, 15) and k == name + suffix
                    and streams.get(name) == nr and lo <= (seq & rolling.MAX_SEQ) <= hi,
                    "Damaged or misdirected record")
            records += 1
            comm = name.split("/")[0]
            if comm not in affected or suffix or seq <= cuts.get(k, 0):
                continue
            event = decoder.consume(raw)
            if not event or event["event"] not in ("entered", "snapshot", "complete"):
                continue
            ident = (comm, seq, rank)
            if event["event"] == "complete":
                open_ops.pop(ident, None)
                last_done[name] = max(last_done.get(name, 0), seq)
            elif seq > last_done.get(name, 0):
                prior = open_ops.get(ident)
                if not prior or prior["mono_ns"] < event["mono_ns"]:
                    open_ops[ident] = event
    # Incomplete fragment pairs cannot establish a waiting peer.
    torn = {(f"{comm:016x}", op, rank) for comm, rank, op, *_ in
            (*decoder.pending, *decoder.fragments)}
    for identity in torn:
        open_ops.pop(identity, None)
    for key, lost in losses.items():
        c, r = key.split("/")
        r = int(r)
        hosts = {v["rank"]: v.get("host") for v in init.values() if v["comm_hash"] == c}
        witnesses = {}
        if bad is not None and not drops and key not in bad:
            for (comm, seq, peer), event in open_ops.items():
                if (comm != c or peer == r or (c, seq, r) in torn or seq <= last_done.get(key, 0)
                        or seq <= cuts.get(key, 0) or c + "/" + str(peer) in bad
                        or event["event"] != "snapshot" or seq < lost["op_count"]):
                    continue
                states = {peer: event}
                if (c, seq, r) in open_ops:
                    states[r] = open_ops[c, seq, r]
                if r in exit_witnesses(seq, states, {r: lost}, hosts):
                    witnesses.setdefault(seq, []).append(peer)
        facts.append(dict(node=node, comm_hash=c, rank=r, last_op_count=lost["op_count"],
                          process_exited=bool(lost.get("process_exited")),
                          partial_record=bool(lost.get("partial_record")),
                          same_host_waits={op: sorted(rs) for op, rs in witnesses.items()}))
    return list(init.values()), facts, dict(node=node, head=head, evicted=evicted, seal=seal,
            unsafe=unsafe, drops=drops, streams=len(streams), terminal_records=len(ends),
            payload_records=records, incomplete_wait_or_progress=len(torn), streams_without_end=len(streams)-len(ends))


def recover(base):
    yield dict(category="coverage_gap", kind="undetermined", roots=[], coverage_ok=False,
               reason="Incident recovery only. Missing data cannot establish absence, cause or order.")
    # An earlier independent decision remains readable even if all DBs are
    # gone. Preserve it as a nested historical record, never issue it again.
    watch = base / "watch.jsonl"
    if watch.is_file():
        with watch.open("rb") as f:
            for number, line in enumerate(f, 1):
                try:
                    require(line.endswith(b"\n"), "Interrupted watch line")
                    item = json.loads(line)
                    require(isinstance(item, dict), "Invalid watch record")
                except (ValueError, UnicodeError) as exc:
                    yield dict(category="coverage_gap", line=number, reason=str(exc))
                    continue
                if item.get("category") in ("rank_liveness", "coverage_gap") or item.get("kind") == "H1":
                    yield dict(category="historical_watch", line=number, original=item)
    job = json.loads((base / "job.json").read_text())
    n = job["nodes"]
    require(job.get("mode") == "offline" and type(n) is int and n > 0, "Invalid offline job")
    maps, seen, facts = RankMaps(), set(), []
    for i in range(n):
        folder = base / "rolling" / f"node-{i}"
        try:
            with copy_store(folder / "recent.sqlite") as db:
                initial, losses, report = inspect_db(db, i)
        except ERRORS as exc:
            yield dict(category="coverage_gap", node=i, reason=str(exc) or type(exc).__name__)
            continue
        for event in initial:
            key = event["comm_hash"], event["rank"]
            if key in seen:
                maps.conflicts.add(key[0])
            seen.add(key)
            maps.observe(event)
        facts.extend(losses)
        yield dict(category="recovered_prefix", **report, status_present=(folder/"status.json").is_file(),
                   failure_marker=(base/f"collector-failed-{i}").is_file())
    for fact in facts:
        yield maps.enrich(dict(category="recovered_evidence", kind="process_exit"
                               if fact["process_exited"] else "stream_loss", **fact))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    os.umask(0o077)
    try:
        for row in recover(p.parse_args().capture):
            print(json.dumps(row, separators=(",", ":")), flush=True)
    except ERRORS as exc:
        print(json.dumps(dict(category="coverage_gap", reason=str(exc))), flush=True)
    sys.exit(2)
