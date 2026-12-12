"""Read a closed CCL-D archive into the evidence used in the R3 offline check."""

from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
from ccld.tools.trace_storage import events, sources
from ccld.tools.decode_async_wait import WaitDecoder

FIELDS = (
    "event",
    "comm_hash",
    "op_count",
    "rank",
    "world_size",
    "mono_ns",
    "start_mono_ns",
    "duration_ns",
    "count",
    "bytes",
    "op",
    "datatype",
    "algorithm",
    "protocol",
    "reduction_op",
    "n_channels",
    "peer",
    "peer_ordinal",
    "wait_id",
    "producer_comm",
    "producer_op",
    "producer_rank",
    "active",
)


def project(source, groups):
    counts = Counter()
    ranks = defaultdict(hashlib.sha256)
    entries, slow_tp, other = {}, set(), []
    edges = []
    for path in sources(source):
        for row in events([path], WaitDecoder(defer_channels=True)):
            kind = row["event"]
            comm, op, local = row["comm_hash"], row["op_count"], row["rank"]
            axis = groups[comm]["axis"]
            rank = groups[comm]["members"][local]
            key = comm, op, rank
            counts[kind] += 1
            if kind in ("rank_stream_lost", "dropped", "coverage_gap"):
                raise ValueError("capture lost telemetry")
            if kind == "wait_observation" and row["active"]:
                edges.append(
                    [comm, op, local, row["producer_comm"], row["producer_op"], row["producer_rank"]]
                )
            # Compare every native identity, signature and local timestamp in order.
            ranks[rank].update(repr(tuple(map(row.get, FIELDS))).encode())
            if kind not in ("entered", "complete", "snapshot") or op == groups[comm]["prime_op"]:
                continue
            if kind == "entered":
                if key in entries:
                    raise ValueError("duplicate entry")
                entries[key] = row["mono_ns"]
            elif kind == "complete":
                start = entries.pop(key)
                if start != row["start_mono_ns"]:
                    raise ValueError("start mismatch")
                if axis == "tp":
                    if row["duration_ns"] >= 500_000_000:
                        slow_tp.add((comm, op))
                    other.append((comm, op, rank, start, row["mono_ns"]))
                    continue
            if axis == "tp" and kind != "snapshot":
                continue
            if kind == "snapshot":
                row["primitive_progress"] = sum(
                    ch["send_count"] + ch["recv_count"] for ch in row["channels"]
                )
            row.pop("channels", None)
            yield "row", row
    if entries:
        raise ValueError("unclosed capture")
    for comm, op, rank, start, end in other:
        if (comm, op) in slow_tp or (comm, op + 1) in slow_tp:
            yield "tp", [comm, op, rank, start, end]
    yield "edges", edges
    yield "audit", dict(
        counts=counts,
        digest=hashlib.sha256(b"".join(ranks[k].digest() for k in sorted(ranks))).hexdigest(),
    )
