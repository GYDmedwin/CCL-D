"""Fold completed local TP collectives before forwarding live diagnostics."""

from collections import Counter
from dataclasses import dataclass, field
import json
import time

from placement import armed_placement, ranked_groups, tag


@dataclass
class LocalCollective:
    first_receipt_ns: int
    waiting: list = field(default_factory=list)
    entered: set = field(default_factory=set)
    completed: set = field(default_factory=set)
    forwarded: bool = False


class TpFeed:
    def __init__(self, dwell_ns=160_000_000):
        self.dwell_ns = dwell_ns
        self.tp_markers = {tag("tp", ranks) for ranks in ranked_groups(armed_placement())["tp"]}
        self.first_ops = {}
        self.active = {}
        self.stats = Counter()

    def update(self, records, now=None):
        outgoing = []
        for source in records:
            row = json.loads(source)
            self.stats["input"] += 1
            comm, op, kind = row["comm_hash"], row.get("op_count", 0), row["event"]
            if (kind == "entered" and row.get("op") == "AllReduce"
                    and row.get("datatype") == "ncclFloat32" and row.get("count") in self.tp_markers):
                self.first_ops.setdefault(comm, op)
            if (comm not in self.first_ops or op <= self.first_ops[comm]
                    or kind not in ("entered", "snapshot", "complete") or row.get("op") != "AllReduce"):
                outgoing.append(row)
                continue
            record = self.active.setdefault((comm, op), LocalCollective(row["receipt_ns"]))
            record.waiting.append(row)
            if kind == "entered":
                record.entered.add(row["rank"])
            elif kind == "complete":
                record.completed.add(row["rank"])
        now = time.monotonic_ns() if now is None else now
        frontiers = {}
        for (comm, op), operation in list(self.active.items()):
            closed = len(operation.entered) == len(operation.completed) == 4
            if closed and not operation.forwarded:
                for member in operation.entered:
                    key = comm, member
                    if frontiers.get(key, 0) < op:
                        frontiers[key] = op
                self.stats["folded_tp_operations"] += 1
                del self.active[comm, op]
                continue
            if operation.forwarded or now - operation.first_receipt_ns >= self.dwell_ns:
                if not operation.forwarded:
                    self.stats["admitted_live_tp_operations"] += 1
                for row in operation.waiting:
                    if row["event"] == "entered":
                        row["relay_age_ns"] = max(0, now - row["receipt_ns"])
                    outgoing.append(row)
                operation.forwarded = True
                operation.waiting.clear()
            if closed:
                del self.active[comm, op]
        outgoing.extend(dict(event="tp_frontier", comm_hash=comm, op_count=op, rank=rank)
                        for (comm, rank), op in frontiers.items())
        self.stats["forwarded"] += len(outgoing)
        return outgoing
