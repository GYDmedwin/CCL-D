"""Run the existing passive classifier against admitted operations and live shadow samples."""

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from queue import Empty
import sys
import time

from ccld.tools.pathvector.passive_decision import decide
from ccld.tools.pathvector.pp_attribution import PpPairs, ProgressWindow
from placement import armed_placement, ranked_groups, tag
from fault_node import Journal
from fault_feed import Receiver
from tp_feed import TpFeed


WAIT_NS = 500_000_000
DWELL_NS = 120_000_000
FRESH_NS = 230_000_000


def dump(out, row):
    print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


def prime_groups():
    for axis, groups in ranked_groups(armed_placement()).items():
        for members in groups:
            yield tag(axis, members), axis, members


@dataclass
class Shadow:
    state: str
    generation: int
    first_ns: int
    last_ns: int


@dataclass
class Operation:
    first_ns: int
    axis: str
    count: int
    members: tuple
    entered: set = field(default_factory=set)
    completed: set = field(default_factory=set)
    progressed: set = field(default_factory=set)
    progress: ProgressWindow = field(default_factory=ProgressWindow)
    shadows: dict = field(default_factory=dict)
    reported: set = field(default_factory=set)


class Observer:
    def __init__(self, root, stop):
        directory = root / "diagnosis"
        self.root = root
        self.native = Journal(directory / "node-0.jsonl")
        self.local_tp = TpFeed()
        self.loop_gaps_ns = []
        self.phase = Journal(directory / "phase-0.jsonl")
        self.nodes = int(os.environ["WORLD_SIZE"]) // 8
        self.remote = Receiver(self.nodes)
        self.local_done = stop
        self.remote_done = set()
        self.remote_counts = defaultdict(int)
        self.primes = {count: (axis, ranks) for count, axis, ranks in prime_groups()}
        self.groups = {}
        self.operations = {}
        self.latest = defaultdict(lambda: -1)
        self.first_op = {}
        self.p2p = PpPairs(WAIT_NS)
        self.first_pp_roots = {}
        self.remote_alive_ns = {}
        self.edge_rows = defaultdict(list)
        self.unmapped = defaultdict(list)

    def ingest(self, row, now):
        kind = row["event"]
        if kind == "tp_frontier":
            comm = row["comm_hash"]
            group = self.groups.get(comm)
            if group and group[0] == "tp":
                self.latest[comm, group[1][row["rank"]]] = max(
                    self.latest[comm, group[1][row["rank"]]], row["op_count"])
            return
        if row.get("native_p2p"):
            comm = row["comm_hash"]
            group = self.groups.get(comm)
            if group and group[0] == "pp":
                self.p2p.add(row, now, group[1])
            else:
                if len(self.unmapped[comm]) < 100:
                    self.unmapped[comm].append(row)
            return
        if kind == "wait_observation":
            if row["active"]:
                source = (row["producer_comm"], row["producer_op"], row["producer_rank"])
                self.edge_rows[(row["comm_hash"],row["op_count"])].append((source, row))
            return
        if kind not in ("entered", "snapshot", "complete") or row.get("op") != "AllReduce":
            return
        comm, op, local = row["comm_hash"], row["op_count"], row["rank"]
        count = row["count"]
        marker = self.primes.get(count) if row.get("datatype") == "ncclFloat32" else None
        if marker is not None and kind == "entered" and len(marker[1]) == row["world_size"]:
            existing = self.groups.setdefault(comm, marker)
            if existing != marker:
                raise ValueError("conflicting calibration collective")
            self.first_op.setdefault(comm, op)
            if marker[0] == "pp":
                for endpoint in self.unmapped.pop(comm, ()):
                    self.p2p.add(endpoint, now, marker[1])
        group = self.groups.get(comm)
        if group is None:
            return
        axis, members = group
        if len(members) != row["world_size"]:
            raise ValueError("communicator membership changed")
        rank = members[local]
        if kind == "entered":
            self.latest[comm, rank] = max(self.latest[comm, rank], op)
        if op == self.first_op[comm] or axis == "pp":
            return
        key = comm, op
        operation = self.operations.setdefault(key, Operation(now - row.get("relay_age_ns", 0), axis, count, members))
        if operation.count != count:
            raise ValueError("collective participants disagree on count")
        if kind == "entered":
            operation.entered.add(rank)
        elif kind == "complete":
            operation.completed.add(rank)
        if row.get("primitive_progress", 0) > 0:
            operation.progressed.add(rank)
        if kind == "snapshot" and row.get("part")==0 and row.get("parts")==1:
            operation.progress.ingest(rank, row.get("primitive_progress"), row["mono_ns"], now)

    def probe(self, row, now):
        comm, op, local = row["key"]
        operation = self.operations.get((comm, op))
        if operation is None:
            return
        rank = operation.members[local]
        previous = operation.shadows.get(rank)
        origin = now
        if (previous and previous.state == row["state"] and previous.generation == row["generation"]
                and now - previous.last_ns < FRESH_NS):
            origin = previous.first_ns
        operation.shadows[rank] = Shadow(row["state"], row["generation"], origin, now)

    async def classify(self, comm, op, operation, now):
        async def inspect(_comm, _op, rank):
            if rank in operation.completed:
                state = "completed"
            elif rank in operation.entered:
                state = "active"
            elif self.latest[comm, rank] == op - 1:
                state = "not_entered"
            else:
                state = "unknown"
            return state, rank in operation.progressed

        async def query(_comm, _op, rank, expected):
            shadow = operation.shadows.get(rank)
            if shadow is None or now - shadow.last_ns >= FRESH_NS or expected not in (0, shadow.generation):
                return "unknown", 0
            if shadow.state == "pending" and (shadow.first_ns == shadow.last_ns or now - shadow.first_ns < DWELL_NS):
                return "unknown", 0
            return shadow.state, shadow.generation

        return await decide(comm, op, operation.members, query, inspect,
                            progress_stalled=lambda ranks: operation.progress.stalled(ranks, now))

    async def run(self):
        output = self.root / "diagnosis"
        with (output / "online.jsonl").open("x", buffering=1) as out:
            (output / "observer.ready").touch(exist_ok=False)
            settled = None
            last_loop_ns = time.monotonic_ns()
            while True:
                now = time.monotonic_ns()
                self.loop_gaps_ns.append(now - last_loop_ns)
                last_loop_ns = now
                for row in self.local_tp.update(self.native.raw(), now):
                    self.ingest(row, now)
                for row in self.phase.read():
                    self.probe(row, now)
                while True:
                    try:
                        node, kind, row = self.remote.rows.get_nowait()
                    except Empty:
                        break
                    self.remote_counts[kind] += 1
                    if kind in ("alive","native","phase"):
                        self.remote_alive_ns[node] = now
                    if kind == "native":
                        self.ingest(row, now)
                    elif kind == "phase":
                        self.probe(row, now)
                    elif kind == "sealed":
                        self.remote_done.add(node)
                    elif kind != "alive":
                        raise RuntimeError(row)
                for root in self.p2p.candidates(now, lambda rank: rank < 8 or now - self.remote_alive_ns.get(rank // 8, 0) < 300_000_000):
                    # Use the observed endpoint key (ordered Send -> Recv identity).
                    actual=self.p2p.by_endpoint[tuple(root["witness"])]
                    self.first_pp_roots[actual] = root
                    dump(out, dict(root,event="pp_root"))
                for key, operation in list(self.operations.items()):
                    if len(operation.completed) == len(operation.members):
                        del self.operations[key]
                        continue
                    if now - operation.first_ns < WAIT_NS or not operation.entered or operation.completed:
                        continue
                    meta = dict(comm=key[0], op=key[1], axis=operation.axis, count=operation.count,
                                members=operation.members, earliest_observed_ns=operation.first_ns)
                    if "candidate" not in operation.reported:
                        operation.reported.add("candidate")
                        dump(out, dict(meta, event="candidate", observed_ns=time.monotonic_ns(),
                                       entered=sorted(operation.entered)))
                    answer = await self.classify(*key, operation, now)
                    signature = answer["scope"], tuple(answer["ranks"]), answer["reason"]
                    if signature not in operation.reported:
                        operation.reported.add(signature)
                        parents = set()
                        for source, wait in self.edge_rows.get(key, ()):
                            pp_key = self.p2p.by_endpoint.get(source)
                            if pp_key in self.first_pp_roots:
                                parents.add(pp_key)
                        ancestry = list(parents)
                        dump(out, dict(meta, event="classification", observed_ns=time.monotonic_ns(),
                                       explicit_pp_parents=ancestry,
                                       presentation="downstream" if len(parents)==1 else "independent", **answer))
                closed = self.local_done.is_file() and len(self.remote_done) == self.nodes - 1
                if closed:
                    settled = now if settled is None else settled
                    if now - settled > 300_000_000:
                        break
                await asyncio.sleep(.03)
        table = {comm: {"axis": axis, "members": ranks, "prime_op": self.first_op[comm]}
                 for comm, (axis, ranks) in self.groups.items()}
        (output / "groups.json").write_text(json.dumps(table, indent=2) + "\n")
        (output / "relay.json").write_text(json.dumps(dict(events=self.remote_counts, sealed_remote_nodes=sorted(self.remote_done),
                                                                 local_tp=self.local_tp.stats,
                                                                 loop_gaps_ns=sorted(self.loop_gaps_ns)[-20:]), indent=2) + "\n")
        unbound = {comm:len(rows) for comm, rows in self.unmapped.items()}
        (output / "p2p-registry.json").write_text(json.dumps(dict(
            unmatched_comm=unbound, roots=len(self.first_pp_roots), linked_waits=sum(map(len,self.edge_rows.values()))),
            indent=2) + "\n")
        if len(table) != len(self.primes):
            raise RuntimeError(f"observed {len(table)} of {len(self.primes)} TP, DP and PP groups")


if __name__ == "__main__":
    asyncio.run(Observer(Path(sys.argv[1]), Path(sys.argv[2])).run())
