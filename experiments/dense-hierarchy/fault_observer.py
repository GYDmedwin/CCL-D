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
from ccld.tools.pathvector.pp_evidence import Evidence, confirmed_waiters
from placement import armed_placement, ranked_groups, tag
from tp_feed import TpFeed
from ccld.analyzer.adaptive_wait import WaitProfiles, MS
from ccld.analyzer.context_parallel import ContextTracker


WAIT_NS = 500_000_000
DWELL_NS = 120_000_000
FRESH_NS = 230_000_000


def unknown_ordinal():
    return -1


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
    signatures: dict = field(default_factory=dict)
    starts: dict = field(default_factory=dict)
    fences: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    timing_key: tuple = ()
    review_ns: int = WAIT_NS
    all_entered_ns: int = 0
    first_done_ns: int = 0
    incomplete: bool = False
    reviewed_service: bool = False
    unsafe_review: bool = False
    advancing: set = field(default_factory=set)


class Observer:
    def __init__(self, root, stop):
        from fault_node import Journal
        from fault_feed import Receiver
        directory = root / "diagnosis"
        self.root = root
        self.native = Journal(Path(os.environ["DENSE_DIAG_DIR"]) / "node-0.jsonl")
        self.local_tp = TpFeed()
        self.loop_gaps_ns = []
        self.phase = Journal(Path(os.environ["DENSE_DIAG_DIR"]) / "phase-0.jsonl")
        self.nodes = int(os.environ["WORLD_SIZE"]) // 8
        self.remote = Receiver(self.nodes)
        self.local_done = stop
        self.remote_done = set()
        self.remote_counts = defaultdict(int)
        self.init_state()

    def init_state(self):
        self.primes = {count: (axis, ranks) for count, axis, ranks in prime_groups()}
        self.groups = {}
        self.operations = {}
        self.latest = defaultdict(unknown_ordinal)
        self.first_op = {}
        self.notices = []
        cap = max(4096, 3 * int(os.environ["WORLD_SIZE"]))
        self.p2p = PpPairs(WAIT_NS, capacity=cap, emit=self.notices.append)
        self.links = Evidence(cap, self.notices.append)
        self.tp_waiters = {}
        self.p2p.collective_wait = self.active_tp
        # For a fixed non-interleaved schedule use its directed exchange count.
        # Unknown or interleaved schedules retain a direction-only profile.
        self.p2p.timing_period = int(os.getenv("DENSE_PP_DIRECTIONAL_PERIOD", "1"))
        if self.p2p.timing_period < 1:
            raise ValueError("invalid PP timing period")
        self.timing = WaitProfiles() if os.getenv("DENSE_ADAPTIVE_WAIT", "1") == "1" else None
        self.n_roots = 0
        self.tp_owners = {r: members[0] for members in ranked_groups(armed_placement())["tp"] for r in members}
        self.startup_pairs = int(os.environ.get("DENSE_STARTUP_PAIRS",0))
        self.remote_alive_ns = {}
        self.verify_admission = os.environ.get('CCLD_HANDOFF_ADMISSION') == '1'
        self.admission_prefix = {}
        self.pp_prefix = {}
        if self.verify_admission:
            self.p2p.admit_missing = self.confirmed_pp
        self.unmapped = defaultdict(list)
        self.cp = ContextTracker(self.notices.append,limit=cap)

    def begin_cut(self, now, enabled):
        self.p2p.timing = self.timing if enabled else None
        if self.timing is not None:
            self.timing.tick(now)
            if not enabled:
                for pair in self.p2p.open.values():
                    pair.review_ns = 0

    def count_guard(self, which):
        if hasattr(self, "events"):
            self.events["guard_" + which] += 1

    def record_review(self, op, answer):
        if op.axis != "dp":
            return
        # A review is a request to check evidence. Only a progressing, fully
        # admitted service interval may rejoin calibration after a review.
        if (answer.get("reason") != "progress_plateau_unconfirmed" or answer.get("scope")
                or answer.get("ranks") or not op.all_entered_ns or op.completed):
            op.unsafe_review = True
        else:
            op.reviewed_service = True

    def learn_cut(self, enabled):
        if self.timing is not None:
            for (c, n), op in self.operations.items():
                if not enabled:
                    op.incomplete = True
                if (op.axis != 'dp' or not op.timing_key or op.incomplete or
                        n <= self.first_op[c] + 1 or c in self.links.gapped):
                    continue
                # Separate missing participants from a service delay after all entered.
                if len(op.completed) == len(op.members):
                    if (not op.all_entered_ns or op.first_done_ns < op.all_entered_ns
                            or len(op.signatures) != len(op.members)
                            or len(set(op.signatures.values())) != 1):
                        continue
                    if op.unsafe_review or (op.reported and
                            (not op.reviewed_service or op.advancing != set(op.members))):
                        self.count_guard('excluded_review')
                        continue
                    if op.reported:
                        self.count_guard('accepted_review')
                    self.timing.learn(('entry', op.timing_key), op.all_entered_ns - op.first_ns)
                    self.timing.learn(('service', op.timing_key), op.first_done_ns - op.first_ns)
                elif not op.reported:
                    state = 'service' if op.all_entered_ns else 'entry'
                    op.review_ns = self.timing.age((state, op.timing_key), WAIT_NS, 200 * MS)

    def due(self, operation, now):
        age = now - operation.first_ns
        if age >= operation.review_ns:
            return True
        # A slow but progressing transfer may need a long service profile.
        # Independent stall or pending-input evidence keeps the cold deadline.
        if operation.axis != "dp" or age < WAIT_NS or not operation.all_entered_ns:
            return False
        pending = any(r not in operation.progressed and s.state == "pending"
                      and s.last_ns - s.first_ns >= DWELL_NS and 0 <= now - s.last_ns < FRESH_NS
                      for r,s in operation.shadows.items())
        if pending or operation.progress.stalled(operation.members, now):
            operation.review_ns = WAIT_NS
            self.count_guard("early_review")
            return True
        return False

    def confirmed_missing(self, comm, op, rank, operation, now):
        if self.latest[comm, rank] != op-1:
            return False
        if not getattr(self, "verify_admission", False):
            return True
        witness = self.admission_prefix.get((comm,rank))
        if not witness or not (operation.first_ns <= witness[1] <= now
                               and now - witness[1] <= 160*MS):
            self.count_guard("unknown")
            return False
        ok = witness[0] == op-1
        self.count_guard("confirmed" if ok else "log_behind")
        return ok

    def confirmed_pp(self, c, rank, first, now):
        # Compare the contiguous endpoint prefix, not a per-peer ordinal.
        witness = self.admission_prefix.get((c,rank))
        if not witness or not first <= witness[1] <= now or now-witness[1] > 160*MS:
            self.count_guard("pp_unknown")
            return False
        ok = witness[0] == self.pp_prefix.get((c,rank))
        self.count_guard("pp_confirmed" if ok else "pp_behind")
        return ok

    def receive_pp(self, row, now, members):
        if self.verify_admission and row["event"] == "entered":
            key = row["comm_hash"], members[row["rank"]]
            n = row["op_count"] - (1 << 63)
            old = self.pp_prefix.get(key, 0)
            self.pp_prefix[key] = n if old is not None and n == old+1 else None
        self.p2p.add(row, now, members)

    def active_tp(self, rank):
        key = self.tp_waiters.get(rank)
        op = self.operations.get(key)
        if not op or op.completed or key[0] in self.links.gapped or rank not in op.progressed:
            return None
        missing = set(op.members) - op.entered
        if (len(missing) != 1 or rank not in op.entered or
                not self.confirmed_missing(key[0],key[1],next(iter(missing)),op,self.now) or
                len(set(op.signatures.values())) != 1):
            return None
        return dict(comm_hash=key[0],op_count=key[1],missing=sorted(missing))

    def ingest(self, row, now):
        kind = row["event"]
        if kind == "tp_frontier":
            comm = row["comm_hash"]
            group = self.groups.get(comm)
            if group and group[0] == "tp":
                self.latest[comm, group[1][row["rank"]]] = max(
                    self.latest[comm, group[1][row["rank"]]], row["op_count"])
            return
        c=row.get("comm_hash")
        axis,members=self.groups.get(c,(None,()))
        if axis in ("cp","dp_only"):
            if (axis=="cp" and not (row.get("op")=="AllReduce" and row.get("op_count")==self.first_op.get(c))):
                self.cp.ingest(row,now,members)
            return
        if row.get("native_p2p"):
            comm = row["comm_hash"]
            group = self.groups.get(comm)
            if group and group[0] == "pp":
                self.receive_pp(row, now, group[1])
            else:
                if len(self.unmapped[comm]) < 100:
                    self.unmapped[comm].append(row)
            return
        if kind == "wait_observation":
            group = self.groups.get(row["comm_hash"])
            upstream = self.groups.get(row["producer_comm"])
            if group and upstream and upstream[0]=="pp":
                waiter = group[1][row["rank"]]
                if waiter == upstream[1][row["producer_rank"]]:
                    self.links.wait(row,waiter,now)
            return
        if kind in ("dropped","coverage_gap","rank_stream_lost"):
            self.links.gapped.add(row["comm_hash"])
            self.p2p.gapped.add(row["comm_hash"])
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
            if marker[0] == "cp":
                for endpoint in self.unmapped.pop(comm,()):
                    self.cp.ingest(endpoint,now,marker[1])
                return
            if marker[0] == "pp":
                # All lanes must belong to the same sequence of TP groups.
                self.p2p.families[comm] = ",".join(str(self.tp_owners[x]) for x in marker[1])
                for endpoint in self.unmapped.pop(comm, ()):
                    self.receive_pp(endpoint, now, marker[1])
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
        if kind == "entered":
            operation.signatures[rank] = (count,row.get("datatype"))
            if len(operation.signatures)==len(members) and len(set(operation.signatures.values()))>1:
                from collections import Counter
                sig,num = Counter(operation.signatures.values()).most_common(1)[0]
                faults = sorted(r for r,v in operation.signatures.items() if v!=sig) if 2*num>len(members) else []
                self.links.forget(key)
                self.notices.append(dict(kind="H2",comm_hash=comm,op_count=op,
                         observed_ns=now,roots=faults,scope="signature_mismatch",axis=axis))
        if kind == "entered":
            operation.entered.add(rank)
            if not operation.timing_key:
                operation.timing_key = (axis, comm, len(members), count, row.get('datatype'),
                                        row.get('algorithm'), row.get('protocol'))
                if axis == 'tp' and getattr(self, 'timing', None) is not None:
                    operation.review_ns = row.get('tp_review_ns', WAIT_NS)
            if len(operation.entered) == len(members):
                operation.all_entered_ns = now
            operation.starts[rank] = row.get("mono_ns", 0)
        elif kind == "complete":
            if not operation.completed:
                operation.first_done_ns = now
            operation.completed.add(rank)
        if row.get("primitive_progress", 0) > 0:
            operation.progressed.add(rank)
        if kind == "snapshot" and row.get("part")==0 and row.get("parts")==1:
            value = row.get("primitive_progress")
            if axis == "dp" and self.timing is not None:
                prev = operation.progress.members.get(rank)
                if prev and type(value) is int:
                    dt = row["mono_ns"] - prev.sampled_ns
                    if dt <= 0 or dt > operation.progress.freshness_ns or value < prev.count:
                        operation.unsafe_review = True
                    elif value > prev.count:
                        operation.advancing.add(rank)
                    elif row["mono_ns"] - prev.since_ns >= operation.progress.dwell_ns:
                        operation.unsafe_review = True
            operation.progress.ingest(rank, value, row["mono_ns"], now)

    def align_cursor(self, row, node):
        if row.get("state") != "admission":
            return
        c, _, i = row["key"]
        group = self.groups.get(c)
        bounds = self.remote.bounds.get(node)
        if (group and bounds and 0 <= i < len(group[1]) and group[1][i]//8 == node
                and 0 <= bounds[1]-bounds[0] <= 10*MS):
            row.update(verified_since=row['query_begin_ns']+bounds[0],verified_until=row['ns']+bounds[1])

    def probe(self, row, now):
        comm, op, local = row["key"]
        if row.get("state") == "admission":
            group = self.groups.get(comm)
            if not self.verify_admission or not group or not 0 <= local < len(group[1]):
                return
            who = group[1][local]
            lo, hi = row.get("verified_since"), row.get("verified_until")
            if not (type(lo) is int and type(hi) is int and 0 <= hi-lo <= 75*MS
                    and type(op) is int and op > 0):
                return
            previous = self.admission_prefix.get((comm,who))
            if previous and (op < previous[0] or lo <= previous[1]):
                return
            self.admission_prefix[comm,who] = op, lo
            self.count_guard("cursor")
            return
        operation = self.operations.get((comm, op))
        if operation is None:
            return
        rank = operation.members[local]
        previous = operation.shadows.get(rank)
        fence = operation.fences.get(rank)
        if (fence and row['state']=='pending' and row['generation']>0
                and row.get('query_begin_ns',0)>fence['ready_ns']):
            previous_check=operation.checks.get(rank)
            same=previous_check and previous_check[0]==row['generation'] and now-previous_check[3]<FRESH_NS
            first=previous_check[1] if same else row['query_begin_ns']
            operation.checks[rank]=(row['generation'],first,row['query_begin_ns'],now)
        else:
            operation.checks.pop(rank,None)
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
            elif self.confirmed_missing(comm, op, rank, operation, now):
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
                self.now = now
                self.begin_cut(now, True)
                for row in self.local_tp.update(self.native.raw(), now):
                    self.ingest(row, now)
                for row in self.phase.read():
                    self.align_cursor(row, 0)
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
                        self.align_cursor(row, node)
                        self.probe(row, now)
                    elif kind == "sealed":
                        self.remote_done.add(node)
                    elif kind != "alive":
                        raise RuntimeError(row)
                self.learn_cut(True)
                for root in self.p2p.candidates(now, lambda rank: rank < 8 or now - self.remote_alive_ns.get(rank // 8, 0) < 300_000_000):
                    if root["ordinal"] <= self.startup_pairs:
                        dump(out, dict(root,event="startup_wait",scope="unconfirmed_startup",roots=[]))
                        continue
                    self.n_roots += 1
                    self.links.root(root)
                    dump(out, dict(root,event="pp_root"))
                self.links.poll(now)
                for event in self.notices:
                    dump(out,dict(event,event=event["kind"],comm=event.get("comm_hash"),
                                  op=event.get("op_count")))
                self.notices.clear()
                for key, operation in list(self.operations.items()):
                    if len(operation.completed) == len(operation.members):
                        del self.operations[key]
                        continue
                    if len(set(operation.signatures.values())) > 1:
                        continue
                    if not operation.entered or operation.completed or not self.due(operation, now):
                        continue
                    meta = dict(comm=key[0], op=key[1], axis=operation.axis, count=operation.count,
                                members=operation.members, earliest_observed_ns=operation.first_ns)
                    if "candidate" not in operation.reported:
                        operation.reported.add("candidate")
                        dump(out, dict(meta, event="candidate", review_ns=operation.review_ns, observed_ns=time.monotonic_ns(),
                                       entered=sorted(operation.entered)))
                    answer = await self.classify(*key, operation, now)
                    self.record_review(operation, answer)
                    if operation.axis=="tp" and answer["scope"]=="host_pre_enqueue_late":
                        proof = answer["evidence"]
                        for waiting in confirmed_waiters(operation.members,proof.get("admission",{}),
                                proof.get("last_admission",{}),answer["ranks"]):
                            self.tp_waiters[waiting] = key
                    signature = (answer["scope"], tuple(answer["ranks"]), answer["reason"],
                                 tuple(answer.get("candidate_ranks", ())))
                    if signature not in operation.reported:
                        operation.reported.add(signature)
                        binding = {"roots": []} if answer.get("candidate_ranks") else {}
                        if answer["scope"]=="host_pre_enqueue_late" and len(answer["ranks"])==1:
                            binding = self.links.begin(key,answer["ranks"][0],now)
                        binding.setdefault("presentation", "independent")
                        dump(out, dict(meta, event="classification", observed_ns=time.monotonic_ns(),
                                       explicit_pp_parents=binding.get("pp_witnesses",[]),
                                       **binding, **answer))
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
            unmatched_comm=unbound, roots=self.n_roots, linked_waits=self.links.n_edges, evicted_open=self.p2p.evicted_open, held=self.p2p.phases.held),
            indent=2) + "\n")
        if len(table) != len(self.primes):
            raise RuntimeError(f"observed {len(table)} of {len(self.primes)} TP, DP and PP groups")


if __name__ == "__main__":
    observer = Observer(Path(sys.argv[1]), Path(sys.argv[2]))
    if 'DENSE_DOMAIN_OWNERS' in os.environ:
        from domain_observer import run
        asyncio.run(run(observer))
    else:
        asyncio.run(observer.run())
