"""Fold completed local TP collectives before forwarding live diagnostics."""

from collections import Counter
from dataclasses import dataclass, field
import json
import os
from ccld.analyzer.adaptive_wait import WaitProfiles, MS
from ccld.analyzer.admission_order import AdmissionOrder
import time
from pathlib import Path
from ccld.analyzer.call_boundary import LocalBoundary
from ccld.analyzer.frame_coverage import located

from ccld.analyzer.cp_admission import ScopeSampler
from placement import armed_placement, ranked_groups, tag


@dataclass
class LocalCollective:
    first_receipt_ns: int
    waiting: list = field(default_factory=list)
    entered: set = field(default_factory=set)
    completed: set = field(default_factory=set)
    forwarded: bool = False
    expected: int = 0
    signatures: set = field(default_factory=set)


class TpFeed:
    def __init__(self, dwell_ns=160_000_000):
        self.dwell_ns = dwell_ns
        self.timing = WaitProfiles() if os.getenv("DENSE_ADAPTIVE_WAIT", "1") == "1" else None
        self.tp_markers = {tag("tp", ranks) for ranks in ranked_groups(armed_placement())["tp"]}
        self.first_ops = {}
        self.recovery = os.getenv("DENSE_FRAME_RECOVERY") == "1"
        self.unfold = {}
        self.active = {}
        self.stats = Counter()
        self.schedule = None
        self.binding_log = self.prebind_log = None
        self.audit = os.getenv("DENSE_BIND_AUDIT") == "1"
        # O(local DP groups + local members). Only the closing watermark
        # and per-member serials survive a successful join.
        self.pending_close = {}
        self.cp_sampler = None
        if os.getenv("DENSE_CP_CALLS") == "1" and int(os.getenv('DENSE_CP','1'))>1:
            self.cp_sampler = ScopeSampler(Path(os.environ['NCCL_CCLD_NODE_SOCKET']).parent,
                                           int(os.environ['SLURM_NODEID']))
        self.boundary = None
        if os.getenv("DENSE_CALL_SCOPE")=="1":
            self.boundary=LocalBoundary(Path(os.environ['NCCL_CCLD_NODE_SOCKET']).parent/'calls.jsonl',
                                        int(os.environ['SLURM_NODEID']))
        if self.boundary and self.audit and self.boundary.lifecycle:
            self.boundary.audit_prebind = self.prebind
        if self.boundary or os.environ.get('DENSE_ORDER_HINTS') == '1':
            self.schedule = AdmissionOrder({tag(a, m):(a, m) for a, groups in
                ranked_groups(armed_placement()).items() for m in groups})

    def prebind(self, row, stamp):
        if self.prebind_log is None:
            path = Path(os.environ["DENSE_DIAG_DIR"]) / f"reserve-{self.boundary.node}.jsonl"
            self.prebind_log = path.open("x", buffering=1)
        c, n = row["dp_native"][:2]
        print(json.dumps([row["global_rank"],c,n,stamp,time.monotonic_ns()]), file=self.prebind_log)

    def joined(self, item):
        c = item["comm_hash"]
        rank = item["global_rank"]
        slots = self.pending_close.setdefault(c, {})
        count, last, stamp = slots.get(rank, (0, -1, 0))
        if item["op_count"] <= last:
            self.stats["nonmonotonic_joins"] += 1
        slots[rank] = (count + 1, item["op_count"], max(stamp, item["bound_ns"]))

    def closed(self, row):
        slots = self.pending_close.pop(row["comm_hash"], None)
        if not slots:
            return
        margin = row["receipt_ns"] - max(x[2] for x in slots.values())
        total = sum(x[0] for x in slots.values())
        if margin > 0:
            self.stats["certified_live"] += total
        else:
            self.stats["uncertified"] += total
        self.stats["min_margin_ns"] = min(margin, self.stats.get("min_margin_ns", margin))

    def update(self, records, now=None):
        outgoing = []
        for source in records:
            row = json.loads(source)
            self.stats["input"] += 1
            if self.schedule:
                if self.recovery and row["event"] == "dropped" and located(row, self.schedule.groups, self.boundary):
                    # Keep the original drop in the journal. Only the relay
                    # envelope changes. No gap in the actual admission order.
                    c, n = row["comm_hash"], row["op_count"]
                    row["event"] = "frame_loss"
                    self.stats["scoped_losses"] += 1
                    if self.schedule.groups[c][0] == "tp":
                        # Expose bounded raw successors for the central cut.
                        self.unfold[c] = max(self.unfold.get(c, 0), n+32)
                        for key in list(self.active):
                            if key[0] == c:
                                del self.active[key]
                self.schedule.observe(row)
                if self.boundary:
                    if row["event"] == "comm_end":
                        self.closed(row)
                    self.boundary.observe(row,self.schedule.groups)
            comm, op, kind = row["comm_hash"], row.get("op_count", 0), row["event"]
            if (kind == "entered" and row.get("op") == "AllReduce"
                    and row.get("datatype") == "ncclFloat32" and row.get("count") in self.tp_markers):
                self.first_ops.setdefault(comm, op)
            if comm in self.unfold and op <= self.unfold[comm]:
                outgoing.append(row)
                continue
            if (comm not in self.first_ops or op <= self.first_ops[comm]
                    or kind not in ("entered", "snapshot", "complete") or row.get("op") != "AllReduce"):
                outgoing.append(row)
                continue
            record = self.active.setdefault((comm, op), LocalCollective(row["receipt_ns"]))
            record.waiting.append(row)
            record.expected = row["world_size"]
            if kind == "entered":
                record.signatures.add((row.get("datatype"),row.get("count")))
            if kind == "entered":
                record.entered.add(row["rank"])
            elif kind == "complete":
                record.completed.add(row["rank"])
        now = time.monotonic_ns() if now is None else now
        frontiers = {}
        if self.timing is not None:
            self.timing.tick(now)
        for (comm, op), operation in list(self.active.items()):
            closed = (len(operation.entered) == operation.expected and
                      operation.entered == operation.completed)
            if closed and not operation.forwarded and len(operation.signatures) == 1:
                for member in operation.entered:
                    key = comm, member
                    if frontiers.get(key, 0) < op:
                        frontiers[key] = op
                if self.timing is not None:
                    row = operation.waiting[0]
                    profile = (comm, operation.expected, row.get("datatype"), row.get("count"),
                               row.get("algorithm"), row.get("protocol"))
                    self.timing.learn(profile, operation.waiting[-1]["receipt_ns"] - operation.first_receipt_ns)
                self.stats["folded_tp_operations"] += 1
                del self.active[comm, op]
                continue
            if operation.forwarded or len(operation.signatures)>1 or now - operation.first_receipt_ns >= self.dwell_ns:
                if not operation.forwarded:
                    self.stats["admitted_live_tp_operations"] += 1
                for row in operation.waiting:
                    if row["event"] == "entered":
                        row["relay_age_ns"] = max(0, now - row["receipt_ns"])
                        if self.timing is not None and not operation.forwarded:
                            profile = (comm, operation.expected, row.get("datatype"), row.get("count"),
                                       row.get("algorithm"), row.get("protocol"))
                            row["tp_review_ns"] = self.timing.age(profile, 500*MS, max(200*MS, self.dwell_ns))
                    outgoing.append(row)
                operation.forwarded = True
                operation.waiting.clear()
            if closed:
                del self.active[comm, op]
        outgoing.extend(dict(event="tp_frontier", comm_hash=comm, op_count=op, rank=rank)
                        for (comm, rank), op in frontiers.items())
        if self.schedule:
            if os.environ.get('DENSE_ORDER_HINTS') == '1':
                outgoing.extend(self.schedule.poll(now))
        if self.boundary:
            for item in self.boundary.poll(now):
                self.stats['relay_'+item['event']]+=1
                if item['event']=='input_fence':
                    # Timestamp the actual node join, before any forwarding.
                    # The journal is audit-only and never read by the analyzer.
                    item["bound_ns"] = time.monotonic_ns()
                    self.stats['bound_dp_inputs'] += 1
                    self.joined(item)
                    if self.audit:
                        if self.binding_log is None:
                            path = Path(os.environ["DENSE_DIAG_DIR"]) / f"bind-{self.boundary.node}.jsonl"
                            self.binding_log = path.open("x", buffering=1)
                        print(json.dumps(item, separators=(",", ":")), file=self.binding_log)
                outgoing.append(item)
            for name, count in self.boundary.stats.items():
                self.stats[name] = count
            self.stats['dp_inputs_unresolved'] = len(self.boundary.fences)
        if self.cp_sampler:
            outgoing.extend(self.cp_sampler.poll(now))
        if self.cp_sampler and self.schedule and os.getenv('DENSE_RELAY_VECTOR')=='1':
            outgoing = self.cp_pack(outgoing)
        self.stats["forwarded"] += len(outgoing)
        return outgoing

    def cp_pack(self, rows):
        # Same sequence per communicator. Markers, failures, P2P and metadata
        # travel verbatim. No CP terminal is inferred from a later operation.
        segments, out = {}, []
        for row in rows:
            c, e = row.get('comm_hash'), row['event']
            if (e in ('entered','complete','snapshot') and
                    row.get('op') in ('AllGather','ReduceScatter') and
                    self.schedule.groups.get(c,('',))[0]=='cp' and
                    not row.get('native_p2p') and 'ring_channels' not in row):
                if e=='snapshot':
                    # ContextTracker consumes only entries and terminals.
                    self.stats['cp_snapshot_local']+=1
                    continue
                vec=segments.get(c)
                if vec is None or len(vec)>=256:
                    vec=segments[c]=[]
                    out.append(dict(event='cp_vector',comm_hash=c,items=vec))
                vec.append([e,row['op'],row['rank'],row['world_size'],row['op_count'],
                            row.get('count'),row.get('datatype'),row['mono_ns']])
                self.stats['cp_vector_'+e]+=1
            else:
                if c:segments.pop(c,None)
                out.append(row)
        return out
