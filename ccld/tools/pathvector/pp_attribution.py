"""Pair native point-to-point endpoint records and check communicator progress."""

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import time

from .evidence import PRIMITIVE_DWELL_NS, PRIMITIVE_FRESH_NS, ProgressSample, Registry


class ProgressWindow:
    def __init__(self, dwell_ns=PRIMITIVE_DWELL_NS, freshness_ns=PRIMITIVE_FRESH_NS):
        self.dwell_ns = dwell_ns
        self.freshness_ns = freshness_ns
        self.members = {}

    def ingest(self, rank, count, sampled_ns, arrived_ns):
        self.members[rank] = ProgressSample.update(self.members.get(rank), count, sampled_ns,
                                                   arrived_ns, self.freshness_ns)

    def stalled(self, ranks, now):
        rows = [self.members.get(rank) for rank in ranks]
        return bool(rows) and all(row and row.stalled(now, self.dwell_ns, self.freshness_ns) for row in rows)


@dataclass
class EndpointPair:
    ranks: tuple
    first_arrival_ns: int
    count: int
    byte_count: int
    matched: dict = field(default_factory=dict)
    terminal: set = field(default_factory=set)
    uncertain: bool = False
    reported: bool = False


class PpPairs:
    """Measure waiting on observer time. Monotonic endpoint clocks stay per host."""

    def __init__(self, minimum_age_ns=500_000_000, capacity=4096, warmup_pairs=0):
        self.minimum_age_ns = minimum_age_ns
        self.capacity = capacity
        self.warmup_pairs = warmup_pairs
        self.pairs = {}
        self.latest = {}
        self.by_endpoint = {}

    def add(self, row, arrival, members):
        op = row["op"]
        position, peer = row["rank"], row["peer"]
        here, other = members[position], members[peer]
        send = op == "Send"
        endpoints = (here, other) if send else (other, here)
        comm, ordinal = row["comm_hash"], row["peer_ordinal"]
        key = (comm, *endpoints, ordinal)
        pair = self.pairs.get(key)
        if pair is None:
            if row["event"] != "entered":
                return
            if len(self.pairs) == self.capacity:
                self.expire(next(iter(self.pairs)))
            pair = self.pairs[key] = EndpointPair(endpoints, arrival, row["count"], row["bytes"])
        identity = comm, row["op_count"], position
        if (pair.count, pair.byte_count) != (row["count"], row["bytes"]):
            pair.uncertain = True
        if row["event"] == "entered":
            if here in pair.matched:
                pair.uncertain = True
            pair.matched[here] = identity
            self.by_endpoint[identity] = key
            direction = comm, here, other, op
            previous = self.latest.get(direction, 0)
            if ordinal != previous + 1:
                pair.uncertain = True
            self.latest[direction] = max(previous, ordinal)
        else:
            if pair.matched.get(here) != identity:
                pair.uncertain = True
            pair.terminal.add(here)
            if row["event"] == "dropped":
                pair.uncertain = True

    def expire(self, key):
        pair = self.pairs.pop(key)
        for value in pair.matched.values():
            self.by_endpoint.pop(value, None)

    def candidates(self, now, live, communicator_live=None):
        for key, pair in self.pairs.items():
            if (pair.reported or pair.uncertain or len(pair.matched) != 1 or pair.terminal
                    or key[3] <= self.warmup_pairs or now - pair.first_arrival_ns < self.minimum_age_ns):
                continue
            source, target = pair.ranks
            seen, = pair.matched
            late = target if seen == source else source
            direction = "Recv" if late == target else "Send"
            if (not live(late) or (communicator_live is not None and not communicator_live(key[0], late))
                    or self.latest.get((key[0], late, seen, direction), 0) != key[3] - 1):
                continue
            pair.reported = True
            yield dict(comm=key[0], source_rank=late, peer=seen, direction=direction.lower(),
                       ordinal=key[3], witness=list(pair.matched[seen]),
                       earliest_observed_ns=pair.first_arrival_ns, observed_ns=now,
                       scope="host_pre_enqueue_late", axis="pp", ranks=[late])


class PipelineLive:
    """Link paired endpoints to collective decisions through observed native waits."""

    def __init__(self, layout_file, emit, warmup_pairs=0):
        self.registry = Registry(json.loads(layout_file.read_text()))
        self.emit = emit
        self.pairs = PpPairs(warmup_pairs=warmup_pairs)
        self.active = set()
        self.gapped = set()
        self.roots = OrderedDict()
        self.edges = OrderedDict()

    def add(self, row):
        kind, comm, rank = row["event"], row["comm_hash"], row["rank"]
        group = self.registry.domains.get(int(comm, 16))
        if group is None or len(group.ranks) != row["world_size"]:
            return
        member = (comm, group.ranks[rank])
        if kind == "comm_init":
            self.active.add(member)
        elif kind == "comm_end":
            self.active.discard(member)
        elif kind in ("dropped", "coverage_gap", "rank_stream_lost"):
            self.gapped.add(comm)
        if row.get("native_p2p"):
            self.pairs.add(row, time.monotonic_ns(), group.ranks)
        elif kind == "wait_observation" and row["active"]:
            producer_comm = row["producer_comm"]
            producer = self.registry.domains.get(int(producer_comm, 16))
            producer_rank = row["producer_rank"]
            if producer is None or producer_rank >= len(producer.ranks) or producer.ranks[producer_rank] != member[1]:
                return
            consumer = (comm, row["op_count"])
            source = (producer_comm, row["producer_op"], producer_rank)
            sources = self.edges.setdefault(consumer, set())
            if len(sources) < 32:
                sources.add(source)
            self.edges.move_to_end(consumer)
            if len(self.edges) > self.pairs.capacity:
                self.edges.popitem(last=False)

    def evaluate(self):
        def live(comm, rank):
            return comm not in self.gapped and (comm, rank) in self.active
        for row in self.pairs.candidates(time.monotonic_ns(), lambda rank: True, live):
            key = self.pairs.by_endpoint[tuple(row["witness"])]
            self.roots[key] = row
            if len(self.roots) > self.pairs.capacity:
                self.roots.popitem(last=False)
            self.emit(dict(row, category="cross_domain", kind="pp_peer_late",
                           comm_hash=row["comm"], roots=row["ranks"], root_scope="pipeline"))

    def annotate(self, item):
        consumer = item.get("comm_hash"), item.get("op_count")
        parents = {
            parent for source in self.edges.get(consumer, ()) if source[0] not in self.gapped
            if (parent := self.pairs.by_endpoint.get(source)) in self.roots
        }
        if len(parents) == 1 and consumer[0] not in self.gapped:
            parent = self.roots[next(iter(parents))]
            item = dict(item, presentation="downstream", pp_root=parent)
        self.emit(item)
