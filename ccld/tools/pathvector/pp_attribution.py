"""Pair native point-to-point endpoint records and check communicator progress."""

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import time

from .pp_evidence import PhaseProgress, Evidence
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
    phase: tuple = ()
    concurrent: bool = False
    clear_ns: int = 0
    local_start_ns: int = 0
    review_ns: int = 0


class PpPairs:
    """Measure waiting on observer time. Monotonic endpoint clocks stay per host."""

    def __init__(self, minimum_age_ns=500_000_000, capacity=4096, warmup_pairs=0, emit=None, families=None):
        self.minimum_age_ns = minimum_age_ns
        self.timing = None
        self.timing_period = 1
        self.capacity = capacity
        self.warmup_pairs = warmup_pairs
        self.pairs = {}
        self.latest = {}
        self.by_endpoint = {}
        self.finished = OrderedDict()
        self.retire_terminal = False
        self.admit_missing = None
        self.open = {}
        self.released = set()
        self.ends = {}
        self.track_releases = False
        self.inflight = {}
        self.collective_wait = None
        self.evicted_open = 0
        self.gapped = set()
        self.emit = emit
        self.families = families or {}
        self.phases = PhaseProgress(max(4096, capacity), self._phase_notice)
        if capacity < 1:
            raise ValueError("pair capacity must be positive")

    def drain_ends(self):
        old, self.ends = self.ends, {}
        return old

    def drain_released(self):
        old, self.released = self.released, set()
        return old

    def _release(self, pair):
        if self.track_releases and pair.reported and len(pair.matched) == 1 and not pair.terminal:
            self.released.update(pair.matched.values())

    def _phase_notice(self, reason, phase, now):
        if self.emit:
            self.emit(dict(category="pipeline_status" if reason == "pipeline_collective_wait" else "coverage_gap",
                           kind=reason, phase=list(phase), observed_ns=now, roots=[]))

    def _recycle(self, arrival):
        if self.finished:
            self.expire(next(iter(self.finished)))
            return
        old = next(iter(self.pairs))
        self.evicted_open += 1
        if old[0] not in self.gapped:
            self.gapped.add(old[0])
            if self.emit:
                self.emit(dict(category="coverage_gap", kind="undetermined", comm_hash=old[0],
                               reason="pipeline_open_pair_capacity", endpoints=list(old[1:3]),
                               ordinal=old[3], observed_ns=arrival, roots=[]))
        self.expire(old)

    def timing_key(self, pair, comm, ordinal):
        # A schedule slot refines the timing prior only. Never use it to pair
        # endpoints, infer a peer, or replace the full native ordinal.
        return ('pp', comm, pair.ranks, pair.count, pair.byte_count,
                (ordinal - 1) % self.timing_period)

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
                self._recycle(arrival)
            pair = self.pairs[key] = EndpointPair(endpoints, arrival, row["count"], row["bytes"])
            pair.phase = (self.families.get(comm, len(members)),
                          position if send else peer, peer if send else position, ordinal)
            self.open[key] = pair
            if self.timing is not None and ordinal > self.warmup_pairs:
                profile = self.timing_key(pair, comm, ordinal)
                pair.review_ns = self.timing.age(profile, self.minimum_age_ns, 200_000_000)
            pair.local_start_ns = row.get("mono_ns", 0)
            self.phases.update(pair.phase, 1, 0, arrival)
        was_reported = pair.reported
        self._release(pair)
        identity = comm, row["op_count"], position
        if (pair.count, pair.byte_count) != (row["count"], row["bytes"]):
            pair.uncertain = True
        if row["event"] == "entered":
            if here in pair.matched:
                pair.uncertain = True
            pair.matched[here] = identity
            self.by_endpoint[identity] = key
            self.inflight.setdefault((comm, here), {})[key] = (arrival, other, identity)
            direction = comm, here, other, op
            previous = self.latest.get(direction, 0)
            if ordinal != previous + 1:
                pair.uncertain = True
            self.latest[direction] = max(previous, ordinal)
            if len(pair.matched) == 2 and key in self.open:
                self.open.pop(key)
                if not pair.uncertain:
                    if (self.timing is not None and pair.review_ns and not was_reported
                            and not pair.concurrent and comm not in self.gapped and not pair.terminal):
                        self.timing.learn(self.timing_key(pair, comm, ordinal),
                                          arrival - pair.first_arrival_ns)
                    self.phases.update(pair.phase, 0, 1, arrival)
        else:
            if pair.matched.get(here) != identity:
                pair.uncertain = True
            if self.track_releases and pair.reported and pair.matched.get(here) == identity:
                self.ends[identity] = row.get("mono_ns", 0)
            self._retire(comm, here, key)
            pair.terminal.add(here)
            if len(pair.terminal) == 2:
                if self.retire_terminal:
                    self.expire(key)
                else:
                    self.finished[key] = None
            if row["event"] == "dropped":
                pair.uncertain = True

    def _retire(self, comm, rank, key):
        bucket = self.inflight.get((comm, rank))
        if bucket:
            bucket.pop(key, None)
            if not bucket:
                self.inflight.pop((comm, rank))

    def _occupied(self, key, pair, late, peer, now):
        # A late host may already be blocked in a different PP exchange.
        # Concurrent endpoints are evidence of ambiguity, not a causal edge.
        busy = self.inflight.get((key[0],late), {})
        prev = [identity for start,other,identity in busy.values()
                if other != peer and now - start >= (pair.review_ns or self.minimum_age_ns) // 2]
        collective = self.collective_wait(late) if self.collective_wait else None
        if prev or collective is not None:
            if not pair.concurrent and self.emit:
                self.emit(dict(category="pipeline_status",kind="pp_concurrent_wait",
                               comm_hash=key[0], waiter_global_rank=late, peer=peer,
                               ordinal=key[3], witness=list(pair.matched[peer]),
                               concurrent_collective=collective,
                               concurrent_endpoints=[list(v) for v in prev[:8]],
                               observed_ns=now, roots=[]))
            pair.concurrent = True
            pair.clear_ns = 0
            return True
        if pair.concurrent:
            if not pair.clear_ns:
                pair.clear_ns = now
            return now - pair.clear_ns < min(75_000_000,self.minimum_age_ns // 5)
        return False

    def expire(self, key):
        self.open.pop(key, None)
        self.finished.pop(key, None)
        pair = self.pairs.pop(key)
        self._release(pair)
        for rank, value in pair.matched.items():
            self._retire(key[0], rank, key)
            self.by_endpoint.pop(value, None)

    def candidates(self, now, live, communicator_live=None, gate=None):
        for key, pair in self.open.items():
            if (pair.reported or pair.uncertain or len(pair.matched) != 1 or pair.terminal
                    or key[3] <= self.warmup_pairs or now - pair.first_arrival_ns < (pair.review_ns or self.minimum_age_ns)):
                continue
            source, target = pair.ranks
            seen, = pair.matched
            late = target if seen == source else source
            direction = "Recv" if late == target else "Send"
            if (not live(late) or (communicator_live is not None and not communicator_live(key[0], late))
                    or self.latest.get((key[0], late, seen, direction), 0) != key[3] - 1):
                continue
            if key[0] in self.gapped or not (gate or self.phases).allow(
                    pair.phase, now, pair.first_arrival_ns, self.minimum_age_ns):
                continue
            if self._occupied(key, pair, late, seen, now):
                continue
            if self.admit_missing and not self.admit_missing(key[0], late, pair.first_arrival_ns, now):
                continue
            pair.reported = True
            yield dict(comm=key[0], source_rank=late, peer=seen, direction=direction.lower(),
                       ordinal=key[3], witness=list(pair.matched[seen]),
                       review_ns=pair.review_ns or self.minimum_age_ns,
                       witness_start_ns=pair.local_start_ns, endpoint_count=pair.count,
                       earliest_observed_ns=pair.first_arrival_ns, observed_ns=now,
                       scope="host_pre_enqueue_late", axis="pp", ranks=[late])


class PipelineLive:
    """Join PP endpoints and collective decisions on an exact global waiter."""
    def __init__(self, layout_file, emit, warmup_pairs=0):
        layout = layout_file if isinstance(layout_file, dict) else json.loads(layout_file.read_text())
        self.registry = Registry(layout)
        self.tp_groups = {c: tuple(desc['ranks']) for c,desc in layout["communicators"].items()
                          if desc.get("axis") == 'tp'}
        self.tp_frontier = {}
        self.waiters = {}
        self.emit = emit
        cap = int(layout.get("pipeline_capacity", max(4096, 3 * len(self.registry.hosts))))
        self.evidence = Evidence(cap, emit)
        self.gapped = self.evidence.gapped
        self.pairs = PpPairs(capacity=cap, warmup_pairs=warmup_pairs, emit=self.notice,
                             families=layout.get("pipeline_families"))
        self.pairs.collective_wait = self.waiters.get
        self.timing = None
        if not layout.get("dense_batch_v1") and layout.get("adaptive_pp_wait", True):
            from ...analyzer.adaptive_wait import WaitProfiles
            self.timing = self.pairs.timing = WaitProfiles()
            period = layout.get("pp_directional_period", 1)
            if type(period) is not int or period < 1:
                raise ValueError("expected a positive PP directional period")
            self.pairs.timing_period = period
        self.pairs.track_releases = True
        self.active = set()
        self.edges = self.evidence.edges
        self.roots = self.evidence.roots

    def notice(self, item):
        if item.get('category') == 'coverage_gap' and item.get('comm_hash'):
            self.gapped.add(item['comm_hash'])
        self.emit(item)

    def add(self, row, now=None):
        now = time.monotonic_ns() if now is None else now
        kind, comm, rank = row["event"], row["comm_hash"], row["rank"]
        group = self.registry.domains.get(int(comm, 16))
        if group is None or len(group.ranks) != row["world_size"] or not 0 <= rank < len(group.ranks):
            return
        member = (comm, group.ranks[rank])
        if kind == "comm_init":
            self.active.add(member)
        elif kind == "comm_end":
            self.active.discard(member)
            self.evidence.release([s for s in self.roots if s[0] == comm], now)
        elif kind in ("dropped", "coverage_gap", "rank_stream_lost"):
            self.gapped.add(comm)
            self.pairs.gapped.add(comm)
        if row.get("native_p2p"):
            if not 0 <= row['peer'] < len(group.ranks) or rank == row['peer']:
                self.evidence.gap(comm, row['op_count'], 'invalid_pipeline_endpoint', now)
                return
            self.pairs.add(row, now, group.ranks)
        elif kind == "wait_observation":
            producer = self.registry.domains.get(int(row["producer_comm"], 16))
            i = row["producer_rank"]
            if producer and 0 <= i < len(producer.ranks) and producer.ranks[i] == member[1]:
                self.evidence.wait(row, member[1], now)

    def evaluate(self, now=None, poll=True):
        def live(comm, rank):
            return comm not in self.gapped and (comm, rank) in self.active
        now = time.monotonic_ns() if now is None else now
        self.evidence.release(self.pairs.drain_released(), now)
        self.evidence.finish(self.pairs.drain_ends())
        self.last_evaluation = now
        if self.timing is not None:
            self.timing.tick(now)
        for row in self.pairs.candidates(now, lambda rank: True, live):
            self.evidence.root(row, live=True)
            self.emit(dict(row, category="cross_domain", kind="pp_peer_late",
                           comm_hash=row["comm"], roots=row["ranks"], root_scope="pipeline"))
        if poll:
            self.evidence.poll(now)

    def observe_tp(self, comms):
        # Only explicitly named TP domains. A PP claim can be deferred only
        # for a participant that has made positive progress at two polls.
        from .pp_evidence import confirmed_waiters
        self.waiters.clear()
        front = {}
        for c, members in self.tp_groups.items():
            state = comms.get(c)
            if (not state or state.gap or state.ended or c in self.gapped
                    or not state.last_hang or len(state.observed) != len(members)):
                continue
            op, kind, missing = state.last_hang
            if (op != state.next_op or kind != 'H1' or len(missing)!=1 or
                    state.observed.get(missing[0]) != op-1):
                continue
            rows = state.pending.get(op, {})
            if len(rows) != len(members)-1 or missing[0] in rows:
                continue
            if any(row["event"] not in ("entered","snapshot") for row in rows.values()):
                continue
            key = (c,op)
            view = {members[missing[0]]:('not_entered',False)}
            for pos,row in rows.items():
                progress = any((v.get('send_count') or 0)>0 or (v.get('recv_count') or 0)>0
                               for v in row.get('channels',()))
                view[members[pos]] = ('active',progress)
            front[key] = view
            absent = [members[missing[0]]]
            for r in confirmed_waiters(members,self.tp_frontier.get(key,{}),view,absent):
                self.waiters[r]=dict(comm_hash=c,op_count=op,missing=absent)
        self.tp_frontier = front

    def same_rank(self, comm, rank, upstream, up_rank):
        a = self.registry.domains.get(int(comm, 16))
        b = self.registry.domains.get(int(upstream, 16))
        return (a and b and 0 <= rank < len(a.ranks) and 0 <= up_rank < len(b.ranks)
                and a.ranks[rank] == b.ranks[up_rank])

    def global_absent(self, absent):
        result = {}
        for (c, n), pos in absent.items():
            group = self.registry.domains.get(int(c, 16))
            if group and 0 <= pos < len(group.ranks):
                result[c, n] = group.ranks[pos]
        return result

    def extend_frontier(self, item):
        sources = set()
        for target in item["upstream_candidates"]:
            key = target["comm_hash"], target["op_count"]
            p = self.evidence.pending.get(key)
            if p is None or not p.signature or key[0] in self.gapped:
                return
            if any(k[0] in self.gapped for k in p.supports):
                return
            live = self.evidence.live_sources(key)
            if not live:
                return
            sources.update(p.supports[k]["source_rank"] for k in live)
        if sources:
            item["pp_source_ranks"] = sorted(sources)
            item["presentation"] = "downstream" if len(sources)==1 else "multiple_sources"

    def annotate(self, item, now=None):
        key = item.get("comm_hash"), item.get("op_count")
        kind = item.get("kind")
        now = time.monotonic_ns() if now is None else now
        if item.get("category") == "coverage_gap":
            self.gapped.add(key[0])
        if kind in ("H2", "H3"):
            self.evidence.forget(key)
        elif kind == "H1":
            group = self.registry.domains.get(int(key[0], 16))
            missing = item.get("missing_ranks", item.get("roots", ()))
            if group and len(missing) == 1 and 0 <= missing[0] < len(group.ranks):
                waiter = group.ranks[missing[0]]
                item = dict(item, missing_global_ranks=[waiter],
                            **self.evidence.begin(key, waiter, now, live=True))
                self.evidence.pending[key].count = item.get('count',0)
            else:
                self.evidence.forget(key)
        elif kind is None and "category" not in item:
            # Compatibility for endpoint-only callers with no diagnosis.
            waiters = {v[0] for v in self.edges.get(key, ())}
            if len(waiters) == 1:
                item = dict(item, **self.evidence.begin(key, next(iter(waiters)), getattr(self, "last_evaluation", now)))
        self.emit(item)
