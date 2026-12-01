"""Attribute slow steps on a streaming set of registered physical domains."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
import time

from .first_hop import PhaseHistory, Round, Span, attribute_seeded, gap_end_lower, gap_frontier, observed_samples
from .physical_scope_funnel import (
    WAKEUP_JITTER_LIMIT_NS, Hit, Incident, Witness, bound_incident, classify, scope_catalog,
)
from .thresholds import HIGH, MID, Persistence


MAX_OPEN_STEPS = 8
HEARTBEAT_GRACE_NS = 500_000_000


def integer_median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    total = ordered[middle - 1] + ordered[middle]
    return total // 2 if total >= 0 else -((-total) // 2)


@dataclass(frozen=True)
class Layout:
    ranks: tuple[int, ...]
    period: int
    first: int = 1
    phases: tuple = ()

    def position(self, op):
        offset = op - self.first
        step, slot = divmod(offset, self.period)
        return step + 1, slot


class ScopeStream:
    history_type = PhaseHistory

    def __init__(self, clocks, warmup, measured, emit):
        self.clocks = clocks
        self.first = max(1, warmup)
        self.next_step = self.first
        self.last_step = warmup + measured
        self.thresholds = {spec.floor_ns: spec for spec in (MID, HIGH)}
        self.floors = tuple(self.thresholds)
        self.persistence = Persistence()
        self.emit = emit
        self.layouts = {}
        self.hosts = {}
        self.catalog = {}
        self.anchor_comms = set()
        self.coordinates = {}
        self.histories = {}
        self.rounds = defaultdict(lambda: defaultdict(dict))
        self.previous_anchors = {}
        self.timeline = {}
        self.stages = []
        self.pending = []
        self.decisions = []
        self.shadows = []
        self.counts = Counter()
        self.score_cpu_ns = 0

    def configure(self, layouts, hosts, coordinates=None):
        if self.histories:
            raise ValueError("scope registry cannot change during qualification")
        if not layouts or not hosts:
            raise ValueError("empty physical scope registry")
        self.layouts = layouts
        self.hosts = hosts
        for layout in layouts.values():
            if (layout.period <= 0 or layout.first < 0 or not layout.ranks
                    or (layout.phases and len(layout.phases) != layout.period)
                    or len(set(layout.ranks)) != len(layout.ranks)
                    or not set(layout.ranks) <= hosts.keys()):
                raise ValueError("invalid collective scope membership or step layout")
        self.catalog = scope_catalog({name: layout.ranks for name, layout in layouts.items()}, hosts)
        self.anchor_comms = {comm for comm, domain in self.catalog.items() if len(domain.hosts) > 1} or set(layouts)
        if coordinates is None:
            placement = defaultdict(list)
            for rank, host in sorted(hosts.items()):
                placement[host].append(rank)
            coordinates = {rank: (i,) for ranks in placement.values() for i, rank in enumerate(ranks)}
        self.coordinates = coordinates
        self.histories = self.make_histories()

    def make_histories(self):
        return {floor: self.history_type(self.hosts, self.coordinates, self.clocks.offset,
                                         threshold=threshold, corroborates=self.incident)
                for floor, threshold in self.thresholds.items()}

    def receive(self, comm, op, states, world, profile):
        layout = self.layouts.get(comm)
        if layout is None:
            return
        if world != len(layout.ranks) or set(states) != set(range(world)):
            raise ValueError(f"incomplete physical scope {comm}/{op}")
        times = [(states[i]["start_mono_ns"], states[i]["mono_ns"]) for i in range(world)]
        self.receive_spans(comm, op, times, profile)

    def receive_spans(self, comm, op, times, profile):
        layout = self.layouts.get(comm)
        if layout is None:
            return
        step, slot = layout.position(op)
        if not self.first <= step <= self.last_step:
            return
        if not self.next_step <= step < self.next_step + MAX_OPEN_STEPS:
            raise ValueError(f"scope operation outside buffered steps at {comm}/{op}, next {self.next_step}")
        if len(times) != len(layout.ranks):
            raise ValueError(f"incomplete physical scope {comm}/{op}")
        if any(type(start) is not int or type(end) is not int or end < start for start, end in times):
            raise ValueError(f"invalid source timestamps at {comm}/{op}")
        entries = self.rounds[step][comm]
        if slot in entries:
            raise ValueError(f"duplicate scope operation {comm}/{op}")
        domain = "Inter-Host" if len(self.catalog[comm].hosts) > 1 else "Intra-Host"
        phase = (profile, *layout.phases[slot]) if layout.phases else (profile, slot)
        entries[slot] = self.make_round(comm, op, step, domain, phase, layout.ranks, times)
        self.counts["complete_rank_events"] += len(times)

    def make_round(self, comm, op, step, domain, phase, ranks, times):
        spans = tuple(Span(rank, *times[i]) for i, rank in enumerate(ranks))
        return Round(comm, op, step, domain, phase, spans)

    @staticmethod
    def hit(event):
        return Hit(event.sample.comm, event.bounds, gap_end_lower(event), event.sample.phase)

    def incident(self, events):
        timed = (self.hit(e)
                 for e in events if e.sample.kind == "Collective" and e.bounds is not None)
        return bound_incident(self.catalog, timed)

    def advance(self):
        while self.next_step in self.rounds:
            buffer = self.rounds[self.next_step]
            if any(len(buffer.get(comm, ())) != layout.period for comm, layout in self.layouts.items()):
                break
            started = time.thread_time_ns()
            step = self.next_step
            self.next_step += 1
            self.rounds.pop(step)
            anchors = self.step_anchors(buffer)
            samples = self.prepare_step(buffer, step)
            if self.previous_anchors:
                interval = integer_median(t - self.previous_anchors[key] for key, t in anchors.items())
                if interval <= 0:
                    raise ValueError(f"invalid physical scope step interval {step}")
                self.score(step, interval, samples)
            self.previous_anchors = anchors
            self.score_cpu_ns += time.thread_time_ns() - started
        self.flush()

    def step_anchors(self, buffer):
        return {(comm, span.rank): span.start_ns
                for comm, group in buffer.items() if comm in self.anchor_comms
                for span in group[0].spans}

    def prepare_step(self, buffer, step):
        rounds = [entry for group in buffer.values() for entry in group.values()]
        return self.build_samples(rounds, step)

    def build_samples(self, rounds, step):
        return observed_samples(rounds, self.hosts, self.timeline)[step]

    def score(self, step, interval, samples):
        candidates = {}
        medium = ()
        for floor, history in self.histories.items():
            excursions, state = history.score(interval, samples)
            self.counts.update(item.sample.kind for item in excursions)
            self.stages.append(dict(step=step, floor_ns=floor, excursions=len(excursions),
                                    samples=len(samples), **state))
            incident = self.incident(excursions)
            if floor == MID.floor_ns:
                medium = excursions
            if incident is not None:
                candidates[floor] = incident, excursions
        if not candidates:
            local = self.local_host_gap(medium)
            if local:
                incident, front, witness = local
                first = dict(first_hop=[e.report() for e in front])
                self.decide((step, MID.floor_ns, incident, witness, first, self.affected(front),
                             time.monotonic_ns()), {})
            return

        floor = max(candidates)
        incident, excursions = candidates[floor]
        seeds = [e for e in excursions if e.bounds is not None and e.sample.kind == "Collective"
                 and self.hit(e) in incident.hits]
        # Use medium evidence for scope when it supports the same incident.
        evidence = candidates.get(MID.floor_ns, (None, excursions))[1]
        timed = sorted((e for e in evidence if e.bounds is not None), key=lambda e: e.bounds)
        clockless = {e.sample.step for e in evidence if e.bounds is None}
        qualified = [e for e in timed if e.peer_qualified]
        first = attribute_seeded(qualified, seeds, self.hosts, self.coordinates, clockless, self.incident)
        affected = {}
        front = gap_frontier(timed, min(e.bounds[0] for e in seeds), {step})
        if len({self.hosts[e.sample.root] for e in front}) > 1:
            affected = self.affected(front)
            first = dict(kind="Multi-Host-Stall", host=None, root_ranks=[], first_hop=[e.report() for e in front])
        witness = []
        if first["host"] is not None and first["root_ranks"]:
            source = "rank ICG and local entry skew" if first["kind"] == "S1" else "qualified ICG"
            name = "Host-Stall (ICG)" if first["kind"] == "Host-Stall" else first["kind"]
            witness.append(Witness(name, first["host"], tuple(first["root_ranks"]), source))
            affected = self.affected(e for e in qualified if e.sample.root in first["root_ranks"]
                                     and e.sample.kind in ("ICG", "S1"))
        now = time.monotonic_ns()
        entry = (step, floor, incident, witness, first, affected, now)
        if witness or affected:
            self.decide(entry, {})
        else:
            self.pending.append(entry)

    def local_host_gap(self, excursions):
        """Corroborate host-local admission stalls independent of downstream DP."""
        candidates = defaultdict(list)
        for event in excursions:
            if event.sample.kind != "ICG" or not event.peer_qualified or event.bounds is None:
                continue
            domain = self.catalog[event.sample.comm]
            if len(domain.hosts) == 1:
                candidates[self.hosts[event.sample.root]].append(event)

        pairs = []
        for host, events in candidates.items():
            for a, b in combinations(events, 2):
                left, right = self.catalog[a.sample.comm], self.catalog[b.sample.comm]
                begin = max(a.bounds[1], b.bounds[1])
                end = min(gap_end_lower(a), gap_end_lower(b))
                if left.ranks.isdisjoint(right.ranks) and begin < end:
                    pairs.append((min(a.bounds[1], b.bounds[1]), host, begin, end))
        if not pairs:
            return None
        _, host, begin, end = min(pairs)
        front = [e for e in candidates[host] if max(begin, e.bounds[1]) < min(end, gap_end_lower(e))]
        comms = tuple(sorted({e.sample.comm for e in front}))
        onset = min(e.bounds[0] for e in front), min(e.bounds[1] for e in front)
        ranks = tuple(sorted({e.sample.root for e in front}))
        incident = Incident(onset, comms, "Intra-Host", (host,), ())
        return incident, front, [Witness("Host-Stall (ICG)", host, ranks, "overlapping gaps in disjoint local groups")]

    def affected(self, events):
        result = defaultdict(dict)
        for e in events:
            rank = e.sample.root
            host = self.hosts[rank]
            excess = (e.sample.value_ns - e.limit_ns) / 1e6
            current = result[host].get(rank)
            if current is None or excess > current["excess_over_limit_ms"]:
                result[host][rank] = dict(rank=rank, comm=e.sample.comm, op=e.sample.op,
                                          observed_ms=e.sample.value_ns / 1e6, excess_over_limit_ms=excess)
        return {host: [ranks[rank] for rank in sorted(ranks)] for host, ranks in sorted(result.items())}

    def flush(self, final=False):
        keep = []
        now = time.monotonic_ns()
        for entry in self.pending:
            incident = entry[2]
            brackets = {host: self.clocks.bracket(host, incident.onset) for host in incident.suspects}
            if final or (not keep and (all(brackets.values()) or now >= entry[-1] + HEARTBEAT_GRACE_NS)):
                self.decide(entry, brackets)
            else:
                keep.append(entry)
        self.pending = keep

    def decide(self, entry, brackets):
        step, floor, incident, witness, first, affected, detected = entry
        jitter = {}
        for host, sample in brackets.items():
            value = None if sample is None else sample["jitter_ns"]
            if value is not None and value > WAKEUP_JITTER_LIMIT_NS:
                # CPU time in the proxy can also postpone a Python timer.
                if value - sample["agent_cpu_ns"] <= WAKEUP_JITTER_LIMIT_NS:
                    value = None
            jitter[host] = value
        result = classify(incident, witness, jitter, "node-agent wakeup thread")
        if len(affected) > 1:
            result.pop("conflicting_l1", None)
            result.pop("diagnostic_actions", None)
            result.update(tier="L1", kind="Multi-Host-Stall", host=None, roots=(), causal_confirmation=False,
                          sources=["overlapping first-hop rank gaps"])
        elif result["tier"] == "L2":
            affected = {result["host"]: []}
        roots = result["roots"]
        unique = roots[0] if len(roots) == 1 else None
        immediate = floor == HIGH.floor_ns or unique is not None
        trigger = "immediate_spike" if immediate else "sustained_degradation"
        first_step = step
        first_crossing = incident.onset[1]
        if not immediate:
            raised = False
            if affected:
                key = (result["tier"], tuple(affected))
                first_step, first_crossing, raised = self.persistence.observe(step, key, first_crossing)
            if not raised:
                self.shadows.append(dict(step=step, first_step=first_step, tier=result["tier"], kind=result["kind"],
                                         affected_hosts=list(affected), domains=incident.domains))
                return
        decided = time.monotonic_ns()
        row = dict(category="physical_scope_slow", step=step, floor_ns=floor,
                   detected_mono_ns=detected, decided_mono_ns=decided,
                   detection_since_crossing_ms=(detected - incident.onset[1]) / 1e6,
                   decision_since_first_crossing_ms=(decided - first_crossing) / 1e6,
                   attribution_after_detection_ms=(decided - detected) / 1e6,
                   first_hop=first["first_hop"], wakeups=brackets, **result,
                   trigger=trigger, first_step=first_step, persistence_wait_steps=step - first_step,
                   unique_root=unique, affected_hosts=list(affected), affected_ranks_by_host=affected)
        self.decisions.append(row)
        self.emit(row)

    def report(self):
        self.flush(final=True)
        return dict(layouts={comm: dict(ranks=layout.ranks, period=layout.period, first=layout.first,
                                        hosts=sorted(self.catalog[comm].hosts))
                             for comm, layout in self.layouts.items()},
                    hosts=self.hosts, expected_last_step=self.last_step, last_closed_step=self.next_step - 1,
                    stages=self.stages, decisions=self.decisions, shadow=self.shadows,
                    thresholds=self.persistence.report(), counts=dict(self.counts),
                    heartbeat=self.clocks.report(), score_cpu_s=self.score_cpu_ns / 1e9)


def read_layout(path):
    data = json.loads(path.read_text())
    layouts = {comm: Layout(tuple(row["ranks"]), row["period"], row.get("first", 1),
                           tuple(tuple(phase) for phase in row.get("phases", ())))
               for comm, row in data["communicators"].items()}
    hosts = {int(rank): host for rank, host in data["hosts"].items()}
    coordinates = {int(rank): tuple(value) for rank, value in data.get("coordinates", {}).items()}
    return layouts, hosts, coordinates or None
