"""Build a slow-episode shadow from completed, host-clocked collective rounds."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from functools import cached_property
from itertools import combinations
from statistics import median
from typing import Callable

from .thresholds import HIGH


WINDOW = 16
MIN_SAMPLES = 3


@dataclass(frozen=True)
class Span:
    rank: int
    start_ns: int
    end_ns: int


@dataclass(frozen=True)
class Round:
    comm: str
    op: int
    step: int
    domain: str
    phase: tuple
    spans: tuple[Span, ...]

    @property
    def members(self):
        return tuple(sorted(span.rank for span in self.spans))

    @cached_property
    def context(self):
        return self.domain, self.phase


@dataclass(frozen=True)
class Sample:
    kind: str
    step: int
    members: tuple[int, ...]
    phase: tuple
    value_ns: int
    comm: str
    op: int
    clock_rank: int | None = None
    anchor_ns: int | None = None
    root: int | None = None

    @property
    def key(self):
        return self.kind, self.members, self.phase


@dataclass(frozen=True)
class Excursion:
    sample: Sample
    limit_ns: int
    step_ns: int
    peer_qualified: bool
    host: str | None
    clock_offset: Callable | None = field(repr=False, compare=False)

    @cached_property
    def bounds(self):
        sample = self.sample
        if self.clock_offset is None or sample.anchor_ns is None:
            return None
        offsets = self.clock_offset(self.host, sample.anchor_ns, sample.anchor_ns + sample.value_ns)
        if offsets is None:
            return None
        crossing = sample.anchor_ns + self.limit_ns
        return crossing + offsets[0], crossing + offsets[1]

    def report(self):
        s = self.sample
        crossed = None if s.anchor_ns is None else s.anchor_ns + self.limit_ns
        offsets = None if self.bounds is None or crossed is None else [
            bound - crossed for bound in self.bounds
        ]
        return dict(kind=s.kind, step=s.step, ranks=s.members, root=s.root,
                    comm=s.comm, op=s.op, value_ns=s.value_ns, limit_ns=self.limit_ns,
                    source_rank=s.clock_rank, source_start_ns=s.anchor_ns,
                    source_end_ns=None if s.anchor_ns is None else s.anchor_ns + s.value_ns,
                    offset_ns=offsets, crossing_ns=self.bounds, peer_qualified=self.peer_qualified)


def observed_samples(rounds, hosts, frontier=None, emit=None):
    """Use the union of each rank's intervals across all observed communicators."""
    if frontier is None:
        frontier = {}
    by_step = defaultdict(list)
    if emit is None:
        def emit(kind, step, *fields):
            by_step[step].append(Sample(kind, step, *fields))

    timelines = defaultdict(list)
    for row in rounds:
        for span in row.spans:
            timelines[span.rank].append((span, row))
        spans = row.spans
        physical = row.domain in ("Inter-Host", "Intra-Host")
        collective = physical or (row.domain == "DP" and len({hosts[s.rank] for s in spans}) > 1)
        local = row.domain == "Intra-Host" or (row.domain == "TP" and len({hosts[s.rank] for s in spans}) == 1)
        if collective or local:
            members = row.members
        if collective:
            longest = max(spans, key=lambda s: s.end_ns - s.start_ns)
            emit(
                "Collective" if physical else "DP",
                row.step, members, row.phase, longest.end_ns - longest.start_ns,
                row.comm, row.op, longest.rank, longest.start_ns)
        if local:
            last = spans[0]
            first = last.start_ns
            root = last.rank
            for span in spans[1:]:
                first = min(first, span.start_ns)
                if span.start_ns > last.start_ns:
                    last, root = span, span.rank
                elif span.start_ns == last.start_ns:
                    root = None
            emit(
                "S1", row.step, members, row.phase, last.start_ns - first,
                row.comm, row.op, last.rank, first, root)

    for rank, timeline in timelines.items():
        previous = frontier.get(rank)
        for span, row in sorted(timeline, key=lambda item: (item[0].start_ns, item[0].end_ns)):
            if previous is not None:
                prior_span, prior_round = previous
                gap = max(0, span.start_ns - prior_span.end_ns)
                phase = prior_round.context, row.context, row.step - prior_round.step
                emit(
                    "ICG", row.step, (rank,), phase, gap, row.comm, row.op,
                    rank, prior_span.end_ns, rank)
                if span.end_ns <= prior_span.end_ns:
                    continue
            previous = span, row
        frontier[rank] = previous
    return by_step


def independent_dp(excursions):
    domains = {e.sample.members for e in excursions if e.sample.kind == "DP"}
    return any(set(left).isdisjoint(right) for left, right in combinations(domains, 2))


class PhaseHistory:
    """Score completed steps against preceding eligible samples from the same run."""

    def __init__(self, hosts, coordinates, clock_offset=None, *,
                 threshold=HIGH, corroborates=independent_dp):
        self.hosts = hosts
        self.coordinates = coordinates
        self.clock_offset = clock_offset
        self.threshold = threshold
        self.corroborates = corroborates
        self.values = defaultdict(lambda: deque(maxlen=WINDOW))
        self.steps = deque(maxlen=WINDOW)

    def score(self, step_ns, samples):
        if step_ns <= 0:
            raise ValueError("step interval must be positive")
        step_base = int(median(self.steps)) if self.steps else step_ns
        margin = self.threshold.margin(step_base)
        grouped = defaultdict(list)
        for sample in samples:
            grouped[sample.key].append(sample)
        peaks = {key: max(s.value_ns for s in items) for key, items in grouped.items()}

        peers = defaultdict(dict)
        cohorts = {}
        for key, value in peaks.items():
            kind, members, phase = key
            rank = members[0]
            coordinate = self.coordinates.get(rank)
            if coordinate is not None and kind in ("ICG", "S1"):
                layout = coordinate if kind == "ICG" else coordinate[0]
                cohorts[key] = kind, layout, phase
                peers[cohorts[key]][rank] = value

        excursions = []
        for key, candidates in grouped.items():
            kind, members, _ = key
            history = self.values[key]
            if len(history) < MIN_SAMPLES:
                continue
            center = int(median(history))
            mad = int(median(abs(value - center) for value in history))
            limit = center + max(margin, self.threshold.mad_multiplier * mad)
            peer_limit = limit
            if kind in ("ICG", "S1"):
                rank = members[0]
                cohort = peers.get(cohorts.get(key), {})
                reference = [value for peer, value in cohort.items()
                             if self.hosts[peer] != self.hosts[rank]]
                if reference:
                    peer_limit = max(limit, int(median(reference)) + margin)
                elif kind == "ICG":
                    peer_limit = float("inf")
            for sample in candidates:
                if sample.value_ns > limit:
                    excursions.append(self.excursion(sample, limit, step_base, peer_limit))

        rejected = bool(self.corroborates(excursions))
        if not rejected:
            affected_ranks = {e.sample.root for e in excursions if e.sample.kind == "ICG"}
            affected_keys = {e.sample.key for e in excursions if e.sample.root in affected_ranks}
            self.steps.append(step_ns)
            for key, peak in peaks.items():
                if key not in affected_keys:
                    self.values[key].append(peak)
        return excursions, dict(margin_ns=margin, baseline_step_ns=step_base,
                                rejected=rejected, baseline_samples=len(self.steps),
                                provisional=len(self.steps) < WINDOW)

    def excursion(self, sample, limit, step_base, peer_limit):
        host = self.hosts.get(sample.clock_rank)
        return Excursion(sample, limit, step_base, sample.value_ns > peer_limit, host, self.clock_offset)


def attribute(items, hosts, coordinates, clockless_steps, frontier=None, dp_seeds=(),
              corroborates=independent_dp):
    if frontier is None:
        first_upper = min(e.bounds[1] for e in items)
        frontier = [e for e in items if e.bounds[0] <= first_upper]
    ranks = {e.sample.root for e in frontier if e.sample.root is not None}
    hosts_of_frontier = {hosts[r] for r in ranks}
    steps = {e.sample.step for e in items}
    confirmed = (all(e.sample.root is not None for e in frontier)
                 and steps.isdisjoint(clockless_steps))
    kind, host, root_ranks = "Unresolved-Slow", None, []
    frontier_end = max(e.bounds[1] for e in frontier)
    supported = set().union(*(set(e.sample.members) for e in frontier))
    related, unresolved = [], []
    corroboration = []
    for event in items:
        if event in frontier:
            continue
        connected = supported.intersection(event.sample.members) or event in dp_seeds
        if event.bounds[0] > frontier_end and connected:
            related.append(event)
            supported.update(event.sample.members)
            if event.bounds[0] - frontier_end <= event.step_ns:
                corroboration.append(event)
        else:
            unresolved.append(event)

    if confirmed and len(ranks) == 1:
        root, = ranks
        root_ranks = [root]
        host = hosts[root]
        first_step = min(e.sample.step for e in frontier)
        kind = "S1" if any(e.sample.kind == "S1" and e.sample.root == root and e.sample.step == first_step
                           for e in (*frontier, *related)) else "Rank-Stall"
    elif (confirmed and len(hosts_of_frontier) == 1
          and all(e.sample.kind == "ICG" for e in frontier)
          and len({coordinates[r] for r in ranks if r in coordinates}) >= 2
          and corroborates(corroboration)):
        kind, host = "Host-Stall", next(iter(hosts_of_frontier))
        root_ranks = sorted(ranks)

    return dict(kind=kind, host=host, root_ranks=root_ranks,
                affected_ranks=sorted(supported), steps=sorted(steps),
                first_hop=[e.report() for e in frontier],
                cascaded_symptoms=[e.report() for e in related] if root_ranks else [],
                unassigned=[e.report() for e in unresolved + ([] if root_ranks else related)])


def timed_groups(excursions):
    timed = sorted((e for e in excursions if e.bounds is not None), key=lambda e: e.bounds)
    group = []
    end = None
    for event in timed:
        if end is not None and event.bounds[0] - end >= 2 * event.step_ns:
            yield group
            group, end = [], None
        group.append(event)
        end = event.bounds[1] if end is None else max(end, event.bounds[1])
    if group:
        yield group


def seeded_groups(excursions, corroborated_steps):
    """Allow only independent DP evidence to start or extend a training incident."""
    seeds = [e for e in excursions if e.sample.kind == "DP"
             and e.sample.step in corroborated_steps]
    used = set()
    for group in timed_groups(seeds):
        steps = {e.sample.step for e in group}
        lower = min(e.bounds[0] - 2 * e.step_ns for e in group)
        upper = max(e.bounds[1] + 2 * e.step_ns for e in group)
        following = max(steps) + 1
        candidates = [e for e in excursions if e.bounds is not None and e not in used
                      and lower <= e.bounds[0] <= upper
                      and (e.sample.step in steps or (e.sample.step == following
                                                     and following not in corroborated_steps))]
        used.update(candidates)
        yield steps, upper, sorted(candidates, key=lambda e: e.bounds), group


def gap_end_lower(event):
    """Translate the end of a gap using the same bound as its threshold crossing."""
    return event.bounds[0] + event.sample.value_ns - event.limit_ns


def gap_frontier(items, first_dp, steps):
    gaps = [e for e in items if e.sample.kind == "ICG" and e.sample.step in steps
            and e.sample.root is not None and e.bounds[1] < first_dp]
    if not gaps:
        return []
    first_upper = min(e.bounds[1] for e in gaps)
    front = [e for e in gaps if e.bounds[0] <= first_upper]
    # Distinct cohorts need a common interval of observed inactivity.
    overlap_begin = max(e.bounds[1] for e in front)
    overlap_end = min(gap_end_lower(e) for e in front)
    if overlap_begin >= overlap_end:
        return front
    for event in sorted(gaps, key=lambda e: e.bounds[1]):
        if event in front:
            continue
        begin = max(overlap_begin, event.bounds[1])
        end = min(overlap_end, gap_end_lower(event))
        if begin < end:
            front.append(event)
            overlap_begin, overlap_end = begin, end
    return front


def attribute_seeded(items, seeds, hosts, coordinates, clockless_steps,
                     corroborates=independent_dp):
    steps = {e.sample.step for e in seeds}
    first_dp = min(e.bounds[0] for e in seeds)
    front = gap_frontier(items, first_dp, steps)
    if not front:
        first_upper = min(e.bounds[1] for e in seeds)
        front = [e for e in seeds if e.bounds[0] <= first_upper]
    report = attribute(items, hosts, coordinates, clockless_steps, front, seeds, corroborates)
    report["seed_steps"] = sorted(steps)
    return report


def group_episodes(excursions, hosts, coordinates):
    """Cluster nearby excursions with comparable clocks and preserve ambiguous fronts."""
    clockless = [e for e in excursions if e.bounds is None]
    clockless_steps = {e.sample.step for e in clockless}
    episodes = [attribute(group, hosts, coordinates, clockless_steps)
                for group in timed_groups(excursions)]
    return episodes, [e.report() for e in clockless]
