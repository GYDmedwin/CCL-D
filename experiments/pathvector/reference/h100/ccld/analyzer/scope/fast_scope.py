"""Batch the two shadow floors while preserving phase-history decisions."""

from bisect import bisect_left
from collections import defaultdict

from .first_hop import MIN_SAMPLES, WINDOW, PhaseHistory, Sample, observed_samples
from .physical_scope_funnel import Incident
from .scope_stream import ScopeStream, integer_median


class PreparedSamples:
    def __init__(self, floor, key_ids, keys):
        self.count = 0
        self.floor = floor
        self.key_ids = key_ids
        self.keys = keys
        self.groups = {}
        self.cohorts = defaultdict(dict)
        self.cohort_keys = {}
        self.statistics = {}

    def add(self, kind, step, members, phase, value, comm, op, clock_rank, anchor, root=None):
        self.count += 1
        key = kind, members, phase
        key_id = self.key_ids.get(key)
        if key_id is None:
            key_id = len(self.keys)
            self.key_ids[key] = key_id
            self.keys.append(key)
        item = self.groups.get(key_id)
        if item is None:
            item = self.groups[key_id] = [value, []]
        elif value > item[0]:
            item[0] = value
        if value > self.floor:
            item[1].append(Sample(kind, step, members, phase, value, comm, op, clock_rank, anchor, root))

    @staticmethod
    def cohort_for(kind, rank, phase, coordinates):
        coordinate = coordinates.get(rank)
        if coordinate is None:
            return None
        return kind, coordinate if kind == "ICG" else coordinate[0], phase

    def prepare(self, coordinates):
        wanted = set()
        for key_id, (peak, _) in self.groups.items():
            if peak > self.floor:
                kind, members, phase = self.keys[key_id]
                if kind not in ("ICG", "S1"):
                    continue
                cohort = self.cohort_for(kind, members[0], phase, coordinates)
                if cohort is not None:
                    wanted.add(cohort)
                    self.cohort_keys[key_id] = cohort
        if wanted:
            for key_id, (peak, _) in self.groups.items():
                kind, members, phase = self.keys[key_id]
                if kind in ("ICG", "S1"):
                    rank = members[0]
                    cohort = self.cohort_for(kind, rank, phase, coordinates)
                    if cohort in wanted:
                        self.cohorts[cohort][rank] = peak

    def __len__(self):
        return self.count


class BatchHistory(PhaseHistory):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.statistics = {}

    def window_statistics(self, key_id, history, shared):
        key = key_id, tuple(history)
        cached = self.statistics.get(key_id)
        if cached is None:
            cached = shared.get(key)
            if cached is None:
                center = integer_median(history)
                mad = integer_median([abs(value - center) for value in history])
                cached = center, mad
            self.statistics[key_id] = cached
        shared[key] = cached
        return cached

    def score(self, step_ns, prepared):
        if step_ns <= 0:
            raise ValueError("step interval must be positive")
        step_base = integer_median(self.steps) if self.steps else step_ns
        margin = self.threshold.margin(step_base)
        excursions = []
        for key_id, (peak, candidates) in prepared.groups.items():
            # All observed gaps, durations and peer reference values are nonnegative.
            # Consequently every trained limit is at least the absolute/relative margin.
            if peak <= margin:
                continue
            history = self.values.get(key_id)
            if history is None or len(history) < MIN_SAMPLES:
                continue
            center, mad = self.window_statistics(key_id, history, prepared.statistics)
            limit = center + max(margin, self.threshold.mad_multiplier * mad)
            peer_limit = limit
            kind, members, _ = prepared.keys[key_id]
            if kind in ("ICG", "S1"):
                host = self.hosts[members[0]]
                peers = prepared.cohorts.get(prepared.cohort_keys.get(key_id), {})
                reference = [value for rank, value in peers.items() if self.hosts[rank] != host]
                if reference:
                    peer_limit = max(limit, integer_median(reference) + margin)
                elif kind == "ICG":
                    peer_limit = float("inf")
            if peak > limit:
                excursions.extend(self.excursion(s, limit, step_base, peer_limit)
                                  for s in candidates if s.value_ns > limit)

        rejected = bool(self.corroborates(excursions))
        if not rejected:
            affected = {e.sample.root for e in excursions if e.sample.kind == "ICG"}
            excluded = {prepared.key_ids[e.sample.key] for e in excursions if e.sample.root in affected}
            self.steps.append(step_ns)
            for key_id, (peak, _) in prepared.groups.items():
                if key_id not in excluded:
                    self.values[key_id].append(peak)
            for key_id in tuple(self.statistics):
                if key_id in prepared.groups and key_id not in excluded:
                    del self.statistics[key_id]
        return excursions, dict(margin_ns=margin, baseline_step_ns=step_base, rejected=rejected,
                                baseline_samples=len(self.steps), provisional=len(self.steps) < WINDOW)


def overlapping_hits(grouped, disjoint):
    windows = {}
    for comm, hits in grouped.items():
        starts, max_ends = [], []
        for hit in sorted(hits, key=lambda h: h.crossing[1]):
            starts.append(hit.crossing[1])
            max_ends.append(max(hit.end_lower_ns, max_ends[-1]) if max_ends else hit.end_lower_ns)
        windows[comm] = starts, max_ends

    involved = set()
    for comm, hits in grouped.items():
        peers = [windows[name] for name in disjoint[comm] if name in windows]
        for hit in hits:
            for starts, max_ends in peers:
                index = bisect_left(starts, hit.end_lower_ns)
                if index and max_ends[index - 1] > hit.crossing[1]:
                    involved.add(hit)
                    break
    return involved


class FastScopeStream(ScopeStream):
    backend = "python"
    history_type = BatchHistory

    def configure(self, layouts, hosts, coordinates=None):
        super().configure(layouts, hosts, coordinates)
        self.cross = {name: d for name, d in self.catalog.items() if len(d.hosts) >= 2}
        self.disjoint = {
            key: [peer for peer, other in self.cross.items() if domain.ranks.isdisjoint(other.ranks)]
            for key, domain in self.cross.items()
        }
        self.requires_overlap = len({d.ranks for d in self.cross.values()}) > 1
        self.local = len({host for d in self.catalog.values() for host in d.hosts}) == 1
        self.last_excursions = None
        self.last_incident = None
        self.key_ids = {}
        self.keys = []

    def build_samples(self, rounds, step):
        prepared = PreparedSamples(min(self.floors), self.key_ids, self.keys)
        observed_samples(rounds, self.hosts, self.timeline, emit=prepared.add)
        prepared.prepare(self.coordinates)
        return prepared

    def incident(self, events):
        if events is self.last_excursions:
            return self.last_incident
        self.last_incident = self._incident(events)
        self.last_excursions = events
        return self.last_incident

    def _incident(self, events):
        if not self.cross and not self.local:
            return None
        grouped = defaultdict(list)
        for event in events:
            if (event.sample.kind == "Collective" and (not self.cross or event.sample.comm in self.cross)
                    and event.bounds is not None):
                hit = self.hit(event)
                if hit.crossing[0] <= hit.crossing[1] < hit.end_lower_ns:
                    grouped[hit.communicator].append(hit)
        hits = (overlapping_hits(grouped, self.disjoint) if self.requires_overlap
                else {hit for values in grouped.values() for hit in values})
        if not hits:
            return None
        comms = tuple(sorted({h.communicator for h in hits}))
        hosts = tuple(sorted({host for name in comms for host in self.catalog[name].hosts}))
        families = tuple(sorted({self.catalog[h.communicator].family(h.signature) for h in hits}, key=repr))
        onset = min(h.crossing[0] for h in hits), min(h.crossing[1] for h in hits)
        return Incident(onset, comms, "Inter-Host" if self.cross else "Intra-Host", hosts, families, frozenset(hits))
