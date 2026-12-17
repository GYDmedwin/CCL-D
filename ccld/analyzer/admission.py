"""Rank-local host intervals for overlapping communication diagnoses."""
from __future__ import annotations

from collections import deque
from statistics import median
from typing import NamedTuple


class AdmissionEvidence(NamedTuple):
    spread_ns: float
    delayed_rank: int | None
    confirmed_rank: int | None
    max_excess_ns: float


class RankAdmission:
    """Compare consecutive admission intervals with their own rank baselines."""
    MIN_BASELINE = 3
    BASELINE_LIMIT = 8
    MIN_EXCESS_NS = 3_000_000
    MIN_SEPARATION_NS = 1_000_000

    def __init__(self):
        self.previous = None
        self.samples = []
        self.baseline = None
        self.votes = deque(maxlen=5)

    def observe(self, operation, states, baseline_ready):
        if len(states) < 2:
            return None
        previous = self.previous
        self.previous = operation, {rank: event['mono_ns'] for rank, event in states.items()}
        if previous is None or previous[0] != operation - 1 or previous[1].keys() != states.keys():
            self.votes.clear()
            return None
        gaps = {}
        for rank, event in states.items():
            start = event.get('start_mono_ns')
            if type(start) is not int or start < previous[1][rank]:
                self.votes.clear()
                return None
            gaps[rank] = start - previous[1][rank]
        if not baseline_ready:
            if len(self.samples) < self.BASELINE_LIMIT:
                self.samples.append(gaps)
            return None
        if self.baseline is None:
            if len(self.samples) < self.MIN_BASELINE:
                return None
            self.baseline = {rank: median(row[rank] for row in self.samples) for rank in gaps}
            self.samples.clear()
        excess = sorted(((gap - self.baseline[rank], rank) for rank, gap in gaps.items()), reverse=True)
        (largest, rank), (second, _) = excess[:2]
        delayed = rank if largest >= self.MIN_EXCESS_NS and largest - max(second, 0) >= self.MIN_SEPARATION_NS else None
        self.votes.append(delayed)
        confirmed = delayed if delayed is not None and self.votes.count(delayed) >= 3 else None
        return AdmissionEvidence(largest - excess[-1][0], delayed, confirmed, largest)


def late_entry_set(states, durations, hosts, base_ms, slow_threshold):
    """Test for multiple late entrants in *one* Ring collective.

    A short duration alone can mean early completion. Require the long-lived
    peers on each entrant's host to have been waiting before its entry.
    An early peer must observe release within the normal service envelope. Never compare host clocks.
    Return (possible cohort, evidence status, minimum local separation in ms).
    """
    envelope = base_ms * (1 + slow_threshold)
    short = sorted(r for r, d in durations.items() if 0 < d <= envelope)
    waiting = [r for r, d in durations.items() if d > envelope]
    if (len(short) < 2 or not waiting or len(short) + len(waiting) != len(durations)
            or min(durations[r] for r in waiting) - max(durations[r] for r in short)
            <= base_ms * slow_threshold):
        return (), None, None
    local = {}
    for rank in durations:
        host = hosts.get(rank)
        event = states[rank]
        start, end = event.get('start_mono_ns'), event.get('mono_ns')
        if (not isinstance(host, str) or not host or type(start) is not int or type(end) is not int
                or start < 0 or end - start != event['duration_ns']):
            return short, 'missing_entry_evidence', None
        local.setdefault(host, []).append(rank)
    early = set(waiting)
    separation = None
    for ranks in local.values():
        observers = [r for r in ranks if r in early]
        entrants = [r for r in ranks if r not in early]
        if not entrants:
            continue
        if not observers:
            return short, 'no_local_observer', None
        starts = [states[r]['start_mono_ns'] for r in ranks]
        ends = [states[r]['mono_ns'] for r in ranks]
        gap = (min(states[r]['start_mono_ns'] for r in entrants)
               - max(states[r]['start_mono_ns'] for r in observers))
        # One peer finishing later (e.g. delayed host callback) does not
        # invalidate a positive release witness from another waiting peer.
        release = min(states[r]['mono_ns'] for r in observers)
        if (gap <= base_ms * slow_threshold * 1e6 or max(starts) > min(ends)
                or release - max(starts) > envelope * 1e6):
            return short, 'inconsistent_entry_or_completion', None
        separation = gap if separation is None else min(separation, gap)
    return short, 'verified_local_entry', separation / 1e6
