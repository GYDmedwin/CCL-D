"""Rank-local host intervals for overlapping communication diagnoses."""
from __future__ import annotations

from collections import deque
from statistics import median
from typing import NamedTuple

if __package__:
    from .clock_bounds import ClockBounds
else:
    from clock_bounds import ClockBounds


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


def late_entry_set(states, durations, hosts, base_ms, slow_threshold, *, allow_single=False):
    """Test for multiple late entrants in *one* collective.

    A short duration alone can mean early completion. Require the long-lived
    peers on each entrant's host to have been waiting before its entry.
    An early peer must observe release within the normal service envelope. Never compare host clocks.
    Return (possible cohort, evidence status, minimum local separation in ms).
    """
    envelope = base_ms * (1 + slow_threshold)
    short = sorted(r for r, d in durations.items() if 0 < d <= envelope)
    waiting = [r for r, d in durations.items() if d > envelope]
    if len(short) < (1 if allow_single else 2) or not waiting or len(short) + len(waiting) != len(durations):
        return (), None, None
    if (min(durations[r] for r in waiting) - max(durations[r] for r in short)
            <= base_ms * slow_threshold):
        # An isolated late completion can leave many apparently short
        # participants. It supplies no evidence for naming the minimum.
        return short, 'ambiguous_duration_split', None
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


def release_anchor(op, states, hosts):
    """A completed, nonempty AllReduce spans a common instant on all participants.

    Keep only per-rank intervals, never the full channel payload. The caller
    checks collective kind, complete membership, signature and service time.
    """
    intervals = {}
    for r, e in states.items():
        a, b = e.get('start_mono_ns'), e.get('mono_ns')
        if (not hosts.get(r) or e.get('event') != 'complete' or e.get('op_count') != op
                or type(a) is not int or type(b) is not int or not 0 <= a < b
                or b - a != e.get('duration_ns') or e.get('coverage') in
                ('completion_only', 'plan_completion_only')):
            return None
        intervals[r] = a, b, hosts[r]
    return op, intervals


def bracket_late_entries(states, hosts, cohort, anchors, base_ms, slow_threshold):
    """Bound admission order using *local elapsed times* since prior AllReduces.

    For common instant t of an earlier collective [a_r,b_r] on rank r,
    entry_r - t is in [entry_r-b_r, entry_r-a_r], up to drift. Compare
    conservative bounds, never raw timestamps across hosts. Require two
    prior intervals, a common overlap and prompt release of a waiting peer.
    """
    if len(anchors) < 2:
        return None
    short = set(cohort)
    waiting = states.keys() - short
    if not short or not waiting:
        return None
    evidence = []
    for previous, anchor in anchors:
        if anchor.keys() != states.keys():
            return None
        lower, upper, end_upper = {}, {}, {}
        for rank, event in states.items():
            a, b, host = anchor[rank]
            start, end = event['start_mono_ns'], event['mono_ns']
            if (event.get('op_count', 0) <= previous or start < b
                    or hosts.get(rank) != host or end < start):
                return None
            age = end - a
            pad = (age + ClockBounds.DRIFT_DIVISOR - 1) // ClockBounds.DRIFT_DIVISOR
            lower[rank], upper[rank] = start - b - pad, start - a + pad
            end_upper[rank] = end - a + pad
        if max(lower.values()) > min(end_upper.values()):
            return None
        earliest = min(lower[r] for r in short)
        gap = earliest - max(upper[r] for r in waiting)
        if gap <= 0:
            return None
        release = min(end_upper[r] for r in waiting) - earliest
        if (gap > base_ms * slow_threshold * 1e6
                and 0 <= release <= base_ms * (1 + slow_threshold) * 1e6):
            evidence.append((previous, gap))
    if len({op for op, _ in evidence}) < 2:
        return None
    return min(gap for _, gap in evidence) / 1e6


class IdleEntry:
    """Bound late admission when queued collectives dominate the service baseline.

    'Idle' refers only to the previous operation of this communicator.
    Require every participant to have observed its completion before entering
    the next operation. Never treat an unknown predecessor as an idle queue.
    """
    def __init__(self):
        self.previous = None
        self.values = deque(maxlen=31)
        self.anchors = deque(maxlen=3)

    def observe_local(self, current, states, hosts, previous, source, cfg):
        """Learn a service envelope only after the whole local queue drained."""
        if previous is None or previous.keys() != states.keys():
            return None
        starts = [start for start, _, _ in current[1].values()]
        preceding = [end for _, end in previous.values()]
        if any(type(end) is not int for end in preceding) or max(preceding) > min(starts):
            return None
        longest = max(row['duration_ns'] for row in states.values()) / 1e6
        reference = median(self.values) if len(self.values) >= 5 else None
        if reference is None or longest <= reference * (1 + cfg.slow_threshold):
            self.values.append(longest)
            return None
        # All members must have time to complete after the last admission.
        # A long independent communication tail cannot establish pure S1.
        tail = max(row['mono_ns'] for row in states.values()) - max(starts)
        if source != 'dynamic' or tail > reference * (1 + cfg.slow_threshold) * 1e6:
            return None
        cohort = fresh_cohort(states, hosts, previous, reference, cfg)
        return (reference, cohort) if cohort is not None else None

    def observe(self, now, states, hosts, base, source, cfg):
        op = now[0]
        prev, self.previous = self.previous, now
        if (prev is None or prev[0] != op - 1
                or prev[1].keys() != states.keys()):
            return None
        for r, (a, _, host) in now[1].items():
            if prev[1][r][2] != host or a < prev[1][r][1]:
                return None
        times = {r: (b - a) / 1e6 for r, (a, b, _) in now[1].items()}
        hi, lo = max(times.values()), min(times.values())
        ref = median(self.values) if len(self.values) >= 5 else None
        scale = 1 + cfg.slow_threshold
        if ref is None or hi <= ref * scale:
            self.values.append(hi)
            if hi - lo <= lo * cfg.slow_threshold:
                self.anchors.append(now)
            return None
        # Do not lower the ordinary communication slowdown threshold. This
        # secondary path requires independent proof of late admission.
        if source != 'dynamic' or hi > base * scale or (hi - lo) <= cfg.beta * (hi - ref):
            return None
        short = sorted(r for r, t in times.items() if t <= ref * scale)
        waiting = states.keys() - set(short)
        if (not short or not waiting or min(times[r] for r in waiting)
                - max(times[r] for r in short) <= ref * cfg.slow_threshold):
            return None
        anchors = tuple(self.anchors)
        gap = bracket_late_entries(states, hosts, short, anchors, ref, cfg.slow_threshold)
        if gap is not None:
            return ref, short, gap, anchors
        return None


def fresh_arrivals(states, hosts, previous):
    """Bound fresh local admission skew by idle time after the preceding call.

    Compare clocks only within a host. Every host needs a witness. If a host
    has no overlapping waiter or the preceding frontier is incomplete, the
    absence of a late entrant cannot be established.
    """
    if not previous or previous.keys() != states.keys():
        return None
    by_host = {}
    for r, e in states.items():
        prior_start, prior = previous[r]
        start, end = e.get('start_mono_ns'), e.get('mono_ns')
        host = hosts.get(r)
        if (not isinstance(host, str) or not host or
                any(type(t) is not int or t < 0 for t in (prior_start, prior, start, end)) or prior_start > prior or
                end - start != e.get('duration_ns') or start > end):
            return None
        by_host.setdefault(host, []).append((start, r))
    fresh = {}
    for peers in by_host.values():
        if len(peers) < 2:
            return None
        start, r = max(peers)
        if any(states[j]['mono_ns'] < start for _, j in peers):
            return None
        second = max(t for t, j in peers if j != r)
        fresh[r] = max(0, start - max(second, previous[r][1])) / 1e6
    return fresh


def fresh_cohort(states, hosts, previous, base, cfg):
    """Verify a late cohort and bound the portion after its preceding calls."""
    if not previous or previous.keys() != states.keys() or base <= 0:
        return None
    durations = {rank: event['duration_ns'] / 1e6 for rank, event in states.items()}
    shortest, longest = min(durations.values()), max(durations.values())
    if longest <= base * (1 + cfg.slow_threshold) or longest - shortest <= cfg.beta * (longest - base):
        return None
    # The fresh path also checks the entrant's predecessor and requires
    # independent confirmations. A singleton can use the same local
    # admission and release evidence as a cohort.
    ranks, status, _ = late_entry_set(states, durations, hosts, base, cfg.slow_threshold, allow_single=True)
    if status != 'verified_local_entry':
        return None

    entrants = set(ranks)
    waiting_start = {}
    for rank, event in states.items():
        if rank not in entrants:
            host = hosts[rank]
            waiting_start[host] = max(waiting_start.get(host, 0), event['start_mono_ns'])
    gaps = []
    for rank in ranks:
        prior_start, prior_end = previous[rank]
        if type(prior_start) is not int or type(prior_end) is not int or not 0 <= prior_start <= prior_end:
            return None
        # Both timestamps are in the entrant's clock domain. Prior completion
        # clips any inherited waiting, including when it overlapped this call.
        ready = max(prior_end, waiting_start[hosts[rank]])
        gaps.append(states[rank]['start_mono_ns'] - ready)
    gap_ms = min(gaps) / 1e6
    return (tuple(ranks), gap_ms) if gap_ms > base * cfg.slow_threshold else None


class AdmissionSupport:
    """Count independently witnessed late admissions in a live baseline horizon."""
    def __init__(self):
        self.last = None
        self.count = 0
        self.operations = deque(maxlen=16)

    def reset(self):
        self.last = None
        self.count = 0
        self.operations.clear()

    def observe(self, ranks, op, when, horizon_ns):
        if self.last:
            prior_ranks, prior_op, prior_time = self.last
            if ranks != prior_ranks or op <= prior_op or not 0 < when - prior_time <= horizon_ns:
                self.count = 0
                self.operations.clear()
        self.last = ranks, op, when
        self.operations.append(op)
        self.count += 1
        return self.count


def vote_horizon_ns(cfg):
    # Winners in adjacent windows can be almost two windows apart.
    # A timeout shorter than that must not make confirmation impossible.
    return min(cfg.baseline_s, max(2 * cfg.window_s, cfg.hang_s)) * 1e9


class WindowSupport:
    """A vote is one operation per distinct analysis window, never a poll.

    The previous vote must still be in the live baseline horizon. Use only
    rank 0's local clock, including when successive calls use different hosts.
    """
    def __init__(self):
        self.last = None
        self.count = 0
        self.operations = deque(maxlen=16)

    def reset(self):
        self.last = None
        self.count = 0
        self.operations.clear()

    def add(self, key, op, window, now, cfg):
        if self.last:
            old, prev_op, prev_window, start = self.last
            if (old != key or op <= prev_op or window <= prev_window or
                    not 0 < now - start <= vote_horizon_ns(cfg)):
                self.reset()
        self.last = key, op, window, now
        self.operations.append(op)
        self.count += 1
        return self.count

class EntrySkew:
    """Retain repeated local delays below the configured whole-call gate.

    A confirmed S1 still requires the operator's duration gate. Compare a
    candidate with *its own* host peers, then require a matching duration
    split over the complete group and ordinary service after admission.
    """
    def __init__(self):
        self.reference = deque(maxlen=31)
        self.votes = AdmissionSupport()

    def observe(self, states, previous, hosts, base, cfg, op, warm):
        gaps = fresh_arrivals(states, hosts, previous)
        if not gaps:
            return
        rank = max(gaps, key=gaps.get)
        fresh = gaps[rank]
        durations = {r: e['duration_ns'] / 1e6 for r, e in states.items()}
        hi = max(durations.values())
        if not warm or hi <= base:
            self.reference.append(fresh)
            self.votes.reset()
            return
        # The operation baseline must already be warm. Its calibration
        # length can exceed the separate, bounded local reference.
        need = min(self.reference.maxlen, max(2, cfg.baseline_rounds))
        if len(self.reference) < need or hi > (1 + cfg.slow_threshold) * base:
            return
        level = median(self.reference)
        limit = max(base, level * (1 + cfg.slow_threshold))
        if (fresh <= limit or durations[rank] > base
                or any(g > limit for r, g in gaps.items() if r != rank)
                or any(d - durations[rank] <= base for r, d in durations.items() if r != rank)):
            return
        if self.votes.last and self.votes.last[1] != op - 1:
            self.votes.reset()
        count = self.votes.observe((rank,), op, states[0]['mono_ns'], vote_horizon_ns(cfg))
        if count == cfg.repeats:
            return dict(kind='detected', roots=[], candidate_kind='S1', compute_candidates=[rank],
                        evidence_scope='local_admission_skew', detections=count,
                        entry_gap_ms=fresh, entry_baseline_ms=level, entry_limit_ms=limit,
                        t_base_ms=base, t_max_ms=hi, t_min_ms=durations[rank],
                        supporting_ops=list(self.votes.operations),
                        reason='repeated fresh arrival skew below the configured operation threshold')
