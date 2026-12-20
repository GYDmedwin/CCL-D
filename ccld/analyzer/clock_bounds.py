"""Clock translation bounds for phase comparisons across training nodes."""
from bisect import bisect_left, bisect_right
from collections import deque
from operator import attrgetter


_agent_time = attrgetter('agent_ns')


class ClockBounds:
    HISTORY = 16
    MAX_AGE_NS = 2_000_000_000
    # Allow for relative monotonic-clock drift, including ordinary clock slewing.
    DRIFT_DIVISOR = 1000

    def __init__(self):
        self.samples = {}
        self.endpoints = {}

    def add(self, endpoint, sample):
        binding = self.endpoints.setdefault(sample.host, (endpoint, sample.epoch))
        if binding != (endpoint, sample.epoch):
            # Two agents claiming the same host, or an epoch change, cannot
            # provide an unambiguous clock for buffered records.
            self.samples.pop(sample.host, None)
            self.endpoints[sample.host] = None
            return
        self.samples.setdefault(sample.host, deque(maxlen=self.HISTORY)).append(sample)

    def offset(self, host, start, end):
        """Bound the clock offset throughout one round on a given host."""
        return self._intersection(self.samples.get(host, ()), start, end)

    def _intersection(self, samples, start, end):
        lower = upper = None
        for sample in samples:
            age = max(abs(start - sample.agent_ns), abs(end - sample.agent_ns))
            if age <= self.MAX_AGE_NS:
                pad = (age + self.DRIFT_DIVISOR - 1) // self.DRIFT_DIVISOR
                lo, hi = sample.lower_ns - pad, sample.upper_ns + pad
                lower = lo if lower is None else max(lower, lo)
                upper = hi if upper is None else min(upper, hi)
                if lower > upper:
                    return None
        return (lower, upper) if lower is not None else None


class LiveClockBounds(ClockBounds):
    """Keep local calibration history when TCP decode or attribution lags.

    At the 100 ms sampler cadence this retains about 51 s of observations.
    This is a storage budget, never a license to extrapolate further. The
    hierarchical exchange still uses the small ClockBounds snapshot.
    """
    HISTORY = 512

    def __init__(self):
        super().__init__()
        self.evicted_through = {}

    def add(self, endpoint, sample):
        host = sample.host
        history = self.samples.get(host)
        # A single sampler per endpoint issues sequential requests. A clock
        # reversal would make both the time index and past bounds ambiguous.
        if sample.lower_ns > sample.upper_ns or (history and sample.agent_ns <= history[-1].agent_ns):
            self.samples.pop(host, None)
            self.endpoints[host] = None
            return
        if history and len(history) == history.maxlen:
            self.evicted_through[host] = history[0].agent_ns
        super().add(endpoint, sample)

    def offset(self, host, start, end):
        history = self.samples.get(host)
        if not history or end < start:
            return None
        # A sample is usable only when *both* ends of the operation are
        # within the drift horizon. Include in-flight and just-after samples
        # for long operations and for ranks that predate the first exchange.
        left, right = end - self.MAX_AGE_NS, start + self.MAX_AGE_NS
        evicted = self.evicted_through.get(host)
        if left > right or (evicted is not None and evicted >= left):
            # A missing bound could have contradicted the surviving samples.
            return None
        first = bisect_left(history, left, key=_agent_time)
        stop = bisect_right(history, right, lo=first, key=_agent_time)
        return self._intersection((history[i] for i in range(first, stop)), start, end)


def rank_clock_shifts(states, hosts, anchor, clocks):
    """Bound each clock's offset relative to the anchor rank's clock."""
    if len(states) < 3 or anchor not in states:
        return None
    if any(type(e.get('start_mono_ns')) is not int or e['mono_ns'] < e['start_mono_ns']
           or not hosts.get(r) for r, e in states.items()):
        return None
    by_host = {}
    for rank, event in states.items():
        host = hosts[rank]
        start, end = event['start_mono_ns'], event['mono_ns']
        if host in by_host:
            old_start, old_end = by_host[host]
            start, end = min(start, old_start), max(end, old_end)
        by_host[host] = (start, end)
    offsets = {host: clocks.offset(host, start, end) for host, (start, end) in by_host.items()}
    if any(offset is None for offset in offsets.values()):
        return None

    anchor_host = hosts[anchor]
    anchor_lo, anchor_hi = offsets[anchor_host]
    shifts = {}
    for rank in states:
        if hosts[rank] == anchor_host:
            shifts[rank] = (0, 0)
        else:
            lo, hi = offsets[hosts[rank]]
            shifts[rank] = (lo - anchor_hi, hi - anchor_lo)
    return shifts


def bracket_peer_waits(states, snapshots, shifts, ready, window_ns):
    """Bracket the all-rank admission interval with sample times outside it."""
    ready_lo, ready_hi = ready
    samples = {}
    for rank, final in states.items():
        shift_lo, shift_hi = shifts[rank]
        start = final['start_mono_ns']
        if start + shift_lo == ready_hi:
            # This rank is definitely last and its counters start at zero.
            continue
        before, after = None, None
        for event in (*snapshots.get(rank, ()), final):
            if event.get('start_mono_ns') != start:
                continue
            when = event['mono_ns']
            lo, hi = when + shift_lo, when + shift_hi
            if ready_hi - window_ns <= lo and hi <= ready_lo and (before is None or when > before['mono_ns']):
                before = event
            if ready_hi <= lo and hi <= ready_lo + window_ns and (after is None or when < after['mono_ns']):
                after = event
        # Zero counters at admission are a valid earlier bound for a rank
        # whose entry might itself lie inside the common ready interval.
        if after is None or (before is None and start + shift_lo < ready_hi - window_ns):
            return None
        samples[rank] = before, after
    return samples
