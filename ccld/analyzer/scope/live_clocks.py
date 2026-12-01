"""Keep clock-bounded node wakeup samples in the experimental analyzer."""

from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from itertools import islice
from operator import attrgetter
from statistics import median

from ccld.analyzer.clock_bounds import ClockBounds
from .physical_scope_funnel import WAKEUP_JITTER_LIMIT_NS


AGENT_TIME = attrgetter("agent_ns")


class HeartbeatClocks(ClockBounds):
    sample_single_node = True

    def __init__(self):
        super().__init__()
        self.wakeups = defaultdict(lambda: deque(maxlen=512))
        self.first_sequence = {}
        self.last_sequence = {}
        self.lost_samples = defaultdict(int)
        self.jitter = defaultdict(lambda: deque(maxlen=8192))
        self.sample_count = defaultdict(int)
        self.cpu = {}

    def add(self, endpoint, sample):
        self.samples.setdefault(sample.host, deque(maxlen=512))
        super().add(endpoint, sample)
        if self.endpoints.get(sample.host) != (endpoint, sample.epoch):
            self.wakeups.pop(sample.host, None)
            return
        last = self.last_sequence.get(sample.host, 0)
        for item in getattr(sample, "wakeups", ()):
            if item.sequence <= last:
                continue
            self.first_sequence.setdefault(sample.host, item.sequence)
            self.lost_samples[sample.host] += item.sequence - last - 1
            self.wakeups[sample.host].append(item)
            self.jitter[sample.host].append(item.jitter_ns)
            start, first_cpu, _, _ = self.cpu.get(sample.host, (item.start_ns, 0, 0, 0))
            if last == 0 and item.sequence > 1:
                start, first_cpu = item.end_ns, item.heartbeat_cpu_ns
            self.cpu[sample.host] = start, first_cpu, item.end_ns, item.heartbeat_cpu_ns
            self.sample_count[sample.host] += 1
            last = item.sequence
        self.last_sequence[sample.host] = last

    def bracket(self, host, onset):
        """Require full coverage by one interval or adjacent healthy intervals."""
        if self.endpoints.get(host) is None:
            return None
        previous = None
        for item in self.wakeups.get(host, ()):
            shift = self.offset(host, item.start_ns, item.end_ns)
            if shift is None:
                previous = None
                continue
            lo = item.start_ns + shift[1]
            hi = item.end_ns + shift[0]
            if lo <= onset[0] and onset[1] <= hi:
                return self.evidence(item)
            if previous is not None:
                start, older = previous
                if (older.sequence + 1 == item.sequence and older.end_ns == item.start_ns
                        and start <= onset[0] <= onset[1] <= hi
                        and max(older.jitter_ns, item.jitter_ns) <= WAKEUP_JITTER_LIMIT_NS):
                    chosen = max((older, item), key=lambda sample: sample.jitter_ns)
                    return dict(self.evidence(chosen), interval_sequences=(older.sequence, item.sequence))
            if lo > onset[1]:
                break
            previous = lo, item
        return None

    @staticmethod
    def evidence(sample):
        span = sample.end_ns - sample.start_ns
        return dict(sequence=sample.sequence, source_interval_ns=(sample.start_ns, sample.end_ns),
                    jitter_ns=sample.jitter_ns, agent_cpu_ns=sample.process_cpu_ns,
                    agent_cpu_pct=100 * sample.process_cpu_ns / span)

    def report(self):
        result = {}
        for host, values in self.jitter.items():
            ordered = sorted(values)
            start, initial_cpu, end, cpu = self.cpu[host]
            low = [j for j in ordered if j <= WAKEUP_JITTER_LIMIT_NS]
            result[host] = dict(
                samples=self.sample_count[host], jitter_window_samples=len(ordered),
                p50_jitter_ns=median(ordered),
                p95_jitter_ns=ordered[(95 * len(ordered) + 99) // 100 - 1],
                max_jitter_ns=ordered[-1], delay_samples=len(ordered) - len(low),
                max_below_l2_ns=low[-1] if low else None,
                missed_samples=self.lost_samples[host],
                missed_before_first=self.first_sequence[host] - 1, cpu_ns=cpu - initial_cpu,
                timer_cpu_pct=100 * (cpu - initial_cpu) / (end - start) if end > start else None,
            )
        return result


class IndexedHeartbeatClocks(HeartbeatClocks):
    def __init__(self):
        super().__init__()
        self.address_hosts = {}

    def host_for(self, name):
        return self.address_hosts.get(name, name)

    def bracket(self, host, onset):
        return super().bracket(self.host_for(host), onset)

    def offset(self, host, start, end):
        history = self.samples.get(self.host_for(host))
        if not history:
            return None
        if end < start:
            start, end = end, start
        left = bisect_left(history, end - self.MAX_AGE_NS, key=AGENT_TIME)
        right = bisect_right(history, start + self.MAX_AGE_NS, key=AGENT_TIME)
        if left >= right:
            return None
        middle = (start + end) // 2
        divisor = self.DRIFT_DIVISOR
        lower, upper = float("-inf"), float("inf")
        for sample in islice(history, left, right):
            stamp = sample.agent_ns
            age = end - stamp if stamp <= middle else stamp - start
            pad = (age + divisor - 1) // divisor
            lo, hi = sample.lower_ns - pad, sample.upper_ns + pad
            lower = lo if lo > lower else lower
            upper = hi if hi < upper else upper
        if lower <= upper:
            return lower, upper
        return None
