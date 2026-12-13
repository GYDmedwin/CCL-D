"""Bounded timing profiles. No rank labels or injected schedule are inputs."""
from collections import OrderedDict, deque
from statistics import median

MS = 1_000_000


class WaitProfiles:
    """Calibrate candidate ages from closed operations in the observer clock.

    Never mix communication domains, PP directions or different message sizes.
    The minimum is an evidence acquisition budget, not a stall classification.
    Values are computed once per small batch, never on each poll.
    """
    def __init__(self, capacity=2048, warmup=6, history=31):
        if capacity < 1 or not 3 <= warmup <= history:
            raise ValueError("invalid timing profile capacity")
        self.capacity, self.warmup, self.history = capacity, warmup, history
        self.profiles = OrderedDict()
        self.periods = deque(maxlen=15)
        self.previous = None
        self.period = 30 * MS

    def tick(self, now):
        last, self.previous = self.previous, now
        if last is not None and now > last:
            self.periods.append(now - last)
            if len(self.periods) >= 4:
                self.period = int(median(self.periods))

    def learn(self, key, duration):
        if duration < 0:
            return
        row = self.profiles.get(key)
        if row is None:
            if len(self.profiles) >= self.capacity:
                self.profiles.popitem(last=False)
            row = self.profiles[key] = [deque(maxlen=self.history), 0, 0]
        self.profiles.move_to_end(key)
        values = row[0]
        values.append(duration)
        row[2] += 1
        if len(values) < self.warmup or (len(values) > self.warmup and row[2] % 4):
            return
        center = median(values)
        mad = median(abs(v - center) for v in values)
        # Do not let an isolated stall in a short startup prefix set the gate.
        upper = sorted(values)[int(.9 * (len(values) - 1))]
        row[1] = int(max(upper, center + max(center / 4, 4 * 1.4826 * mad)))

    def age(self, key, cold, minimum):
        row = self.profiles.get(key)
        if row is None or len(row[0]) < self.warmup:
            return cold
        # Two extra polls for arrival jitter. Never shorten the evidence budget.
        return max(minimum, row[1] + 2 * self.period, 4 * self.period)


class RollingTimes:
    """Score with the previous reference, update for the next operation only."""
    def __init__(self, window=31):
        self.values = deque(maxlen=window)
        self.peak = self.fast = None
        self.accepted = 0

    def feed(self, high, low, seed, fast_seed, multiplier):
        base = self.peak if self.peak is not None else seed
        fast = self.fast if self.fast is not None else fast_seed
        if (0 < low <= high <= base * multiplier
                and (not fast or low <= fast * multiplier)):
            self.values.append((high, low))
            self.accepted += 1
            if len(self.values) >= 5 and (self.accepted == 5 or not self.accepted % 4):
                self.peak = median(t[0] for t in self.values)
                self.fast = median(t[1] for t in self.values)
        return base, fast
