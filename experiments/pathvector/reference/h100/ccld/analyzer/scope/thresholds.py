"""Adaptive phase limits and the consecutive-step alert rule."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Threshold:
    floor_ns: int
    relative_percent: int
    mad_multiplier: int
    relative_step_cap_ns: int

    def margin(self, baseline_step_ns):
        step = min(baseline_step_ns, self.relative_step_cap_ns)
        return max(self.floor_ns, step * self.relative_percent // 100)


MID = Threshold(20_000_000, 10, 6, 750_000_000)
HIGH = Threshold(50_000_000, 20, 8, 750_000_000)
PERSISTENCE = 3


class Persistence:
    def __init__(self, consecutive=PERSISTENCE):
        if consecutive < 2:
            raise ValueError("persistence needs at least two consecutive steps")
        self.consecutive = consecutive
        self.previous = {}

    def observe(self, step, key, crossing_ns):
        self.previous = {k: value for k, value in self.previous.items() if value[0] >= step - 1}
        last, first, first_crossing = self.previous.get(key, (0, step, crossing_ns))
        if last != step - 1:
            first, first_crossing = step, crossing_ns
        self.previous[key] = step, first, first_crossing
        return first, first_crossing, step - first + 1 == self.consecutive

    def report(self):
        return dict(mid=asdict(MID), high=asdict(HIGH), consecutive_steps=self.consecutive)
