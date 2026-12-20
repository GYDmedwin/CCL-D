"""TCP evidence must age with the operation, independently of decoder lag."""
import unittest

from ccld.analyzer.ccld_analyze import Config
from ccld.analyzer.clock_bounds import ClockBounds, LiveClockBounds
from ccld.analyzer.live import LiveAnalysis
from ccld.tools.live_transport import ClockSample


MS = 1_000_000
T = 60_000 * MS


def add(clocks, ms, lo=10, hi=15, endpoint='node-a', epoch=b'a'):
    clocks.add(endpoint, ClockSample('a', epoch, T + ms * MS, lo, hi))


class TestLiveClockHistory(unittest.TestCase):
    def test_flat_only_and_reader_six_seconds_late(self):
        cfg = Config(ring_wait_phases=True)
        clocks = LiveAnalysis(cfg, self.fail).clocks
        self.assertIsInstance(clocks, LiveClockBounds)
        short = ClockBounds()
        for ms in range(-2000, 6100, 100):
            add(clocks, ms)
            add(short, ms)
        self.assertEqual(len(short.samples['a']), 16)
        self.assertIsNone(short.offset('a', T, T + 20 * MS))
        self.assertEqual(clocks.offset('a', T, T + 20 * MS), (10 - 20_000, 15 + 20_000))

    def test_cold_start_and_long_operation(self):
        clocks = LiveClockBounds()
        add(clocks, 100)
        self.assertEqual(clocks.offset('a', T, T + 20 * MS), (10 - 100_000, 15 + 100_000))
        # Neither an entry nor a completion sample alone covers this interval.
        add(clocks, 2000)
        add(clocks, 4000)
        self.assertEqual(clocks.offset('a', T, T + 4000 * MS), (10 - 2_000_000, 15 + 2_000_000))
        self.assertIsNone(clocks.offset('a', T, T + 4000 * MS + 1))
        self.assertIsNone(clocks.offset('a', T, T - 1))

    def test_both_endpoints_and_age_limit(self):
        for ms in (-2000, 2020):
            clocks = LiveClockBounds()
            add(clocks, ms)
            self.assertIsNone(clocks.offset('a', T, T + 20 * MS))
        for ms in (-1980, 2000):
            clocks = LiveClockBounds()
            add(clocks, ms)
            self.assertIsNotNone(clocks.offset('a', T, T + 20 * MS))

    def test_conflicting_sample_not_hidden_by_later_window(self):
        clocks = LiveClockBounds()
        add(clocks, -1500, 9 * MS, 10 * MS)
        for ms in range(-1400, 3500, 100):
            add(clocks, ms)
        self.assertIsNone(clocks.offset('a', T, T + 20 * MS))

    def test_retention_bound_and_partial_eviction(self):
        clocks = LiveClockBounds()
        for i in range(clocks.HISTORY + 1):
            add(clocks, i * 100)
        self.assertEqual(len(clocks.samples['a']), clocks.HISTORY)
        self.assertIsNone(clocks.offset('a', T, T + 20 * MS))
        self.assertIsNotNone(clocks.offset('a', T + 3000 * MS, T + 3010 * MS))

    def test_ambiguous_sources_and_clock_reversal_stay_quarantined(self):
        for kwargs in ({'endpoint': 'other'}, {'epoch': b'b'}, {'ms': -1}, {'lo': 20, 'hi': 10}):
            clocks = LiveClockBounds()
            add(clocks, 0)
            add(clocks, **{'ms': 1, **kwargs})
            add(clocks, 2)
            self.assertIsNone(clocks.offset('a', T, T + 20 * MS))
