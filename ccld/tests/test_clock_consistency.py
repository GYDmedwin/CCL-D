"""A narrow calibration must agree with every collective rendezvous."""
import unittest

from ccld.analyzer.clock_bounds import ClockBounds
from ccld.analyzer.ring_roles import entry_bounds, _joint_ready
from ccld.tools.live_transport import ClockSample


MS = 1_000_000
HOSTS = {r: "abc"[r // 2] for r in range(6)}


def fixture():
    anchors = []
    for op, t in enumerate((0, 12, 24), start=1):
        # Host a spans both peers individually, even with opposite shifts.
        group = {r: ((t + (0 if h == "a" else 4)) * MS,
                     (t + (10 if h == "a" else 5)) * MS, h)
                 for r, h in HOSTS.items()}
        anchors.append((op, group))
    previous = {r: mark[:2] for r, mark in anchors[-1][1].items()}
    states = {}
    for r, host in HOSTS.items():
        start = dict(a=50, b=48, c=52)[host] * MS
        states[r] = dict(op_count=4, start_mono_ns=start,
                         mono_ns=start + 20 * MS, duration_ns=20 * MS)
    return states, HOSTS, previous, anchors


def calibration(offsets):
    clocks = ClockBounds()
    for h, delta in offsets.items():
        clocks.add(h, ClockSample(h, b"test", 46 * MS, delta, delta))
    return clocks


class ClockConsistency(unittest.TestCase):
    def test_pairwise_against_reference_does_not_certify_all_hosts(self):
        args = fixture()
        # Bad calibration makes 4 ms of actual spread look simultaneous.
        # Its historical intervals on b and c would have been [6,7] and
        # [2,3] ms. Neither can be reconciled with the other.
        clocks = calibration(dict(a=0, b=2 * MS, c=-2 * MS))
        for origin in HOSTS:
            self.assertIsNone(entry_bounds(*args, (0,), clocks, origin=origin))
        for admission in (True, False):
            self.assertIsNone(_joint_ready(*args, clocks, admission_only=admission))

    def test_real_span_not_erased(self):
        args = fixture()
        for clocks in (None, calibration(dict(a=0, b=0)),
                       calibration(dict(a=0, b=0, c=0))):
            ready = _joint_ready(*args, clocks, admission_only=True)
            self.assertIsNotNone(ready)
            self.assertGreaterEqual(ready[2] - args[0][2]['start_mono_ns'], 4 * MS)
        self.assertEqual(_joint_ready(*args, None),
                         _joint_ready(*args, calibration(dict(a=0, b=0))))

    def test_valid_clock_translation_and_drift(self):
        states, hosts, previous, anchors = fixture()
        # A different local clock origin must translate history as well.
        deltas = dict(a=0, b=2 * MS, c=-2 * MS)
        for _, group in anchors:
            for r, (start, end, h) in group.items():
                group[r] = start - deltas[h], end - deltas[h], h
        previous = {r: mark[:2] for r, mark in anchors[-1][1].items()}
        ready = _joint_ready(states, hosts, previous, anchors, calibration(deltas))
        self.assertIsNotNone(ready)
        self.assertLess(max(ready[r] - e['start_mono_ns'] for r, e in states.items()), MS)
        # A ten-microsecond projection gap lies within drift uncertainty.
        for r in (2, 3):
            start, end, h = anchors[0][1][r]
            anchors[0][1][r] = start + MS + 10_000, end + MS + 10_000, h
        self.assertIsNotNone(entry_bounds(states, hosts, previous, anchors, (),
                                          calibration(deltas)))

    def test_current_call_without_global_intersection(self):
        states, hosts, previous, anchors = fixture()
        for r in (2, 3):
            states[r].update(mono_ns=51 * MS, duration_ns=3 * MS)
        clocks = calibration(dict(a=0, b=0, c=0))
        self.assertIsNone(entry_bounds(states, hosts, previous, anchors, (), clocks))
