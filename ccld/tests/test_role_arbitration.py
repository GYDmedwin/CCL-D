"""Competing entry and service evidence must survive arbitration."""

import unittest

from ccld.tests.test_mixed_episode import CFG, MS, HOSTS, group
from ccld.analyzer.ccld_analyze import SlowWindows
from ccld.analyzer import ring_roles as rr
from ccld.analyzer.admission import release_anchor


def run(
    *,
    lag=16,
    tail=6,
    shift=0,
    slow_poll=0,
    loss=False,
    mark=True,
    calib=4,
    miss=False,
    anch=1,
    badwork=False,
    cancel=False,
    duplicate=False,
    small=False,
    sampleB=3,
    sender=6
):
    rows = []
    tracker = SlowWindows('a', CFG, rows.append)
    anchors = []
    prev = {}
    for op in range(1, 7):
        w, _ = group(op, op * 10, op * 10 + anch, stagger=calib, sender=-1)
        if small:
            for r in (5, 6, 7):
                w[r]['duration_ns'] -= calib * MS
                w[r]['mono_ns'] -= calib * MS
        tracker.add(op, w, len(w), HOSTS)
        anchors.append(release_anchor(op, w, HOSTS))
        prev = {r: (v['start_mono_ns'], v['mono_ns']) for r, v in w.items()}
    checks = []
    for op in range(7, 13):
        start = 80 + 60 * (op - 7)
        end = start + lag + tail
        states, ss = group(
            op, start, end, delay=lag, shift=shift, stagger=slow_poll, sample=end - 1, sender=sender
        )
        if lag and mark:
            for s in (states[2], ss[2][0]):
                s['channels'][0]['first_data_wait_observed_mono_ns'] = int((start + 0.25) * MS)
        if loss:
            states[4]['_phase_capacity_lost'] = True
        if badwork:
            states[5]['channels'][0]['send_count'] -= 1
        if cancel:
            states[2]['_terminal_conflict'] = True
        if duplicate:
            states[3]['channels'][0]['ring_next'] = 2
        if small:
            for r in (5, 6, 7):
                states[r]['duration_ns'] -= (slow_poll - shift) * MS
                states[r]['mono_ns'] -= (slow_poll - shift) * MS
        if slow_poll:
            for r in range(4, 8):
                ss[r][0]['mono_ns'] += int(sampleB * MS)
                ss[r][0]['duration_ns'] += int(sampleB * MS)
        if miss:
            ss = {}
        b = rr.entry_bounds(states, HOSTS, prev, anchors[-3:], ())
        if b:
            checks.append(
                (
                    min((e['mono_ns'] - b[1][r]) / MS for r, e in states.items()),
                    rr.paired_pressure(states, CFG.ring_wait_gap, ss, b[1], validate_tail=True),
                )
            )
        tracker.add(op, states, len(HOSTS), HOSTS, ss)
        prev = {r: (v['start_mono_ns'], v['mono_ns']) for r, v in states.items()}
    tracker.flush()
    return rows, checks


def inherited():
    """All calls in the tested signature inherit rank1's pending predecessor."""
    rows = []
    tracker = SlowWindows('a', CFG, rows.append)
    for op in range(1, 7):
        w, _ = group(op, op * 10, op * 10 + 2, sender=-1)
        tracker.add(op, w, len(w), HOSTS)
    for i in range(6):
        start = 100 + 90 * i
        op = 7 + 2 * i
        prev, _ = group(op, start - 6, start - 4, sender=-1)
        for v in prev.values():
            v['count'] = 2048
        prev[1]['mono_ns'] = (start + 24) * MS
        prev[1]['duration_ns'] = 30 * MS
        tracker.add(op, prev, len(prev), HOSTS)
        states, ss = group(op + 1, start, start + 27, delay=25, sender=-1)
        states[2]['channels'][0]['first_data_wait_observed_mono_ns'] = (start + 1) * MS
        tracker.add(op + 1, states, len(states), HOSTS, ss)
    tracker.flush()
    return [r for r in rows if r['op_count'] % 2 == 0]


def habitual():
    """A recurring directed phase skew alone is not a new event."""
    rows = []
    tracker = SlowWindows('a', CFG, rows.append)
    for op in range(1, 15):
        begin = 50 * op
        lag, tail = (6, 2) if op % 2 else (5, 3)
        events, _ = group(op, begin, begin + lag + tail, delay=lag, sender=-1)
        events[2]['channels'][0]['first_data_wait_observed_mono_ns'] = (begin + 1) * MS
        tracker.add(op, events, len(events), HOSTS)
    tracker.flush()
    return rows


def formal(rows):
    return [
        (r['op_count'], r['kind'], r.get('roots'), r.get('method'))
        for r in rows
        if r['kind'] in ('S1', 'S2', 'S3')
    ]


class TestJointRegressions(unittest.TestCase):
    def test_delayed_predecessor_supplies_almost_entire_gap(self):
        # Prior release at +24, observed admission +25. Fresh gap is only 1.
        self.assertFalse(formal(inherited()))

    def test_habitual_entry_offset_is_not_new(self):
        self.assertFalse(formal(habitual()))

    def test_matched_not_preempted_by_late_entry(self):
        # Shortest healthy 1, slowest 5. Rank1 enters at 25 and all finish
        # at 37. Even under clock uncertainty, residual exceeds 4.
        rows, checks = run(lag=25, tail=12)
        self.assertTrue(all(t > 4 and senders == (6,) for t, senders in checks))
        selected = formal(rows)
        self.assertTrue(selected)
        self.assertTrue(all(k == 'S3' and roots == [1, 6] for _, k, roots, _ in selected), selected)

    def test_single_slow_callback_cannot_hide_common_service(self):
        # One healthy rank observes 10 ms, all others 1. Despite a fresh
        # 15 ms admission, an 8 ms common tail and bilateral pressure remain.
        rows, checks = run(lag=15, tail=8, calib=9, small=True)
        self.assertTrue(all(t > 4 and senders == (6,) for t, senders in checks))
        self.assertFalse([f for f in formal(rows) if f[1] == 'S1'])

    def test_early_remote_release_does_not_confirm_service(self):
        # Host A has delayed input at t+10 and completes at t+18. Host B
        # enters only at t+15. Observer 3 is on A. The joint tail is 3 ms
        # even with perfect clocks; no >4 ms service proof is possible.
        # Repeat on B: a delayed observation at the sender alone is not
        # evidence that the previously blocked producer still awaited it.
        for sender in (3, 6):
            with self.subTest(sender=sender):
                rows, checks = run(lag=10, tail=8, shift=15, slow_poll=19, small=True, sender=sender)
                self.assertTrue(all(t < 4 and senders == (sender,) for t, senders in checks))
                self.assertFalse([f for f in formal(rows) if f[1] in ('S2', 'S3')])

    def test_lost_or_conflicting_terminal_on_nonzero_rank(self):
        for key in ('loss', 'cancel'):
            for lag, tail in ((25, 3), (0, 30)):
                with self.subTest(condition=key, lag=lag):
                    rows, _ = run(lag=lag, tail=tail, **{key: True})
                    self.assertFalse(formal(rows))

    def test_work_mismatch_never_restored_by_fallback(self):
        for lag, tail in ((25, 3), (0, 30)):
            with self.subTest(lag=lag):
                rows, _ = run(lag=lag, tail=tail, badwork=True)
                self.assertFalse(formal(rows))

    def test_missing_mark_does_not_replace_proof_with_window(self):
        rows, _ = run(lag=25, tail=12, mark=False)
        self.assertFalse(formal(rows))

    def test_late_host_cannot_pass_as_pure_service(self):
        for stagger in (10, 34):
            rows = []
            tracker = SlowWindows('a', CFG, rows.append)
            for op in range(1, 9):
                warm, _ = group(op, op * 10, op * 10 + (6 if op <= 4 else 1))
                tracker.add(op, warm, len(HOSTS), HOSTS)
            for op in range(9, 15):
                start = 100 + 80 * (op - 9)
                states, samples = group(
                    op, start, start + 40, shift=10, stagger=stagger, sender=2, sample=start + 25
                )
                tracker.add(op, states, len(HOSTS), HOSTS, samples)
            tracker.flush()
            self.assertFalse([r for r in rows if r.get('kind') == 'S2'])
            partial = [r for r in rows if r.get('service_confirmed')]
            self.assertTrue(partial)
            for r in partial:
                self.assertTrue(r.get('entry_separation_observed'))
                self.assertEqual(r['roots'], [])
                self.assertEqual(r['communication_roots'], [2])

    def test_early_producer_release_cannot_confirm_service(self):
        rows, _ = run(lag=10, tail=8, shift=15, slow_poll=19, small=True, sender=6)
        self.assertFalse([f for f in formal(rows) if f[1] in ('S2', 'S3')])
