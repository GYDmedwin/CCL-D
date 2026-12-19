"""Exposure, release, baseline contamination and blind controls for direct S1."""
import unittest

from ccld.analyzer.ccld_analyze import Config, SlowWindows

MS = 1_000_000
HOSTS = {r: 'left' if r < 3 else 'right' for r in range(6)}


def call(op, *, delay=0, service=4, shift=0, producer=1, nominal=0, mark=True):
    states = {}
    for r, host in HOSTS.items():
        origin = op * 40 + (shift if host == 'right' else 0)
        start = origin + ((delay or nominal) if r == producer else 0)
        end = origin + delay + service
        channel = dict(id=0, ring_prev=(r-1) % 6, ring_next=(r+1) % 6, send_count=8,
                       recv_count=8, wait_data_spins=50, wait_credit_spins=1,
                       send_rate=.4, recv_rate=.3)
        if delay and r == (producer+1) % 6 and mark:
            channel['first_data_wait_observed_mono_ns'] = (origin + 1) * MS
        states[r] = dict(event='complete', rank=r, world_size=6, op_count=op,
                         comm_hash='a', op='AllReduce', count=8192, datatype='float32',
                         algorithm='Ring', protocol='Simple', reduction_op='sum', n_channels=1,
                         wait_probe=True, channels=[channel], start_mono_ns=start * MS,
                         mono_ns=end * MS, duration_ns=(end-start) * MS)
    return states


def run(change=None, *, rounds=4, shift=0, nominal=0, repeats=2):
    rows = []
    tracker = SlowWindows('a', Config(baseline_scope='signature', baseline_rounds=3,
                         window_s=.3, hang_s=2., repeats=repeats, ring_wait_phases=True), rows.append)
    for op in range(1, 7):
        tracker.add(op, call(op, shift=shift, nominal=nominal), 6, HOSTS)
    for op in range(7, 7+rounds):
        states = call(op, delay=10, service=2, shift=shift)
        samples = {}
        if change:
            change(op, states, samples)
        tracker.add(op, states, 6, HOSTS, samples)
    tracker.flush()
    return [row for row in rows if row.get('method') == 'ring_direct_admission']


class TestEntryProof(unittest.TestCase):
    def test_fresh_clock_tightens_service_after_long_idle(self):
        from types import SimpleNamespace

        def replay(clocks, tail=0):
            rows = []
            tracker = SlowWindows('a', Config(baseline_scope='signature', baseline_rounds=3,
                                  window_s=.3, hang_s=2., repeats=2, ring_wait_phases=True),
                                  rows.append)
            for op in range(1, 7):
                tracker.add(op, call(op), 6, HOSTS)
            for op in (7, 8, 9):
                states = call(op, delay=25, service=2)
                for e in states.values():
                    e['start_mono_ns'] += 6000 * MS
                    e['mono_ns'] += 6000 * MS
                    ch = e['channels'][0]
                    if 'first_data_wait_observed_mono_ns' in ch:
                        ch['first_data_wait_observed_mono_ns'] += 6000 * MS
                states[4]['mono_ns'] += tail * MS
                states[4]['duration_ns'] += tail * MS
                tracker.add(op, states, 6, HOSTS, {}, clocks)
            tracker.flush()
            return [r for r in rows if r.get('method') == 'ring_direct_admission']

        observed = SimpleNamespace(offset=lambda *_: (-50000, 50000))
        rows = replay(observed)
        self.assertEqual([(r['kind'], r['roots']) for r in rows],
                         [('detected', []), ('S1', [1]), ('S1', [1])])
        self.assertTrue(all(r['service_upper_ms'] == 2.1 for r in rows))
        for unclear in (replay(None), replay(observed, 20)):
            self.assertEqual(len(unclear), 3)
            self.assertTrue(all(not r['roots'] and not r['service_in_envelope'] for r in unclear))
        conflict = SimpleNamespace(offset=lambda h, *_: (0, 0) if h == 'left' else (18 * MS, 18 * MS))
        self.assertFalse(replay(conflict))

    def test_real_wait_before_entry_is_clock_shift_invariant_and_does_not_self_train(self):
        for shift in (0, 500_000):
            rows = run(shift=shift, rounds=16)
            self.assertEqual(len(rows), 16)
            self.assertEqual(rows[0]['kind'], 'detected')
            for r in rows[1:]:
                self.assertEqual((r['kind'], r['roots'], r['data_wait_observers']), ('S1', [1], [2]))
                self.assertEqual(r['t_base_ms'], 4)
                self.assertLess(r['t_max_ms'], 4 * r['t_base_ms'])
                self.assertLess(r['service_upper_ms'], r['service_limit_ms'])

    def test_directed_wait_must_exceed_healthy_same_edge(self):
        self.assertFalse(run(nominal=3))

    def test_no_promotion_from_direction_or_inconsistent_timing(self):
        def invalidate(kind):
            def mutate(op, states, samples):
                q = states[2]
                peer = q['channels'][0]
                if kind == 'no_timestamp':
                    peer.pop('first_data_wait_observed_mono_ns')
                elif kind == 'other_edge':
                    states[0]['channels'][0].update(peer)
                elif kind == 'wait_after_entry':
                    peer['first_data_wait_observed_mono_ns'] = states[1]['start_mono_ns'] + MS
                elif kind == 'unequal_work':
                    peer['recv_count'] -= 1
                elif kind == 'capacity':
                    states[4]['_phase_capacity_lost'] = True
                elif kind == 'counter_before_entry':
                    samples[2] = [dict(q, event='snapshot', mono_ns=q['start_mono_ns'] + 2 * MS,
                                       duration_ns=2 * MS)]
                elif kind == 'remote_tail':
                    states[4]['mono_ns'] += 20 * MS
                    states[4]['duration_ns'] += 20 * MS
                elif kind == 'local_tail':
                    q['mono_ns'] += 4 * MS
                    q['duration_ns'] += 4 * MS
                elif kind == 'simultaneous_service':
                    states.update(call(op, delay=10, service=7))
                elif kind == 'competing_rank':
                    states[3]['start_mono_ns'] += 10 * MS
                    states[3]['duration_ns'] -= 10 * MS
                elif kind == 'no_global_proof':
                    states.update(call(op, delay=7, service=2))
            return mutate
        for kind in ('no_timestamp', 'other_edge', 'wait_after_entry', 'unequal_work', 'capacity',
                     'counter_before_entry', 'remote_tail', 'local_tail', 'simultaneous_service',
                     'competing_rank', 'no_global_proof'):
            with self.subTest(kind=kind):
                rows = run(invalidate(kind))
                if kind in ('local_tail', 'remote_tail', 'simultaneous_service'):
                    self.assertTrue(all(r['kind'] == 'undetermined' and not r['roots'] for r in rows))
                else:
                    self.assertFalse(rows)

    def test_vote_needs_independent_contiguous_calls(self):
        def remove_every_other(op, states, samples):
            if op % 2 == 0:
                states.update(call(op))
        rows = run(remove_every_other)
        self.assertTrue(rows)
        self.assertFalse([r for r in rows if r['roots']])
        rows = run(repeats=3)
        self.assertEqual([r['kind'] for r in rows], ['detected', 'detected', 'S1', 'S1'])

    def test_exposed_but_unresolved_cannot_teach_or_vote(self):
        def tail(op, states, samples):
            if op == 9:
                states[2]['mono_ns'] += 2 * MS + 1
                states[2]['duration_ns'] += 2 * MS + 1
        rows = run(tail, rounds=8)
        self.assertEqual([r['op_count'] for r in rows], list(range(7, 15)))
        self.assertEqual([r['kind'] for r in rows[:5]],
                         ['detected', 'S1', 'undetermined', 'detected', 'S1'])
        self.assertFalse(rows[2]['roots'])
        self.assertFalse(rows[2]['service_in_envelope'])
        self.assertEqual(rows[4]['supporting_ops'], [10, 11])

    def test_release_skew_cannot_hide_long_supplier_service(self):
        def prolonged(op, states, samples):
            states.update(call(op, delay=10, service=5))
        rows = run(prolonged)
        self.assertTrue(rows)
        self.assertTrue(all(not r['roots'] and not r['service_in_envelope'] for r in rows))

    def test_entry_screen_does_not_preempt_distinct_profile_evidence(self):
        rows = []
        tracker = SlowWindows('a', Config(baseline_scope='signature', baseline_rounds=3,
                             window_s=.3, hang_s=2., repeats=2, ring_wait_phases=True), rows.append)
        for op in range(1, 7):
            tracker.add(op, call(op, service=4 if op < 4 else 2), 6, HOSTS)
        for op in range(7, 10):
            tracker.add(op, call(op, delay=20, service=3), 6, HOSTS)
        tracker.flush()
        self.assertEqual([(r['op_count'], r['roots']) for r in rows if r['kind'] == 'S1'],
                         [(8, [1]), (9, [1])])

    def test_component_review_cannot_seed_or_update_service_history(self):
        from ccld.analyzer.ring_wait import ServiceWindows
        cfg = Config(rolling_baseline=True, baseline_rounds=3)
        service = ServiceWindows(cfg)
        for op in range(1, 6):
            service.consider(op, call(op), {1: 0.01}, True, cfg, learn=False)
        self.assertFalse(service.history)
        for op in range(6, 9):
            service.consider(op, call(op), {1: 0.01}, True, cfg)
        before = list(service.history)
        service.consider(9, call(9, delay=10, service=3), {1: 10}, True, cfg, learn=False)
        self.assertEqual(list(service.history), before)
