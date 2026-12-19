"""Counterfactual checks for independent admission and directional service."""

import unittest

from ccld.analyzer.ccld_analyze import Config, SlowWindows
from ccld.analyzer.ring_roles import (RoleRun, bounded_wait_deficits, entry_bounds,
                                      paired_pressure)
from ccld.analyzer.ring_wait import graph_wait_scores


MS = 1_000_000
N = 10
STRIDES = (1, -1, 3)


def matrix(op, senders, late, hosts, tail, *, offset=99_000, asymmetric=False):
    # The channel permutations differ even on the same physical hosts.
    end = {}
    last = max(late.values(), default=0)
    for r in hosts:
        start = (1 + op * 52 + int(hosts[r]) * offset) * MS
        enter = start + int(late.get(r, 0) * MS)
        finish = start + int((last + tail) * MS)
        channels = []
        for cid, step in enumerate(STRIDES):
            p, n = (r - step) % N, (r + step) % N
            channels.append(dict(id=cid, ring_prev=p, ring_next=n, send_count=10, recv_count=10,
                                 send_rate=.5, recv_rate=.5, wait_credit_spins=1 + senders.get(n, 0),
                                 wait_data_spins=1 if asymmetric else 1 + senders.get(p, 0)))
        end[r] = dict(event='complete', rank=r, world_size=N, op_count=op, op='AllReduce',
                      comm_hash='f', count=8192, datatype='float16', algorithm='Ring',
                      protocol='Simple', reduction_op='sum', n_channels=len(STRIDES),
                      wait_probe=True, channels=channels, start_mono_ns=enter,
                      mono_ns=finish, duration_ns=finish - enter)
    return end


def run(senders, late, *, tail=7, cross=False, intervals=5, mutate=None, **options):
    hosts = {r: str(int(cross and r >= N // 2)) for r in range(N)}
    cfg = Config(baseline_scope='signature', baseline_skip=1, baseline_rounds=3,
                 window_s=5., ring_wait_phases=True)
    rows = []
    tracker = SlowWindows('f', cfg, rows.append)
    for op in range(1, 9 + intervals):
        if op <= 8:
            states = matrix(op, {}, {}, hosts, 1, **options)
        else:
            states = matrix(op, senders, late, hosts, tail, **options)
        samples = mutate(op, states) if mutate and op > 8 else None
        tracker.add(op, states, N, hosts, samples)
    tracker.flush()
    return rows


class TestRingRoles(unittest.TestCase):
    def test_distinct_bilateral_members_can_be_adjacent(self):
        rows = run({0: 100, 1: 100, 6: 270}, {})
        self.assertEqual([r['kind'] for r in rows[:3]], ['detected', 'detected', 'S2'])
        for r in rows[2:]:
            self.assertEqual((r['compute_roots'], r['communication_roots']), ([], [0, 1, 6]))

    def test_tied_one_sided_pressure_only_retains_candidates(self):
        rows = run({2: 120, 7: 120}, {}, asymmetric=True)
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual((row['roots'], row['communication_candidates']), ([], [2, 7]))

    def test_channel_mismatch_cannot_supply_bilateral_evidence(self):
        states = matrix(1, {6: 250}, {}, {r: '0' for r in range(N)}, 7)
        for state in states.values():
            for c in state['channels']:
                c['wait_data_spins' if c['id'] else 'wait_credit_spins'] = 1
        self.assertEqual(graph_wait_scores(states)['forced_top_ranks'], [6])
        self.assertEqual(paired_pressure(states, .2), ())

    def test_complete_late_cohort_does_not_depend_on_tail_length(self):
        for tail in (5, 20):
            rows = run({2: 120, 9: 170}, {4: 11, 8: 12}, tail=tail)
            self.assertEqual((rows[-1]['kind'], rows[-1]['compute_roots'],
                              rows[-1]['communication_roots']), ('S3', [4, 8], [2, 9]))

    def test_cross_host_ordering_is_invariant_to_clock_origin(self):
        for offset in (0, 412_337):
            rows = run({0: 200}, {3: 15, 7: 15}, tail=8, cross=True, offset=offset)
            self.assertEqual((rows[-1]['kind'], rows[-1]['compute_roots'],
                              rows[-1]['communication_roots']), ('S3', [3, 7], [0]))

    def test_local_last_arrival_can_be_globally_early(self):
        # The entire second host arrives after the apparent late rank.
        late = {r: 12 for r in range(5, 10)}
        late[3] = 7
        rows = run({9: 200}, late, tail=8, cross=True)
        self.assertTrue(rows)
        self.assertTrue(all(not row['roots'] for row in rows))
        self.assertIn(3, rows[-1]['compute_candidates'])

    def test_two_phases_need_distinct_evidence(self):
        rows = run({3: 200}, {3: 11})
        self.assertTrue(rows)
        self.assertTrue(all(not row['roots'] for row in rows))

    def test_post_entry_counter_rollback_abstains(self):
        def samples(op, states):
            result = {}
            for r, end in states.items():
                stamp = end['mono_ns'] - 3 * MS
                chans = [dict(c, wait_data_spins=999) for c in end['channels']]
                result[r] = [dict(end, event='snapshot', mono_ns=stamp, channels=chans,
                                  duration_ns=stamp-end['start_mono_ns'])]
            return result
        rows = run({6: 200}, {4: 10}, mutate=samples)
        self.assertTrue(rows)
        self.assertTrue(all(not row['roots'] for row in rows))

    def test_intervening_healthy_call_breaks_support(self):
        def healthy(op, states):
            if op == 11:
                states.update(matrix(op, {}, {}, {r: '0' for r in range(N)}, 1))
        rows = run({4: 200}, {}, mutate=healthy)
        self.assertTrue(all(not row['roots'] for row in rows))
        self.assertEqual(rows[-1]['supporting_ops'], [12, 13])

    def test_inherited_predecessor_wait_cannot_be_counted_again(self):
        hosts = {r: '0' for r in range(N)}
        states = matrix(19, {0: 100}, {3: 15}, hosts, 6)
        previous = {r: (0, 1) for r in states}
        previous[3] = (0, states[3]['start_mono_ns'] - 1)
        gap, _ = entry_bounds(states, hosts, previous, (), [3])
        self.assertEqual(gap, 1 / MS)
        previous[3] = (0, previous[3][1] + 2)
        self.assertIsNone(entry_bounds(states, hosts, previous, (), [3]))

    def test_cross_host_service_can_outlast_a_short_previous_overlap(self):
        cfg = Config()
        hosts = {r: str(r // 5) for r in range(N)}
        for busy_ms, expected in [(.4, 'S2'), (6.5, 'undetermined')]:
            tracker = RoleRun()
            for op in range(5, 9):
                states = matrix(op, {0: 100}, {}, hosts, 7)
                previous = {r: (0, state['start_mono_ns'] + int((busy_ms if r == 3 else 0) * MS))
                            for r, state in states.items()}
                row = tracker.observe(states, hosts, previous, (), None, None, 1, op,
                                      cfg, graph_wait_scores(states))
            self.assertEqual(row['kind'], expected)
            self.assertAlmostEqual(row['min_fresh_service_ms'], 7 - busy_ms)
            self.assertEqual(row['roots'], [0] if expected == 'S2' else [])

    def test_subthreshold_fresh_lateness_cannot_be_silently_assigned_to_service(self):
        rows = run({2: 120}, {4: 2})
        self.assertTrue(rows)
        self.assertTrue(all(row['roots'] == [] and row['compute_candidates'] == [4]
                            for row in rows))

    def test_equal_work_deficit_uses_both_outer_boundaries(self):
        hosts = {r: '0' for r in range(N)}
        states = matrix(19, {}, {}, hosts, 10)
        for rank, event in states.items():
            for c in event['channels']:
                c.update(wait_credit_spins=2 if rank in (3, 4) else 100,
                         wait_data_spins=2 if rank in (3, 4) else 100)
        # The internal edge is quiet, both outer edges remain active.
        self.assertEqual(paired_pressure(states, .2), ())
        self.assertEqual(bounded_wait_deficits(states, hosts, (), .2), {3: 3, 4: 3})
        for rank, event in states.items():
            for c in event['channels']:
                if rank not in (3, 4) and c['ring_prev'] in (3, 4):
                    c.update(wait_data_spins=0, wait_credit_spins=200)
        self.assertEqual(bounded_wait_deficits(states, hosts, (), .2), {})

    def test_unequal_work_or_cross_channel_mismatch_cannot_vote(self):
        hosts = {r: '0' for r in range(N)}
        states = matrix(23, {}, {}, hosts, 8)
        for rank, event in states.items():
            for c in event['channels']:
                c.update(wait_credit_spins=1 if rank == 5 else 100,
                         wait_data_spins=1 if rank == 5 else 100)
                if rank == 5 and c['id']:
                    c['recv_count'] -= 1
        self.assertEqual(bounded_wait_deficits(states, hosts, (), .2), {})
        for c in states[5]['channels']:
            c['recv_count'] = c['send_count']
        self.assertEqual(bounded_wait_deficits(states, hosts, (5,), .2), {})
        self.assertEqual(bounded_wait_deficits(states, hosts, (), .2), {5: 3})

    def test_conflicting_whole_call_pressure_has_to_explain_entry_first(self):
        # The late participant attracts the largest raw pressure, but only
        # an independent early rank shows an own-wait deficit at equal work.
        def mask(op, states):
            for r, event in states.items():
                for c in event['channels']:
                    c.update(wait_data_spins=5 if r == 6 else 100,
                             wait_credit_spins=5 if r == 6 else 100)
                    if c['ring_prev'] == 1 and r != 6:
                        c.update(wait_data_spins=500)
                    if c['ring_next'] == 1 and r != 6:
                        c.update(wait_credit_spins=500)
        rows = run({}, {1: 15}, mutate=mask)
        self.assertEqual(rows[-1]['kind'], 'S3')
        self.assertEqual(rows[-1]['compute_roots'], [1])
        self.assertEqual(rows[-1]['communication_roots'], [6])

    def test_unchanged_service_does_not_alert_on_direction_alone(self):
        self.assertEqual(run({2: 200, 6: 100}, {}, tail=1, intervals=25), [])


if __name__ == '__main__':
    unittest.main()
