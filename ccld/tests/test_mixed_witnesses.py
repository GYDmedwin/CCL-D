"""Separate fresh admission, persistent service and retrospective confirmation."""
import unittest

from ccld.analyzer.results import RankMaps, compact
from ccld.tests.test_mixed_episode import MS, episode, group
from ccld.tests.test_split_adversarial import episode as run_split


def shared_wait(rival, lead=0, **options):
    def shift(op, states, samples):
        # The original late supplier and another member both finish early.
        # Their extra idle time can then be entirely inherited, despite
        # a repeatable difference in the two completion-to-start gaps.
        start = 40 + 30 * (op - 7)
        current, progress = group(op, start, start+30, delay=6 if op == 7 else lead,
                                  sample=start+20)
        for r, gap in ((1, 7), (rival, 5)):
            current[r]['mono_ns'] -= gap * MS
            current[r]['duration_ns'] -= gap * MS
        states.update(current)
        samples.update(progress)

    return episode(shift, **options)


def high_volume(change=None, **options):
    def dilute(op, states, samples):
        # A large one-sided background propagates around the Ring. The
        # sender has a small *additional bilateral* service signature.
        for r, event in states.items():
            ch = event['channels'][0]
            ch['wait_data_spins'] += 1000
            if r == 5:
                ch['wait_credit_spins'] += 1000
                ch['wait_cut_credit'] += 1000
            if r == 7:
                ch['wait_data_spins'] += 1000
                ch['wait_cut_data'] += 1000
        if change:
            change(op, states)

    return run_split(dilute, delay=10, service=24, **options)


class TestMixedWitnesses(unittest.TestCase):
    def test_unexplained_peer_gap_stops_inherited_support(self):
        for rival in (2, 5):  # Local competitor or different clock domain.
            with self.subTest(rival=rival):
                rows = shared_wait(rival)
                self.assertEqual([r['op_count'] for r in rows], [7, 8, 9])
                self.assertEqual(rows[0]['compute_candidates'], [1])
                self.assertFalse(any(r['roots'] or 'corroborates_op' in r for r in rows))
                self.assertTrue(all(r['local_entry_outliers'] == [1, rival] for r in rows[1:]))
                self.assertFalse(any(r['compute_candidates'] for r in rows[1:]))
                service = rows[-1]
                self.assertTrue(service['service_confirmed'])
                self.assertEqual(service['admission_status'], 'unresolved')
                self.assertEqual(service['service_supporting_ops'], [7, 8, 9])
                self.assertEqual(service['communication_roots'], [6])
                self.assertNotIn('confirmed_prior_ops', service)

    def test_service_requires_own_votes(self):
        self.assertFalse(any(r.get('service_confirmed') for r in shared_wait(2, repeats=4)))
        rows = shared_wait(2, repeats=4, rounds=5)
        self.assertEqual([r['service_detections'] for r in rows if r.get('service_confirmed')], [4, 5])
        self.assertFalse(any(r['roots'] for r in rows))

    def test_fresh_lag_still_qualifies(self):
        rows = shared_wait(2, lead=3)
        self.assertEqual(rows[-1]['kind'], 'S3')
        self.assertEqual(rows[-1]['roots'], [1, 6])
        self.assertEqual(rows[-1]['confirmed_prior_ops'], [7, 8])
        self.assertEqual(len(rows), 3)

    def test_late_evidence_survives_high_background(self):
        rows = high_volume()
        self.assertEqual([r['kind'] for r in rows], ['undetermined'] * 2 + ['S3'] * 4)
        self.assertEqual([r['confirmed_prior_ops'] for r in rows if 'confirmed_prior_ops' in r], [[7, 8]])
        for r in rows[2:]:
            self.assertEqual((r['compute_roots'], r['communication_roots']), ([1], [6]))
            self.assertEqual(r['service_proof'], 'bilateral_excess_dominance')
            self.assertGreater(r['paired_tail_excess'], 4 * max(r['historical_paired_peak'],
                                                               r['competing_spins_bound']))
        maps = RankMaps()
        maps.members['a'] = {i: 100-i for i in range(8)}
        maps.size['a'] = 8
        summary = compact(maps.enrich(rows[2]))
        self.assertEqual(summary['global_compute_roots'], [99])
        self.assertEqual(summary['global_communication_roots'], [94])
        self.assertEqual(summary['confirmed_prior_ops'], [7, 8])

    def test_no_confirmation_without_complete_ordered_tail(self):
        for fault in ('inactive', 'competitor', 'no_edge', 'no_cut', 'workload', 'counter'):
            def change(op, states):
                ch = states[0]['channels'][0]
                if fault == 'inactive':
                    ch['wait_cut_send_pending'] = False
                if fault == 'competitor':
                    ch['wait_credit_spins'] += 50
                if fault == 'no_edge':
                    states[2]['channels'][0].pop('first_data_wait_observed_mono_ns')
                if fault == 'no_cut':
                    for k in list(ch):
                        if k.startswith('wait_cut_'):
                            del ch[k]
                if fault == 'workload':
                    ch['send_count'] += 1
                    states[1]['channels'][0]['recv_count'] += 1
                if fault == 'counter':
                    ch['wait_cut_data'] = ch['wait_data_spins'] + 1

            with self.subTest(fault=fault):
                rows = high_volume(change)
                self.assertFalse(any(r.get('roots') or r.get('confirmed_prior_ops') for r in rows))
        self.assertFalse(any(r.get('roots') for r in high_volume(warm_sender=6)))

    def test_progress_values_do_not_change_completed_layout(self):
        def change(op, states, samples):
            for sample in samples.values():
                sample[0]['channels'][0].update(send_count=op, recv_count=op)
            for s in states.values():
                s['channels'][0]['wait_data_spins'] += op

        def other_work(op, states, samples):
            change(op, states, samples)
            if op == 8:
                states[4]['channels'][0]['send_count'] += 1
                states[5]['channels'][0]['recv_count'] += 1

        self.assertTrue(any(r['roots'] for r in episode(change)))
        self.assertFalse(any(r['roots'] for r in episode(other_work)))

    def test_no_vote_across_a_hole(self):
        # Op 10 has no observed predecessor, so the first usable vote is 11.
        rows = high_volume(ops=(7, 8, 10, 11, 12, 13))
        self.assertEqual([r['op_count'] for r in rows if r.get('roots')], [13])
        self.assertEqual(rows[-1]['confirmed_prior_ops'], [11, 12])


def skewed_poll(*, exposure=5, competitor=False, warm_sender=None, missing=False):
    def warm(op, states):
        if op in (2, 3):
            states[3]['duration_ns'] += 3 * MS
            states[3]['mono_ns'] += 3 * MS

    def upset(op, states, samples):
        # A later host masks global launch order, while 2 still waits for
        # the unsubmitted local input on 1 and 6 has repeatable pressure.
        for r in (4, 5, 6, 7):
            states[r]['start_mono_ns'] += 9 * MS
            states[r]['mono_ns'] += 9 * MS
        edge = states[2]['channels'][0]
        edge['first_data_wait_observed_mono_ns'] = states[1]['start_mono_ns'] - exposure * MS
        if missing:
            del edge['first_data_wait_observed_mono_ns']
        if competitor:
            states[0]['channels'][0]['wait_credit_spins'] += 32
            states[2]['channels'][0]['wait_data_spins'] += 32

    return run_split(upset, delay=8, service=27, warm_change=warm, warm_sender=warm_sender)


class TestComparableDirectWait(unittest.TestCase):
    def test_independent_edge_and_service_during_late_remote_completion(self):
        rows = skewed_poll()
        alerts = [r for r in rows if r['roots']]
        self.assertEqual([r['op_count'] for r in alerts], [10, 11, 12])
        self.assertEqual(alerts[0]['confirmed_prior_ops'], [8, 9])
        for row in alerts:
            self.assertEqual((row['kind'], row['compute_roots'], row['communication_roots']),
                             ('S3', [1], [6]))
            self.assertEqual(row['entry_proof'], 'comparable_direct_wait')
            self.assertEqual(row['service_proof'], 'bilateral_excess_dominance')
            self.assertEqual(row['local_entry_limit_ms'], 4)
            self.assertEqual(row['min_observed_lead_ms'], 5)
            self.assertEqual(row['t_base_ms'], 6)

    def test_direct_wait_needs_both_independent_proofs(self):
        for change in (dict(exposure=4), dict(competitor=True), dict(missing=True), dict(warm_sender=6)):
            with self.subTest(change=change):
                rows = skewed_poll(**change)
                self.assertTrue(rows)
                self.assertFalse(any(r.get('roots') or r.get('confirmed_prior_ops') for r in rows))
