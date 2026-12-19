"""A window sample cannot erase a verified same-operation dependency."""
import unittest
from unittest.mock import patch

from ccld.analyzer import ccld_analyze as ca
from ccld.tests.test_mixed_episode import MS
from ccld.tests.test_split_adversarial import episode


class TestServiceArbitration(unittest.TestCase):
    def test_rank_local_poll_cannot_exclude_a_service_stall(self):
        for delay in (0, 1, 2, 3):
            def jitter(op, states):
                if op == 5:
                    states[3]['mono_ns'] += delay * MS
                    states[3]['duration_ns'] += delay * MS

            with self.subTest(poll_delay=delay):
                rows = episode(delay=18, service=5, warm_change=jitter)
                self.assertEqual([r['op_count'] for r in rows], list(range(7, 13)))
                self.assertTrue(all(r['kind'] == 'undetermined' and not r['roots']
                                    for r in rows[:2]))
                self.assertTrue(all(r['kind'] == 'S3' and r['compute_roots'] == [1]
                                    and r['communication_roots'] == [6] for r in rows[2:]))

    def test_window_can_still_select_an_independent_earlier_operation(self):
        add = ca.SlowWindows.add

        def short_service_history(self, op, states, *args, **kwargs):
            # Different service and whole-call references are legitimate.
            # With the shorter one a window would also select these calls.
            if op == 7:
                profile, = self.profiles.values()
                profile.service.history.clear()
                profile.service.history.extend([(1, .5)] * 3)
                profile.service.reference = None
            return add(self, op, states, *args, **kwargs)

        def single_window_sample(op, states, samples):
            if op == 7:
                states[2]['channels'][0].pop('first_data_wait_observed_mono_ns')

        with patch.object(ca.SlowWindows, 'add', short_service_history):
            rows = episode(single_window_sample)
        previous = [r for r in rows if r['op_count'] == 7]
        self.assertEqual(len(previous), 1)
        self.assertEqual(previous[0]['method'], 'ring_service_and_local_admission')
        self.assertEqual([r['op_count'] for r in rows if r['kind'] == 'S3'], [10, 11, 12])
        self.assertEqual(len(rows), len(set(r['op_count'] for r in rows)))

    def test_disagreeing_admission_is_not_overwritten(self):
        original = ca.direct_admission

        def competing(*args, **kwargs):
            answer = original(*args, **kwargs)
            if answer:
                base, (_, gap), detail = answer
                return base, ((3,), gap), detail

        with patch.object(ca, 'direct_admission', competing):
            rows = episode()
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r['kind'] == 'undetermined' and r['compute_candidates'] == [3]
                            and not r['roots'] for r in rows))

    def test_conflicting_direction_stays_unresolved(self):
        score = dict(forced_top_ranks=[7], top_gap=1)
        with patch.object(ca, 'graph_wait_scores', return_value=score):
            rows = episode()
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(not r['roots'] for r in rows))
        self.assertTrue(all(r['communication_candidates'] == [7] for r in rows[2:]))

    def test_normal_suffix_still_allows_pure_admission(self):
        rows = episode(delay=18, service=4)
        self.assertEqual(rows[0]['kind'], 'detected')
        self.assertTrue(all(r['kind'] == 'S1' and r['roots'] == [1] for r in rows[1:]))
