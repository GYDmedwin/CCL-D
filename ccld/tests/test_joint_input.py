"""One operation may carry distinct evidence on either side of submission."""
import unittest
from ccld.tests.test_native_input import evidence


def combined(mode, stage='wait', *, missing=False, service=3):
    def attach(op, states):
        for e in states.values():
            t = e['start_mono_ns']
            e['_stream_span'] = (0, t+1000, 0, t+80000)
        if op != 7:
            return
        if missing:
            del states[3]['_input_scope']
        e = states[1]
        t = e['start_mono_ns']
        if stage == 'queue':
            e['_stream_span'] = (t+900000, t+950000, 0, t+1000000)
        elif stage == 'prefix':
            e['_stream_prefix'] = True
            e['_stream_span'] = (0, t, t+900000, t+1000000)
        else:
            e['_stream_span'] = (0, t+50000, t+900000, t+1000000)
            e['_source_at_record'] = stage
    return evidence(8, mode, service=service, change=attach)


class JointInput(unittest.TestCase):
    def test_disjoint_proofs_survive_submission(self):
        for stage, origin in [('pending', 'async_wait_interval'), ('ready', 'async_wait_interval'),
                              ('queue', 'queue_before_wait'), ('prefix', 'stream_backlog')]:
            with self.subTest(stage=stage):
                rows = combined('cpu', stage)
                self.assertCountEqual([r['input_origin'] for r in rows], [origin, 'active_thread'])
                wait, = [r for r in rows if r['input_origin'] == origin]
                alarm, = [r for r in rows if r['roots']]
                self.assertFalse(wait['roots'])
                self.assertFalse(wait['producer_verified'])
                self.assertEqual((alarm['kind'], alarm['roots'], alarm['supporting_ops']), ('S1', [1], [7]))
                self.assertEqual(alarm['detections'], 1)
                self.assertAlmostEqual(alarm['active_thread_lower_ms'], 6.96)
                self.assertEqual(wait['op_count'], alarm['op_count'])

    def test_explanations_are_not_two_votes(self):
        for mode, origin in [('pre', 'predecessor_wait'), ('sleep', 'unresolved')]:
            with self.subTest(mode=mode):
                rows = combined(mode, 'ready')
                self.assertCountEqual([r['input_origin'] for r in rows], ['async_wait_interval', origin])
                self.assertFalse(any(r['roots'] or r['category'] != 'observation' for r in rows))

    def test_partial_host_does_not_promote(self):
        row, = combined('cpu', 'pending', missing=True)
        self.assertEqual(row['input_origin'], 'async_wait_interval')
        self.assertFalse(row['roots'])

    def test_service_ambiguity_preserves_only_components(self):
        rows = combined('cpu', 'pending', service=5)
        self.assertCountEqual([r['input_origin'] for r in rows], ['async_wait_interval', 'active_thread'])
        self.assertFalse(any(r['roots'] for r in rows))

    def test_follow_preserves_both_intervals_exactly_once(self):
        from ccld.analyzer.ccld_analyze import _follow_key
        notes = combined('pre', 'pending')
        self.assertEqual(len({_follow_key(x, 'verified') for x in notes + notes}), 2)

    def test_no_unverified_service_when_host_phase_is_missing(self):
        for stage in ('pending', 'ready', 'queue', 'prefix'):
            rows = combined('sleep', stage, missing=True)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['category'], 'observation')
            self.assertFalse(rows[0]['roots'])

    def test_large_exposed_backlog_is_not_service(self):
        # The shortest whole duration exceeds the service envelope.
        # Post-submit readiness must not erase a distinct host cause.
        def attach(op, states):
            for e in states.values():
                t = e['start_mono_ns']
                e['_stream_span'] = (0, t, 0, t+80000)
            if op == 7:
                e = states[1]
                t = e['start_mono_ns']
                e['_stream_prefix'] = True
                e['_stream_span'] = (0, t, t+18000000, t+18100000)
        for mode in ('cpu', 'sleep', 'pre'):
            rows = evidence(8, mode, service=21, change=attach)
            self.assertTrue(any(r.get('input_origin') == 'stream_backlog' for r in rows))
            votes = [r for r in rows if r['roots']]
            if mode == 'cpu':
                self.assertEqual([(r['kind'], r['roots']) for r in votes], [('S1', [1])])
                self.assertEqual(votes[0]['service_credit_lower_ms'], 18)
            else:
                self.assertFalse(votes)
        rows = evidence(8, 'cpu', service=26, change=attach)
        self.assertFalse(any(r['roots'] for r in rows))

    def test_post_ready_is_conservative_with_missing_evidence(self):
        from ccld.analyzer.single_operation import _after_inputs
        from ccld.tests.test_mixed_episode import HOSTS, group
        from ccld.tests.test_split_adversarial import Bounds
        states, _ = group(7, 70, 100, delay=8, sender=None)
        entry = {r:e['start_mono_ns'] for r, e in states.items()}
        for r, e in states.items():
            t = entry[r]
            e['_stream_span'] = (0, t, 0, t + 9000000)
        cut = _after_inputs(entry, states, HOSTS, Bounds())
        self.assertTrue(all(cut[r] >= entry[r] + 9000000 for r in states))
        del states[2]['_stream_span']
        self.assertIsNone(_after_inputs(entry, states, HOSTS, Bounds()))
