"""Slowdown needs fresh service evidence, even in the window fallback."""
import unittest
from ccld.analyzer.ccld_analyze import Config, SlowWindows, queued_normal_service
from ccld.tests.test_ring_roles import matrix, N, MS


class QueuedService(unittest.TestCase):
    def setUp(self):
        self.hosts = {r: str(r // 5) for r in range(N)}

    def test_local_only_and_complete_membership(self):
        q = matrix(2, {}, {}, self.hosts, 12)
        prev = {r: (s['start_mono_ns'] - MS, s['mono_ns'] - MS) for r, s in q.items()}
        self.assertTrue(queued_normal_service(q, self.hosts, prev, 1))
        for end in (q[0]['start_mono_ns'], q[0]['mono_ns'] - 2 * MS,
                    q[0]['mono_ns'], q[0]['mono_ns'] + 1, None):
            prev[0] = (prev[0][0], end)
            self.assertFalse(queued_normal_service(q, self.hosts, prev, 1))
        del prev[0]
        self.assertFalse(queued_normal_service(q, self.hosts, prev, 1))

    def test_arrival_skew_is_advisory_on_same_host_too(self):
        hosts = {r: '0' for r in range(N)}
        rows = []
        cfg = Config(baseline_scope='signature', baseline_skip=1, baseline_rounds=3,
                     window_s=.07, hang_s=5, repeats=2, ring_wait_phases=True, rolling_baseline=True)
        tracker = SlowWindows('f', cfg, rows.append)
        for op in range(1, 15):
            tracker.add(op, matrix(op, {}, {2: 2} if op > 8 else {}, hosts, 1), N, hosts)
        tracker.flush()
        self.assertEqual([r['compute_candidates'] for r in rows if r.get('candidate_kind') == 'S1'], [[2]])
        self.assertFalse(any(r['roots'] for r in rows))
