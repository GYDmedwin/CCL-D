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

class QueuedWindowEvidence(unittest.TestCase):
    """Same queue, same bilateral pressure. Vary only post-drain cost."""
    def replay(self, after_ms, threshold=3):
        from ccld.tests.test_ring_roles import N, MS, matrix
        from ccld.analyzer.ccld_analyze import Config, SlowWindows
        hosts={r:'0' for r in range(N)}
        out=[]
        cfg=Config(baseline_scope='signature', baseline_skip=1, baseline_rounds=3,
                   window_s=.004, hang_s=5, repeats=2, ring_wait_phases=True,
                   rolling_baseline=True, slow_threshold=threshold)
        w=SlowWindows('ring',cfg,out.append)
        for op in range(1,30):
            rows=matrix(op,{2:120} if op>8 else {},{},hosts,1)
            if op>8:
                for r,e in rows.items():
                    e['start_mono_ns']=int((430+(op-9)*.4)*MS)
                    e['mono_ns']=int((460+(op-9)*after_ms)*MS)
                    e['duration_ns']=e['mono_ns']-e['start_mono_ns']
            w.add(op,rows,N,hosts)
        w.flush()
        return [(row['op_count'],row['roots']) for row in out if row['kind']=='S2']
    def test_overlap_does_not_sustain_directional_alert(self):
        self.assertFalse(self.replay(1.4))
    def test_separate_service_still_votes(self):
        alerts=self.replay(7)
        self.assertTrue(alerts)
        self.assertTrue(all(roots==[2] for op,roots in alerts))
    def test_defer_to_original_relative_slowdown_gate(self):
        self.assertFalse(self.replay(3,3))
        self.assertTrue(self.replay(3,1))
