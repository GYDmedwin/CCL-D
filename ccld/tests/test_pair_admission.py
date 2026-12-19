"""A pair needs a fresh admission and prompt service, or an independent phase proof."""
import unittest
from collections import defaultdict
from ccld.analyzer.ccld_analyze import Config, analyze, slow_decision
from ccld.analyzer.live import LiveAnalysis
from ccld.analyzer.ring_wait import PairVotes


MS = 10**6
CFG = Config(baseline_scope='signature', baseline_rounds=3, repeats=2,
             ring_wait_phases=True, window_s=.05, flush_last_window=True)


def event(op, r, start, end):
    return dict(event='complete', rank=r, world_size=2, comm_hash='a', n_channels=1,
                channels=[dict(id=0, send_count=5, recv_count=5, send_rate=.5, recv_rate=.5)],
                mono_ns=end * MS, duration_ns=(end - start) * MS, start_mono_ns=start * MS,
                op_count=op, op='AllReduce', algorithm='Ring', protocol='Simple', count=256,
                datatype='float32', bytes=1024, reduction_op='sum', wait_probe=True)


class PairAdmission(unittest.TestCase):
    def setUp(self):
        self.detections = defaultdict(int)

    def step(self, op, starts, ends, predecessor):
        states = {r: event(op, r, starts[r], ends[r]) for r in range(2)}
        return slow_decision('a', op, states, 'ring', op, [0, 1], None, 1, 'dynamic',
                             self.detections, CFG, {0: 'h', 1: 'h'},
                             predecessor={r: predecessor[r] * MS for r in range(2)})

    def test_slow_service_does_not_vote_for_admission_or_inherit_votes(self):
        for op in (1, 2, 3):
            self.step(op, [100, 100], [140, 140], [80, 80])
        first = self.step(4, [200, 230], [240, 240], [170, 170])
        second = self.step(5, [300, 330], [340, 340], [270, 270])
        for item in (first, second):
            self.assertEqual((item['kind'], item['roots'], item['entry_check']),
                             ('detected', [], 'service_not_recovered'))
        self.assertEqual(self.step(6, [400, 430], [431, 431], [380, 380])['detections'], 1)
        self.assertEqual(self.step(7, [500, 530], [531, 531], [490, 490])['roots'], [1])

    def test_predecessor_and_release_are_both_required(self):
        for j in range(3):
            t = 100 + 120 * j
            queued = self.step(j + 1, [t, t + 80], [t + 91] * 2, [t + 90] * 2)
            self.assertEqual((queued['roots'], queued['entry_check'], queued['post_drain_service_ms']),
                             ([], 'overlapping_predecessor', 1))
        for j in range(3):
            t = 500 + 100 * j
            # Raw service is short but the late entrant had no fresh idle interval.
            inherited = self.step(j + 4, [t, t + 25], [t + 26] * 2, [t + 24] * 2)
            self.assertEqual((inherited['roots'], inherited['entry_check']), ([], 'overlapping_predecessor'))
        for j in range(3):
            t = 800 + 100 * j
            # The shortest member arrived at the same instant, just completed sooner.
            callback = self.step(j + 7, [t, t], [t + 26, t + 1], [t - 20] * 2)
            self.assertEqual((callback['roots'], callback['entry_check']),
                             ([], 'inconsistent_entry_or_completion'))

    def test_healthy_service_after_a_repeated_admission_is_accepted(self):
        for remote in (False, True):
            hosts = ('h', 'j' if remote else 'h')
            rows = [dict(event='comm_init', rank=r, global_rank=7 + r, host=hosts[r], op_count=0,
                         mono_ns=0, comm_hash='a', world_size=2) for r in range(2)]
            for op in range(1, 11):
                for r in range(2):
                    epoch = op * 100 + (90_000 if remote and r else 0)
                    delay = 24 if op in (8, 9) else 0
                    rows.append(event(op, r, epoch + (delay if r else 0), epoch + delay + 1))
            out = []
            engine = LiveAnalysis(CFG, out.append)
            for e in rows:
                engine.add(e)
                engine.evaluate()
            engine.comms['a'].window.flush()
            for result in (out, analyze(rows, CFG)):
                self.assertEqual([(item['kind'], item['roots']) for item in result],
                                 [('detected', []), ('S1', [1])])
                self.assertEqual(result[-1]['entry_check'],
                                 'verified_collective_bounds' if remote else 'verified_local_entry')

    def test_bilateral_witness_has_an_independent_vote_counter(self):
        for late in (1, None):
            votes = PairVotes()
            vote = (late, 0, 'pair_post_entry_wait')
            item = self.step(1, [200, 230], [240, 240], [170, 170])
            item['detections'] = 50
            first = votes.refine(item, vote, 1, 1, 2)
            self.assertEqual(first['roots'], [])
            # Counts on the base path can reset as the amount of skew changes.
            second = votes.refine(dict(item, detections=1), vote, 2, 2, 2)
            self.assertEqual((second['kind'], second['roots'], second['pair_confirmations']),
                             ('S2', [0], 2) if late is None else ('S3', [0, 1], 2))
            self.assertNotIn('entry_check', second)
            self.assertNotIn('reason', second)


if __name__ == '__main__':
    unittest.main()
