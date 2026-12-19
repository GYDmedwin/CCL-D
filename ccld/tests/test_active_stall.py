"""A slow age and an imbalanced snapshot alone do not establish an active H3."""
import unittest

from ccld.analyzer.ccld_analyze import Config, analyze
from ccld.analyzer.live import LiveAnalysis
from ccld.tests.test_hang_history import fixture, MS


def at(row, offset_ms, delta=0):
    result = dict(row, mono_ns=row["mono_ns"] + offset_ms * MS,
                  duration_ns=row["duration_ns"] + offset_ms * MS)
    result["channels"] = [dict(c, send_count=c["send_count"] + delta)
                          for c in row["channels"]]
    return result


def cuts(cfg, *batches):
    out = []
    engine = LiveAnalysis(cfg, out.append)
    for batch in batches:
        for row in batch:
            engine.add(row)
        engine.evaluate()
        engine.evaluate()  # polls alone cannot establish or duplicate a plateau
    return out


class ActiveStall(unittest.TestCase):
    cfg = Config(hang_s=1, baseline_scope="signature")

    def compare(self, rows, cfg=None):
        cfg = cfg or self.cfg
        for out in (cuts(cfg, rows), analyze(list(reversed(rows)), cfg)):
            out = [item for item in out if item["op_count"] == 2]
            self.assertEqual(len(out), 1, out)
            yield out[0]

    def test_eight_member_queued_ring_with_distinct_host_clocks(self):
        # Uneven progress at ~5.5 s, only ~0.1 s after predecessor drain.
        cfg = Config(hang_s=5)
        prefix, progress, end = fixture(world=8, lag=(0,))
        for r in range(8):
            prefix[8+r] = at(prefix[8+r], 5489)
        for row in progress:
            rank = row['rank']
            count = 8 if rank == 0 else 228
            row["channels"][0].update(send_count=count, recv_count=count)
        current = [at(e, 4300) for e in progress[-8:]]
        rows = prefix + progress[:8] + current
        for alert in self.compare(rows, cfg):
            self.assertEqual((alert['kind'], alert['roots']), ('undetermined', []))
            self.assertEqual((alert['candidate_kind'], alert['candidate_ranks']), ('H3', [0]))
            self.assertEqual(alert['comparisons'][0]['scores'], {0:16, **dict.fromkeys(range(1,8),456)})
        done = [at(e, 3900) for e in end]
        for e in done:
            e["channels"][0].update(send_count=256, recv_count=256)
        out = cuts(cfg, rows, done)
        self.assertEqual([r["kind"] for r in out if r["op_count"] == 2], ["undetermined", "resolved"])
        self.assertFalse(any(r.get('confirmed_kind') for r in out))
        # The same imbalance remains real if it persists after predecessor drain.
        for delta, expected in ((4899, 'undetermined'), (4900, 'H3')):
            extended = rows + [at(e, delta) for e in current]
            for alert in self.compare(extended, cfg):
                self.assertEqual(alert['kind'], expected)
                if expected == 'H3':
                    self.assertEqual(alert['min_local_stall_ms'], 5000)
                    self.assertEqual(alert['roots'], [0])

    def test_pending_minimum_promotes_once_before_completion(self):
        for tree, lag in ((False, (1,)), (True, (3,))):
            p, s, end = fixture(tree=tree, lag=lag)
            delayed = [at(e, 1100) for e in s[-4:]]
            out = cuts(self.cfg, p + s[-4:], delayed, [at(e, 1100) for e in end])
            self.assertEqual([r['kind'] for r in out], ['undetermined', 'H3', 'resolved'])
            self.assertEqual(out[1]['roots'], list(lag))
            self.assertEqual(out[1]['min_local_stall_ms'], 1100)
            self.assertEqual(out[1]['evidence_scope'], 'active_progress_plateau')
            self.assertFalse(out[1].get('observed_after_completion'))

    def test_one_peer_moved_after_a_past_plateau(self):
        p, s, _ = fixture()
        moved = [at(e, 20, int(e['rank']==2)) for e in s[-4:]]
        for row in self.compare(p+s+moved):
            self.assertEqual(row['kind'], 'undetermined')
        # Do not add two stationary runs. Requalify only after a fresh timeout.
        for delta, expected in ((999, 'undetermined'), (1000, 'H3')):
            for row in self.compare(p+s+moved+[at(e,delta) for e in moved]):
                self.assertEqual(row['kind'], expected)
                if expected == 'H3':
                    self.assertEqual(row['min_local_stall_ms'], 1000)

    def test_stale_or_insufficient_evidence_never_promotes(self):
        for case in ('one', 'missing', 'predecessor', 'terminal_conflict', 'host', 'layout', 'clock'):
            with self.subTest(case=case):
                p, s, _ = fixture()
                if case == 'one':
                    s = s[-4:]
                elif case == 'missing':
                    s.pop(0)
                elif case == 'predecessor':
                    # Standalone archived operation after retention trimming.
                    alert, = analyze(p[:4]+s, self.cfg)
                    self.assertEqual(alert['kind'], 'undetermined')
                    continue
                elif case == 'terminal_conflict':
                    p[-1]['_terminal_conflict'] = True
                elif case == 'host':
                    p[1]['host'] = None
                elif case == 'layout':
                    s[0]['channels'][0]['tree_parent'] = 3
                else:
                    s[0]['duration_ns'] -= 1
                for row in self.compare(p+s):
                    self.assertEqual((row['kind'], row['roots']), ('undetermined', []))
                    self.assertEqual((row['candidate_kind'], row['candidate_ranks']), ('H3', [1]))

    def test_admission_and_signature_proofs_still_use_a_single_cut(self):
        p, s, _ = fixture()
        for alert in self.compare(p + s[-4:-1]):
            self.assertEqual((alert['kind'],alert['roots']), ('H1', [3]))
        s[-1]['count'] += 128
        for alert in self.compare(p + s[-4:]):
            self.assertEqual((alert['kind'],alert['roots']), ('H2', [3]))
