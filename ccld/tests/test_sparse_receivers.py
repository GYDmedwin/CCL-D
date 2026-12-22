"""Independent controls for sparse reception and prior same-stream waits."""
import struct
import unittest
from types import SimpleNamespace

from ccld.analyzer.exchange_progress import (
    _historical_receivers, _matched_receivers, _ReceiverHistory)
from ccld.analyzer.live import LiveAnalysis, Endpoint
from ccld.analyzer.ccld_analyze import Config
from ccld.analyzer.exchange_batch import native
from ccld.tests.test_exchange_proof import fixture
from ccld.tests.test_exchange_batch import wire


class SparseReceiverTests(unittest.TestCase):
    def sample(self, size=128, wait=10, parts=1):
        obs = SimpleNamespace(terminal={}, previous=dict.fromkeys(range(9), 9))
        for r in range(9):
            for p in range(9):
                if p != r:
                    obs.terminal[r,2*p] = (size,0,25,parts)
                    obs.terminal[p,2*r+1] = (size,wait,10,parts)
        return obs

    def history(self, sequences=range(1,9), **kw):
        ref = _ReceiverHistory(8)
        for seq in sequences:
            ref.remember(seq,self.sample(**kw))
        return ref

    def burst(self, count=5, ticks=200):
        obs = self.sample(size=8)
        for r in range(1,9):
            obs.terminal[0,2*r] = (128,0,20,1)
            obs.terminal[r,1] = (128,ticks if r <= count else 10,10,1)
        return obs

    def check(self, obs, history=None):
        spans = dict.fromkeys(range(9),100)
        self.assertIsNone(_matched_receivers(obs,0,spans,20,4))
        return _historical_receivers(obs,0,spans,20,4,10,history or self.history())

    def test_sparse_fanout_and_controls(self):
        proof = self.check(self.burst())
        self.assertEqual(proof['agreeing_receivers'],[1,2,3,4,5])
        self.assertEqual(proof['positive_receivers'],8)
        for kw in (dict(parts=2),dict(size=64),dict(wait=0),dict(wait=50),
                   dict(sequences=range(7,13))):
            self.assertIsNone(self.check(self.burst(),self.history(**kw)))
        self.assertIsNone(self.check(self.burst(4)))
        self.assertIsNone(self.check(self.burst(ticks=40)))

    def test_disjoint_receivers_vote_once_and_current_evidence_wins(self):
        obs = self.burst()
        # Two receivers can compare with four large current transfers.
        # For these receivers even an unhelpful history is irrelevant.
        history = _ReceiverHistory(8)
        for seq in range(1, 9):
            healthy = self.sample()
            for r in (1, 2):
                healthy.terminal[r, 7] = (128, 100, 10, 1)
            history.remember(seq, healthy)
        for r in (1, 2):
            for p in range(3, 7):
                obs.terminal[r, 2*p+1] = (128, 10, 10, 1)
                obs.terminal[p, 2*r] = (128, 0, 20, 1)
        proof = self.check(obs, history)
        self.assertEqual(proof['contemporary_receivers'], [1, 2])
        self.assertEqual(proof['historical_receivers'], [3, 4, 5])
        self.assertEqual(proof['agreeing_receivers'], [1, 2, 3, 4, 5])
        # A fourth receiver with both references cannot count twice.
        obs.terminal[5, 1] = (128, 10, 10, 1)
        self.assertIsNone(self.check(obs))
        # Even one conflicting large transfer must block historical rescue.
        obs.terminal[5, 1] = (128, 200, 10, 1)
        obs.terminal[5, 7] = (128, 50, 10, 1)
        obs.terminal[3, 10] = (128, 0, 20, 1)
        self.assertIsNone(self.check(obs))

    def test_only_past_operations_and_positive_lanes(self):
        self.assertIsNone(self.check(self.burst(), self.history(range(7, 15))))
        obs = self.burst()
        for p in range(2, 6):
            obs.terminal[1, 2*p+1] = (0, 0, 0, 1)
            obs.terminal[p, 2] = (0, 0, 0, 1)
        self.assertIsNone(self.check(obs))

    def test_shared_wait_and_missing_predecessor_are_not_votes(self):
        obs = self.burst()
        for p in range(2,9):
            obs.terminal[1,2*p+1] = (8,100,10,1)
        self.assertIsNone(self.check(obs))
        for r in (0,1):
            obs = self.burst()
            del obs.previous[r]
            self.assertIsNone(self.check(obs))
        obs = self.burst()
        obs.terminal[0,2] = (0,0,20,1)
        self.assertIsNone(self.check(obs))

    def test_budget_and_worst_wait_on_smaller_lane(self):
        ref = _ReceiverHistory(8,budget=18)
        obs = self.sample()
        obs.terminal[1,5] = (8,500,10,1)
        obs.terminal[1,7] = (0,9999,10,1)
        for seq in range(12):
            ref.remember(seq,obs)
        self.assertEqual(len(ref.rows),2)
        self.assertEqual(ref.controls(12,{(1,1):128})[1],[500,500])
        self.assertEqual(ref.used,18*24)

    @unittest.skipUnless(hasattr(native(),'ccld_receiver_controls_v1'),'native folding optional')
    def test_raw_and_folded_controls_match(self):
        records = [wire(e) for e in fixture(1,n=9) if e['event']=='exchange']
        def run(packed):
            analyzer = LiveAnalysis(Config(),lambda _:None)
            endpoint = Endpoint('test',0)
            data = b''.join(records)
            if packed:
                analyzer.receive(endpoint,data)
                self.assertEqual(analyzer.exchanges.packed_seals,1)
            else:
                analyzer._ordinary(endpoint.decoder,data)
            tracker = next(iter(analyzer.exchanges.trackers.values()))
            chunk = tracker.receivers['AllToAllv'].rows[-1][1]
            return sorted(struct.iter_unpack('<IIQQ',chunk))
        self.assertEqual(run(True),run(False))
