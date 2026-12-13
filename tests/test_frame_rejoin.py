"""Real relay and inline owner. No model or accelerator is required."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/dense-hierarchy"))
from domain_observer import PassiveCoordinator
from placement import tag
from tp_feed import TpFeed


class TestFrameRejoin(unittest.TestCase):
    def exercise(self, axis, ranks):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.dict(os.environ, dict(SLURM_NODEID='0', WORLD_SIZE='16',
                DENSE_FRAME_RECOVERY='1', DENSE_DP_LIFETIME='1', DENSE_CALL_SCOPE='1',
                DENSE_DP_MULTI='1', NCCL_CCLD_NODE_SOCKET=str(Path(tmp.name)/'socket'))):
            relay = TpFeed()
            marker = tag(axis, ranks)
            obs = SimpleNamespace(groups={}, first_op={}, primes={marker:(axis,ranks)}, nodes=2)
            output = []
            h = PassiveCoordinator(obs, output.append, 1)
            self.addCleanup(lambda: h.initialized and h.pool.close())
            c = '0000000000000001'
            now = time.monotonic_ns()

            def send(n, reason=None, full=True):
                nonlocal now
                now += 10_000_000
                raw = []
                for i in range(len(ranks)):
                    row = dict(event='entered', comm_hash=c, world_size=len(ranks), op_count=n,
                               rank=i, mono_ns=now+i, receipt_ns=now+i+10, op='AllReduce',
                               datatype='ncclFloat32', count=marker if n==1 else 2000000)
                    raw.append(row)
                    if i==0 and reason:
                        raw.append(dict(row,event="dropped",reason=reason))
                    else:
                        raw.append(dict(row,event='complete',start_mono_ns=now+i,mono_ns=now+i+100))
                batch = relay.update(map(json.dumps,raw), now)
                h.accept(now, [('native', r) for r in batch], full)

            send(1)
            send(2, "frame_slot_busy")
            self.assertIn(c, h.rejoin.pending)
            self.assertNotIn(c, h.pipeline.gapped)
            send(3)
            send(4, "frame_slot_busy")
            send(5)
            send(6, full=False)
            self.assertFalse(h.primed)
            self.assertIn(c, h.rejoin.pending)
            h.accept(now+1, [], True)
            self.assertEqual(h.rejoin.floor[c], 6)
            self.assertEqual(h.primed, set(ranks) if axis == "dp" else set())
            self.assertTrue(h.rejoin.stale(c, 6))
            send(7)
            send(8, "frame_budget_exhausted")
            send(9)
            send(10)
            self.assertEqual(h.rejoin.floor[c], 10)
            updates = [x['event'] for x in output if x.get('event','').startswith('coverage_')]
            self.assertEqual(updates, ['coverage_paused','coverage_restored']*2)
            send(11, "binary_queue_overflow")
            send(12)
            send(13)
            self.assertIn(c, h.pipeline.gapped)
            self.assertEqual(h.rejoin.floor[c], 10)
            self.assertFalse(any(x.get("roots") for x in output))

    def test_dp(self):
        self.exercise("dp", (0,4))

    def test_tp(self):
        self.exercise("tp", (0,1,2,3))
