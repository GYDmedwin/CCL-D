import json
import tempfile
import unittest
from pathlib import Path

from ccld.analyzer.call_boundary import LocalBoundary, MS
from ccld.analyzer.frame_coverage import Rejoin, located


class Multi(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.f = Path(tmp.name)/"events"
        self.b = LocalBoundary(self.f, 0)
        self.b.lifecycle = self.b.multi = self.b.early = True
        self.b.frame_entries = {}
        self.b._state = lambda row: ("live", 510*MS)
        self.g = {"d": ("dp", [0, 8])}
        self.add(1)
        self.a, self.z = [dict(global_rank=0, pre_ready=True, axis="dp", batch_size=2,
            batch_index=i, batch_gen=4, serial=3+i, bucket=i+1, count=2_000_000,
            coalesced=True, started_ns=30*MS, returned_ns=56*MS, ready_ns=60*MS,
            enqueue_started_ns=10*MS, enqueue_returned_ns=20*MS,
            dtype_name="torch.float32", dp_native=["d", i+2, 0, 1, 91],
            dp_ticket=[111, 30, 500+i]) for i in range(2)]

    def add(self, n):
        self.b.observe(dict(event="entered", comm_hash="d", op="AllReduce",
            rank=0, op_count=n, count=17 if n == 1 else 2_000_000,
            mono_ns=(12+n*12)*MS, datatype="ncclFloat32"), self.g)

    def poll(self, *rows, now=500*MS):
        with self.f.open("a") as w:
            for row in rows:
                print(json.dumps(row), file=w)
        return list(self.b.poll(now))

    def test_late_equal_size_and_mixed_completion(self):
        self.assertEqual(self.poll(self.z), [])
        self.assertEqual(self.poll(self.a), [])
        self.assertEqual(self.b.stats["dp_prebound"], 2)
        self.add(2)
        self.assertEqual(self.poll(), [])
        self.add(3)
        self.b.observe(dict(comm_hash="d", event="complete", rank=0, op_count=2), self.g)
        rows = self.poll()
        self.assertEqual([r["op_count"] for r in rows], [3])
        self.assertNotIn("enqueue_started_ns", rows[0])
        self.assertEqual(rows[0]["evidence_scope"], "coalesced_dispatch")
        self.assertEqual(self.b.stats["dp_batch_open"], 1)
        self.assertEqual(self.b.stats["dp_live_over_250ms"], 1)
        self.assertEqual(self.b.stats["late_after_terminal"], 1)
        self.assertEqual(self.b.stats["dp_multi_verified"], 2)

    def test_lost_ticket_cannot_bind(self):
        self.add(2)
        self.add(3)
        self.b.observe(dict(comm_hash="d", event="frame_loss", op_count=2), self.g)
        rows = self.poll(self.a, self.z)
        self.assertEqual([r["op_count"] for r in rows], [3])
        self.assertEqual(self.b.stats["dp_lifecycle_unknown"], 1)

    def test_selective_retire(self):
        from ccld.analyzer.stream_chain import StreamChain
        chain = StreamChain()
        for i in (1, 2):
            chain.ingest(dict(event="work_link", src=["t",i], dst=["d"+str(i),3], rank=4), 55)
        chain.invalidate("d1")
        self.assertEqual(list(chain.links), [("t",2,4)])

    def test_multiple_live(self):
        self.add(2)
        self.add(3)
        self.assertEqual([r["op_count"] for r in self.poll(self.z, self.a)], [2, 3])

    def test_refuse_reused_token(self):
        self.add(2)
        self.add(3)
        self.assertFalse(self.poll(self.a, dict(self.z, dp_ticket=self.a["dp_ticket"])))
        self.assertEqual(self.b.stats["dp_identity_unavailable"], 2)

    def test_missing(self):
        self.add(2)
        self.add(3)
        self.assertFalse(self.poll(self.a))
        self.assertFalse(self.poll(now=32_000*MS))
        self.assertFalse(self.b.fences)

    def test_bad_manifest(self):
        for bad in [dict(dp_ticket=None), dict(dp_ticket=[111, 31, 501]),
                    dict(dp_native=["d", 3, 0, 1, 92]), dict(dp_native=["d", 2, 0, 1, 91]),
                    dict(batch_index=0), dict(serial=2), dict(dtype_name="torch.float16")]:
            with self.subTest(bad=bad):
                self.setUp()
                self.add(2)
                self.add(3)
                self.assertFalse(self.poll(self.a, dict(self.z, **bad)))

    def test_scoped(self):
        self.add(2)
        d = dict(event="dropped", comm_hash="d", rank=0, world_size=2, op_count=2,
                 reason="frame_slot_busy")
        self.assertTrue(located(d, self.g, self.b))
        for fields in (dict(rank=1), dict(op_count=3), dict(reason="binary_queue_overflow"),
                       dict(reason="multiple_collectives"), dict(dropped_records=1)):
            self.assertFalse(located(dict(d, **fields), self.g, self.b))


class Recovery(unittest.TestCase):
    def setUp(self):
        self.g = Rejoin()
        self.ranks = [0, 8]
        self.group = "dp", self.ranks
        self.loss = dict(event="frame_loss", comm_hash="d", op_count=5, rank=0,
                         world_size=2, reason="frame_slot_busy")
        self.assertTrue(self.g.pause(self.loss, self.group))

    def pair(self, n, who=(0, 1), **options):
        for i in who:
            r = dict(comm_hash="d", rank=i, op_count=n, world_size=2, _origin=i,
                     op="AllReduce", datatype="ncclFloat32", count=22, mono_ns=n*10)
            self.g.observe(dict(r, event="entered"), self.ranks)
            r.update(event="complete", start_mono_ns=n*10, mono_ns=n*10+2)
            if i:
                r.update(options)
            self.g.observe(r, self.ranks)

    def test_rejoin(self):
        self.pair(6)
        self.pair(7, [1])
        self.assertFalse(self.g.seal(True))
        self.pair(7, [0])
        self.assertFalse(self.g.seal(False))
        self.assertEqual(self.g.seal(True), [("d", 7)])
        self.assertTrue(self.g.stale("d", 7))
        self.assertFalse(self.g.stale("d", 8))
        self.assertFalse(self.g.stale("other", 7))

    def test_mismatch_and_duplicate(self):
        self.pair(6, count=30)
        self.pair(7)
        self.assertFalse(self.g.seal(True))
        self.pair(8, start_mono_ns=1)
        self.assertFalse(self.g.seal(True))
        self.pair(9)
        self.pair(9)
        self.pair(10)
        self.assertFalse(self.g.seal(True))
        self.pair(11)
        self.assertEqual(self.g.seal(True), [("d", 11)])

    def test_new_loss(self):
        self.pair(6)
        self.assertTrue(self.g.pause(dict(self.loss, op_count=7), self.group))
        self.pair(8)
        self.assertFalse(self.g.seal(True))
        self.pair(9, _origin=0)
        self.assertIn("d", self.g.blocked)
        self.assertFalse(self.g.seal(True))

    def test_permanent(self):
        self.g.observe(dict(self.loss, event="rank_stream_lost"), self.ranks)
        self.assertFalse(self.g.pause(self.loss, self.group))
        self.pair(6)
        self.pair(7)
        self.assertFalse(self.g.seal(True))

    def test_bound(self):
        for i in range(6, 5000):
            self.pair(i, who=[0])
        self.assertLessEqual(len(self.g.pending["d"]["ops"]), 2)
        self.assertFalse(self.g.seal(True))
