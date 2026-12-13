"""Fail closed when a live cross-domain receipt is incomplete."""

import unittest

from ccld.analyzer.stream_chain import MS, StreamChain


def state(c, n, rank, stamp, scope="host_pre_enqueue_late"):
    return dict(key=[c, n], axis=c, ranks=[rank], entries={0: stamp}, scope=scope)


class TestStreamChain(unittest.TestCase):
    def setUp(self):
        self.t = 500 * MS
        self.chain = StreamChain()
        self.work = dict(
            event="work_link",
            src=["tp", 5],
            dst=["dp", 7],
            rank=0,
            entry_ns=12,
            wait_ns=13,
            dst_ns=14,
            queue=["tp", 5, 0, 3, 25],
        )
        self.tps = [state("tp", n, 1, n + 7) for n in (3, 4, 5)]
        self.dp = state("dp", 7, 0, 14, "compute_input_pending")
        self.gaps = set()
        self.live = self.tps + [self.dp]
        self.out = []
        self.src = dict(
            event="boundary_evidence",
            axis="tp",
            comm_hash="tp",
            rank=1,
            op_count=5,
            kind="upstream_admission",
        )

    def barrier(self):
        self.src = dict(
            event="boundary_evidence",
            axis="pp",
            comm_hash="pp",
            rank=9,
            ordinal=11,
            witness=["pp", 27, 0],
            peer=1,
            kind="upstream_admission",
        )
        for row in self.tps[1:]:
            row["scope"] = "unresolved"
        self.live.append(state("dp", 9, 1, 17))
        self.chain.ingest(
            dict(event="pp_sync", global_rank=1, key=["pp", 27, 0], sampled_ns=300 * MS, since=5 * MS), self.t
        )

    def resolve(self):
        self.chain.note(self.src, self.t)
        if self.work:
            self.chain.ingest(self.work, self.t)
        for _ in range(2):
            self.chain.resolve([dict(live=self.live)], self.gaps, self.t, self.out.append)
        return [x["kind"] for x in self.out]

    def test_link_once(self):
        self.assertEqual(self.resolve(), ["tp_dp_stream"])

    def test_missing_wait(self):
        self.work = None
        self.assertEqual(self.resolve(), [])

    def test_wrong_entry(self):
        self.work["entry_ns"] += 1
        self.assertEqual(self.resolve(), [])

    def test_after_bucket(self):
        self.work["wait_ns"] = 16
        self.assertEqual(self.resolve(), [])

    def test_gap(self):
        self.gaps.add("dp")
        self.assertEqual(self.resolve(), [])

    def test_queue(self):
        self.barrier()
        self.assertEqual(self.resolve(), ["pp_blocked_admission", "pp_tp_dp_queue"])

    def test_nonconsecutive(self):
        self.barrier()
        del self.live[1]
        self.assertEqual(self.resolve(), ["pp_blocked_admission"])

    def test_queue_receipt_before_fence(self):
        self.barrier()
        self.work["native"] = True
        q = self.work.pop("queue")
        self.chain.ingest(dict(event="queue_receipt", queue=q, src=["tp", 5], rank=0, entry_ns=12), self.t)
        self.assertEqual(self.resolve(), ["pp_blocked_admission", "pp_tp_dp_queue"])
        self.assertFalse(self.chain.pre)

    def test_queue_identity_cannot_prove_gpu_ready(self):
        self.src["kind"] = "tp_tail_pending"
        self.tps[-1]["scope"] = "gpu_start_not_observed"
        self.chain.ingest(
            dict(event="queue_receipt", queue=self.work["queue"], src=["tp", 5], rank=0, entry_ns=12), self.t
        )
        self.assertEqual(self.resolve(), [])

    def test_frontier_advance(self):
        self.barrier()
        self.resolve()
        self.out.clear()
        self.live[0]["scope"] = "completed"
        self.live[1]["scope"] = "host_pre_enqueue_late"
        self.chain.resolve([dict(live=self.live)], set(), self.t + 35 * MS, self.out.append)
        self.assertEqual(self.out, [])

    def test_pp_closed(self):
        self.barrier()
        self.chain.note(self.src, self.t)
        self.chain.ingest(self.work, self.t)
        self.chain.resolve([dict(live=self.live)], set(), self.t, self.out.append, lambda _: False)
        self.assertEqual(self.out, [])

    def test_recreated_stream(self):
        self.barrier()
        self.work["queue"][3] = 4
        self.assertEqual(self.resolve(), ["pp_blocked_admission"])

    def test_stale_sync(self):
        self.barrier()
        self.t += 141 * MS
        self.assertEqual(self.resolve(), [])

    def test_different_peer(self):
        self.barrier()
        self.src["peer"] = 2
        self.assertEqual(self.resolve(), [])

    def test_no_ready_input(self):
        self.src["kind"] = "tp_tail_pending"
        self.tps[-1]["scope"] = "gpu_start_not_observed"
        self.assertEqual(self.resolve(), [])

    def test_capacity(self):
        self.chain = StreamChain(1)
        self.chain.ingest(dict(self.work, rank=2), self.t)
        self.assertEqual(self.resolve(), ["stream_chain_capacity", "tp_dp_stream"])


class NativeReceipt(unittest.TestCase):
    def evidence(self, change=None):
        from ccld.analyzer.call_boundary import LocalBoundary
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as path:
            feed = LocalBoundary(Path(path) / "calls", 0)
            groups = {"a": ("tp", [0, 1, 2, 3]), "b": ("dp", [1, 5])}

            def entry(c, n, r, stamp):
                feed.observe(
                    dict(
                        event="entered",
                        comm_hash=c,
                        op_count=n,
                        rank=r,
                        mono_ns=stamp,
                        op="AllReduce",
                        count=2222222,
                    ),
                    groups,
                )

            w = dict(
                event="wait_observation",
                comm_hash="b",
                op_count=8,
                rank=0,
                producer_comm="a",
                producer_op=6,
                producer_rank=1,
                active=True,
                wait_source="transparent_device",
                wait_began_ns=12,
                mono_ns=14,
            )
            if isinstance(change, dict):
                w.update(change)
            feed.observe(w, groups)
            self.assertEqual(list(feed.poll(14)), [])
            entry("a", 6, 1, 10)
            entry("b", 8, 0, 13)
            if change == "conflict":
                feed.observe(dict(w, producer_op=7), groups)
            if change == "end":
                feed.observe(dict(event="comm_end", comm_hash="a"), groups)
            return list(feed.poll(19))

    def test_linked_terminal(self):
        from ccld.analyzer.wait_history import WaitHistory

        h = WaitHistory(capacity=1, grace=50)
        k = ("a", 2, 0)
        h.retain_linked(k, 10, 20, 100)
        self.assertEqual(h.completed(k, 110), (10, 20))
        self.assertIsNone(h.completed(k, 151))
        h.retain_linked(k, 10, 30, 120)
        self.assertIsNone(h.completed(k, 130))
        self.assertEqual(h.lost, 1)
        h.retain_linked(("b", 5, 0), 10, 20, 132)
        self.assertEqual(len(h.terminal), 1)

    def test_ordered_wait(self):
        links = self.evidence()
        self.assertEqual(len(links), 1)
        self.assertTrue(links[0]["native"])
        self.assertEqual(links[0]["rank"], 1)

    def test_reject_ineligible(self):
        for change in (
            "conflict",
            "end",
            dict(active=False),
            dict(producer_rank=2),
            dict(wait_began_ns=8),
            dict(wait_began_ns=15),
            dict(wait_source="transparent_host"),
            dict(producer_op=7),
            dict(mono_ns=12),
        ):
            with self.subTest(change=change):
                self.assertEqual(self.evidence(change), [])
