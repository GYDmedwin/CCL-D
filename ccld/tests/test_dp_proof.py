"""Only joint, operation-specific evidence can produce a DP2 execution alert."""

import unittest
from ccld.analyzer.joint_live import LiveJoint
from ccld.analyzer.dp_prefix import MS
from ccld.tests.test_pair_wait import row


class Proof(unittest.TestCase):
    def setup_pair(self, *, offset=0, members=(2, 3), late=False, call_id=16, batch=1):
        self.events = []
        self.offset = offset
        self.now = 0
        self.ranks = members
        self.joint = LiveJoint(
            "test", {"0011": ("dp", members), "tp": ("tp", [2, 4])}, self.events.append, dp_phase=True
        )
        self.p = self.joint.prefix
        self.p.clock = lambda: self.now
        self.joint.hosts["0011"] = {0: "a", 1: "a"}
        for i in range(2):
            self.p.register(
                dict(comm_hash="0011", rank=i), members[i] // 8, (-offset * MS, -offset * MS)
            )
        for op in [4, 5, 6]:
            for i in (0, 1):
                self.p.observe(
                    dict(
                        row(i, 10 * op + offset, 10 * op + offset + 3),
                        _origin=members[i] // 8,
                        event="complete",
                        op_count=op,
                    ),
                    op * 10 * MS,
                )
        self.start = [100 + offset, 100 + offset + 300 * late]
        self.fences = []
        for i in range(2):
            if late and i == 1:
                self.p.observe(row(0, self.start[0], 210, 8000), 210 * MS)
                k = (members[1], 16, "dp", "0011", "allreduce", -1, 7, 4096)
                for t in [230, 260]:
                    self.p.call(
                        dict(key=k, active=True, started_ns=100 * MS, sampled_ns=t * MS), t * MS
                    )
                    self.tick(t)
                self.joint.publish(
                    dict(
                        event="source_decision",
                        kind="upstream_admission",
                        rank=members[1],
                        axis="dp",
                        comm_hash="0011",
                        op_count=7,
                        call_id=16,
                        call_started_ns=100 * MS,
                        roots=[members[1]],
                        basis="open_framework_call_and_missing_native_endpoint",
                    )
                )
                self.p.call(dict(key=k, active=False), 390 * MS)
            entry = self.start[i] * MS
            self.p.observe(
                dict(
                    event="entered",
                    rank=i,
                    world_size=2,
                    comm_hash="0011",
                    op_count=7,
                    mono_ns=entry,
                    count=4096,
                    _origin=members[i] // 8,
                ),
                entry - offset * MS,
            )
            fence = dict(
                event="input_fence",
                global_rank=members[i],
                entry_ns=entry,
                ready_ns=entry + MS,
                comm_hash="0011",
                op_count=7,
                coalesced=True,
                batch_index=0,
                batch_size=batch,
                batch_gen=4,
                call_id=call_id,
                _origin=members[i] // 8,
            )
            if late and i == 1:
                fence.update(enqueue_started_ns=100 * MS, enqueue_returned_ns=390 * MS)
            self.fences.append(fence)
            self.p.observe(fence, entry - offset * MS)

    def setUp(self):
        self.setup_pair()

    def tick(self, t, full=True, gap=False):
        self.now = t * MS
        self.p.poll(self.now, full, {"0011"} if gap else set())

    def samples(self, start=1, end=7, zero=False, skip=-1, issue=None):
        for j in range(start, end):
            t = 500 + j * 100
            for i in (0, 1):
                ts = t + self.offset
                if skip != i:
                    phase = dict(
                        key=("0011", 7, i),
                        state="pending" if issue == "pending" and not i else "ready",
                        query_begin_ns=(ts - 9) * MS,
                        ns=(ts - 8) * MS,
                        generation=30 + i,
                        _origin=self.ranks[i] // 8,
                    )
                    if i == 0:
                        if issue == "generation" and j > 3:
                            phase["generation"] += 1
                        if issue == "foreign":
                            phase["_origin"] = 7
                        if issue == "op":
                            phase["key"] = ("0011", 6, i)
                    self.p.phase(phase)
                r = row(
                    i,
                    self.start[i],
                    ts,
                    data=50000 * j * i + (8000 if self.start[0] != self.start[1] and i == 0 else 0),
                    send=i if zero else 10 * j,
                )
                r["_origin"] = self.ranks[i] // 8
                for ch in r["channels"]:
                    if not zero:
                        ch["recv_count"] = 10 * j - 1
                    if issue == "idle" and i and ch["id"] == 0:
                        ch["wait_data_spins"] = 0
                    if issue == "credit":
                        ch["wait_credit_spins"] = j
                    if issue == "both":
                        ch["send_count"] = ch["wait_data_spins"] = 0
                    if issue == "frozen" and not i:
                        ch["send_count"] = 1
                self.p.observe(r, t * MS)
            self.tick(t, full=not (issue == "partial" and j == 3))

    def get(self, event="source_decision"):
        return [x for x in self.events if x["event"] == event]

    def test_two_disjoint_windows(self):
        self.samples(end=6)
        self.assertFalse(self.get())
        self.samples(6, 10)
        (alert,) = self.get()
        self.assertEqual((alert["kind"], alert["roots"]), ("S2", [2]))
        x, y = alert["confirmation_intervals_ns"]
        self.assertLess(x[1], y[0])

    def test_zero_sends_after_ready(self):
        self.samples(zero=True)
        (alert,) = self.get()
        self.assertEqual((alert["kind"], alert["roots"], alert["peer"]), ("H3", [2], 3))
        self.assertIsNone(alert["kernel_started"])
        self.assertEqual(alert["scope"], "zero_send_after_input_ready")

    def test_mixed_replaces_admission(self):
        self.setup_pair(late=True)
        self.samples()
        first, mixed = self.get()
        self.assertEqual(mixed["supersedes"], first["source_id"])
        self.assertEqual(
            (mixed["kind"], mixed["roots"], mixed["compute_roots"], mixed["communication_roots"]),
            ("S3", [2, 3], [3], [2]),
        )

    def test_mismatched_batch_or_call(self):
        for kw in [dict(late=True, call_id=34), dict(late=True, batch=2)]:
            self.setup_pair(**kw)
            self.samples()
            self.assertEqual([x["kind"] for x in self.get()], ["upstream_admission"])

    def test_missing_or_wrong_phase(self):
        for zero in [True, False]:
            for mode in [
                "pending",
                "generation",
                "op",
                "foreign",
                "partial",
                "credit",
                "idle",
                "both",
                "frozen",
            ]:
                with self.subTest(zero=zero, mode=mode):
                    self.setup_pair()
                    self.samples(zero=zero, issue=mode)
                    self.assertFalse(self.get())
        self.setup_pair()
        self.samples(skip=1)
        self.assertFalse(self.get())

    def test_stale_shadow_and_conflicting_fence(self):
        self.samples(end=4)
        self.samples(4, 8, skip=1)
        self.assertFalse(self.get())
        self.setup_pair()
        self.p.observe(dict(self.fences[0], entry_ns=99 * MS), 120 * MS)
        self.samples(zero=True)
        self.assertFalse(self.get())

    def test_remote_same_host_clock(self):
        self.setup_pair(offset=789456, members=(16, 17))
        self.samples(zero=True)
        self.assertEqual(self.get()[0]["roots"], [16])

    def test_upstream_revises_confirmed(self):
        self.samples()
        self.joint.publish(
            dict(event="source_decision", axis="tp", rank=4, roots=[4], comm_hash="tp", op_count=5)
        )
        self.joint.publish(
            dict(
                event="chain_evidence",
                kind="tp_dp_stream",
                native=True,
                axis="tp",
                comm_hash="tp",
                op_count=5,
                rank=4,
                waiter=2,
                consumer=["0011", 7],
                tp_ns=1,
                wait_ns=2,
                dp_ns=3,
            )
        )
        self.tick(1150)
        self.tick(1160)
        (cancel,) = self.get("source_withdrawn")
        self.assertEqual(cancel["supersedes"], self.get()[0]["source_id"])
        self.assertEqual(cancel["reason"], "upstream_link")

    def test_gap_pause_and_clock_withdraw_once(self):
        for trigger in ["gap", "pause", "clock", "counter"]:
            self.setup_pair()
            self.samples(zero=True)
            if trigger == "gap":
                self.tick(1110, gap=True)
            if trigger == "pause":
                self.p.pause("0011")
            if trigger == "clock":
                self.p.register(dict(comm_hash="0011", rank=0), 5, (0, 0))
            if trigger == "counter":
                self.p.observe(row(1, 100, 1102, data=0), 1102 * MS)
            self.tick(1120)
            self.tick(1140)
            self.assertEqual(len(self.get("source_withdrawn")), 1)
            self.assertFalse(self.get("dp_live_withdrawn"))

    def test_first_completion_blocks_promotion(self):
        self.samples(end=4)
        self.p.observe(dict(row(0, 100, 840, send=35), event="complete"), 840 * MS)
        self.samples(4, 9)
        self.assertFalse(self.get())

    def test_normal_seal_keeps_history(self):
        self.samples()
        self.p.seal("0011", set())
        self.tick(1150, gap=True)
        self.assertFalse(self.get("source_withdrawn"))
        self.assertFalse(self.p.confirmed)
        self.assertFalse(self.p.live)
