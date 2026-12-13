"""Transport integration for joint decisions. No fault schedule is passed to LiveJoint."""
import unittest
from unittest.mock import patch

from ccld.analyzer.joint_live import LiveJoint


class LiveDecisions(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.groups = {"d": ("dp", [0, 4]), "t": ("tp", [0, 1, 2, 3])}
        self.engine = LiveJoint("trial", self.groups, self.events.append)
        self.native = dict(event="complete", comm_hash="d", op_count=21, rank=0,
                           algorithm="Ring", wait_probe=True, world_size=2)
        self.alert = dict(category="slow", kind="S2", group="ring-wait",
                          comm_hash="d", op_count=21, roots=[1], communication_roots=[1])
        self.source = dict(event="source_decision", axis="tp", comm_hash="t", op_count=2041,
                           rank=3, roots=[3], basis="open_framework_call_and_missing_native_endpoint")
        self.edge = dict(event="chain_evidence", axis="tp", comm_hash="t", rank=3,
                         op_count=2041, kind="tp_dp_stream", waiter=0, consumer=["d", 21],
                         native=True, tp_ns=1, wait_ns=2, dp_ns=3)

    def test_source_and_symptom_use_different_rank_spaces(self):
        self.engine.publish(self.source)
        self.engine.publish(self.edge)
        self.engine.slow(self.alert)
        src, edge, out = self.events
        self.assertEqual((src["roots"], src["admission_component"]), ([3], "S1"))
        self.assertEqual(edge, self.edge)
        self.assertEqual(out["roots"], [])
        self.assertEqual(out["members"][out["local_roots"][0]], 4)
        self.assertEqual(out["upstream_links"][0]["rank"], 3)

    def test_late_evidence_revises_only_the_original(self):
        self.engine.slow(self.alert)
        self.engine.slow(dict(self.alert, op_count=22))
        self.engine.publish(self.source)
        self.engine.publish(self.edge)
        self.assertEqual(len(self.events), 5)
        self.assertEqual(self.events[-1]["supersedes"], self.events[0]["verdict_id"])
        self.assertEqual(self.events[1]["presentation"], "independent")

    def test_incomplete_pair_or_missing_probe_does_not_classify(self):
        self.engine.native(self.native)
        self.engine.native(dict(self.native, wait_probe=False, rank=1))
        self.engine.native(dict(self.native, comm_hash="t", rank=1))
        self.engine.native(dict(self.native, rank=2))
        self.engine.native(dict(self.native, world_size=4, rank=1))
        self.engine.native(dict(self.native, algorithm="Tree", rank=1))
        stats = self.engine.finish()
        self.assertEqual((stats["unavailable"], stats["partial"]), (4, 1))
        self.assertFalse(self.events)

    def test_duplicate_pair_revokes_link(self):
        self.engine.publish(self.source)
        self.engine.publish(self.edge)
        self.engine.slow(self.alert)
        self.engine.native(self.native)
        self.engine.native(self.native)
        self.assertEqual(self.events[-1]["event"], "ring_attachment_withdrawn")
        self.assertEqual(self.events[-1]["roots"], [1])

    def test_collect_in_reverse_and_flush_on_close(self):
        with patch("ccld.analyzer.joint_live.SlowWindows") as window:
            self.engine.native(dict(self.native, event="snapshot"))
            self.engine.native(dict(self.native, rank=1))
            self.engine.native(self.native)
            args, kwargs = window.return_value.add.call_args
            self.assertEqual((args[0], set(args[1]), args[2]), (21, {0, 1}, 2))
            self.assertEqual(len(kwargs["snapshots"][0]), 1)
            self.engine.close("d")
            self.engine.native(self.native)
            stats = self.engine.finish()
            window.return_value.flush.assert_called_once()
            self.assertEqual((stats["wait_records"], stats["operations"], stats["partial"]),
                             (2, 1, 0))
            self.assertEqual(stats["unavailable"], 1)

    def test_no_admission_label_for_pending_device_input(self):
        self.engine.publish(dict(self.source, basis="upstream_input"))
        self.assertNotIn("admission_component", self.events[0])

    def test_clock_domain_from_init_never_from_rank_id(self):
        for r in [1, 0]:
            self.engine.native(dict(event="comm_init", comm_hash="d", rank=r,
                                    world_size=2, host="node7"))
        with patch("ccld.analyzer.joint_live.SlowWindows") as window:
            self.engine.native(self.native)
            self.engine.native(dict(self.native, rank=1))
            self.assertEqual(window.return_value.add.call_args.kwargs["rank_hosts"],
                             {0: "node7", 1: "node7"})
        self.engine.close("d")
        self.assertNotIn("d", self.engine.hosts)

    def test_conflicting_host_fails_closed(self):
        init = dict(event="comm_init", comm_hash="d", rank=0, world_size=2, host="node7")
        self.engine.native(init)
        self.engine.native(dict(init, host="node8"))
        self.engine.native(self.native)
        self.assertEqual(self.events[-1]["event"], "coverage_gap")
        self.assertIn("d", self.engine.policy.invalid)

    def test_partial_init_is_not_clock_evidence(self):
        self.engine.native(dict(event="comm_init", comm_hash="d", rank=0, world_size=2, host="node7"))
        with patch("ccld.analyzer.joint_live.SlowWindows") as window:
            self.engine.native(self.native)
            self.engine.native(dict(self.native, rank=1))
            self.assertIsNone(window.return_value.add.call_args.kwargs["rank_hosts"])
