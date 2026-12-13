import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.audit_dense_lifetime import audit, inspect


def good():
    return dict(dp_inputs_seen=3, dp_receipts_registered=3, dp_receipts_verified=3,
                dp_page_reads=3, dp_live_rechecked=2, bound_dp_inputs=2, late_after_terminal=1)


def owner(n):
    return dict(input_fence=n, dp_at_owner=n, dp_before_member_completion=n,
                dp_before_any_completion=n-1)


class AccountingTests(unittest.TestCase):
    def test_live_and_retired_are_distinct(self):
        result = audit([good()], [], owner(2), {"candidate":5}, 1, 3, True)
        self.assertTrue(result["accounted"])
        self.assertEqual((result["primary"], result["live_rechecked"], result["late_after_terminal"]), (0,2,1))

    def test_cancelling_errors_cannot_hide_under_global_total(self):
        a, b = good(), good()
        a["dp_inputs_seen"] -= 1
        b["dp_inputs_seen"] += 1
        self.assertFalse(audit([a,b],[1],owner(4),{},2,3)["accounted"])

    def test_health_expectation_is_explicit(self):
        events = dict(source_decision=1)
        self.assertTrue(audit([good()],[],owner(2),events,1,3)["accounted"])
        self.assertFalse(audit([good()],[],owner(2),events,1,3,True)["accounted"])

    def test_unknown_and_missing_evidence_fail_closed(self):
        for change in (dict(dp_lifecycle_unknown=1,late_after_terminal=0), dict(dp_capacity_drop=1),
                       dict(dp_inputs_unresolved=1), dict(dp_prebound=1), dict(dp_probes=1),
                       dict(dp_receipts_verified=2), dict(dp_live_rechecked=1)):
            self.assertFalse(audit([dict(good(),**change)], [], owner(2), {}, 1, 3)["accounted"])
        self.assertFalse(audit([good()], [], owner(1), {}, 1, 3)["accounted"])
        self.assertFalse(audit([good()], [], owner(2), {"coverage_gap":1}, 1, 3)["accounted"])
        self.assertFalse(audit([good()], [1], owner(2), {}, 2, 3)["accounted"])
        self.assertFalse(audit([good(),good()], [2], owner(4), {}, 2, 3)["accounted"])
        with self.assertRaises(ValueError):
            audit([dict(good(),dp_lifecycle_unknown=-1)],[],owner(2),{},1,3)

    def test_complete_and_truncated(self):
        with TemporaryDirectory() as t:
            run = Path(t)
            (run/"completed").touch()
            d = run/"diagnosis"
            d.mkdir()
            (d/"relay.json").write_text(json.dumps(dict(local_tp=good(),sealed_remote_nodes=[1])))
            (d/"p2p-registry.json").write_text(json.dumps(dict(dp_owner=owner(4))))
            (d/"relay-1.log").write_text(json.dumps(good())+"\n")
            online = d/"online.jsonl"
            online.write_text('{"event":"candidate"}\n')
            self.assertTrue(inspect(run,2,3,True)["accounted"])
            events = [dict(event="coverage_gap", reason="binary_queue_overflow", dropped_records=64, comm_hash="x"),
                      dict(event="coverage_gap", reason="frame_slot_busy", comm_hash="x"),
                      dict(event="operator_view", kind="absence_snapshot")]
            online.write_text("".join(json.dumps(row)+"\n" for row in events))
            result = inspect(run,2,3,True)
            self.assertEqual((result["accounted"], result["affected_domains"], result["coverage_gaps"],
                              result["queue_reported_lost_records"],result["advisory"]), (False,1,2,64,1))
            online.write_text('{"event":"cand')
            with self.assertRaises(ValueError):
                inspect(run,2,3,True)
            online.write_text("")
            with self.assertRaises(ValueError):
                inspect(run,2,3,True)
            (d/"relay-1.log").unlink()
            with self.assertRaises(ValueError):
                inspect(run,2,3,True)
