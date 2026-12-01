import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hpdc.scoring.holdout_adapters import flight, notice, v2
from hpdc.scoring.holdout_contract import H100, QWEN, load_plan, prepare, step_classes, validate_plan
from hpdc.scoring.holdout_report import summarize
from hpdc.scoring.holdout_run import evaluate, file_sha, seal
from hpdc.scoring.holdout_truth import generate


def arm(arena, cases, *, cold=False):
    modes = ["ccld"] if arena == QWEN else ["fr_watchdog", "ccld"] if cold else ["ccld", "off", "fr_request"]
    if arena == H100 and not cold and not cases:
        modes += ["off"]
    return validate_plan(dict(version=1, arena=arena, profile="cold" if cold else "steady", cases=cases, arms=modes))


def delay(case_id, step, rank, kind="host", **extra):
    return dict(id=case_id, step=step, source=rank, kind=kind, **(dict(bucket=1, duration_ms=500) | extra))


class CustodyTests(unittest.TestCase):
    def test_rank_projection_keeps_event_identity_private_and_sustained_windows(self):
        plan = arm(QWEN, [delay("sustained", 20, 0, last_step=22), delay("other", 22, 9, "input", bucket="last")])
        drain, neg = step_classes(plan)
        self.assertEqual(drain, [23])
        self.assertTrue(all(step not in neg for step in (20, 21, 22, 23)))
        self.assertEqual(step_classes(arm(QWEN, [])), ([], list(range(7, 49))))
        self.assertEqual(arm(H100, [])["arms"].count("off"), 2)
        with self.assertRaises(ValueError):
            arm(QWEN, plan["cases"] + [delay("colliding", 21, 8)])
        with TemporaryDirectory() as folder:
            staged = Path(folder) / "stage"
            prepare(plan, staged)
            meta = json.loads((staged/"execution.json").read_text())
            self.assertNotIn("cases", meta)
            p0 = json.loads((staged/"trainers/rank-0.json").read_text())
            self.assertEqual([r["step"] for r in p0["cases"]], [20, 21, 22])
            p9 = json.loads((staged/"trainers/rank-9.json").read_text())
            self.assertEqual(p9["cases"], [dict(step=22, source=9, kind="input", bucket="last", duration_ms=500)])

    def test_truth_resolves_native_dp_identity_and_distinguishes_group_and_rank(self):
        plan = arm(QWEN, [delay("fault", 19, 8, "post_send", bucket="last")])
        hosts = {str(r): "example-a" for r in range(32)}
        members = list(range(0, 32, 4))
        op = (19-1)*127+127
        layout = dict(hosts=hosts, communicators={"a": dict(ranks=members, period=127, first=1)})
        row = dict(kind="post_send", source=8, step=19, bucket=127, host="example-a", comm=10, op=op,
                   members=members, actual_local=2, onset_ns=[200, 210], end_ns=[400, 410])
        truth = generate(plan, layout, [row], {"19":"complete"}, clocks={"example-a":[(250, -10, 10)]})
        event = truth["events"][0]["segments"][0]
        self.assertEqual((event["answers"], event["operations"]), ([], [[10, op]]))
        self.assertEqual(event["operation_answers"], [["in_collective_stall", [10, op]]])
        self.assertEqual(event["recovery_ns"], [389, 421])
        self.assertEqual(event["end_ns"], 2_000_000_421)
        failed = generate(plan, layout, [dict(row, op=op+1)], {"19":"complete"}, clocks={"example-a":[(250, -10, 10)]})
        self.assertEqual(failed["step_coverage"]["19"], "gap")

    def test_cold_has_a_deadline_and_undefined_recovery(self):
        plan = arm(H100, [dict(id="cold", source=1, step=1, kind="skip", bucket=1)], cold=True)
        layout = dict(hosts={"0":"a", "1":"b"}, communicators={"1":dict(ranks=[0,1], period=1, first=1)})
        w = dict(step=1, source=1, host="b", kind="skip", bucket=1, op=1, onset_ns=[200,200])
        truth = generate(plan, layout, [w], {"1":"complete"}, rank_clocks={1:[(200, 195, 205)]}, cold_window={"end_ns":900})
        row = notice(1, 1, 1, 400, "observed_late_ranks", [1,1,[1]])
        report = summarize(truth, [row])
        result = report["events"]["cold"][0]
        self.assertIsNone(result["in_step_before_recovery"])
        self.assertIsNone(result["recovery_ns"])
        self.assertTrue(result["final_primary"][0]["exact"])

    def test_changed_raw_capture_prevents_scoring_and_failed_arm_remains_incomplete(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root/"run"
            raw.mkdir()
            (raw/"failure.log").write_text("trainer failed")
            plan = root/"custody.json"
            plan.write_text(json.dumps(arm(H100, [delay("host", 31, 0)])))
            sha = file_sha(plan)
            self.assertEqual(load_plan(plan, sha)["cases"][0]["step"], 31)
            checksum = root/"seal.json"
            seal(raw, checksum)
            report = root/"score"
            evaluate(raw, checksum, file_sha(checksum), plan, sha, "flight", report)
            result = json.loads((report/"SCORE.json").read_text())
            self.assertEqual(result["original"]["first_primary_counts"]["events"], {"unobserved":1})
            (raw/"failure.log").write_text("injected receipt")
            with self.assertRaises(ValueError):
                evaluate(raw, checksum, file_sha(checksum), plan, sha, "flight", root/"retry")


class AdapterTests(unittest.TestCase):
    def test_flight_and_duration_keep_their_independent_publication_times(self):
        layout = {"communicators":{"a":dict(first=1, period=1)}}
        acquired = {"requests":[dict(answer=dict(scope="collective_pending", sequence=31), decision_ns=200,
                                      native_start_assessment=dict(scope="gpu_start_not_observed", sequence=31, ranks=[1]),
                                      native_start_publication_return_ns=205)],
                    "completed_capture":dict(duration_only_decision_ns=351, all_read_ns=350,
                                             duration_only_answers=[dict(sequence=31, ranks=[1])])}
        self.assertEqual([row["observer_ns"] for row in flight(acquired, layout, "flight")], [200,205])
        self.assertEqual(flight(acquired, layout, "duration")[0]["observer_ns"], 351)
        decision = dict(decided_mono_ns=440, first_hop=[dict(comm="a",op=31,ranks=[0,1])], roots=[1,7])
        self.assertEqual(v2([decision], layout)[0]["target"], [10,31,[1]])

    def test_retrospective_primary_cannot_retime_a_hidden_answer(self):
        truth = dict(events=[dict(id="test",segments=[dict(step=31, onset_ns=[100,110], end_ns=900,
            recovery_ns=[300,310], verified_witness=True, operations=[[1,31]], operation_answers=[], fallback_answers=[],
            answers=[["root_rank",[1,31,[1]]]])])], step_coverage={"31":"complete","32":"complete","33":"complete"},
            negative_steps=[33], post_fault_drain_steps=[32])
        wrong = dict(notice(1,31,31,130,"root_rank",[1,31,[0]]), evidence_id="wrong")
        detail = dict(notice(1,31,31,200,"root_rank",[1,31,[1]]), evidence_id="good", presentation="detail")
        next_step = dict(notice(1,32,32,400,"root_rank",[1,32,[0]]), evidence_id="drain",
                         reassign={"wrong":"good","good":"good"})
        final = summarize(truth, [wrong, detail, next_step])
        self.assertEqual(final["original"]["events"]["test"]["first_primary"]["status"], "wrong")
        self.assertEqual(final["original"]["events"]["test"]["first_primary"]["wrong_objects_before_correct"], 1)
        reported = final["events"]["test"][0]
        self.assertFalse(reported["in_step_before_recovery"])
        self.assertEqual(reported["final_primary"][0]["observer_ns"], 400)
        self.assertEqual(final["primary_outside_annotated_windows"], 2)
        self.assertEqual(final["post_fault_drain_steps"]["primary_targets"], 1)
        self.assertEqual(final["negative_steps"]["steps"], [33])
