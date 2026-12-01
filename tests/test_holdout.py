import unittest

from hpdc.scoring.holdout_score import score


def segment(step, rank, *, onset=(100, 110)):
    return dict(step=step, onset_ns=list(onset), end_ns=1000,
                operations=[[3, step]], answers=[["observed_late_ranks", [3, step, [rank]]]])


def emitted(step, stamp, rank=None, **extra):
    row = dict(step=step, observer_ns=stamp, comm=3, op=step,
               phase="symptom" if rank is None else "localization",
               scope="collective_stall" if rank is None else "observed_late_ranks",
               target=None if rank is None else [3, step, [rank]])
    return dict(row, **extra)


class HoldoutTests(unittest.TestCase):
    def test_receipt_curve_counts_uncertain_onset_silence_and_health_burden(self):
        cases = [dict(id=str(i), segments=[segment(i, 7)]) for i in range(1, 5)]
        cases[2]["segments"][0]["answers"] = []
        data = dict(events=cases, step_coverage={str(i): "complete" for i in (1, 2, 3, 5, 6)},
                    negative_steps=[5, 6, 7])
        report = score(data, [emitted(1, 200, 7), emitted(5, 210), emitted(5, 225, 8), emitted(7, 240)])
        self.assertEqual(report["first_primary_accuracy"],
                         dict(correct=1, denominator=2, rate=.5, operation_only=1, incomplete=1))
        curve = report["subscriber_latency"]["first_correct_primary_ms"]
        self.assertEqual((curve["received"], curve["without_receipt"], curve["denominator"]), (1, 1, 2))
        self.assertEqual(curve["points"], [dict(ms=90/1e6, definitely_received=0, possibly_received=1),
                                           dict(ms=100/1e6, definitely_received=1, possibly_received=1)])
        self.assertEqual(report["negative_steps"], dict(registered=3, fully_observed=2, alerted=[5], receipts=2,
                                                        primary_targets=1, steps_with_primary=[5], receipts_per_100_steps=100))
        with self.assertRaises(ValueError):
            score(dict(data, events=cases + cases[:1]), [])

    def test_first_public_target_and_wrong_objects_before_the_correct_answer(self):
        truth = dict(events=[dict(id="fault", segments=[segment(2, 7)])],
                     step_coverage={"2": "complete"}, negative_steps=[])
        # Both timelines have the same first symptom, first correct answer and wrong-target count.
        rows = [emitted(2, 120), emitted(2, 150, 3), emitted(2, 160, 3), emitted(2, 200, 7)]
        later = [rows[0], rows[3], emitted(2, 240, 3), emitted(2, 250, 3)]
        early, late = (score(truth, r) for r in (rows, later))
        for name in ("first_signal_ms", "first_correct_ms"):
            self.assertEqual(early["events"]["fault"][name], late["events"]["fault"][name])
        for report, expected, stamp, rank, count in ((early, "wrong", 150, 3, 1), (late, "correct", 200, 7, 0)):
            first = report["events"]["fault"]["first_primary"]
            self.assertEqual((first["status"], first["observer_ns"], first["wrong_objects_before_correct"]),
                             (expected, stamp, count))
            self.assertEqual(first["targets"][0]["target"], [3, 2, [rank]])
            self.assertEqual(first, report["steps"][2]["fault"]["first_primary"])
            self.assertEqual(first, report["step_first_primary"][2])

    def test_two_concurrent_sources_and_unobserved_interval(self):
        truth = dict(events=[dict(id="a", segments=[segment(2, 1), segment(3, 1)]),
                             dict(id="b", segments=[segment(2, 7)]),
                             dict(id="c", segments=[segment(9, 2)])],
                     step_coverage={"2": "complete", "3": "complete", "4": "complete", "9": "gap"},
                     negative_steps=[4])
        rows = [emitted(2, 105), emitted(2, 114), emitted(2, 160, 1), emitted(2, 210, 8),
                emitted(2, 225, 7), emitted(4, 500, 2)]
        report = score(truth, rows)
        self.assertEqual(report["independent_events"], dict(total=3, fully_observed=2, matched=2, silent=0))
        self.assertEqual(report["injected_steps"]["all_sources_matched"], 1)
        self.assertEqual(report["totals"]["ambiguous_signal"], 2)
        self.assertEqual(report["totals"]["unmatched_primary"], 2)
        self.assertEqual(report["negative_steps"]["alerted"], [4])
        self.assertEqual(report["steps"][2]["a"]["boundary_ambiguous"], 1)
        self.assertEqual(report["events"]["a"]["first_primary"]["status"], "correct")
        self.assertEqual(report["events"]["b"]["first_primary"]["status"], "ambiguous")
        self.assertEqual(report["events"]["b"]["first_primary"]["wrong_objects_before_correct"], 0)
        self.assertEqual(report["events"]["c"]["first_primary"]["status"], "unobserved")
        self.assertIsNone(report["events"]["c"]["first_primary"]["wrong_objects_before_correct"])

    def test_reassigned_detail_only_counts_when_it_becomes_visible(self):
        truth = dict(events=[dict(id="a", segments=[segment(7, 1)])],
                     step_coverage={"7": "complete"}, negative_steps=[])
        rows = [emitted(7, 145, 1, phase="propagation", presentation="detail", evidence_id="a"),
                emitted(7, 200, 2, presentation="primary", evidence_id="b", reassign={"a": "a"})]
        report = score(truth, rows)
        self.assertEqual(report["events"]["a"]["first_correct_ms"], [90 / 1e6, 100 / 1e6])
        self.assertEqual(report["totals"]["visible_localizations"], 2)
        first = report["events"]["a"]["first_primary"]
        self.assertEqual((first["status"], first["observer_ns"], first["wrong_objects_before_correct"]),
                         ("ambiguous", 200, 0))
        self.assertCountEqual([x["assessment"] for x in first["targets"]], ["wrong", "correct"])

    def test_shared_clock_boundary_and_unrelated_operation_do_not_manufacture_blame(self):
        truth = dict(events=[dict(id="a", segments=[segment(2, 7, onset=(100, 105))]),
                             dict(id="b", segments=[segment(2, 7, onset=(110, 130))])],
                     step_coverage={"2": "complete"}, negative_steps=[])
        rows = [emitted(2, 115, 3, op=99), emitted(2, 120, 7)]
        report = score(truth, rows)
        self.assertEqual(report["step_first_primary"][2]["observer_ns"], 115)
        self.assertEqual(report["step_first_primary"][2]["status"], "ambiguous")
        self.assertEqual(report["independent_events"]["matched"], 0)
        for event in report["events"].values():
            self.assertIsNone(event["first_correct_ms"])
            self.assertEqual(event["first_primary"]["observer_ns"], 120)
            self.assertEqual(event["first_primary"]["status"], "ambiguous")
            self.assertEqual(event["first_primary"]["wrong_objects_before_correct"], 0)

    def test_demotion_preserves_first_wrong_across_a_sustained_event(self):
        truth = dict(events=[dict(id="s", segments=[segment(2, 1), segment(3, 1, onset=(200, 210))])],
                     step_coverage={"2": "complete", "3": "complete"}, negative_steps=[])
        rows = [emitted(2, 150, 8, evidence_id="old"),
                emitted(3, 240, 1, evidence_id="new", reassign={"old": "new"})]
        report = score(truth, rows)
        self.assertEqual(report["first_primary_counts"], dict(events={"wrong": 1}, steps={"wrong": 1, "correct": 1}))
        self.assertEqual(report["totals"]["demotions"], 1)
        self.assertEqual(report["events"]["s"]["first_primary"]["wrong_objects_before_correct"], 1)
        self.assertEqual(report["events"]["s"]["first_correct_ms"], [130 / 1e6, 140 / 1e6])

    def test_silence_is_right_censored_only_if_coverage_is_complete(self):
        truth = dict(events=[dict(id="a", segments=[segment(3, 2)])],
                     step_coverage={"3": "complete"}, negative_steps=[])
        report = score(truth, [])
        self.assertEqual(report["independent_events"]["silent"], 1)
        self.assertEqual(report["steps"][3]["a"]["observation_window_ms"], [890 / 1e6, 900 / 1e6])
        self.assertEqual(report["first_primary_counts"], dict(events={"silent": 1}, steps={"silent": 1}))
