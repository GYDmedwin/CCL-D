import unittest

from ccld.tools.pathvector.cascade import CascadeIndex
from ccld.tools.pathvector.notices import NoticeIndex


def notice(comm, ranks, scope, start, end, source=None):
    row = dict(comm=comm, op=9, phase="localization", scope=scope,
               target=[comm, 9, ranks], node="worker", reporting_rank=3,
               step=5, severity="Slow", stalled_ns=start, detected_ns=end)
    if source:
        row["evidence_source"] = source
    return row


class CascadePhaseTests(unittest.TestCase):
    def setUp(self):
        self.layout = {"communicators": {
            "1": {"ranks": [1, 2, 3, 4]}, "2": {"ranks": [1, 2, 3]},
            "3": {"ranks": [2, 3]},
        }}
        self.index = CascadeIndex(self.layout, gap_ms=0)
        self.upstream = notice(1, [4], "observed_late_ranks", 10, 60)
        self.input = notice(2, [1], "compute_input_pending", 20, 50, "CCL-D passive handoff")

    def test_overlapping_exact_input_remains_primary_in_both_arrival_orders(self):
        for order in ((self.upstream, self.input), (self.input, self.upstream)):
            index = CascadeIndex(self.layout, gap_ms=0)
            for row in order:
                result = index.observe(row, 90)
                if row is self.input:
                    identity = result["evidence_id"]
                    self.assertEqual(result["presentation"], "primary")
            self.assertEqual(index.graph.roots[identity], identity)

    def test_exact_host_evidence_can_explain_downstream_late_rank(self):
        host = notice(2, [1], "host_pre_enqueue_late", 20, 50, "CCL-D passive handoff")
        early = self.index.observe(self.upstream, 70)
        exact = self.index.observe(host, 80)
        self.assertNotEqual(early["primary_id"], exact["primary_id"])
        self.assertEqual(exact["presentation"], "primary")
        # Only the exact witness overlaps this subsequent operation.
        self.index.complete(dict(comm=2, op=9, node="worker", reporting_rank=3, completed_ns=110), 115)
        child = self.index.observe(notice(3, [2], "observed_late_ranks", 90, 100), 120)
        self.assertEqual(child["primary_id"], exact["evidence_id"])
        self.assertEqual(child["presentation"], "detail")

    def test_coarse_unconfirmed_and_multi_rank_evidence_still_folds(self):
        early = self.index.observe(self.upstream, 70)
        for scope, ranks, source in (("gpu_start_not_observed", [1], "CCL-D passive handoff"),
                                     ("compute_input_pending", [1], None),
                                     ("host_pre_enqueue_late", [1, 2], "CCL-D passive handoff")):
            result = self.index.observe(notice(2, ranks, scope, 20, 50, source), 80)
            self.assertEqual(result["primary_id"], early["evidence_id"])

    def test_same_operation_host_confirmation_stays_one_notice(self):
        merge = NoticeIndex()
        coarse = notice(2, [1], "observed_late_ranks", 20, 50)
        initial = self.index.observe(merge.observe(coarse), 60)
        host = notice(2, [1], "host_pre_enqueue_late", 20, 50, "CCL-D passive handoff")
        update = self.index.observe(merge.passive(host, 70, "observer"), 70)
        self.assertEqual(update["confirms_evidence_id"], initial["evidence_id"])
        self.assertEqual(update["presentation"], "detail")
