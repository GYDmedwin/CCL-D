"""Within-operation Ring evidence is independent of repeated-window votes."""
from copy import deepcopy
from dataclasses import replace
import unittest

from ccld.analyzer.admission import release_anchor
from ccld.analyzer.ccld_analyze import Config
from ccld.analyzer.live import SlowWindow
from ccld.analyzer.service_evidence import service_witness
from ccld.tests.test_service_windows import HOSTS, event


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.sender = 1
        self.anchors = [release_anchor(o, {r: event(r, o) for r in HOSTS}, HOSTS) for o in (9, 10)]
        self.end = {}
        self.prev = {r: a[:2] for r, a in self.anchors[-1][1].items()}
        self.samples = {}
        for r in HOSTS:
            final = self.end[r] = event(r, 11, delay=6 if r == 5 else 0, duration=32)
            ch = final["channels"][0]
            ch.update(wait_data_spins=900 if r == 2 else 20,
                      wait_credit_spins=900 if r == 0 else 20, send_count=16, recv_count=16)
            self.samples[r] = []
            for k, t in enumerate((10, 14, 18, 22, 26)):
                sample = deepcopy(final)
                d = (t - (6 if r == 5 else 0)) * 1_000_000
                sample.update(event="snapshot", duration_ns=d, mono_ns=final["start_mono_ns"] + d)
                sample["channels"][0].update(send_count=1, recv_count=0,
                    wait_data_spins=100*k if r == 2 else 0 if r == self.sender else k,
                    wait_credit_spins=100*k if r == 0 else 0 if r == self.sender else k)
                self.samples[r].append(sample)

    def assess(self):
        return service_witness(self.end, self.samples, HOSTS, self.anchors,
                               self.prev, self.sender, (5,), 4, 1)

    def test_direction_and_entry_bounded_in_different_clock_domains(self):
        v = self.assess()
        self.assertEqual((v["status"], v["phase"]), ("corroborated", "after_progress"))
        self.assertEqual(v["paired_channels"], 1)
        self.assertGreater(v["entry_gap_lower_ms"], 1)
        self.assertLess(v["entry_gap_lower_ms"], 6)
        for e in self.samples[self.sender]:
            e["channels"][0]["send_count"] = 0
        self.assertEqual(self.assess()["phase"], "before_observed_progress")

    def test_clock_translation_does_not_change_result(self):
        before = self.assess()
        for r in HOSTS:
            if HOSTS[r] == HOSTS[1]:
                continue
            delta = 33_000_000_000_000
            for item in self.samples[r] + [self.end[r]]:
                item["mono_ns"] += delta
                item["start_mono_ns"] += delta
            for _, intervals in self.anchors:
                a, b, h = intervals[r]
                intervals[r] = (a + delta, b + delta, h)
            self.prev[r] = tuple(t + delta for t in self.prev[r])
        self.assertEqual(before, self.assess())

    def test_predecessor_or_inconclusive_clock_cannot_be_charged_as_mixed(self):
        a, b = self.prev[5]
        self.prev[5] = (a, self.end[5]["start_mono_ns"] - 1)
        self.assertEqual(self.assess()["status"], "ambiguous_admission")
        self.prev[5] = (a, b)
        self.anchors.pop()
        self.assertEqual(self.assess()["status"], "unbounded_admission")

    def test_no_informative_samples_does_not_prove_absence_of_progress(self):
        self.samples[3] = []
        self.assertEqual(self.assess()["status"], "insufficient_samples")

    def test_direction_alone_does_not_prove_an_independent_stall(self):
        for k, sample in enumerate(self.samples[self.sender]):
            sample["channels"][0]["recv_count"] = k
        self.assertEqual(self.assess()["status"], "no_post_entry_plateau")

    def test_another_quiet_peer_is_ambiguous(self):
        for sample in self.samples[3]:
            sample["channels"][0].update(wait_data_spins=0, wait_credit_spins=0)
        self.assertEqual(self.assess()["status"], "incomplete_peer_witness")

    def test_opposite_sides_must_grow_in_same_channel(self):
        for r in self.end:
            for sample in self.samples[r]+[self.end[r]]:
                sample["n_channels"] = 2
                first = sample["channels"][0]
                second = dict(first, id=1, wait_credit_spins=0)
                first["wait_data_spins"] = 0
                sample["channels"].append(second)
        self.assertEqual(self.assess()["status"], "missing_opposite_wait")

    def test_stale_link_duplicate_counter_rollback_and_coverage(self):
        orig = self.samples[2][2]
        for key, val in (("op_count", 10), ("comm_hash", "other"), ("rank", 7),
                         ("mono_ns", self.samples[2][1]["mono_ns"]), ("wait_probe", False)):
            with self.subTest(key=key):
                self.samples[2][2] = dict(orig, **{key: val})
                self.assertEqual(self.assess()["status"], "inconsistent_samples")
        self.samples[2][2] = orig
        for k, v in (("ring_prev", 3), ("wait_data_spins", 0), ("id", 3), ("send_count", -1)):
            with self.subTest(k=k):
                ch = orig["channels"][0]
                orig["channels"] = [dict(ch, **{k: v})]
                self.assertEqual(self.assess()["status"], "inconsistent_samples")
                orig["channels"] = [ch]
        self.end[2]["coverage"] = "completion_only"
        self.assertEqual(self.assess()["status"], "inconsistent_samples")

    def test_integration_does_not_count_snapshots_as_multiple_operations(self):
        cfg = Config(baseline_scope="signature", window_s=.02, baseline_rounds=5,
                     repeats=2, ring_wait_phases=True, hang_s=.5)
        for repeats in (2, 4):
            items = []
            window = SlowWindow("c", replace(cfg, repeats=repeats), items.append)
            for op in range(1,11):
                window.add(op, {r: event(r,op) for r in HOSTS}, 8, HOSTS)
            window.add(11, self.end, 8, HOSTS, self.samples)
            window.flush()
            row, = [x for x in items if x.get("group") == "ring-service"]
            single, = [x for x in items if x.get("group") == "ring-operation"]
            self.assertEqual(single["service_evidence"]["status"], "corroborated")
            self.assertEqual((single["candidate_kind"],single["roots"]),("S3",[]))
            self.assertEqual((row["detections"],row["kind"],row["roots"]), (1,"detected",[]))
            self.assertEqual(row["communication_candidates"], [1])
            self.assertEqual(row["compute_candidates"], [5])


class PhaseBudgetTest(unittest.TestCase):
    def setUp(self):
        from ccld.analyzer.live import Communicator

        self.rows = []
        self.comm = Communicator("c", 8, Config(ring_wait_phases=True), self.rows.append)
        self.comm.observed = {r: 0 for r in HOSTS}

    def feed(self, op, n=1):
        for t in range(1,n+1):
            self.comm.add(dict(event(0, op, duration=t), event="snapshot"))

    def test_sparse_followers_cannot_evict_an_earlier_inflight_operation(self):
        self.feed(1,5)
        for op in range(2,81):
            self.feed(op)
        self.assertEqual(len(self.comm.phase_samples[1][0]),5)
        self.assertEqual(self.comm.phase_size,84)
        for op in range(1,81):
            for r in HOSTS:
                self.comm.add(event(r, op, duration=10))
        self.comm.ended = set(HOSTS)
        self.comm.evaluate(False)
        self.assertFalse(self.comm.gap)
        self.assertEqual((self.comm.phase_samples, self.comm.phase_size), ({}, 0))

    def test_exhaustion_cannot_be_repaired_by_an_unmarked_suffix(self):
        self.comm.PHASE_SAMPLES_PER_MEMBER = 1
        self.feed(1,6)
        self.feed(2,3)
        self.assertEqual(self.comm.phase_size,6)
        self.assertEqual(self.comm.phase_lost,{2})
        self.comm._take_phases(1)
        self.feed(2)
        states = {r: event(r,2) for r in HOSTS}
        result = self.comm._take_phases(2, states)
        self.assertIsNone(result)
        self.assertEqual(service_witness(states,result,HOSTS,(),None,3,(),4,1)["status"],
                         "phase_budget_exhausted")
        self.assertFalse(self.comm.phase_lost)
        self.assertEqual(self.comm.phase_size,0)

    def test_one_long_stall_is_bounded_and_reset_clears_history(self):
        self.feed(1,80)
        self.assertEqual(self.comm.phase_size,self.comm.MAX_PHASE_SNAPSHOTS)
        self.comm.mark_gap(1,"source unavailable")
        self.assertEqual(self.comm.phase_size,0)
        self.assertEqual(self.comm.phase_samples,{})
        self.assertFalse(self.comm.phase_lost)
