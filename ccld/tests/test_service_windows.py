"""Mixed stalls on a real Ring topology, with different host-clock origins."""

from dataclasses import replace
import unittest

from ccld.analyzer.admission import fresh_arrivals
from ccld.analyzer.ccld_analyze import Config, analyze_comm
from ccld.analyzer.live import SlowWindow


def event(rank, op, delay=0, duration=1, sender=1):
    start = (100 + 60 * op + (rank // 4) * 200000 + delay) * 1_000_000
    return dict(
        event="complete",
        rank=rank,
        world_size=8,
        comm_hash="c",
        op_count=op,
        start_mono_ns=start,
        mono_ns=start + duration * 1_000_000,
        duration_ns=duration * 1_000_000,
        algorithm="Ring",
        op="AllReduce",
        count=256,
        datatype="float32",
        protocol="Simple",
        reduction_op="sum",
        wait_probe=True,
        n_channels=1,
        channels=[
            dict(
                id=0,
                ring_prev=(rank - 1) % 8,
                ring_next=(rank + 1) % 8,
                send_rate=0.5,
                recv_rate=0.5,
                send_count=1,
                recv_count=1,
                wait_data_spins=1,
                wait_credit_spins=100 if (rank + 1) % 8 == sender else 1,
            )
        ],
    )


HOSTS = {r: str(r // 4) for r in range(8)}


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(
            baseline_scope="signature",
            window_s=0.02,
            baseline_rounds=5,
            repeats=2,
            ring_wait_phases=True,
            hang_s=0.5,
        )

    def run_trace(self, patterns, cfg=None):
        rows = []
        windows = SlowWindow("c", cfg or self.cfg, rows.append)
        for op, name in enumerate(["ok"] * 10 + patterns, 1):
            late = 5 if name == "mixed" else None
            sender = 3 if name == "other" else 1
            states = {
                r: event(r, op, 6 if r == late else 0, 1 if name == "ok" else 20, sender)
                for r in range(8)
            }
            if name == "invalid":
                states[0]["channels"][0]["ring_prev"] = 2
            if name == "clock":
                states[1]["start_mono_ns"] = None
            if name == "tie":
                for v in states.values():
                    v["channels"][0]["wait_credit_spins"] = 1
            windows.add(op, states, 8, HOSTS)
        windows.flush()
        return [row for row in rows if row.get("group") == "ring-service"]

    def test_intervening_healthy_calls_cannot_vote_or_clear(self):
        rows = self.run_trace(["send", "ok", "send", "ok", "send"])
        self.assertEqual([x["kind"] for x in rows], ["detected", "detected", "S2"])
        self.assertEqual(rows[-1]["supporting_ops"], [11, 13, 15])
        self.assertEqual(rows[-1]["communication_roots"], [1])
        self.assertEqual(rows[-1]["compute_roots"], [])

    def test_change_in_role_starts_a_new_series(self):
        rows = self.run_trace(["send", "send", "mixed", "mixed", "mixed"])
        self.assertEqual([x["detections"] for x in rows], [1, 2, 1, 2, 3])
        self.assertEqual(rows[-1]["kind"], "S3")
        self.assertEqual(rows[-1]["compute_roots"], [5])
        self.assertEqual(rows[-1]["communication_roots"], [1])

    def test_insufficient_or_stale_evidence_never_confirms(self):
        for conflict in ("invalid", "other", "clock", "tie"):
            with self.subTest(conflict=conflict):
                rows = self.run_trace(["send", "send", conflict, "ok", "send"])
                self.assertEqual(rows[-1]["detections"], 1)
        rows = self.run_trace(["send", "send"] + ["ok"] * 12 + ["send"])
        self.assertEqual(rows[-1]["detections"], 1)

    def test_no_false_confirmation_from_one_window(self):
        rows = self.run_trace(["mixed"] * 4, replace(self.cfg, window_s=5))
        self.assertEqual([x["kind"] for x in rows], ["detected"])
        self.assertEqual(self.run_trace(["ok"] * 100), [])

    def test_disabled_and_repeat_override(self):
        self.assertEqual(self.run_trace(["mixed"] * 5, replace(self.cfg, ring_wait_phases=False)), [])
        rows = self.run_trace(["mixed"] * 4, replace(self.cfg, repeats=4))
        self.assertEqual([r["kind"] for r in rows], ["detected"] * 3 + ["S3"])

    def test_queued_entry_contributes_no_fresh_delay(self):
        states = {r: event(r, 5, 6 if r == 5 else 0, 20) for r in range(8)}
        previous = {r: (x["start_mono_ns"] - 10_000_000, x["start_mono_ns"]) for r, x in states.items()}
        self.assertEqual(fresh_arrivals(states, HOSTS, previous)[5], 0)
        self.assertIsNone(fresh_arrivals(states, {**HOSTS, 5: "solo"}, previous))

    def test_partial_completion_is_not_a_signature_error(self):
        states = [event(r, 5, duration=1 if r == 2 else 700) for r in range(8)]
        for x in states:
            if x["rank"] != 2:
                x["event"] = "snapshot"
        (row,) = analyze_comm("c", states, self.cfg)
        self.assertEqual((row["kind"], row["roots"]), ("undetermined", []))
        states[7]["count"] -= 1
        (row,) = analyze_comm("c", states, self.cfg)
        self.assertEqual((row["kind"], row["roots"]), ("H2", [7]))

    def test_recovered_hang_cannot_vote_again_as_slow(self):
        from ccld.analyzer.live import Communicator

        rows = []
        comm = Communicator("c", 8, self.cfg, rows.append)
        comm.observed = {r: int(r != 5) for r in range(8)}
        comm.pending[1] = {
            r: dict(event(r, 1, duration=700), event="snapshot") for r in range(8) if r != 5
        }
        comm.evaluate(True)
        self.assertEqual([(x["kind"], x["roots"]) for x in rows], [("H1", [5])])
        comm.pending[1] = {r: event(r, 1, duration=700) for r in range(8)}
        comm.evaluate(True)
        self.assertEqual(rows[-1]["kind"], "resolved")
        self.assertFalse(comm.completed_by_time)
        comm.pending[2] = {r: event(r, 2) for r in range(8)}
        comm.evaluate(True)
        self.assertEqual([x[1] for x in comm.completed_by_time], [2])

    def test_local_absence_needs_missing_producer_heartbeat(self):
        from ccld.analyzer.live import Communicator

        for arrived in (True, False):
            rows = []
            comm = Communicator("c", 8, self.cfg, rows.append)
            comm.rank_hosts = HOSTS.copy()
            comm.observed = {r: int(r != 5) for r in range(8)}
            comm.pending[1] = {
                r: dict(event(r, 1, duration=520), event="snapshot") for r in range(8) if r != 5
            }
            start = comm.pending[1][4]["start_mono_ns"]
            def pulse(ns):
                comm.add(dict(event="heartbeat", rank=5, world_size=8, op_count=0, mono_ns=ns))
                comm.evaluate(True)
            pulse(start + 499_999_999)
            self.assertEqual((rows[-1]["kind"], rows[-1]["roots"]), ("undetermined", []))
            self.assertEqual(rows[-1]["candidate_ranks"], [5])
            if arrived:
                # Admission occurred before the deadline but reached us later.
                comm.add(dict(event(5, 1, delay=480, duration=40), event="snapshot"))
                comm.evaluate(True)
                self.assertNotIn("H1", [r["kind"] for r in rows])
            else:
                pulse(start + 500_000_000)
                self.assertEqual((rows[-1]["kind"], rows[-1]["roots"]), ("H1", [5]))
                self.assertEqual(rows[-1]["absence_check"], "same_host_heartbeat")

    def test_shrinking_absence_needs_a_fresh_witness(self):
        from ccld.analyzer.live import Communicator

        rows = []
        comm = Communicator("c", 8, self.cfg, rows.append)
        comm.observed = {r: int(r not in (4, 5)) for r in range(8)}
        comm.pending[1] = {
            r: dict(event(r, 1, duration=900), event="snapshot") for r in range(8) if r not in (4, 5)
        }
        comm.evaluate(True)
        comm.pending[1][4] = dict(event(4, 1, duration=20), event="snapshot")
        comm.observed[4] = 1
        comm.evaluate(True)
        comm.evaluate(True)
        self.assertEqual([x["kind"] for x in rows], ["undetermined", "undetermined"])
        self.assertEqual(rows[-1]["candidate_ranks"], [5])
        self.assertEqual(rows[-1]["roots"], [])
        comm.pending[1][4] = dict(event(4, 1, duration=600), event="snapshot")
        comm.evaluate(True)
        self.assertEqual((rows[-1]["kind"], rows[-1]["roots"]), ("H1", [5]))

    def test_inherited_ring_cohort_is_not_a_second_vote(self):
        from collections import defaultdict
        from ccld.analyzer.ccld_analyze import slow_decision

        def check(count, queued):
            group = {
                r: event(r, count, 18 if r in (1, 5) else 0, 1 if r in (1, 5) else 19) for r in range(8)
            }
            prev = {r: v["start_mono_ns"] + (1 if queued else -10_000_000) for r, v in group.items()}
            return slow_decision(
                "c",
                count,
                group,
                "ring",
                count,
                list(group),
                None,
                1,
                "dynamic",
                votes,
                self.cfg,
                HOSTS,
                predecessor=prev,
            )

        votes = defaultdict(int)
        self.assertEqual(check(1, False)["kind"], "detected")
        self.assertEqual(check(2, True)["entry_check"], "overlapping_predecessor")
        self.assertEqual(votes["ring:entry"], 1)
        self.assertEqual(check(3, False)["roots"], [1, 5])

    def test_single_rank_needs_new_delay_not_just_a_loaded_queue(self):
        from collections import defaultdict
        from ccld.analyzer.ccld_analyze import slow_decision

        group = {r: event(r, 2, 18 if r == 6 else 0, 1 if r == 6 else 19) for r in range(8)}
        votes = defaultdict(int)
        prev = {r: v["start_mono_ns"] - 100_000 for r, v in group.items()}
        out = slow_decision(
            "c",
            2,
            group,
            "ring",
            2,
            list(group),
            None,
            1,
            "dynamic",
            votes,
            self.cfg,
            HOSTS,
            predecessor=prev,
        )
        self.assertEqual((out["kind"], out["roots"], out["compute_candidates"]), ("detected", [], [6]))
        self.assertFalse(votes)

    def test_smaller_ambiguous_tail_cannot_erase_window_winner(self):
        from ccld.analyzer.ring_wait import ServiceWindows

        tracker = ServiceWindows(self.cfg)
        for i in range(5):
            tracker.consider(i, {r: event(r, i) for r in range(8)}, {1: 0, 5: 0}, False, self.cfg)
        for window in range(1, 4):
            n = 5 + window * 2
            strong = {r: event(r, n, duration=25) for r in range(8)}
            tail = {r: event(r, n + 1, duration=8, sender=3) for r in range(8)}
            if window == 2:
                for x in tail.values():
                    x["channels"][0]["wait_credit_spins"] = 1
            tracker.consider(n, strong, {1: 0, 5: 0}, True, self.cfg)
            tracker.consider(n + 1, tail, {1: 0, 5: 0}, True, self.cfg)
            op, _, row = tracker.flush(window, self.cfg)
            self.assertEqual(op, n)
            self.assertEqual(row["detections"], window)
        self.assertEqual(row["communication_roots"], [1])

    def test_entry_votes_expire_during_unrelated_activity(self):
        from collections import defaultdict
        from ccld.analyzer.ccld_analyze import slow_decision

        votes = defaultdict(int)
        kinds = []
        for i in (1, 2, 30, 31):
            states = {r: event(r, i, 18 if r == 1 else 0, 1 if r == 1 else 19) for r in range(8)}
            item = slow_decision(
                "c", i, states, "ring", i, list(states), None, 1, "dynamic", votes, self.cfg, HOSTS
            )
            kinds.append(item["kind"])
        self.assertEqual(kinds, ["detected", "S1", "detected", "S1"])

    def test_whole_group_stall_separates_two_admission_episodes(self):
        from collections import defaultdict
        from ccld.analyzer.ccld_analyze import slow_decision

        votes = defaultdict(int)
        for op in (1, 3):
            states = {r: event(r, op, 18 if r == 6 else 0, 1 if r == 6 else 19) for r in range(8)}
            row = slow_decision(
                "c", op, states, "ring", op, list(states), None, 1, "dynamic", votes, self.cfg, HOSTS
            )
            self.assertEqual(row["kind"], "detected")
            votes["ring:service_op"] = 2
