"""Independent collective admission votes and host-local exit witnesses."""
import unittest

from ccld.analyzer.admission import fresh_cohort
from ccld.analyzer.ccld_analyze import Config, analyze
from ccld.analyzer.live import LiveAnalysis, SlowWindow
from ccld.tests.test_rank_diagnosis_evidence import event, inits, MS


class AdmissionEpisodes(unittest.TestCase):
    cfg = Config(baseline_scope="signature", baseline_skip=1, baseline_rounds=3,
                 window_s=.07, hang_s=5, repeats=2, ring_wait_phases=True)

    @staticmethod
    def records(op, epoch, late=(), count=256):
        return {r: event(r, "complete", op, epoch + (25 if r in late else 0),
                         epoch + (26 if late else 1), world=8, count=count) for r in range(8)}

    def stream(self, episodes, period=30):
        rows = []
        w = SlowWindow("example", self.cfg, rows.append)
        for op, ranks in enumerate([()] * 8 + episodes, 1):
            if ranks is None:
                continue
            states = self.records(op, 100 + op * period, ranks)
            w.add(op, states, len(states), {r: "host" for r in states}, {})
        w.flush()
        return [r for r in rows if r.get("evidence_scope") == "collective_admission"]

    def test_verified_admission_cut_after_joint_termination(self):
        # Empty waiting time is possible: launcher cancellation can outrun
        # the first device poll. Every member's final record is required.
        for phase in ("entered", "snapshot"):
            for change in ("intact","two_absent","partial","equal_exit","no_prefix",
                           "peer_missing","one_clock_peer","joint_stop","bad_count","no_exit"):
                rows = inits()
                for r in range(4):
                    if change=="one_clock_peer" and r>=2:
                        rows[r]["host"] = "b"
                    if change!="no_prefix":
                        rows.append(event(r,"complete",1,5,6))
                    if r!=1 and not (change=="two_absent" and r==2):
                        rows.append(event(r,phase,2,10,None if phase=="entered" else 21,
                                          count=9 if r==3 and change=="bad_count" else 256))
                    if change=="peer_missing" and r==2:
                        continue
                    end=1 if r==1 else 2 if change=="joint_stop" else 3
                    time=23 if r==1 or change=="equal_exit" else 26
                    rows.append(dict(event(r,"rank_stream_lost",end,time,host=rows[r]["host"]),
                                     process_exited=not (change=="no_exit" and r==1),
                                     partial_record=change=="partial" and r==1))
                online=[]
                engine=LiveAnalysis(self.cfg, online.append)
                for row in rows:
                    engine.add(row)
                engine.evaluate()
                for output in (online,analyze(rows,self.cfg)):
                    exits = [x for x in output if x.get("evidence_scope")=="terminal_collective_admission"]
                    positive = change=="intact" or (phase=="snapshot" and change=="joint_stop")
                    with self.subTest(phase=phase,change=change):
                        self.assertEqual([(x["op_count"],x["root_kind"],x["roots"]) for x in exits],
                                         [(2,"H1",[1])] if positive else [])
                        if positive and output is online:
                            self.assertEqual(exits[0]["global_roots"], [9])

    def test_rotation_does_not_depend_on_sampling_boundaries(self):
        for period in range(27, 81):
            with self.subTest(period=period):
                ranks = [(r,) for r in (1, 3, 5)] * 12
                rows = self.stream(ranks, period)
                confirmed = [r for r in rows if r["kind"] == "S1"]
                self.assertEqual({r for item in confirmed for r in item["roots"]}, {1, 3, 5})
                for item in confirmed:
                    self.assertEqual(item["roots"], list(ranks[item["op_count"] - 9]))
                    self.assertGreaterEqual(len(set(item["supporting_ops"])), 2)
                    self.assertTrue(all(list(ranks[o-9]) == item["roots"] for o in item["supporting_ops"]))

    def test_healthy_gaps_and_role_changes_interrupt_singleton_evidence(self):
        for intervening in [(), None, (2, 5)]:
            with self.subTest(intervening=intervening):
                rows = self.stream([(5,), intervening, (5,)])
                self.assertEqual([r["supporting_ops"] for r in rows if r.get("compute_candidates") == [5]],
                                 [[9]] if intervening is None else [[9], [11]])
                self.assertFalse(any(r["roots"] for r in rows))
        self.assertEqual([r["roots"] for r in self.stream([(2, 6), (2, 6)])], [[], [2, 6]])

    def test_predecessor_and_same_host_release_witness_are_required(self):
        states = self.records(11, 100, (3,))
        prev = {r: (60 * MS, 75 * MS) for r in states}
        hosts = {r: "a" for r in states}
        self.assertEqual(fresh_cohort(states, hosts, prev, 1, self.cfg), ((3,), 25))
        self.assertIsNone(fresh_cohort(states, {**hosts, 3: "b"}, prev, 1, self.cfg))
        prev[3] = 60 * MS, 124 * MS
        self.assertIsNone(fresh_cohort(states, hosts, prev, 1, self.cfg))

    def test_exit_is_retained_until_the_last_verified_witness(self):
        for start, end, expected in [(51, 60, "rank_exit"), (38, 49, "undetermined")]:
            with self.subTest(start=start):
                rows = inits() + [event(r, "complete", 1, 10, 11) for r in range(4)]
                rows.append(dict(event(1, "rank_stream_lost", 1, 50), process_exited=True))
                rows.append(event(0, "snapshot", 2, start, end))
                rows.extend(event(r, "comm_end", 2, 61) for r in (0, 2, 3))
                online = []
                engine = LiveAnalysis(self.cfg, online.append)
                for row in rows:
                    engine.add(row)
                engine.evaluate()
                for results in (online, analyze(rows, self.cfg)):
                    reports = [x for x in results if x["category"] == "rank_liveness"]
                    self.assertEqual([x["kind"] for x in reports], [expected])
                    self.assertEqual(reports[0]["roots"], [1] if expected == "rank_exit" else [])
                    if expected == "undetermined":
                        self.assertEqual(reports[0]["candidate_ranks"], [1])

    def test_surviving_peers_prove_a_later_interruption_after_lost_tail(self):
        for case in ("tail", "partial", "another_gap", "old_witness", "other_host",
                     "no_waiter", "disagreement", "missing_operation", "open_prefix"):
            with self.subTest(case=case):
                rows = inits() + [event(r, "complete", 1, 10, 11) for r in range(4)]
                if case == "other_host":
                    rows[2]["host"] = "distant"
                rows.append(event(2, "entered", 2, 20))
                rows.append(dict(event(2, "rank_stream_lost", 2, 70,
                                        host=rows[2]["host"]), process_exited=True,
                                 partial_record=case == "partial"))
                for r in (0, 1, 3):
                    for op in (2, 3, 4):
                        if op == 3 and (case == "missing_operation" or (r == 3 and case == "another_gap")):
                            continue
                        kind = "entered" if r == 3 and op == 3 and case == "open_prefix" else "complete"
                        count = 7 if r == 1 and op == 3 and case == "disagreement" else 256
                        rows.append(event(r, kind, op, op*10, op*10+1, count=count))
                    if case != "no_waiter":
                        rows.append(event(r, "snapshot", 5, 50, 65 if case == "old_witness" else 80))
                    rows.append(dict(event(r, "rank_stream_lost", 5, 100), process_exited=True))
                online = []
                engine = LiveAnalysis(self.cfg, online.append)
                for row in rows:
                    engine.add(row)
                engine.evaluate()
                for output in (online, analyze(rows, self.cfg)):
                    exits = [i for i in output if i["kind"] == "rank_exit"]
                    if case == "tail":
                        self.assertEqual([(i["op_count"], i["roots"], i["first_unconfirmed_op"],
                                           i["completed_by_survivors_through"]) for i in exits],
                                         [(5, [2], 2, 4)])
                    else:
                        self.assertFalse(exits)
