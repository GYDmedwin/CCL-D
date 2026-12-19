"""Regressions for window selection, admission phases and abrupt rank exit."""
import unittest

from ccld.analyzer.ccld_analyze import Config, analyze
from ccld.analyzer.live import LiveAnalysis
from ccld.analyzer.hang_evidence import with_exit_witnesses

HOST = "trainer"
MS = 10**6


def event(rank, kind, op, start, end=None, *, world=4, host=HOST, count=256):
    row = dict(rank=rank, event=kind, op_count=op, mono_ns=(start if end is None else end) * MS,
               comm_hash="example", world_size=world, host=host,
               op="AllReduce", bytes=1024, count=count, datatype="ncclFloat32",
               algorithm="Ring", protocol="LL", reduction_op="sum", n_channels=1)
    if end is not None:
        row.update(start_mono_ns=start * MS, duration_ns=(end - start) * MS,
                   channels=[dict(id=0, send_count=20, recv_count=20, send_rate=.5, recv_rate=.5)])
    return row


def inits(world=4):
    return [dict(event(rank, "comm_init", 0, 0, world=world), global_rank=rank+8)
            for rank in range(world)]


class RankDiagnosisEvidence(unittest.TestCase):
    def test_drained_queues_use_their_own_service_reference(self):
        cfg = Config(baseline_rounds=5, baseline_scope="signature", flush_last_window=True)
        for algorithm in ("Ring", "Tree"):
            with self.subTest(algorithm=algorithm):
                rows = inits()

                def record(op, start, end, *, late=0, count=256):
                    for rank in range(4):
                        begin = start + (late if rank in (1, 3) else 0)
                        row = event(rank, "complete", op, begin, end, count=count)
                        row["algorithm"] = algorithm
                        row["channels"][0]["tree_parent"] = (-1, 0, 0, 1)[rank]
                        rows.append(row)

                # The queue makes otherwise identical calls last 250 ms.
                for op in range(1, 25):
                    record(op, op, op + 250)
                for i in range(10):
                    op, epoch = 25 + 2 * i, 300 + 80 * i
                    # The immediate predecessor has a different signature.
                    # Op 38 begins before all ranks finish that predecessor.
                    record(op, epoch, epoch + (8 if i == 6 else 2), count=512)
                    delay = 18 if i in (5, 6, 7, 8) else 0
                    # Op 42 has an additional long tail after all ranks join.
                    tail = 25 if i == 8 else 2
                    record(op + 1, epoch + 5, epoch + 5 + delay + tail, late=delay)

                offline = analyze(rows, cfg)
                live = []
                engine = LiveAnalysis(cfg, live.append)
                for row in rows:
                    engine.add(row)
                    engine.evaluate()
                engine.comms["example"].window.flush()
                for results in (offline, live):
                    selected = [r for r in results if r.get("baseline_queue") == "drained"]
                    self.assertEqual([(r["op_count"], r["kind"], r["roots"]) for r in selected],
                                     [(36, "detected", []), (40, "S1", [1, 3])])
                    self.assertEqual(selected[0]["compute_candidates"], [1, 3])
                    self.assertEqual(selected[1]["supporting_ops"], [36, 40])

    def test_two_late_cohorts_in_one_window_are_independent_votes(self):
        for algorithm in ("Ring", "Tree"):
            for window in (0.01, 60):
                with self.subTest(algorithm=algorithm, window=window):
                    rows = inits()
                    for op, epoch in enumerate((10, 20, 30, 60, 90, 120), 1):
                        for rank in range(4):
                            # Ops 3 and 5 have fresh delayed arrivals. Op 4
                            # inherits a gap from the unsettled previous call.
                            start = epoch + (18 if op in (3, 5) and rank in (1, 3) else 0)
                            end = epoch + (19 if op in (3, 5) else 1)
                            if op == 4:
                                start, end = (49 if rank in (1, 3) else 31), 50
                            row = event(rank, "complete", op, start, end)
                            row["algorithm"] = algorithm
                            row["channels"][0]["tree_parent"] = (-1, 0, 0, 1)[rank]
                            rows.append(row)
                    cfg = Config(baseline_rounds=2, baseline_scope="signature",
                                 window_s=window, flush_last_window=True, repeats=2)
                    selected = [r for r in analyze(rows, cfg)
                                if r.get("method") == algorithm.lower() + "_late_entry_set"]
                    self.assertEqual([(r["op_count"], r["kind"], r["roots"]) for r in selected],
                                     [(3, "detected", []), (5, "S1", [1, 3])])
                    self.assertEqual(selected[0]["compute_candidates"], [1, 3])
                    self.assertEqual(selected[1]["supporting_ops"], [3, 5])

    def test_recent_join_does_not_erase_an_observed_admission_stall(self):
        cfg = Config(hang_s=1)
        rows = inits()
        states = [event(rank, "snapshot", 1, 1101 if rank == 2 else 100, 1102) for rank in range(4)]
        states[2]["channels"][0]["send_count"] = 0
        states[3]["channels"][0]["send_count"] = 0
        for case in (rows + states, list(reversed(rows + states))):
            [result] = analyze(case, cfg)
            self.assertEqual((result["kind"], result["roots"], result["phase"]), ("H1", [2], "admission"))
        for row in states:
            row.update(event="complete")
        result = analyze(rows + states, cfg)[0]
        self.assertEqual((result["kind"], result["late_entry_ranks"]), ("resolved", [2]))

    def test_h3_does_not_use_wait_that_precedes_admission(self):
        rows = inits()
        cfg = Config(hang_s=1)
        states = [event(rank, "snapshot", 1, 500 if rank == 2 else 100, 1200) for rank in range(4)]
        states[2]["channels"][0]["send_count"] = 0
        result = analyze(rows + states, cfg)[0]
        self.assertEqual((result["kind"], result["roots"], result["phase"]),
                         ("undetermined", [], "admission_transition"))
        for state in states:
            state["mono_ns"] = 1510*MS
            state["duration_ns"] = state["mono_ns"] - state["start_mono_ns"]
        early = [dict(e, mono_ns=510*MS, duration_ns=510*MS - e["start_mono_ns"]) for e in states]
        result = analyze(rows + early + states, cfg)[0]
        self.assertEqual((result["kind"], result["roots"]), ("H3", [2]))

    def test_exit_after_completed_prefix_survives_a_batched_read(self):
        cfg = Config(hang_s=10)
        rows = inits()
        rows.extend(event(rank, "complete", 1, 10, 11) for rank in range(4))
        rows.append(dict(event(1, "rank_stream_lost", 1, 50), process_exited=True))
        rows.append(event(0, "snapshot", 2, 51, 60))
        rows.append(event(0, "comm_end", 2, 61))
        results = []
        engine = LiveAnalysis(cfg, results.append)
        for row in rows:
            engine.add(row)
        engine.evaluate(False)
        self.assertFalse(results)
        engine.evaluate()
        self.assertEqual([(r["kind"], r["op_count"], r["global_roots"]) for r in results],
                         [("rank_exit", 2, [9])])
        out = analyze(rows, cfg)
        self.assertEqual([(r["kind"], r["op_count"], r["roots"]) for r in out], [("rank_exit", 2, [1])])

    def test_exit_cascade_is_ordered_only_by_surviving_peers(self):
        first = with_exit_witnesses({}, {1: [2, 3], 3: [0]})
        self.assertEqual((first["kind"], first["roots"]), ("rank_exit", [1]))
        ambiguous = with_exit_witnesses({}, {1: [0], 3: [2]})
        self.assertEqual((ambiguous["kind"], ambiguous["roots"], ambiguous["candidate_ranks"]),
                         ("undetermined", [], [1, 3]))

    def test_exit_contested_by_completion_or_remote_clock_stays_candidate(self):
        init = inits()
        lost = dict(event(1, "rank_stream_lost", 0, 50), process_exited=True)
        peer = event(0, "snapshot", 1, 60, 70)
        for rows in (
            init + [lost, peer, event(1, "complete", 1, 39, 49)],
            [dict(x, host="other") if x["rank"] == 0 else x for x in init] + [lost, peer],
            init + [lost, event(0, "snapshot", 1, 15, 40)],
            init + [dict(lost, partial_record=True), peer],
            init + [lost, peer, event(1, "entered", 1, 51)],
        ):
            out = analyze(rows, Config())
            self.assertEqual([(r["kind"], r["roots"], r["candidate_ranks"]) for r in out],
                             [("undetermined", [], [1])])
