from copy import deepcopy
import unittest

from native_start import start_assessment


def fixture(states):
    traces = []
    for state in states:
        row = dict(pg_id=0, process_group=("0", "world"), collective_seq_id=2, profiling_name="nccl:all_reduce",
                   is_p2p=False, state=state, time_discovered_started_ns=888 if state == "started" else None,
                   time_discovered_completed_ns=None, input_sizes=[[12]], output_sizes=[[12]],
                   input_dtypes=["Float"], output_dtypes=["Float"])
        prev = dict(row, collective_seq_id=1, state="completed", duration_ms=2,
                    time_discovered_started_ns=111, time_discovered_completed_ns=222)
        traces.append(dict(pg_config={"0": dict(name="0", desc="world", ranks=list(range(len(states))))},
                           entries=[prev, row]))
    trigger = dict(trigger_ns=800_000_000, stall_interval_ns=300_000_000, min_completed=1,
                   ranks_completed=[1] * len(states))
    return traces, trigger


class StartAssessmentTests(unittest.TestCase):
    def test_asymmetric_native_starts_report_all_scheduled_ranks(self):
        traces, trigger = fixture(["scheduled", "started", "scheduled"])
        self.assertEqual(start_assessment(traces, trigger, 3),
                         dict(scope="gpu_start_not_observed", sequence=2, ranks=[0, 2], started_ranks=[1]))
        # Native clocks are local to each rank. Only the presence of a native event is used.
        traces[1]["entries"][-1]["time_discovered_started_ns"] = 1
        self.assertEqual(start_assessment(traces, trigger, 3)["ranks"], [0, 2])

    def test_normal_skew_without_stall_and_missing_start_history(self):
        traces, trigger = fixture(["started", "scheduled"])
        for receipt in (None, dict(trigger, stall_interval_ns=8_000_000), dict(trigger, ranks_completed=[1, 2])):
            self.assertEqual(start_assessment(traces, receipt, 2)["scope"], "inconclusive")
        fast = dict(trigger, stall_threshold_ns=50_000_000, stall_interval_ns=50_000_001)
        self.assertEqual(start_assessment(traces, fast, 2)["ranks"], [1])
        self.assertEqual(start_assessment(traces, dict(fast, stall_interval_ns=49_999_999), 2)["scope"],
                         "inconclusive")
        traces[1]["entries"].pop(0)
        self.assertEqual(start_assessment(traces, trigger, 2)["reason"], "no_prior_native_timing_on_every_rank")
        traces, trigger = fixture(["started", "scheduled"])
        for trace in traces:
            trace["entries"] = [dict(trace["entries"][1], collective_seq_id=1)]
        self.assertEqual(start_assessment(traces, dict(trigger, min_completed=0, ranks_completed=[0, 0]), 2)
                         ["reason"], "no_prior_native_timing_on_every_rank")

    def test_symmetric_incomplete_or_noncomparable_snapshots_abstain(self):
        for state in ("started", "scheduled"):
            traces, trigger = fixture([state, state])
            self.assertEqual(start_assessment(traces, trigger, 2)["reason"], "symmetric_start_state")
        traces, trigger = fixture(["started", "scheduled"])
        for change in (dict(profiling_name="nccl:reduce_scatter"), dict(output_sizes=[[4]]),
                       dict(process_group=("1", "new_pg")), dict(state="completed"),
                       dict(time_discovered_started_ns=100), dict(time_discovered_completed_ns=100)):
            changed = deepcopy(traces)
            changed[1]["entries"][-1].update(change)
            self.assertEqual(start_assessment(changed, trigger, 2)["scope"], "inconclusive")
        self.assertEqual(start_assessment(traces[:1], trigger, 2)["reason"], "missing_snapshot")
        traces[1]["entries"].append(traces[1]["entries"][-1])
        self.assertEqual(start_assessment(traces, trigger, 2)["reason"], "absent_or_ambiguous_target")


if __name__ == "__main__":
    unittest.main()
