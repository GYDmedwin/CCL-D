import json
from pathlib import Path
import pickle
import tempfile
import unittest

from duration_only import DurationOnly, audit


def trace(values, state="completed"):
    return {"entries": [dict(pg_id=0, process_group=["world", "default"], profiling_name="nccl:all_reduce",
                              is_p2p=False, collective_seq_id=seq, state=state, duration_ms=ms)
                        for seq, ms in values.items()]}


class DurationBaselineTests(unittest.TestCase):
    def test_waits_for_matching_completion_and_retains_the_receipt_time(self):
        baseline = DurationOnly(4, warmup=2)
        self.assertFalse(baseline.snapshot([trace({1:1, 2:1}), trace({1:1, 2:1})], 10))
        peer = trace({3:8})
        self.assertFalse(baseline.snapshot([trace({3:1}, "started"), peer], 20))
        report, = baseline.snapshot([trace({3:1}), peer], 30)
        self.assertEqual((report["sequence"], report["ranks"], report["input_available_observer_ns"]),
                         (3, [0], 30))
        self.assertFalse(baseline.snapshot([trace({3:1}), peer], 40))
        symmetric, = baseline.snapshot([trace({4:10}), trace({4:10})], 50)
        self.assertEqual(symmetric["ranks"], [])

    def test_completed_snapshot_gives_the_duration_comparator_recovery_evidence_only(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            during = dict(id=1, ranks=[{}, {}], all_read_ns=10)
            complete = dict(id=2, ranks=[{}, {}], all_read_ns=30)
            (run / "result.json").write_text(json.dumps(dict(stall_episodes=[during], completed_capture=complete)))
            (run / "truth.json").write_text(json.dumps(dict(step=9)))
            baseline = {sequence: 1 for sequence in range(1, 9)}
            for rank in range(2):
                (run / f"fr-1-rank-{rank}.pkl").write_bytes(pickle.dumps(trace(baseline)))
                (run / f"fr-2-rank-{rank}.pkl").write_bytes(
                    pickle.dumps(trace(baseline | {9: 8 if rank == 0 else 1})))
            result = audit(run, 4)
        self.assertTrue(result["target_duration_available"])
        self.assertEqual(result["completed_sequences"], 9)
        notice, = result["notices"]
        self.assertEqual((notice["sequence"], notice["ranks"], notice["input_available_observer_ns"]), (9, [1], 30))


if __name__ == "__main__":
    unittest.main()
