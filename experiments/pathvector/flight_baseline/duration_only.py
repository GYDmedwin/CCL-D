"""External comparator that uses only complete PyTorch collective durations."""
import argparse
from collections import defaultdict, deque
import json
import math
from pathlib import Path
import pickle
from statistics import median


class DurationOnly:
    def __init__(self, factor, warmup=8):
        self.factor = factor
        self.warmup = warmup
        self.history = defaultdict(lambda: deque(maxlen=100))
        self.seen = set()

    def snapshot(self, traces, available_ns):
        members = []
        for trace in traces:
            rows = {}
            for row in trace["entries"]:
                duration = row.get("duration_ms")
                if (row.get("is_p2p") or row["state"] != "completed" or duration is None
                        or not math.isfinite(duration) or duration <= 0):
                    continue
                signature = json.dumps((row["pg_id"], row["process_group"], row["profiling_name"],
                                        row.get("input_sizes"), row.get("input_dtypes")))
                rows[signature, row["collective_seq_id"]] = duration
            members.append(rows)
        complete = set.intersection(*(set(rows) for rows in members))
        notices = []
        for key in sorted(complete - self.seen):
            signature, sequence = key
            values = [m[key] for m in members]
            fastest, slowest = min(values), max(values)
            past = self.history[signature]
            if len(past) >= self.warmup and slowest > self.factor * (baseline := median(past)):
                spread = (slowest - fastest) / (slowest - baseline)
                cohort = [r for r, value in enumerate(values) if value <= fastest + .05 * baseline]
                notices.append(dict(sequence=sequence, signature=json.loads(signature),
                                    input_available_observer_ns=available_ns, durations_ms=values, baseline_ms=baseline,
                                    ranks=cohort if spread > .6 and len(cohort) < len(values) else []))
            past.append(slowest)
            self.seen.add(key)
        return notices


def audit(run, factor):
    result = json.loads((run/"result.json").read_text())
    engine = DurationOnly(factor)
    exposed = set()
    notices = []
    copies = 0
    receipts = list(result["stall_episodes"])
    if result.get("completed_capture"):
        receipts.append(result["completed_capture"])
    for receipt in receipts:
        if not receipt.get("all_read_ns"):
            continue
        # The archives contain pickles created by this experiment's PyTorch processes.
        paths = [run/f'fr-{receipt["id"]}-rank-{r}.pkl' for r in range(len(receipt["ranks"]))]
        traces = [pickle.loads(p.read_bytes()) for p in paths]
        copies += 1
        notices.extend(engine.snapshot(traces, receipt["all_read_ns"]))
        exposed.update(seq for _, seq in engine.seen)
    truth_path = run/"truth.json"
    truth = json.loads(truth_path.read_text()) if truth_path.is_file() else None
    target = truth and truth["step"]
    return dict(run=run.name, captures=copies, completed_sequences=len(exposed), target=target,
                target_duration_available=target in exposed if target is not None else None, notices=notices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path, help="trusted archived native Flight Recorder study")
    parser.add_argument("--slow-factor", type=float, default=4.0)
    args = parser.parse_args()
    if not math.isfinite(args.slow_factor) or args.slow_factor <= 1:
        parser.error("--slow-factor must be finite and greater than one")
    runs = sorted(p.parent for p in args.stage.glob("*/result.json"))
    if not runs:
        parser.error("no native recorder runs")
    print(json.dumps([audit(run, args.slow_factor) for run in runs], indent=2))
