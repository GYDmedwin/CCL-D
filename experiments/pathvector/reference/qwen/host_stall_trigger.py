"""Persist anomalous 3D step receipts and a node snapshot when a trigger fires."""

from collections import deque
import json
from pathlib import Path
import signal
import socket
from statistics import median
import subprocess
import sys
import time

from host_step_probe import node_sample


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    temp.replace(path)


class StallTrigger:
    def __init__(self, directory, rank):
        self.directory = directory
        self.rank = rank
        self.host = socket.gethostname().split(".")[0]
        self.recent = deque(maxlen=32)

    def check(self, probe, wall_ms, gpu_ms):
        reference = median(self.recent) if len(self.recent) >= 8 else None
        self.recent.append(wall_ms)
        gap = wall_ms - gpu_ms
        if gap <= 150 and (reference is None or wall_ms <= 1.10 * reference):
            return
        span = probe.rows[-1]
        step = span["step"]
        gc_events = [event for event in probe.gc_events if span["start_ns"] <= event[0] <= span["end_ns"]]
        write_json(self.directory / f"stall-rank-{self.rank}-step-{step}.json",
                   dict(rank=self.rank, host=self.host, step=step, wall_ms=wall_ms,
                        gpu_ms=gpu_ms, gap_ms=gap, prior_median_ms=reference,
                        observed_mono_ns=time.monotonic_ns(),
                        gc_events=gc_events, captured_phases=probe.rows[-2:]))


def slurm_snapshot(host):
    try:
        call = subprocess.run(
            ["squeue", "-h", "-w", host, "-t", "R,CG", "-o", "%i|%P|%C|%R"],
            text=True, capture_output=True, timeout=2, check=True)
        return dict(jobs=call.stdout.splitlines())
    except (OSError, subprocess.SubprocessError) as exc:
        return dict(error=str(exc))


def timed_node_sample(previous_write_ns):
    begin = time.monotonic_ns()
    raw = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    cpu = time.thread_time_ns()
    sample = node_sample()
    run, delay, slices = map(int, Path("/proc/self/schedstat").read_text().split())
    sample["sampler"] = dict(start_mono_ns=begin, raw_ns=raw, thread_cpu_ns=cpu,
                             read_ns=time.monotonic_ns()-begin, previous_write_ns=previous_write_ns,
                             running_ns=run, run_delay_ns=delay, dispatches=slices)
    return sample


def monitor(path):
    host = socket.gethostname().split(".")[0]
    running = True
    history = deque(maxlen=32)
    seen = set()
    batches = 0
    next_scan = 0

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with path.open("x") as out:
        out.write(json.dumps(dict(host=host, clock="CLOCK_MONOTONIC")) + "\n")
        write_ns = 0
        while running:
            sample = timed_node_sample(write_ns)
            history.append(sample)
            began = time.monotonic_ns()
            out.write(json.dumps(sample, separators=(",", ":")) + "\n")
            write_ns = time.monotonic_ns()-began
            if sample["ts_ns"] >= next_scan:
                next_scan = sample["ts_ns"] + 500_000_000
                fresh = sorted(p for p in path.parent.glob("stall-rank-*-step-*.json") if p.name not in seen)
                if fresh:
                    names = [p.name for p in fresh]
                    seen.update(names)
                    write_json(path.parent / f"stall-node-{host}-{batches}.json",
                               dict(host=host, trigger_files=names, observed_mono_ns=sample["ts_ns"],
                                    node_history=list(history), slurm=slurm_snapshot(host)))
                    batches += 1
            time.sleep(0.25)


if __name__ == "__main__":
    monitor(Path(sys.argv[1]))
