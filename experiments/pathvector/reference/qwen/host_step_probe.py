"""Record host-side training phases and Linux scheduler counters for a 3D replay."""

import gc
import json
from pathlib import Path
import signal
import socket
import sys
import threading
import time


def counters(path, wanted):
    values = {}
    with path.open() as source:
        for line in source:
            key, _, value = line.partition(":" if path.name == "status" else " ")
            if key in wanted:
                values[key] = int(value)
    return values


class StepHostProbe:
    def __init__(self):
        self.thread = threading.get_native_id()
        self.task = Path(f"/proc/self/task/{self.thread}")
        self.rows = []
        self.gc_events = []
        gc.callbacks.append(self.on_gc)

    def on_gc(self, phase, info):
        self.gc_events.append((time.monotonic_ns(), phase, info["generation"],
                               threading.get_native_id(), info.get("collected", 0)))

    def sample(self):
        status = counters(self.task / "status", (
            "voluntary_ctxt_switches", "nonvoluntary_ctxt_switches"))
        running, queued, dispatches = map(int, (self.task / "schedstat").read_text().split())
        return dict(ts_ns=time.monotonic_ns(), running_ns=running, run_delay_ns=queued,
                    dispatches=dispatches, **status)

    def begin(self, step):
        self.current = dict(step=step, before=self.sample(), phases=[])

    def mark(self, phase):
        self.current["phases"].append((phase, time.monotonic_ns(), time.thread_time_ns()))

    def call(self, phase, fn, *args, **kwargs):
        self.mark(f"{phase}_begin")
        result = fn(*args, **kwargs)
        self.mark(f"{phase}_end")
        return result

    def end(self, start, end):
        self.current.update(start_ns=start, end_ns=end, after=self.sample())
        self.rows.append(self.current)

    def write(self, path):
        gc.callbacks.remove(self.on_gc)
        mode = Path("/proc/sys/kernel/sched_schedstats")
        path.write_text(json.dumps(dict(
            thread=self.thread, sched_schedstats=int(mode.read_text()) if mode.is_file() else None,
            clock="CLOCK_MONOTONIC", steps=self.rows, gc_events=self.gc_events),
            separators=(",", ":")) + "\n")


def pressure(resource):
    path = Path("/proc/pressure") / resource
    if not path.is_file():
        return {}
    return {fields[0]: int(fields[-1].split("=")[1]) for fields in
            (line.split() for line in path.read_text().splitlines())}


def node_sample():
    values = Path("/proc/stat").read_text().splitlines()
    total = [int(x) for x in values[0].split()[1:9]]
    cpu = dict(zip(("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal"), total))
    selected = ("pgmajfault", "pgscan_direct", "pgsteal_direct", "allocstall_dma",
                "allocstall_dma32", "allocstall_normal", "allocstall_movable",
                "pgscan_direct_throttle", "compact_stall")
    return dict(ts_ns=time.monotonic_ns(), wall_ns=time.time_ns(), cpu_ticks=cpu,
                vmstat=counters(Path("/proc/vmstat"), selected),
                psi={kind: pressure(kind) for kind in ("cpu", "memory", "io")})


def monitor(path):
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with path.open("x") as out:
        out.write(json.dumps(dict(host=socket.gethostname().split(".")[0],
                                  clock="CLOCK_MONOTONIC")) + "\n")
        while running:
            out.write(json.dumps(node_sample(), separators=(",", ":")) + "\n")
            time.sleep(0.25)


if __name__ == "__main__":
    monitor(Path(sys.argv[1]))
