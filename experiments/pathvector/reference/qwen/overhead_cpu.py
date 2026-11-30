"""Read receiver and Path-Vector worker CPU time at training boundaries."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

try:
    from ccld.tools.pathvector.agent import receipt_key, runtime_host
except ImportError:
    from agent import receipt_key, runtime_host


@dataclass(frozen=True)
class ProcessCPU:
    pid: int
    started_ticks: int
    cpu_ticks: int


@dataclass(frozen=True)
class CPUSnapshot:
    wall_ns: int
    receiver: ProcessCPU
    worker: ProcessCPU


def process_cpu(pid):
    # Linux comm in /proc/PID/stat can contain spaces and parentheses.
    stat = Path(f"/proc/{pid}/stat").read_text()
    fields = stat.rpartition(")")[2].split()
    return ProcessCPU(pid, int(fields[19]), int(fields[11]) + int(fields[12]))


def cpu_snapshot(output, receiver_pid):
    if not receiver_pid:
        return None
    index = receipt_key(runtime_host())
    endpoint = json.loads((output / f"pv-endpoint-{index}.json").read_text())
    worker_pid = int(endpoint["worker_pid"])
    if receiver_pid == worker_pid or worker_pid <= 0:
        raise ValueError("receiver and Path-Vector worker need distinct process IDs")
    return CPUSnapshot(time.monotonic_ns(), process_cpu(receiver_pid), process_cpu(worker_pid))


def cpu_delta(before, after):
    if before is None and after is None:
        return None
    if before is None or after is None or after.wall_ns <= before.wall_ns:
        raise ValueError("incomplete process CPU interval")
    result = {"wall_ns": after.wall_ns - before.wall_ns}
    ticks_per_second = os.sysconf("SC_CLK_TCK")
    for name in ("receiver", "worker"):
        initial, final = getattr(before, name), getattr(after, name)
        if (initial.pid != final.pid or initial.started_ticks != final.started_ticks
                or final.cpu_ticks < initial.cpu_ticks):
            raise ValueError(f"{name} process changed during the CPU interval")
        result[f"{name}_ns"] = (final.cpu_ticks - initial.cpu_ticks) * 1_000_000_000 // ticks_per_second
    return result
