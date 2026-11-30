"""Record forward boundaries and label existing FSDP free-event waits."""

import json
import os
from pathlib import Path
from threading import get_native_id
import time


_samples = []
_step = None
_phase = None
_sources = {}
_awaited = {}
_sched = None


def install(*, host_only=False):
    global _sched
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp._limiter_utils import _FreeEventQueue

    _sched = os.open("/proc/thread-self/schedstat", os.O_RDONLY)
    original_enqueue = _FreeEventQueue.enqueue
    original_dequeue = _FreeEventQueue.dequeue_if_needed
    original_synchronize = torch.cuda.Event.synchronize

    def enqueue(queue, event):
        if _step is not None:
            _sources[id(event)] = (_step["step"], _phase)
        return original_enqueue(queue, event)

    def dequeue(queue):
        event = original_dequeue(queue)
        if event is not None:
            producer = _sources.pop(id(event), None)
            if _step is not None:
                _awaited[id(event)] = producer
        return event

    def synchronize(event):
        identity = id(event)
        if identity not in _awaited:
            return original_synchronize(event)
        producer = _awaited.pop(identity)
        cpu = time.thread_time_ns() if host_only else 0
        start = time.monotonic_ns()
        result = original_synchronize(event)
        end = time.monotonic_ns()
        elapsed_cpu = time.thread_time_ns() - cpu if host_only else 0
        _step["fsdp_waits"].append((start, end, _phase, producer, elapsed_cpu))
        return result

    _FreeEventQueue.enqueue = enqueue
    _FreeEventQueue.dequeue_if_needed = dequeue
    torch.cuda.Event.synchronize = synchronize
    if host_only:
        allgather = dist.all_gather_into_tensor

        def mark_allgather(*args, **kwargs):
            if _step is not None:
                _step["allgather_calls"].append(time.monotonic_ns())
            return allgather(*args, **kwargs)

        dist.all_gather_into_tensor = mark_allgather
        reduce_scatter = dist.reduce_scatter_tensor

        def mark_reduce_scatter(*args, **kwargs):
            if _step is not None:
                _step["reduce_scatter_calls"].append(time.monotonic_ns())
            return reduce_scatter(*args, **kwargs)

        dist.reduce_scatter_tensor = mark_reduce_scatter


def begin(step):
    global _step
    _step = dict(step=step + 1, marks=[], fsdp_waits=[], allgather_calls=[], reduce_scatter_calls=[])
    _samples.append(_step)
    mark("step_begin")


def finish():
    global _step, _phase
    _step = None
    _phase = None


def mark(name):
    global _phase
    if _step is None:
        return
    runnable = int(os.pread(_sched, 128, 0).split()[1])
    cpu = time.thread_time_ns()
    stamp = time.monotonic_ns()
    _step["marks"].append((name, stamp, cpu, runnable))
    _phase = name


def write(directory):
    data = dict(thread=get_native_id(), samples=_samples,
                schedstats_sysctl=Path("/proc/sys/kernel/sched_schedstats").read_text().strip())
    directory.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    os.close(_sched)
