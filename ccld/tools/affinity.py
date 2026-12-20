"""Optional Linux per-worker placement. Call before creating communication threads."""
import ctypes
import os
from pathlib import Path
import re


def _siblings(text):
    values = set()
    for part in text.strip().split(","):
        start, _, end = part.partition("-")
        values.update(range(int(start), int(end or start) + 1))
    return tuple(sorted(values))


def physical(allowed, root=Path("/sys/devices/system/cpu")):
    cores = {}
    seen = {}
    for cpu in sorted(allowed):
        path = root / ("cpu%d" % cpu)
        nodes = list(path.glob("node[0-9]*"))
        if len(nodes) != 1:
            raise ValueError("incomplete CPU NUMA topology")
        node = int(nodes[0].name[4:])
        siblings = _siblings((path / "topology/thread_siblings_list").read_text())
        if cpu not in siblings:
            raise ValueError("inconsistent physical core")
        for thread in siblings:
            if seen.setdefault(thread, (node, siblings)) != (node, siblings):
                raise ValueError("conflicting physical cores")
        cores.setdefault(node, {}).setdefault(siblings, cpu)
    return {n: sorted(v.values()) for n, v in cores.items()}


def visible_nodes(count, pci=Path("/sys/bus/pci/devices")):
    hip = ctypes.CDLL("libamdhip64.so")
    size = ctypes.c_int()
    if hip.hipGetDeviceCount(ctypes.byref(size)) or size.value != count:
        raise ValueError("need one visible HIP device per local worker in the same order")
    nodes = []
    ids = set()
    for dev in range(count):
        buf = ctypes.create_string_buffer(64)
        if hip.hipDeviceGetPCIBusId(buf, len(buf), dev):
            raise ValueError("device PCI address unavailable")
        bus = buf.value.decode("ascii").lower()
        if not re.fullmatch(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bus):
            raise ValueError("unexpected PCI address")
        domain, addr = bus.split(":", 1)
        bus = "%04x:%s" % (int(domain, 16), addr)
        if bus in ids:
            raise ValueError("ambiguous device mapping")
        ids.add(bus)
        node = int((pci / bus / "numa_node").read_text())
        if node < 0:
            raise ValueError("device NUMA unavailable")
        nodes.append(node)
    return nodes


def plan(cores, devices):
    """Maximize uniform single-NUMA width, then local placements, then spread load."""
    total = sum(map(len, cores.values()))
    if (not devices or not cores or any(n < 0 for n in devices) or
            len({c for group in cores.values() for c in group}) != total):
        raise ValueError("invalid placement inputs")
    width = total // len(devices)
    while width and sum(len(v) // width for v in cores.values()) < len(devices):
        width -= 1
    if width < 2:
        raise ValueError("insufficient distinct cores for compute and communication")
    slots = {n: len(c) // width for n, c in cores.items()}
    used = dict.fromkeys(slots, 0)
    result = [None] * len(devices)

    def assign(i, node):
        start = used[node] * width
        result[i] = (node, tuple(sorted(cores[node])[start:start + width]))
        used[node] += 1

    for i, node in enumerate(devices):
        if used.get(node, 0) < slots.get(node, 0):
            assign(i, node)
    for i, item in enumerate(result):
        if item is None:
            node = min((n for n in slots if used[n] < slots[n]),
                       key=lambda n: (used[n] / slots[n], n))
            assign(i, node)
    return result


def bind_worker():
    """Explicit opt-in for workers sharing the same allowed mask and visible device list.

    Applies to the calling thread and future threads inheriting its affinity.
    Does not change other threads, processes, or the host configuration.
    """
    try:
        local = int(os.environ["LOCAL_RANK"])
        size = int(os.environ["LOCAL_WORLD_SIZE"])
        if not 0 <= local < size or size < 2:
            raise ValueError("not a multi-device worker")
        allowed = os.sched_getaffinity(0)
        cores = physical(allowed)
        devices = visible_nodes(size)
        node, selected = plan(cores, devices)[local]
        mask = set(selected)
        if not mask or not mask < allowed:
            raise ValueError("invalid worker mask")
        os.sched_setaffinity(0, mask)
    except (AttributeError, KeyError, ValueError, OSError, OverflowError) as exc:
        return dict(applied=False, reason=str(exc))
    actual = os.sched_getaffinity(0)
    return dict(applied=actual == mask, local_rank=local, device_node=devices[local],
                node=node, selected=sorted(actual), original=sorted(allowed))
