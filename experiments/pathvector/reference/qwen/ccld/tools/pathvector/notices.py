"""Publish evidence for an open collective and merge observations on the observer."""

import asyncio
from collections import Counter, OrderedDict, deque
import hmac
import json
import os
import struct
import time

if __package__:
    from .cascade import CascadeIndex
else:
    from cascade import CascadeIndex


PROTOCOL = b"CCLDNT01"
HEADER = struct.Struct("!8s32sQ")


def notice_event(row):
    origin = row["origin"]
    kind = row["kind"]
    target = None
    if kind == "L1-Late":
        root = row["root"]
        # A traced root can belong to an upstream communicator.
        ranks = {s["rank"] for s in [root, *row.get("late_peers", ())]
                 if (s["comm"], s["op"]) == (root["comm"], root["op"])}
        scope, target = "observed_late_ranks", [root["comm"], root["op"], sorted(ranks)]
    elif kind in ("L2-Freeze", "L2-Dead"):
        scope, target = "host_heartbeat" if kind == "L2-Freeze" else "agent_reachability", row["root_host"]
    elif kind == "L3-Edge":
        scope, target = "wait_edge", [[s["comm"], s["op"], s["rank"]] for s in row["edge"]]
    elif kind == "L3-Symmetric" and row.get("basis", "unknown") is None:
        # Preserve directed edges, including in cycles across communicators.
        cycle = [(s["comm"], s["op"], s["rank"]) for s in row["cycle"]]
        first = cycle.index(min(cycle))
        scope, target = "observed_wait_cycle", cycle[first:] + cycle[:first]
    elif kind == "L3-Symmetric":
        scope = "collective_stall"
    else:
        raise ValueError(f"unknown Path-Vector finding {kind}")
    return dict(comm=origin["comm"], op=origin["op"], reporting_rank=origin["rank"], step=row["step"], node=row["node"],
                detected_ns=row["detected_ns"], stalled_ns=row.get("stalled_ns"),
                severity=row["severity"], scope=scope, target=target)


class NoticeIndex:
    def __init__(self, capacity=4096):
        self.operations = OrderedDict()
        self.capacity = capacity
        self.counts = Counter()

    def observe(self, event):
        self.counts["received"] += 1
        key = event["comm"], event["op"]
        opened = key not in self.operations
        if opened and len(self.operations) == self.capacity:
            self.operations.popitem(last=False)
            self.counts["evicted"] += 1
        known = self.operations.setdefault(key, {})
        self.operations.move_to_end(key)
        signature = event["scope"], json.dumps(event["target"], separators=(",", ":"))
        previous = known.get(signature)
        if previous == "Hang" or previous == event["severity"]:
            self.counts["duplicate"] += 1
            return None
        known[signature] = event["severity"]
        change = "open" if opened else "update"
        if previous:
            change = "escalate"
        self.counts[change] += 1
        return dict(event, change=change, phase="symptom" if event["scope"] == "collective_stall" else "localization",
                    has_localization=any(scope != "collective_stall" for scope, _ in known),
                    incident_severity="Hang" if "Hang" in known.values() else "Slow")


class NoticeJournal:
    """The observer subscribes from a cursor. Idle subscriptions sleep until a finding."""
    def __init__(self, capacity=1024):
        self.rows = deque(maxlen=capacity)
        self.end = 0
        self.closed = False
        self.changed = asyncio.Event()

    def wake(self):
        self.changed.set()
        self.changed = asyncio.Event()

    def publish(self, row):
        event = notice_event(row)
        self.rows.append(json.dumps(event, separators=(",", ":")).encode() + b"\n")
        self.end += 1
        self.wake()

    def finish(self):
        self.closed = True
        self.wake()

    async def serve(self, cursor, writer):
        while True:
            oldest = self.end - len(self.rows)
            if not oldest <= cursor <= self.end:
                writer.write(b'{"gap":true}\n')
                await writer.drain()
                return
            while cursor < self.end:
                writer.write(self.rows[cursor - oldest])
                cursor += 1
            if self.closed:
                writer.write(json.dumps({"end": cursor}).encode() + b"\n")
                await writer.drain()
                return
            change = self.changed
            await writer.drain()
            await change.wait()


def subscription(header, token):
    protocol, supplied, cursor = HEADER.unpack(header)
    if protocol == PROTOCOL and hmac.compare_digest(supplied, token):
        return cursor
    return None


async def read_node(address, token, consume):
    cursor = 0
    while True:
        try:
            reader, writer = await asyncio.open_connection(*address, limit=1024 * 1024)
        except OSError:
            await asyncio.sleep(.1)
            continue
        try:
            writer.write(HEADER.pack(PROTOCOL, token, cursor))
            await writer.drain()
            while True:
                line = await reader.readline()
                if not line.endswith(b"\n"):
                    break
                event = json.loads(line)
                if "gap" in event:
                    raise ValueError("Path-Vector notice cursor fell behind the node journal")
                if "end" in event:
                    if event["end"] != cursor:
                        raise ValueError("Path-Vector notice count differs at shutdown")
                    return cursor
                consume(event)
                cursor += 1
        except ConnectionError:
            pass
        finally:
            writer.close()
        await asyncio.sleep(.1)


async def observe_stage(run, node_count, token, *, clock_rows=None):
    index = NoticeIndex()
    cascade = CascadeIndex(clock_rows=clock_rows, gap_ms=int(os.environ.get("CCLD_PV_CASCADE_GAP_MS", "100")))
    layout_file = run / "scope-layout.json"
    layout_stamp = None
    tasks = []
    with (run / "pv-notices.jsonl").open("w", buffering=1) as out:
        def consume(event):
            nonlocal layout_stamp
            notice = index.observe(event)
            if notice is not None:
                notice["observer_ns"] = time.monotonic_ns()
                if notice["phase"] == "localization":
                    if layout_file.is_file() and (stamp := layout_file.stat().st_mtime_ns) != layout_stamp:
                        cascade.register(json.loads(layout_file.read_text()))
                        layout_stamp = stamp
                    notice = cascade.observe(notice, notice["observer_ns"])
                    index.counts[notice["presentation"]] += 1
                out.write(json.dumps(notice, separators=(",", ":")) + "\n")

        try:
            while True:
                endpoints = list(run.glob("pv-endpoint-*.json"))
                if len(endpoints) >= node_count:
                    break
                await asyncio.sleep(.05)
            addresses = [json.loads(path.read_text()) for path in endpoints]
            if len({a["name"] for a in addresses}) != node_count or len(addresses) != node_count:
                raise ValueError("Path-Vector observer endpoint membership differs")
            tasks = [asyncio.create_task(read_node((a["bind"], a["port"]), token, consume)) for a in addresses]
            totals = await asyncio.gather(*tasks)
            return dict(index.counts, complete=True, received_by_node={a["name"]: n for a, n in zip(addresses, totals)})
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
