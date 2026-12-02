"""Publish evidence for an open collective and merge observations on the observer."""

import asyncio
from collections import Counter, OrderedDict, deque
from contextlib import ExitStack
import hmac
import json
import os
import socket
import struct
import time

if __package__:
    from .cascade import CascadeIndex
else:
    from cascade import CascadeIndex


PROTOCOL = b"CCLDNT01"
HEADER = struct.Struct("!8s32sQ")
LOCALIZATION_SCOPES = {"observed_late_ranks", "host_heartbeat", "wait_edge", "observed_wait_cycle",
                       "gpu_start_not_observed", "host_pre_enqueue_late", "compute_input_pending", "in_collective_stall"}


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
        scope = event["scope"]
        phase = "localization" if scope in LOCALIZATION_SCOPES else "symptom"
        if scope == "agent_reachability":
            phase = "diagnostic_path"
            self.counts[phase] += 1
            # The reporting node issued the diagnostic RPC. The reporting rank
            # identifies the blocked collective member for which it was issued.
            event = dict(event, presentation="warning", training_root_rank=None, diagnostic_rpc=dict(
                requester_node=event["node"], queried_node=event["target"], result="no_reply",
                blocked_collective=dict(comm=event["comm"], op=event["op"], reporting_rank=event["reporting_rank"])))
        return dict(event, change=change, phase=phase,
                    has_localization=any(observed in LOCALIZATION_SCOPES for observed, _ in known),
                    incident_severity="Hang" if "Hang" in known.values() else "Slow")


    def native(self, event, now, observer):
        # Only the node subscription opens an incident. Native observations have
        # their own counters and replace only the status of this evidence source.
        known = self.operations.get((event["comm"], event["op"]))
        if known is None:
            return None
        signature = event["scope"], event["evidence_source"]
        status = event["status"]
        if status == "resolved":
            known.pop(signature, None)
        else:
            known[signature] = event["severity"]
        self.counts["native_phase_published" if status == "initial" else "native_phase_updates"] += 1
        return dict(event, node=observer, detected_ns=now, observer_ns=now, clock_domain="observer",
                    change="update", phase="localization" if status == "initial" else "evidence_update",
                    has_localization=any(scope in LOCALIZATION_SCOPES for scope, _ in known),
                    incident_severity="Hang" if "Hang" in known.values() else "Slow")

    def passive(self, event, now, observer):
        known = self.operations.get((event["comm"], event["op"]))
        if known is None:
            return None
        signature = (event["scope"], json.dumps(event["target"], separators=(",", ":")))
        if signature in known:
            return None
        confirmed = (event["scope"] == "host_pre_enqueue_late" and ("observed_late_ranks", signature[1]) in known)
        detail = event["scope"] == "inputs_ready_execution_unresolved" or confirmed
        if confirmed:
            primary = json.dumps((event["comm"], event["op"], "observed_late_ranks", event["target"]), separators=(",", ":"))
            event = dict(event, confirms_evidence_id=primary)
        known[signature] = event["severity"]
        self.counts["passive_details" if detail else "passive_locations"] += 1
        return dict(event, node=observer, detected_ns=now, observer_ns=now, clock_domain="observer",
                    change="update", phase="evidence_update" if detail else "localization",
                    presentation="detail" if detail else "primary",
                    has_localization=any(scope in LOCALIZATION_SCOPES for scope, _ in known),
                    incident_severity="Hang" if "Hang" in known.values() else "Slow")


class NoticeJournal:
    """The observer subscribes from a cursor. Idle subscriptions sleep until a finding."""
    def __init__(self, capacity=1024):
        self.rows = deque(maxlen=capacity)
        self.end = 0
        self.completed = 0
        self.closed = False
        self.changed = asyncio.Event()

    def wake(self):
        self.changed.set()
        self.changed = asyncio.Event()

    def publish(self, row):
        event = notice_event(row)
        self.append(event)
        return event

    def complete(self, notice, stamp):
        self.completed += 1
        self.append(dict(event="complete", comm=notice["comm"], op=notice["op"],
                         reporting_rank=notice["reporting_rank"], node=notice["node"],
                         step=notice["step"], completed_ns=stamp))

    def append(self, event):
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
    from ccld.tools.numeric_tcp import connect_tcp

    cursor = 0
    while True:
        try:
            reader, writer = await connect_tcp(address, limit=1024 * 1024)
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
                if cursor % 64 == 0:
                    await asyncio.sleep(0)
        except ConnectionError:
            pass
        finally:
            writer.transport.abort()
        await asyncio.sleep(.1)


async def observe_stage(run, node_count, token, *, clock_rows=None, native_phase=None, passive_relay=None):
    from ccld.tools.numeric_tcp import resolve_tcp

    index = NoticeIndex()
    cascade = CascadeIndex(clock_rows=clock_rows, gap_ms=int(os.environ.get("CCLD_PV_CASCADE_GAP_MS", "100")))
    layout_file = run / "scope-layout.json"
    layout_stamp = None
    tasks = []
    updates = Counter()
    matched = 0
    evidence_file = None
    with ExitStack() as files:
        out = files.enter_context((run / "pv-notices.jsonl").open("w", buffering=1))

        passive = None
        if passive_relay is not None or os.environ.get("CCLD_PV_PASSIVE_HANDOFF") == "1":
            if __package__:
                from .passive_decision import PassiveObserver
            else:
                from passive_decision import PassiveObserver
            if passive_relay is None:
                if __package__:
                    from .passive_relay import TrainingRelay
                else:
                    from passive_relay import TrainingRelay
                passive_relay = TrainingRelay(run, token)
            audit = files.enter_context((run / "pv-passive-requests.jsonl").open("w", buffering=1))

            def publish_passive(event):
                now = time.monotonic_ns()
                notice = index.passive(event, now, socket.gethostname())
                if notice is None:
                    return False
                notice = cascade.observe(notice, now)
                index.counts[notice["presentation"]] += 1
                out.write(json.dumps(notice, separators=(",", ":")) + "\n")
                return True

            passive = PassiveObserver(passive_relay, publish_passive,
                lambda row: audit.write(json.dumps(row, separators=(",", ":")) + "\n"))

        def publish_native(event):
            now = time.monotonic_ns()
            notice = index.native(event, now, socket.gethostname())
            if notice is None:
                return False
            notice = cascade.observe(notice, now)
            if notice["presentation"] == "primary":
                index.counts["primary"] += 1
            out.write(json.dumps(notice, separators=(",", ":")) + "\n")
            return True

        if native_phase is not None:
            native_phase.attach(publish_native)

        def consume(event, publisher):
            nonlocal layout_stamp, matched, evidence_file
            if event.get("event") == "complete":
                now = time.monotonic_ns()
                accepted = cascade.complete(event, now)
                updates[publisher] += 1
                matched += int(accepted)
                if evidence_file is None:
                    evidence_file = files.enter_context((run / "pv-witness-updates.jsonl").open("w", buffering=1))
                evidence_file.write(json.dumps(dict(event, observer_ns=now, matched=accepted),
                                               separators=(",", ":")) + "\n")
                return
            notice = index.observe(event)
            if notice is not None:
                notice["observer_ns"] = time.monotonic_ns()
                if (notice["phase"] == "localization" or passive is not None) and layout_file.is_file():
                    if (stamp := layout_file.stat().st_mtime_ns) != layout_stamp:
                        cascade.register(json.loads(layout_file.read_text()))
                        layout_stamp = stamp
                if notice["phase"] == "localization":
                    notice = cascade.observe(notice, notice["observer_ns"])
                    index.counts[notice["presentation"]] += 1
                out.write(json.dumps(notice, separators=(",", ":")) + "\n")
                if native_phase is not None:
                    native_phase.notice(notice)
                if passive is not None:
                    passive.notice(notice)

        try:
            while True:
                endpoints = list(run.glob("pv-endpoint-*.json"))
                if len(endpoints) >= node_count:
                    break
                await asyncio.sleep(.05)
            addresses = [json.loads(path.read_text()) for path in endpoints]
            if len({a["name"] for a in addresses}) != node_count or len(addresses) != node_count:
                raise ValueError("Path-Vector observer endpoint membership differs")
            tcp_endpoints = await asyncio.gather(*(asyncio.to_thread(resolve_tcp, a["bind"], a["port"])
                                                  for a in addresses))
            prime_relay = getattr(passive_relay, "pre_resolve", None)
            if prime_relay is not None:
                prime_relay({(a["bind"], a["port"]): tcp
                             for a, tcp in zip(addresses, tcp_endpoints)})
            tasks = [asyncio.create_task(read_node(tcp, token,
                         lambda event, name=a["name"]: consume(event, name)))
                     for a, tcp in zip(addresses, tcp_endpoints)]
            totals = await asyncio.gather(*tasks)
            extra = {}
            if passive is not None:
                await passive.finish()
                extra["passive_handoff"] = {"requests": 0, **passive.counts}
            return dict(index.counts, complete=True,
                        received_by_node={a["name"]: n - updates[a["name"]] for a, n in zip(addresses, totals)},
                        witness_updates_by_node={a["name"]: updates[a["name"]] for a in addresses},
                        witness_updates_received=sum(updates.values()), witness_updates_matched=matched, **extra)
        finally:
            if native_phase is not None:
                native_phase.attach(None)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if passive is not None:
                await passive.cancel()
