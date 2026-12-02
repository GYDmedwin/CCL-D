"""Stream compact completion spans and retrieve the raw evidence named by a decision."""

import argparse
import asyncio
from collections import Counter, defaultdict
import json
from pathlib import Path
import resource
import signal
import sys
import time

from ccld.analyzer import live
from ccld.tools.compact_codec import (FRAGMENT_SHIFT, MAX_PULL, POSITION_MASK, RECORD_BYTES, WAIT_PREFIX,
                                       SpanAssembler, decode)
from ccld.tools.compact_transport import COMPACT, DETAIL, MAX_KEYS, exchange
from ccld.tools.decode_async_wait import WaitDecoder
from ccld.tools.live_transport import REQUEST, RESPONSE, PullConnection, job_token
from ccld.tools.node_heartbeat import sample_clock
from ccld.tools.numeric_tcp import close_tcp, connect_tcp, resolve_tcp
from ccld.tools.pathvector.evidence import host_identity

from .live_clocks import IndexedHeartbeatClocks
from .native_scope import select_stream
from .scope_stream import Layout, read_layout


# Bound retained rank spans while the trainer publishes its registry after warmup.
# A slow trainer can emit many small pulls before the registry is ready.
MAX_PREREGISTRATION_SPANS = 1 << 17
PREREGISTRATION_SPANS_PER_RANK = 4096
BACKFILL_CLOSED_STEPS = 8


class PendingRound:
    __slots__ = ("times", "count", "profile")

    def __init__(self, ranks):
        self.times = [None] * ranks
        self.count = 0
        self.profile = None


class ResolvedPullConnection(PullConnection):
    """Connect to cached socket addresses while keeping the authenticated host identity."""

    def __init__(self, endpoint, addresses, role):
        super().__init__(endpoint.host, endpoint.port)
        self.addresses = addresses
        self.role = role

    async def connect(self):
        return await connect_tcp(self.addresses)

    async def close(self):
        writer = self.writer
        self.reader = self.writer = None
        if writer is not None:
            await close_tcp(writer)

    def discard(self):
        writer = self.writer
        self.reader = self.writer = None
        if writer is not None:
            writer.transport.abort()

    async def request(self, operation, timeout):
        async def exchange_once():
            if self.role == "clock" and self.writer is not None:
                try:
                    return await operation(self.reader, self.writer)
                except (OSError, asyncio.IncompleteReadError):
                    # Preserve the heartbeat's single stale-stream retry inside its original deadline.
                    self.discard()
            if self.writer is None:
                self.reader, self.writer = await self.connect()
            return await operation(self.reader, self.writer)

        async with self.lock:
            try:
                return await asyncio.wait_for(exchange_once(), timeout)
            except BaseException:
                # A failed or cancelled read may leave a partial frame. Never reuse it.
                self.discard()
                raise


def observer_connections(endpoints):
    by_role = {role: {} for role in ("clock", "detail", "summary")}
    for endpoint in endpoints:
        addresses = resolve_tcp(endpoint.host, endpoint.port)
        for role, streams in by_role.items():
            streams[endpoint.host] = ResolvedPullConnection(endpoint, addresses, role)
    return by_role


class CompactScope:
    def __init__(self, args, token):
        self.endpoints = args.node
        self.token = token
        self.connections = observer_connections(self.endpoints)
        self.clocks = IndexedHeartbeatClocks()
        self.pathvector_clock_rows = defaultdict(list)
        self.layout_file = args.layout
        self.world = args.world_size
        self.pre_registration_limit = max(MAX_PREREGISTRATION_SPANS, PREREGISTRATION_SPANS_PER_RANK * (self.world or 0))
        self.period = args.period
        self.first_op = args.first_op
        self.discovered = defaultdict(dict)
        stream_type = select_stream(args.backend)
        self.stream = stream_type(self.clocks, args.warmup, args.steps, self.emit)
        self.pending = {}
        self.fragments = SpanAssembler()
        self.raw_windows = defaultdict(dict)
        self.pre_registration = []
        self.pre_registration_spans = 0
        self.alerts = []
        self.requested = defaultdict(set)
        self.backfills = []
        self.payload = Counter()
        self.header_bytes = Counter()
        self.raw_counts = Counter()
        self.folded = Counter()
        self.peak_queue = 0

    def emit(self, decision):
        live.emit(decision)
        self.alerts.append(decision)

    def register(self, hostname, groups):
        if self.layout_file is not None:
            if self.layout_file.is_file():
                layouts, hosts, coordinates = read_layout(self.layout_file)
                if self.world is not None and set(hosts) != set(range(self.world)):
                    raise ValueError("layout rank membership differs from --world-size")
                self.stream.configure(layouts, hosts, coordinates)
            return
        for op, rows in groups:
            if op.ranks != self.world:
                continue
            placement = self.discovered[op.communicator]
            for rank, _, _, _ in rows:
                if placement.setdefault(rank, hostname) != hostname:
                    raise ValueError("inconsistent world rank placement")
            if len(placement) == self.world:
                ranks = tuple(range(self.world))
                self.stream.configure({op.communicator: Layout(ranks, self.period, self.first_op)}, placement)
                self.discovered.clear()
                return

    def consume(self, hostname, first, groups):
        if not self.stream.layouts:
            self.register(hostname, groups)
            if not self.stream.layouts:
                self.pre_registration_spans += sum(len(rows) for _, rows in groups)
                if self.pre_registration_spans > self.pre_registration_limit:
                    raise ValueError("training registry is missing after the pre-registration span budget")
                self.pre_registration.append((hostname, first, groups))
                return
            self.replay_pre_registration()
        self.ingest(hostname, first, groups)

    def replay_pre_registration(self):
        for host, cursor, replay in self.pre_registration:
            self.ingest(host, cursor, replay)
            self.stream.advance()
        self.pre_registration.clear()

    def ingest(self, hostname, first, groups):
        for op, spans in groups:
            layout = self.stream.layouts.get(op.communicator)
            if layout is None or len(layout.ranks) != op.ranks:
                continue
            step, _ = layout.position(op.ordinal)
            if not self.stream.first <= step <= self.stream.last_step:
                continue
            raw = self.raw_windows[step]
            low, high = raw.get(hostname, (2**64, 0))
            key = op.communicator, op.ordinal
            joined = self.pending.get(key)
            if joined is None:
                joined = self.pending[key] = PendingRound(op.ranks)
            times = joined.times
            for rank, start, end, offset in spans:
                if self.clocks.host_for(self.stream.hosts[layout.ranks[rank]]) != self.clocks.host_for(hostname):
                    raise ValueError("rank span arrived from the wrong training host")
                cursor = first + (offset & POSITION_MASK)
                low = min(low, max(0, cursor - bool(offset & WAIT_PREFIX)))
                high = max(high, cursor + 1)
                completed = op
                if offset >> FRAGMENT_SHIFT:
                    completed = self.fragments.accept(op, rank, start, end, offset)
                    if completed is None:
                        continue
                if times[rank] is not None:
                    raise ValueError("duplicate compact completion")
                times[rank] = start, end
                if rank == 0:
                    joined.profile = completed.profile
                joined.count += 1
            raw[hostname] = low, high
            if joined.count == op.ranks:
                self.stream.receive_spans(op.communicator, op.ordinal, times, joined.profile)
                del self.pending[key]

    def write_pathvector_clock_receipt(self, report):
        if report is None:
            return
        rows_by_host = defaultdict(list)
        for host, rows in self.pathvector_clock_rows.items():
            rows_by_host[host_identity(host)].append(rows)
        clocks = {host: histories[0] for host, histories in rows_by_host.items() if len(histories) == 1}
        name = "scope" if report.name == "physical-scope.json" else report.stem
        path = report.with_name(f"{name}-clock-input.json")
        temporary = path.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps({"clocks": clocks}, separators=(",", ":")) + "\n")
            temporary.replace(path)
        except OSError as error:
            print(f"could not save Path-Vector clock receipt: {error}", file=sys.stderr)

    def transport_event(self, endpoint, role, cursor, state, attempt, started, first, error=None):
        now = time.monotonic_ns()
        record = dict(host=endpoint.host, port=endpoint.port, role=role, cursor=cursor,
                      state=state, attempt=attempt, monotonic_ns=now,
                      attempt_ms=(now - started) / 1e6, elapsed_ms=(now - first) / 1e6)
        if error is not None:
            record.update(error=type(error).__name__, message=str(error))
        print("CCLD_OBSERVER_PULL " + json.dumps(record, separators=(",", ":")), file=sys.stderr, flush=True)

    async def compact_pull(self, endpoint, cursor, protocol=COMPACT, *, limit=MAX_PULL, keys=()):
        # Both protocols read an immutable cursor. State is advanced only by monitor/backfill.
        if protocol not in (COMPACT, DETAIL):
            raise ValueError("only cursor-based compact reads can be replayed")
        role = "summary" if protocol == COMPACT else "detail"
        stream = self.connections[role][endpoint.host]
        first = time.monotonic_ns()
        attempts = 3
        for attempt in range(1, attempts + 1):
            started = time.monotonic_ns()
            try:
                reply = await exchange(endpoint.host, endpoint.port, self.token, cursor, protocol,
                                       limit=limit, keys=keys, connection=stream)
                if endpoint.epoch and reply.epoch != endpoint.epoch:
                    raise ValueError("node-agent epoch changed during compact pull")
            except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError) as error:
                state = "exhausted" if attempt == attempts else "retry"
                self.transport_event(endpoint, role, cursor, state, attempt, started, first, error)
                if attempt == attempts:
                    raise
                await asyncio.sleep(.05 * attempt)
            except ValueError as error:
                self.transport_event(endpoint, role, cursor, "invalid", attempt, started, first, error)
                raise
            else:
                if attempt > 1:
                    self.transport_event(endpoint, role, cursor, "transport_recovered", attempt, started, first)
                return reply

    async def read_clocks(self, stop):
        async def take(endpoint):
            cursor = cursors.get(endpoint.host, 0)
            started = time.monotonic_ns()
            try:
                reply = await sample_clock(endpoint.host, endpoint.port, self.token, .25, cursor,
                                           connection=self.connections["clock"][endpoint.host])
            except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError) as error:
                # Heartbeat samples retain their ordinary cadence and 250 ms deadline.
                first, count = clock_failures.get(endpoint.host, (started, 0))
                clock_failures[endpoint.host] = (first, count + 1)
                self.transport_event(endpoint, "clock", cursor, "sample_failed", count + 1, started, first, error)
                raise
            if endpoint.host in clock_failures and (not endpoint.epoch or endpoint.epoch == reply.epoch):
                first, count = clock_failures.pop(endpoint.host)
                self.transport_event(endpoint, "clock", cursor, "transport_recovered", count + 1, started, first)
            return reply

        clock_failures = {}
        cursors = {}
        while not stop.is_set():
            replies = await asyncio.gather(*(take(e) for e in self.endpoints), return_exceptions=True)
            for endpoint, reply in zip(self.endpoints, replies):
                if not isinstance(reply, Exception) and (not endpoint.epoch or endpoint.epoch == reply.epoch):
                    binding = (endpoint.host, endpoint.port)
                    self.clocks.add(binding, reply)
                    if self.clocks.endpoints.get(reply.host) == (binding, reply.epoch):
                        self.clocks.address_hosts[endpoint.host] = reply.host
                        self.pathvector_clock_rows[reply.host].append(
                            (reply.agent_ns, reply.lower_ns, reply.upper_ns))
                    else:
                        self.pathvector_clock_rows.pop(reply.host, None)
                    if reply.wakeups:
                        cursors[endpoint.host] = reply.wakeups[-1].sequence
            try:
                await asyncio.wait_for(stop.wait(), .1)
            except asyncio.TimeoutError:
                pass

    async def backfill_host(self, endpoint, step, keys):
        ranges = [self.raw_windows[i][endpoint.host] for i in (step - 1, step)
                  if endpoint.host in self.raw_windows.get(i, ())]
        if not ranges:
            return [], 0
        cursor = min(lo for lo, _ in ranges)
        end = max(hi for _, hi in ranges)
        decoder = WaitDecoder(defer_channels=True)
        detail = []
        payload = 0
        while cursor < end:
            result = await self.compact_pull(endpoint, cursor, DETAIL,
                                             limit=min(MAX_PULL, end - cursor), keys=keys)
            if result.epoch != endpoint.epoch or not result.consumed:
                raise ValueError("missing retained raw evidence")
            payload += len(result.body)
            self.header_bytes["detail"] += REQUEST.size + RESPONSE.size + 8 + len(keys) * 16
            for offset in range(0, len(result.body), RECORD_BYTES):
                event = decoder.consume(result.body[offset:offset + RECORD_BYTES])
                if event is not None and event["event"] == "complete":
                    detail.append((event["comm_hash"], event["op_count"], event["rank"]))
            cursor += result.consumed
        decoder.finish()
        return detail, payload

    async def retrieve(self, step, needed):
        keys = [(int(comm, 16), op) for comm, op in sorted(needed)]
        seen = set()
        size = 0
        for i in range(0, len(keys), MAX_KEYS):
            batch = keys[i:i + MAX_KEYS]
            replies = await asyncio.gather(*(self.backfill_host(e, step, batch) for e in self.endpoints))
            for records, payload in replies:
                seen.update(records)
                size += payload
        expected = {(comm, op, rank) for comm, op in needed
                    for rank in range(len(self.stream.layouts[comm].ranks))}
        if seen != expected:
            raise ValueError(f"raw evidence lacks {len(expected - seen)} completion records at step {step}")
        self.payload["detail"] += size
        self.backfills.append(dict(step=step, operations=len(needed), completions=len(seen), bytes=size))

    def detail_tasks(self, active):
        for alert in self.alerts:
            step = alert["step"]
            keys = {(e["comm"], e["op"]) for e in alert["first_hop"]}
            wanted = keys - self.requested[step]
            if wanted:
                self.requested[step].update(wanted)
                active[asyncio.create_task(self.retrieve(step, wanted))] = step
        self.alerts.clear()

    def prune_backfill_indices(self, active_steps):
        oldest = self.stream.next_step - 1 - BACKFILL_CLOSED_STEPS
        protected = {entry[0] for entry in self.stream.pending}
        protected.update(active_steps)
        # An alert can still need the previous step's raw cursor range.
        for step in tuple(self.raw_windows):
            if step < oldest and step not in protected and step + 1 not in protected:
                del self.raw_windows[step]
        for step in tuple(self.requested):
            if step < oldest and step not in protected:
                del self.requested[step]

    async def monitor(self, stop, poll_s):
        tasks = {}
        ready = False
        try:
            while True:
                replies = await asyncio.gather(*(self.compact_pull(e, e.cursor) for e in self.endpoints))
                caught_up = True
                for endpoint, reply in zip(self.endpoints, replies):
                    if endpoint.epoch and endpoint.epoch != reply.epoch:
                        raise ValueError("node-agent epoch changed during compact streaming")
                    endpoint.epoch = reply.epoch
                    self.header_bytes["summary"] += REQUEST.size + RESPONSE.size
                    self.payload["summary"] += len(reply.body)
                    self.peak_queue = max(self.peak_queue, reply.end - endpoint.cursor)
                    counts, groups = decode(reply.body, reply.consumed)
                    if counts.get("dropped") or counts.get("rank_stream_lost"):
                        raise ValueError("source reported incomplete rank telemetry")
                    self.raw_counts.update(counts)
                    self.folded["groups"] += len(groups)
                    self.folded["full_groups"] += sum(len(rows) == op.ranks for op, rows in groups)
                    if groups:
                        self.consume(endpoint.host, endpoint.cursor, groups)
                    endpoint.cursor += reply.consumed
                    caught_up &= endpoint.cursor == reply.end
                # The final buffered completion can precede layout publication.
                if self.pre_registration and self.layout_file is not None and caught_up:
                    self.register(None, ())
                    if self.stream.layouts:
                        self.replay_pre_registration()
                if not ready:
                    print("CCLD_ANALYZER_READY", file=sys.stderr, flush=True)
                    ready = True
                self.stream.advance()
                self.detail_tasks(tasks)
                for task in tuple(tasks):
                    if task.done():
                        task.result()
                        del tasks[task]
                self.prune_backfill_indices(tasks.values())
                if caught_up and stop.is_set() and not any(r.active for r in replies):
                    self.stream.flush(final=True)
                    self.detail_tasks(tasks)
                    await asyncio.gather(*tasks)
                    return
                await asyncio.sleep(poll_s if caught_up else 0)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


async def run(args):
    collector = CompactScope(args, job_token())
    stop = asyncio.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(signum, stop.set)
    clock_task = asyncio.create_task(collector.read_clocks(stop))
    notice_task = None
    if args.pathvector_notices is not None:
        from ccld.tools.pathvector.notices import observe_stage
        notice_task = asyncio.create_task(observe_stage(
            args.pathvector_notices, len(args.node), collector.token,
            clock_rows=collector.pathvector_clock_rows))
    try:
        await collector.monitor(stop, args.poll_s)
    finally:
        stop.set()
        try:
            await clock_task
            await asyncio.gather(*(stream.close() for role in collector.connections.values()
                                   for stream in role.values() if stream is not None))
        finally:
            collector.write_pathvector_clock_receipt(args.report)
    report = collector.stream.report()
    report.update(scoring_backend=collector.stream.backend,
                  wire=dict(payload_bytes=collector.payload, header_bytes=collector.header_bytes,
                            counts=collector.raw_counts, folded=collector.folded,
                            max_pending_at_read=collector.peak_queue,
                            pre_registration_spans=collector.pre_registration_spans,
                            pre_registration_limit=collector.pre_registration_limit),
                  details=collector.backfills)
    if args.report is not None:
        args.report.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    heartbeat = report["heartbeat"]
    if (report["last_closed_step"] != args.steps + args.warmup
            or collector.pending or collector.fragments.pending or collector.pre_registration
            or {collector.clocks.host_for(host) for host in collector.stream.hosts.values()} - heartbeat.keys()
            or any(h["missed_samples"] or h["missed_before_first"] for h in heartbeat.values())
            or collector.raw_counts["entered"] != collector.raw_counts["complete"]):
        raise ValueError("compact stream coverage did not close")
    if notice_task is not None:
        (args.pathvector_notices / "pv-input-drained").touch()
        receipt = await asyncio.wait_for(notice_task, 20)
        (args.pathvector_notices / "pv-notice-summary.json").write_text(
            json.dumps(receipt) + "\n")
    live.emit(dict(category="summary", events=collector.raw_counts, communicators_with_gaps=0,
                   incomplete_communicators=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", type=live.address, action="append", required=True)
    parser.add_argument("--poll-s", type=float, default=.010)
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--world-size", type=int, help="global rank count for flat discovery or a pending layout")
    parser.add_argument("--period", type=int, help="operations per step for the world communicator")
    parser.add_argument("--first-op", type=int, default=1)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--backend", choices=("auto", "python", "native"), default="auto")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--pathvector-notices", type=Path)
    parser.add_argument("--usage", type=Path)
    args = parser.parse_args()
    if (args.warmup < 0 or args.steps < 1 or args.poll_s <= 0
            or (args.world_size is not None and args.world_size < 2)
            or (args.layout is None and (args.world_size is None or not args.period
                                         or args.period < 1 or args.first_op < 0))):
        parser.error("invalid polling interval, step count or world communicator schedule")
    if len({node.host for node in args.node}) != len(args.node):
        parser.error("each training host must have one endpoint")
    tick = time.monotonic()
    try:
        asyncio.run(run(args))
    finally:
        if args.usage is not None:
            cpu = resource.getrusage(resource.RUSAGE_SELF)
            args.usage.write_text(json.dumps(dict(wall_s=time.monotonic() - tick,
                                                 cpu_s=cpu.ru_utime + cpu.ru_stime,
                                                 observer_rss_kib=cpu.ru_maxrss)) + "\n")


if __name__ == "__main__":
    main()
