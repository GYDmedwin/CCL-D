"""Node-local telemetry buffer and remote, cursor-based binary pulls."""
import argparse
import asyncio
import json
from collections import Counter, defaultdict
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass
import hmac
from itertools import groupby
from operator import itemgetter
import os
from pathlib import Path
import resource
import secrets
import signal
import socket
import sys
import stat
import struct
import time
import zlib

from .decode_ccld_binary import Event, RANK_STREAM_LOST, FRAGMENT_KINDS, FRAGMENT_VERSION, RECORD_BYTES, TREE_WAIT
from .node_heartbeat import PROTOCOL as WAKEUP_PROTOCOL, WakeupHeartbeat
from .wait_memory import WAIT_ROW
from .wait_observation import LIMIT, evidence_record, peer_process, process_groups, receive_wait, wait_socket

PROTOCOL = b'CCLDP002'
CLOCK_PROTOCOL = b'CCLDC001'
MULTIPLEXED_RANKS = b'CCLDMS01'
REQUEST = struct.Struct('!8s32sQ')
RESPONSE = struct.Struct('!8s16sQQIIQQ')
CLOCK_RESPONSE = struct.Struct('!8s16sQQ64s')
RECORD_HEADER = struct.Struct('<III4xQQ40xII')
MAX_PULL = 4096
# Keep small replies inline. Large zlib inflations can run across endpoints.
THREADED_INFLATE_BYTES = 256 * 1024


def job_token():
    """Read the job credential without exposing it in command-line arguments."""
    try:
        token = bytes.fromhex(os.environ['CCLD_PULL_TOKEN'])
    except (KeyError, ValueError):
        raise ValueError('CCLD_PULL_TOKEN must be a 32-byte hexadecimal job token') from None
    if len(token) != 32:
        raise ValueError('CCLD_PULL_TOKEN must be a 32-byte hexadecimal job token')
    return token


class NodeBuffer:
    """Single-writer event loop, with a fixed number of resident records."""
    def __init__(self, capacity, compress=True):
        if capacity < 1:
            raise ValueError('node buffer capacity must be positive')
        self.records = [None] * capacity
        self.compress = compress
        self.epoch = secrets.token_bytes(16)
        self.hostname = socket.gethostname().encode()[:63]
        self.end = 0
        self.failed = 0
        self.active = 0
        self.trace = None
        self.heartbeat = None
        self.compact_encoder = None
        self.pathvector = None
        self.pathvector_rank_socket = Counter()
        self.process_streams = defaultdict(Counter)
        self.binding_since = defaultdict(dict)
        self.wait_pages = {}
        self.shared_wait_ids = {}
        self.waits = {}
        self.published_waits = {}
        self.next_wait_id = 0
        self.native_wait_enabled = os.environ.get('CCLD_HANDOFF_TRANSPARENT_WAITS') == '1'
        self.native_waits = defaultdict(list)
        self.native_seen = {}
        self.native_completed = {}
        self.native_active = 0
        self.host_input = Counter()
        self.stream_input = Counter()

    def observe_stream(self, raw):
        # Count supported Ring completion tags. The analyzer validates
        # binding, readiness and exposure separately.
        off = Event.reason.offset
        if (raw[off:off+13] != b'ring_wait_v1\0' or
                raw[Event.op.offset:Event.op.offset+16].split(b'\0', 1)[0].lower()
                not in (b'allreduce', b'allgather', b'reducescatter')):
            return
        bucket = self.stream_input
        bucket['rank_completions'] += 1
        marker = raw[off+16:off+24]
        if marker in (b'hipWv1\0\0', b'hipPv1\0\0', b'hipWv2R\0', b'hipWv2B\0'):
            bucket['paired' if marker[3] == ord('W') else 'prefix'] += 1
            if marker[5] == ord('2'):
                bucket['source_ready' if marker[6] == ord('R') else 'source_pending'] += 1
            if struct.unpack_from('<Q', raw, off+56)[0]:
                bucket['ready'] += 1

    def observe_input(self, raw):
        # Count rank entries, not collective calls or successful diagnoses.
        # The decoder additionally validates the key and the clock bounds.
        off = Event.op.offset
        if raw[off:off+10].lower() != b'allreduce\0':
            return
        self.host_input['rank_entries'] += 1
        off = Event.reason.offset
        if raw[off:off+8] != b'hipInV1\0':
            return
        api, = struct.unpack_from('<Q', raw, off+32)
        if api in (1, 2, 3):
            self.host_input[('device', 'stream', 'event')[api-1]] += 1
            self.host_input['tagged'] += 1

    def append(self, raw):
        if self.trace is not None:
            self.trace.append(raw)
        if self.pathvector is not None and not self.pathvector.offer(raw):
            return
        self.records[self.end % len(self.records)] = raw
        self.end += 1
        if self.native_wait_enabled and len(raw) == RECORD_BYTES and raw[8] == 4:
            event = Event.from_buffer_copy(raw)
            producer = event.hash, event.seq, event.rank
            self.native_completed[producer] = event.nowNs
            if len(self.native_completed) > 8192:
                self.native_completed.pop(next(iter(self.native_completed)))
            for fields in self.native_waits.pop(producer, ()):
                self.native_active -= 1
                self.append(evidence_record(*fields, state=2, source=b'transparent_device'))

    def native_edge(self, consumer, producer, world, began, observed, host):
        if not self.native_wait_enabled:
            return False
        identity = (producer, consumer, began, observed, host)
        if identity in self.native_seen:
            return True
        expired = host or producer in self.native_completed
        if not expired and self.native_active >= 1024:
            return False
        self.native_seen[identity] = True
        if len(self.native_seen) > 8192:
            self.native_seen.pop(next(iter(self.native_seen)))
        self.next_wait_id += 1
        fields = consumer, producer, world, self.next_wait_id
        source = b'transparent_host' if host else b'transparent_device'
        # The edge becomes available at the consumer's real entry, including
        # for host waits whose earlier interval had no known consumer.
        self.append(evidence_record(*fields, state=1, observed=observed, source=source, began=began))
        if expired:
            self.append(evidence_record(*fields, state=2, source=source))
        else:
            self.native_waits[producer].append(fields)
            self.native_active += 1
        return True

    def bind_rank(self, process, identity):
        if self.trace is not None:
            self.trace.bind(process, identity)
        self.process_streams[process][identity] += 1
        self.binding_since[process][identity[:2]] = time.monotonic_ns()

    def unbind_rank(self, process, identity):
        bindings = self.process_streams[process]
        bindings[identity] -= 1
        if bindings[identity] == 0:
            del bindings[identity]
        if not bindings:
            del self.process_streams[process]
        comm, rank, _ = identity
        times = self.binding_since[process]
        if any(key[:2] == (comm, rank) for key in bindings):
            times[comm, rank] = time.monotonic_ns()
        else:
            times.pop((comm, rank), None)
        if not times:
            del self.binding_since[process]
        for wait_id, (owner, records) in list(self.waits.items()):
            if owner == process and any((c[0], c[2]) == (comm, rank) or (p[0], p[2]) == (comm, rank)
                                        for c, p, _, _ in records):
                del self.waits[wait_id]
        if self.native_wait_enabled:
            for producer, pending in list(self.native_waits.items()):
                remaining = []
                for fields in pending:
                    consumer = fields[0]
                    if (comm, rank) in (producer[::2], consumer[::2]):
                        self.native_active -= 1
                        self.append(evidence_record(*fields, state=2, source=b'transparent_device'))
                    else:
                        remaining.append(fields)
                if remaining:
                    self.native_waits[producer] = remaining
                else:
                    del self.native_waits[producer]

    def capture_shared_waits(self):
        active = {}
        for process, page in self.wait_pages.items():
            body = page.snapshot()
            if not body:
                continue
            groups = process_groups(self.process_streams.get(process, {}))
            since = self.binding_since.get(process, {})
            for scope, rows in groupby(WAIT_ROW.iter_unpack(body), key=itemgetter(0)):
                records = []
                for _, started, pc, po, pr, cc, co, cr in rows:
                    producer, consumer = (pc, pr), (cc, cr)
                    if (pc == cc or not po or not co or producer not in groups or consumer not in groups
                            or started < max(since[producer], since[consumer])):
                        break
                    records.append(((cc, co, cr), (pc, po, pr), groups[consumer]))
                else:
                    key = (page, scope)
                    wait_id = self.shared_wait_ids.get(key)
                    if wait_id is None:
                        self.next_wait_id += 1
                        wait_id = self.next_wait_id
                    active[key] = wait_id
                    self.waits[wait_id] = (process, [(*fields, wait_id) for fields in records])
        for key in self.shared_wait_ids.keys() - active.keys():
            self.waits.pop(self.shared_wait_ids[key], None)
        self.shared_wait_ids = active

    def capture_waits(self):
        """Export transitions between pull views of the active wait scopes."""
        if self.wait_pages or self.shared_wait_ids:
            self.capture_shared_waits()
        if not self.waits and not self.published_waits:
            return
        for wait_id in sorted(self.published_waits.keys() - self.waits.keys()):
            for fields in self.published_waits[wait_id][1]:
                self.append(evidence_record(*fields, state=2))
        for wait_id in sorted(self.waits.keys() - self.published_waits.keys()):
            for fields in self.waits[wait_id][1]:
                self.append(evidence_record(*fields, state=1))
        self.published_waits = self.waits.copy()

    def snapshot(self, cursor, limit=MAX_PULL, match=None):
        capacity = len(self.records)
        oldest = max(0, self.end - capacity)
        count = min(limit, self.end - cursor) if oldest <= cursor <= self.end else 0
        start = cursor % capacity
        if match is None:
            contiguous = self.records[start:start + count]
            records = contiguous + self.records[:count - len(contiguous)]
            payload = b''.join(records)
        else:
            records = (self.records[(start + offset) % capacity] for offset in range(count))
            payload = b''.join(raw for raw in records if match(raw))
        header = RESPONSE.pack(PROTOCOL, self.epoch, oldest, self.end, count, len(payload),
                               self.failed, self.active)
        return header, payload

    def batch(self, cursor, limit=MAX_PULL, *, uncompressed=False):
        header, raw = self.snapshot(cursor, limit)
        return encode_snapshot(header, raw) if self.compress and not uncompressed else (header, raw)


def encode_snapshot(header, raw):
    if not raw:
        return header, raw
    compressed = zlib.compress(raw, level=1)
    if len(compressed) >= len(raw):
        return header, raw
    magic, epoch, oldest, end, count, _, failed, active = RESPONSE.unpack(header)
    return RESPONSE.pack(magic, epoch, oldest, end, count, len(compressed), failed, active), compressed


def process_exited(process):
    if process is None:
        return False
    pid, started = process
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()
        return fields[19] != started or fields[0] in ('Z', 'X', 'x')
    except FileNotFoundError:
        return True
    except (IndexError, OSError):
        return False


def rank_stream_lost_record(identity, op_count, exited, host=b"", *, partial=False):
    record = Event()
    record.magic, record.version, record.type = 0x444c4343, 1, RANK_STREAM_LOST
    record.hash, record.rank, record.nranks = identity
    record.seq = op_count
    record.nowNs = time.monotonic_ns()
    record.reserved = int(exited)
    record.host = host
    if partial:
        record.reason = b'truncated_rank_record'
    return bytes(record)


async def _watch_rank_owner(writer, process):
    """Release a fork-held socket only after verified owner death and RX drain."""
    loop = asyncio.get_running_loop()
    fd = None
    try:
        if hasattr(os, 'pidfd_open'):
            try:
                fd = os.pidfd_open(process[0])
                ready = asyncio.Event()
                loop.add_reader(fd, ready.set)
            except (OSError, NotImplementedError):
                if fd is not None:
                    os.close(fd)
                    fd = None
            else:
                try:
                    # Recheck the start time after opening, including PID reuse.
                    if not process_exited(process):
                        await ready.wait()
                finally:
                    loop.remove_reader(fd)
        while not process_exited(process):
            await asyncio.sleep(.05)
        # The transport may be paused for StreamReader backpressure. Wait
        # for it to consume the kernel queue. close() then feeds EOF *after*
        # already buffered data, including a normal communicator end.
        stream = writer.get_extra_info('socket')
        if stream is None or writer.is_closing():
            return
        with socket.fromfd(stream.fileno(), socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            while not writer.is_closing():
                try:
                    if not probe.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT):
                        return  # natural EOF
                except BlockingIOError:
                    writer.close()
                    return
                await asyncio.sleep(.001)
    except OSError:
        # Normal transport teardown can race the notification.
        return
    finally:
        if fd is not None:
            os.close(fd)


async def receive_rank(reader, writer, buffer):
    if buffer.pathvector is not None:
        # Retain the queried socket option for audit. Linux AF_UNIX stream
        # queue pressure is controlled by the peer's send budget.
        options = buffer.pathvector_rank_socket
        options["connections"] += 1
        stream = writer.get_extra_info("socket")
        if stream is not None:
            try:
                before = stream.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
                options[f"reported_before_{before}"] += 1
                stream.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
                after = stream.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
                options[f"reported_after_{after}"] += 1
            except OSError as error:
                options[f"errno_{error.errno}"] += 1
    buffer.active += 1
    process = peer_process(writer)
    owner = asyncio.create_task(_watch_rank_owner(writer, process)) if process is not None else None
    ranks = {}
    seen = False
    try:
        prefix = await reader.readexactly(len(MULTIPLEXED_RANKS))
        multiplexed = prefix == MULTIPLEXED_RANKS
        remainder = b'' if multiplexed else prefix
        while data := await reader.read(64 * RECORD_BYTES):
            data = remainder + data
            boundary = len(data) // RECORD_BYTES * RECORD_BYTES
            for offset in range(0, boundary, RECORD_BYTES):
                raw = data[offset:offset + RECORD_BYTES]
                magic, version, kind, comm, op_count, rank, world = RECORD_HEADER.unpack_from(raw)
                rank_identity = (comm, rank, world)
                if (magic != 0x444c4343 or not (1 <= kind <= 8 or kind in (TREE_WAIT, 15)) or
                        (version != 1 and not (version == FRAGMENT_VERSION and kind in FRAGMENT_KINDS)) or
                        rank >= world):
                    raise ValueError('invalid rank telemetry stream')
                if kind == 1:
                    if rank_identity in ranks or (seen and not multiplexed):
                        raise ValueError('unexpected rank telemetry registration')
                    ranks[rank_identity] = 0
                    seen = True
                    if process is not None:
                        buffer.bind_rank(process, rank_identity)
                elif rank_identity not in ranks:
                    raise ValueError('event belongs to an unregistered rank')
                # A validated exchange cannot publish a Dense frontier,
                # complete a native wait, or update the topology. Preserve
                # all records in arrival order. Archive and fan-out hooks
                # must still observe the normal append and failure path.
                if kind == 15 and buffer.trace is None and buffer.pathvector is None:
                    buffer.records[buffer.end % len(buffer.records)] = raw
                    buffer.end += 1
                    continue
                if kind != 15 and not (kind in (2, 4, 6) and op_count >> 63 and raw[99] & 0x20):
                    ranks[rank_identity] = max(ranks[rank_identity], op_count)
                if kind == 6:
                    from .decode_ccld_binary import decode_record
                    loss = decode_record(raw)
                if kind == 2:
                    buffer.observe_input(raw)
                elif kind == 4 and (version == 1 or raw[13] == 0):
                    buffer.observe_stream(raw)
                buffer.append(raw)
                if kind == 6:
                    # Text logging must not interrupt the binary stream or turn
                    # a single dropped operation into a disconnected rank.
                    with suppress(OSError, ValueError):
                        print(f"CCLD_SOURCE_DROP {json.dumps(loss, default=str)}", flush=True)
                if kind == 8:
                    del ranks[rank_identity]
                    if process is not None:
                        buffer.unbind_rank(process, rank_identity)
            remainder = data[boundary:]
        if ranks:
            exited = process_exited(process)
            if process is not None:
                # The telemetry socket can close before GPU context teardown
                # lets Linux reap the owning process. Other streams still run.
                for _ in range(20):
                    if exited:
                        break
                    await asyncio.sleep(.05)
                    exited = process_exited(process)
            for identity, last_op in ranks.items():
                if not exited and buffer.process_streams.get(process, {}).get(identity, 0) > 1:
                    # The same live process has already registered this rank on a replacement stream.
                    continue
                print(f"CCLD_STREAM_LOST {identity} {last_op} {exited}", flush=True)
                buffer.append(rank_stream_lost_record(
                    identity, last_op, exited, buffer.hostname, partial=bool(remainder)))
        elif not seen or remainder:
            buffer.failed += 1
    except (OSError, ValueError, asyncio.IncompleteReadError):
        buffer.failed += 1
    finally:
        if owner is not None:
            owner.cancel()
            with suppress(asyncio.CancelledError):
                await owner
        buffer.active -= 1
        if process is not None:
            for identity in ranks:
                buffer.unbind_rank(process, identity)
        writer.close()
        with suppress(OSError):
            await writer.wait_closed()


async def serve_pull(reader, writer, buffer, token):
    from .numeric_tcp import close_tcp

    try:
        while True:
            raw = await asyncio.wait_for(reader.readexactly(REQUEST.size), timeout=2)
            received = time.monotonic_ns()
            protocol, credential, cursor = REQUEST.unpack(raw)
            if not hmac.compare_digest(credential, token):
                return
            if protocol == PROTOCOL:
                buffer.capture_waits()
                # Snapshot the single-writer ring before leaving the event loop.
                header, data = buffer.snapshot(cursor)
                if buffer.compress and data:
                    header, data = await asyncio.to_thread(encode_snapshot, header, data)
                writer.write(header)
                writer.write(data)
            elif protocol == CLOCK_PROTOCOL and cursor == 0:
                writer.write(CLOCK_RESPONSE.pack(CLOCK_PROTOCOL, buffer.epoch, received,
                                                 time.monotonic_ns(), buffer.hostname))
            elif protocol == WAKEUP_PROTOCOL and buffer.heartbeat is not None:
                writer.write(buffer.heartbeat.reply(buffer.epoch, received, buffer.hostname, cursor))
            elif buffer.compact_encoder is not None:
                from .compact_transport import COMPACT, DETAIL, reply
                if protocol not in (COMPACT, DETAIL):
                    return
                await reply(reader, writer, buffer, protocol, cursor)
            else:
                return
            await asyncio.wait_for(writer.drain(), timeout=2)
    except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError, ValueError):
        pass
    finally:
        await close_tcp(writer)


class PullConnection:
    """One serialized stream per endpoint and I/O role."""

    def __init__(self, host, port):
        self.host, self.port = host, port
        self.reader = self.writer = None
        self.lock = asyncio.Lock()

    async def close(self):
        writer = self.writer
        self.reader = self.writer = None
        if writer is not None:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    async def request(self, operation, timeout):
        async def exchange():
            # An idle direct peer or a pre-persistence agent may have closed
            # the socket. Requests read by cursor and can be sent again.
            for _ in range(2):
                reused = self.writer is not None
                try:
                    if not reused:
                        self.reader, self.writer = await asyncio.open_connection(self.host, self.port)
                    return await operation(self.reader, self.writer)
                except (OSError, asyncio.IncompleteReadError):
                    await self.close()
                    if not reused:
                        raise
                except BaseException:
                    await self.close()
                    raise
            raise ConnectionError('could not reopen the node-agent stream')

        async with self.lock:
            return await asyncio.wait_for(exchange(), timeout)


async def request_node(host, port, timeout, operation, connection=None):
    if connection is not None:
        return await connection.request(operation, timeout)
    local = PullConnection(host, port)
    try:
        return await local.request(operation, timeout)
    finally:
        await local.close()


@asynccontextmanager
async def connections(endpoints):
    nodes = [PullConnection(endpoint.host, endpoint.port) for endpoint in endpoints]
    try:
        yield nodes
    finally:
        await asyncio.gather(*(node.close() for node in nodes))


@dataclass(frozen=True)
class Pull:
    epoch: bytes
    oldest: int
    end: int
    failed: int
    active: int
    records: bytes
    payload_bytes: int = 0

    @property
    def count(self):
        return len(self.records) // RECORD_BYTES


def _inflate_batch(data, raw_bytes):
    expansion = zlib.decompressobj()
    try:
        data = expansion.decompress(data, max_length=raw_bytes + 1)
    except zlib.error as exc:
        raise ValueError('invalid compressed telemetry batch') from exc
    if len(data) != raw_bytes or not expansion.eof or expansion.unused_data:
        raise ValueError('compressed telemetry batch size does not match its header')
    return data


async def pull(host, port, token, cursor, timeout, *, connection=None):
    async def exchange(reader, writer):
        writer.write(REQUEST.pack(PROTOCOL, token, cursor))
        await writer.drain()
        raw = await reader.readexactly(RESPONSE.size)
        protocol, epoch, oldest, end, count, encoded_bytes, failed, active = RESPONSE.unpack(raw)
        expected = min(MAX_PULL, end - cursor) if oldest <= cursor <= end else 0
        raw_bytes = count * RECORD_BYTES
        if (protocol != PROTOCOL or oldest > end or count != expected or
                encoded_bytes > raw_bytes or (count > 0 and encoded_bytes == 0)):
            raise ValueError('invalid node-agent response')
        data = await reader.readexactly(encoded_bytes)
        if encoded_bytes < raw_bytes:
            # Stay inside the connection's timeout. Each worker owns only
            # its bytes and inflater, never the endpoint cursor or stream.
            if raw_bytes >= THREADED_INFLATE_BYTES:
                data = await asyncio.to_thread(_inflate_batch, data, raw_bytes)
            else:
                data = _inflate_batch(data, raw_bytes)
        return Pull(epoch, oldest, end, failed, active, data, encoded_bytes)
    return await request_node(host, port, timeout, exchange, connection)


@dataclass(frozen=True)
class ClockSample:
    host: str
    epoch: bytes
    agent_ns: int
    lower_ns: int
    upper_ns: int


async def sample_clock(host, port, token, timeout, *, connection=None):
    """Bound the agent-to-observer clock offset using a two-way exchange."""
    async def exchange(reader, writer):
        sent = time.monotonic_ns()
        writer.write(REQUEST.pack(CLOCK_PROTOCOL, token, 0))
        await writer.drain()
        raw = await reader.readexactly(CLOCK_RESPONSE.size)
        received = time.monotonic_ns()
        protocol, epoch, agent_received, agent_sent, name = CLOCK_RESPONSE.unpack(raw)
        hostname = name.split(b'\0', 1)[0].decode()
        lower, upper = sent - agent_received, received - agent_sent
        if protocol != CLOCK_PROTOCOL or not hostname or agent_sent < agent_received or lower > upper:
            raise ValueError('invalid clock sample')
        return ClockSample(hostname, epoch, (agent_received + agent_sent) // 2, lower, upper)
    return await request_node(host, port, timeout, exchange, connection)


async def serve(path, bind, port, capacity, token, compress=True, *, scope=False):
    source_directory = path.parent.stat()
    if source_directory.st_uid != os.getuid() or stat.S_IMODE(source_directory.st_mode) & 0o077:
        raise ValueError('the rank socket must be in a private directory owned by the job user')
    control = Path(wait_socket(path))
    if any(p.exists() or p.is_symlink() for p in (path, control)):
        raise ValueError('node socket already exists')
    node = NodeBuffer(capacity, compress)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    if scope:
        from .compact_codec import Encoder
        node.compact_encoder = Encoder()
        test_delay = int(os.environ.get('CCLD_HEARTBEAT_TEST_DELAY_MS', '0'))
        node.heartbeat = WakeupHeartbeat(100, test_delay)
        if test_delay:
            loop.add_signal_handler(signal.SIGUSR1, node.heartbeat.delay_next.set)
    if path_run := os.environ.get('CCLD_PATHVECTOR_DIR'):
        from .pathvector.worker import PathVectorWorker
        if not scope:
            raise ValueError('path-vector needs the V2 scope heartbeat')
        receiver_cpu = os.environ.get('CCLD_PV_RECEIVER_CPU')
        worker_cpu = os.environ.get('CCLD_PV_WORKER_CPU')
        node.pathvector = PathVectorWorker(
            Path(path_run), bind, token, node.heartbeat,
            record_bytes=RECORD_BYTES,
            receiver_cpu=int(receiver_cpu) if receiver_cpu is not None else None,
            worker_cpu=int(worker_cpu) if worker_cpu is not None else None,
            probe_ms=int(os.environ.get('CCLD_PV_PROBE_MS', 30)),
            hang_ms=int(os.environ.get('CCLD_PV_HANG_MS', 1000)),
            timeout_ms=int(os.environ.get('CCLD_PV_TIMEOUT_MS', 150)))
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop.set)
    local = await asyncio.start_unix_server(lambda r, w: receive_rank(r, w, node), str(path), backlog=256,
                                            start_serving=False)
    try:
        if directory := os.environ.get('CCLD_TRACE_DIR'):
            from .trace_agent import TraceSink
            node.trace = TraceSink(directory, trigger=os.environ.get('CCLD_TRACE_TRIGGER'))
        await local.start_serving()
        waits = await asyncio.start_unix_server(lambda r, w: receive_wait(r, w, node), str(control),
                                                limit=LIMIT, backlog=256)
        try:
            tcp = await asyncio.start_server(lambda r, w: serve_pull(r, w, node, token), bind, port)
            try:
                with node.heartbeat or nullcontext():
                    if node.pathvector is not None:
                        node.pathvector.start()
                    print(f'CCLD_NODE_READY {bind}:{tcp.sockets[0].getsockname()[1]}', flush=True)
                    await stop.wait()
            finally:
                tcp.close()
                await tcp.wait_closed()
        finally:
            waits.close()
            await waits.wait_closed()
            control.unlink(missing_ok=True)
    finally:
        local.close()
        await local.wait_closed()
        path.unlink(missing_ok=True)
        if node.pathvector is not None:
            await node.pathvector.close()
            from .pathvector.agent import atomic_json
            index = node.pathvector.index
            try:
                await asyncio.to_thread(
                    atomic_json, Path(path_run) / f'pv-rank-socket-{index}.json',
                    dict(requested_bytes=4 * 1024 * 1024,
                         socket_options=dict(node.pathvector_rank_socket)))
            except OSError as error:
                print(f'CCL-D Path-Vector socket receipt failed: {error}',
                      file=sys.stderr, flush=True)
        if node.trace is not None:
            await asyncio.to_thread(node.trace.close)
            print(json.dumps(dict(trace_records=node.trace.written, snapshots=node.trace.snapshots,
                                  storage=node.trace.settings.mode)), flush=True)
        if node.host_input:
            fields = {key: node.host_input[key] for key in
                      ('rank_entries', 'tagged', 'device', 'stream', 'event')}
            print('CCLD_HOST_BOUNDARIES', json.dumps(fields), flush=True)
        if node.stream_input:
            fields = {key: node.stream_input[key] for key in
                      ('rank_completions', 'paired', 'prefix', 'ready', 'source_ready', 'source_pending')}
            print('CCLD_STREAM_BOUNDARIES', json.dumps(fields), flush=True)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        print(json.dumps(dict(records=node.end, stream_failures=node.failed,
                              connections_at_shutdown=node.active,
                              cpu_seconds=usage.ru_utime + usage.ru_stime,
                              maxrss_kib=usage.ru_maxrss)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--socket', type=Path, required=True, help='Unix socket path in a private node-local directory')
    p.add_argument('--bind', required=True, help='hostname or address on the job network')
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--records', type=int, default=16384, help='maximum number of retained records on this node')
    p.add_argument('--no-compress', action='store_true', help='send raw telemetry batches')
    p.add_argument('--scope', action='store_true', help='enable compact scope pulls and 100 ms wakeup samples')
    args = p.parse_args()
    if not 0 <= args.port < 65536 or args.records < MAX_PULL:
        p.error(f'port out of range or --records below {MAX_PULL}')
    os.umask(0o077)
    try:
        asyncio.run(serve(args.socket, args.bind, args.port, args.records, job_token(), not args.no_compress,
                          scope=args.scope))
    except (OSError, ValueError) as exc:
        p.exit(1, f'CCL-D node agent: {exc}\n')


if __name__ == '__main__':
    main()
