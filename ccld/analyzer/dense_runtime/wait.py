"""Report a training framework's actual wait to its node-local CCL-D agent."""
from array import array
import asyncio
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import socket
import struct
import threading
import time

from ccld.tools.decode_ccld_binary import Event, WAIT_BEGIN_V1
from ccld.tools.wait_memory import WaitPage, WaitWriter, new_page_fd

LIMIT = 4096
SOCKET_TIMEOUT = .1
PAGE_REPLY = b'W'
_writers = {}
_retry_after = {}
_writer_lock = threading.Lock()


@dataclass(frozen=True)
class Operation:
    comm_hash: str
    op_count: int
    rank: int

    def fields(self):
        return [self.comm_hash, self.op_count, self.rank]


def wait_socket(rank_socket):
    return str(rank_socket) + '.wait'


def peer_process(writer):
    """Identify the live local process owning a connection on Linux."""
    try:
        peer = writer.get_extra_info('socket')
        pid, uid, _ = struct.unpack('3i', peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        if pid <= 0 or uid != os.getuid():
            return None
        started = Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()[19]
        return pid, started
    except (AttributeError, IndexError, OSError, ValueError):
        return None


@lru_cache(maxsize=1024)
def communicator_id(comm_hash):
    if not re.fullmatch(r'[0-9a-f]{16}', comm_hash):
        raise ValueError('invalid wait operation reference')
    return int(comm_hash, 16)


def operation_reference(comm_hash, op_count, rank):
    if (not isinstance(comm_hash, str)
            or type(op_count) is not int or not 0 < op_count < 2**64
            or type(rank) is not int or not 0 <= rank < 2**32):
        raise ValueError('invalid wait operation reference')
    return communicator_id(str.__str__(comm_hash)), op_count, rank


def parse_operation(raw):
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError('invalid wait operation reference')
    return operation_reference(*raw)


def evidence_record(consumer, producer, world, wait_id, state, *, observed=None, source=None, began=None):
    event = Event()
    event.magic, event.version, event.type, event.reserved = 0x444c4343, 1, 9, state
    event.hash, event.seq, event.rank = consumer
    event.startNs, event.count, event.bytes = producer
    event.nranks, event.windowNs = world, wait_id
    event.nowNs = time.monotonic_ns() if observed is None else observed
    if source is not None:
        event.reason = source
    if began is not None:
        if (state != 1 or source not in (b'transparent_host', b'transparent_device')
                or not 0 < began <= event.nowNs):
            raise ValueError('invalid transparent wait interval')
        event.frameBytes = WAIT_BEGIN_V1
        event.frameChannels, event.frameGroups = began & 0xffffffff, began >> 32
    return bytes(event)


def process_groups(bindings):
    groups = {}
    ambiguous = set()
    for (comm, rank, world), count in bindings.items():
        key = (comm, rank)
        if count != 1 or key in groups:
            ambiguous.add(key)
        groups[key] = world
    for key in ambiguous:
        groups.pop(key, None)
    return groups


async def reply(writer, body):
    writer.write(json.dumps(body, separators=(',', ':')).encode() + b'\n')
    await asyncio.wait_for(writer.drain(), timeout=2)


def observe_native_edge(buffer, process, request):
    if not isinstance(request, dict) or request.get('command') != 'native_edge':
        raise ValueError('invalid native edge request')
    groups = process_groups(buffer.process_streams.get(process, {}))
    producer = parse_operation(request.get('producer'))
    consumer = parse_operation(request.get('consumer'))
    began, observed, host = (request.get(name) for name in ('began', 'observed', 'host'))
    since = buffer.binding_since.get(process, {})
    if (producer[0] == consumer[0] or (producer[0], producer[2]) not in groups
            or (consumer[0], consumer[2]) not in groups
            or type(began) is not int or type(observed) is not int or type(host) is not bool
            or not 0 < began <= observed <= time.monotonic_ns()
            or began < since[(producer[0], producer[2])]
            or observed < since[(consumer[0], consumer[2])]):
        raise ValueError('native wait endpoints must be registered at observation time')
    world = groups[(consumer[0], consumer[2])]
    if not buffer.native_edge(consumer, producer, world, began, observed, host):
        raise ValueError('native wait buffer is unavailable')


async def receive_native_edges(reader, writer, buffer, process, request):
    while True:
        try:
            try:
                observe_native_edge(buffer, process, request)
            except ValueError:
                if not buffer.defer_first(process,request):
                    buffer.agent.na["endpoint_rejected"]+=1
                    raise
        except ValueError:
            await reply(writer, {'error': 'wait evidence unavailable'})
        else:
            await reply(writer, {'ok': True})
        message = await reader.readline()
        if not message:
            return
        request = json.loads(message)


async def receive_wait(reader, writer, buffer):
    wait_id = None
    page = None
    try:
        process = peer_process(writer)
        if process is None:
            raise ValueError('process identity is unavailable')
        message = await asyncio.wait_for(reader.readline(), timeout=2)
        request = json.loads(message)
        if not isinstance(request, dict):
            raise ValueError('invalid wait request')
        groups = process_groups(buffer.process_streams.get(process, {}))
        if request.get('command') == 'groups':
            await reply(writer, {'groups': [(f'{comm:016x}', rank, world)
                                           for (comm, rank), world in sorted(groups.items())]})
            return
        if request.get('command') == 'native_edge':
            await receive_native_edges(reader, writer, buffer, process, request)
            return
        if request.get('command') == 'map':
            if process in buffer.wait_pages:
                raise ValueError('process already has a wait page')
            fd = new_page_fd()
            try:
                page = WaitPage(fd)
                buffer.wait_pages[process] = page
                peer = writer.get_extra_info('socket')
                with peer.dup() as control:
                    control.sendmsg([PAGE_REPLY], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array('i', [fd]))])
            finally:
                os.close(fd)
            await reader.read(1)
            return
        # Keep accepting wait sockets from existing training integrations.
        if request.get('command') != 'wait' or not isinstance(request.get('consumers'), list):
            raise ValueError('invalid wait request')
        producer = parse_operation(request.get('producer'))
        consumers = [parse_operation(row) for row in request['consumers']]
        if not consumers or len(consumers) != len(set(consumers)):
            raise ValueError('expected distinct consumer operations')
        if ((producer[0], producer[2]) not in groups
                or any(c[0] == producer[0] or (c[0], c[2]) not in groups for c in consumers)):
            raise ValueError('wait endpoints must be registered in the same process')
        buffer.next_wait_id += 1
        wait_id = buffer.next_wait_id
        buffer.waits[wait_id] = (process, [(consumer, producer, groups[(consumer[0], consumer[2])], wait_id)
                                         for consumer in consumers])
        buffer.active += 1
        await reply(writer, {'ok': True})
        await reader.read(1)  # The scope ends when the client closes its socket.
    except (asyncio.TimeoutError, OSError, ValueError):
        with suppress(asyncio.TimeoutError, OSError):
            await reply(writer, {'error': 'wait evidence unavailable'})
    finally:
        if page is not None:
            del buffer.wait_pages[process]
            page.close()
        if wait_id is not None:
            buffer.waits.pop(wait_id, None)
            buffer.active -= 1
        writer.close()
        with suppress(OSError):
            await writer.wait_closed()


@contextmanager
def request(body, rank_socket):
    path = rank_socket or os.environ.get('NCCL_CCLD_NODE_SOCKET')
    if not path:
        raise OSError('node telemetry socket is unset')
    data = json.dumps(body, separators=(',', ':')).encode() + b'\n'
    if len(data) > LIMIT:
        raise ValueError('wait request is too large')
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(SOCKET_TIMEOUT)
        conn.connect(wait_socket(path))
        conn.sendall(data)
        with conn.makefile('rb') as reply_stream:
            response = json.loads(reply_stream.readline(LIMIT))
        if 'error' in response:
            raise OSError(response['error'])
        yield response


def local_communicators(rank_socket=None):
    """Return registered (comm_hash, local rank, world size) for this process."""
    path = rank_socket or os.environ.get('NCCL_CCLD_NODE_SOCKET')
    with request({'command': 'groups'}, path) as response:
        groups = [tuple(group) for group in response['groups']]
    if groups:
        wait_writer(path)
    return groups


def attach_wait_page(path):
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        conn.settimeout(SOCKET_TIMEOUT)
        conn.connect(wait_socket(path))
        conn.sendall(b'{"command":"map"}\n')
        fds = array('i')
        marker, items, flags, _ = conn.recvmsg(
            1, socket.CMSG_SPACE(fds.itemsize), getattr(socket, 'MSG_CMSG_CLOEXEC', 0))
        for level, kind, value in items:
            if (level, kind) == (socket.SOL_SOCKET, socket.SCM_RIGHTS):
                fds.frombytes(value[:len(value) - len(value) % fds.itemsize])
        try:
            if marker != PAGE_REPLY or flags & socket.MSG_CTRUNC or len(fds) != 1:
                raise OSError('shared wait page is unavailable')
            os.set_inheritable(fds[0], False)
            return WaitWriter(WaitPage(fds[0]), conn)
        finally:
            for fd in fds:
                os.close(fd)
    except BaseException:
        conn.close()
        raise


def wait_writer(path):
    writer = _writers.get(path)
    if writer is not None:
        return writer
    with _writer_lock:
        writer = _writers.get(path)
        if writer is not None or _retry_after.get(path, 0) > time.monotonic():
            return writer
        try:
            writer = attach_wait_page(path)
        except (OSError, ValueError):
            _retry_after[path] = time.monotonic() + 1
            return None
        _writers[path] = writer
        _retry_after.pop(path, None)
        return writer


def reset_writers_after_fork():
    try:
        for writer in _writers.values():
            writer.close()
        _writers.clear()
        _retry_after.clear()
    finally:
        _writer_lock.release()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(before=_writer_lock.acquire, after_in_parent=_writer_lock.release,
                        after_in_child=reset_writers_after_fork)


@contextmanager
def observe_wait(producer, consumers, rank_socket=None):
    """Track an observed wait with exact trace IDs. Yield whether it was recorded."""
    path = rank_socket or os.environ.get('NCCL_CCLD_NODE_SOCKET')
    writer, scope = None, None
    if path:
        try:
            rows = tuple(operation_reference(consumer.comm_hash, consumer.op_count, consumer.rank)
                         for consumer in consumers
                         if consumer.comm_hash != producer.comm_hash)
            if rows and (len(rows) == 1 or len(rows) == len(set(rows))):
                reference = operation_reference(producer.comm_hash, producer.op_count, producer.rank)
                writer = wait_writer(path)
                if writer is not None:
                    scope = writer.begin(reference, rows)
        except (OSError, ValueError):
            pass
    try:
        yield scope is not None
    finally:
        if scope is not None:
            writer.end(scope)
