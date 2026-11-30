"""Run Path-Vector in a process separate from the V2 telemetry receiver."""

import asyncio
from contextlib import suppress
import ctypes
import json
import multiprocessing
from multiprocessing import shared_memory
import os
import sys

try:
    from .notices import subscription
    from .agent import (AUTH, MAX_POLL_BACKLOG, Agent, accepts_auth, atomic_json, enable_nodelay,
                        node_identifier, receipt_key, runtime_host)
except ImportError:
    from notices import subscription
    from agent import (AUTH, MAX_POLL_BACKLOG, Agent, accepts_auth, atomic_json, enable_nodelay,
                       node_identifier, receipt_key, runtime_host)


QUEUE_CAPACITY = 32_768
RECORD_BYTES = 2088
DRAIN_BATCH = 2048
SHUTDOWN_SECONDS = 5
MIRROR_SECONDS = .01
SHM_RESERVE_BYTES = 4 * 1024 * 1024
AUTH_TIMEOUT_SECONDS = 2

HEADER_BYTES = 64
WRITE_SEQ = 0
READ_SEQ = 8
HEARTBEAT_END_NS = 16
CLOSING = 24
OVERFLOW = 32
ATTACHED = 40

ACQUIRE = 2
RELEASE = 3


class AtomicWords:
    """Aligned 64-bit atomic cursors publish complete slots to the other process."""

    def __init__(self, memory):
        self.address = ctypes.addressof(ctypes.c_char.from_buffer(memory))
        runtime = ctypes.CDLL(None)
        if not hasattr(runtime, "__atomic_load_8") and sys.platform.startswith("linux"):
            runtime = ctypes.CDLL("libatomic.so.1")
        try:
            self.load_word = getattr(runtime, "__atomic_load_8")
            self.store_word = getattr(runtime, "__atomic_store_8")
        except AttributeError as error:
            raise RuntimeError("64-bit acquire/release atomics unavailable") from error
        self.load_word.argtypes = (ctypes.c_void_p, ctypes.c_int)
        self.load_word.restype = ctypes.c_uint64
        self.store_word.argtypes = (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int)
        self.store_word.restype = None

    def load(self, offset):
        return self.load_word(self.address + offset, ACQUIRE)

    def store(self, offset, value):
        self.store_word(self.address + offset, value, RELEASE)


class RecordRing:
    """One producer and one consumer with no reuse of unread slots."""

    def __init__(self, shared, capacity, record_bytes):
        self.shared = shared
        self.buffer = shared.buf
        self.words = AtomicWords(self.buffer)
        self.capacity = capacity
        self.record_bytes = record_bytes
        self.written = 0
        self.read = 0
        self.reclaim_limit = capacity

    @classmethod
    def create(cls, capacity, record_bytes):
        if sys.platform.startswith("linux") and os.path.isdir("/dev/shm"):
            info = os.statvfs("/dev/shm")
            available = info.f_bavail * info.f_frsize
            capacity = min(capacity, (available - SHM_RESERVE_BYTES - HEADER_BYTES) // record_bytes)
            if capacity < 1:
                raise RuntimeError("no space for Path-Vector IPC records in /dev/shm")
        shared = shared_memory.SharedMemory(create=True, size=HEADER_BYTES + capacity * record_bytes)
        try:
            ring = cls(shared, capacity, record_bytes)
            # SharedMemory truncates lazily. Reserve the Linux tmpfs pages
            # before starting a producer, so a full mount fails at startup.
            if sys.platform.startswith("linux") and hasattr(os, "posix_fallocate"):
                os.posix_fallocate(shared._fd, 0, shared.size)
            return ring
        except (OSError, RuntimeError):
            shared.close()
            shared.unlink()
            raise

    def offer(self, raw):
        if self.written == self.reclaim_limit:
            self.reclaim_limit = self.words.load(READ_SEQ) + self.capacity
            if self.written == self.reclaim_limit:
                self.words.store(OVERFLOW, 1)
                return False
        start = HEADER_BYTES + (self.written % self.capacity) * self.record_bytes
        self.buffer[start:start + self.record_bytes] = raw
        self.written += 1
        self.words.store(WRITE_SEQ, self.written)
        return True

    def drain(self, consume, *, final=False, through=None):
        limit = self.words.load(WRITE_SEQ) if through is None else through
        if not final:
            limit = min(limit, self.read + DRAIN_BATCH)
        if limit <= self.read:
            return
        while self.read < limit:
            start = HEADER_BYTES + (self.read % self.capacity) * self.record_bytes
            # Agent.record may retain a startup frame. It must own its bytes
            # before the producer can reclaim this shared slot.
            consume(bytes(self.buffer[start:start + self.record_bytes]))
            self.read += 1
        self.words.store(READ_SEQ, self.read)

    def heartbeat_end_ns(self):
        return self.words.load(HEARTBEAT_END_NS) or None

    def unlink(self):
        with suppress(FileNotFoundError):
            self.shared.unlink()

    def close(self):
        self.shared.close()


def save_stats(run, index, fields):
    path = run / f"pv-stats-{index}.json"
    try:
        try:
            stats = json.loads(path.read_text())
        except FileNotFoundError:
            stats = {}
        stats.update(fields)
        if fields.get("pv_terminal_directions_inline"):
            # Worker counters cover periodic Ring directions; the receiver owns
            # the terminal count. Reconcile from both owners at shutdown.
            stats["records_7"] = (stats.get("periodic_direction_records", 0)
                                  + fields["pv_terminal_directions_inline"])
        atomic_json(path, stats)
    except (OSError, ValueError) as error:
        print(f"CCL-D Path-Vector worker could not save ingress: {error}",
              file=sys.stderr, flush=True)


async def serve_agent(run, bind, token, ring, options):
    from . import audit_candidates
    from .evidence import Board
    audit_candidates.install(run, Board, Agent)
    agent = Agent(None, run, token, heartbeat_reader=ring.heartbeat_end_ns, **options)
    stop = asyncio.Event()
    handlers = {}
    observers = set()
    max_ring_backlog = 0

    from . import passive_relay

    async def authenticate_and_serve(reader, writer):
        enable_nodelay(writer)
        try:
            # Bound the unauthenticated handshake independently of peer idle time.
            header = await asyncio.wait_for(reader.readexactly(AUTH.size), AUTH_TIMEOUT_SECONDS)
            if accepts_auth(header, token) and not stop.is_set():
                await agent.serve_peer(reader, writer, refresh=refresh_peer)
            elif passive_relay.authenticated(header, token):
                await passive_relay.serve(header, reader, writer, agent,
                    lambda: passive_relay.consume_prefix(ring, observe_backlog, drain_batch, stop.is_set))
            elif (cursor := subscription(header, token)) is not None:
                observers.add(asyncio.current_task())
                try:
                    await agent.notice_journal.serve(cursor, writer)
                finally:
                    observers.discard(asyncio.current_task())
        except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError, ValueError):
            pass
        finally:
            writer.close()
            with suppress(OSError, asyncio.TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), .1)

    def receive(reader, writer):
        if stop.is_set():
            writer.close()
            return
        # Track the socket before its coroutine starts so shutdown can close it.
        task = asyncio.create_task(authenticate_and_serve(reader, writer))
        handlers[task] = writer
        task.add_done_callback(handlers.pop)

    def observe_backlog():
        nonlocal max_ring_backlog
        pending = ring.words.load(WRITE_SEQ) - ring.read
        max_ring_backlog = max(max_ring_backlog, pending)
        return pending

    def drain_batch(*, final=False, through=None):
        if ring.words.load(CLOSING) or ring.words.load(OVERFLOW):
            stop.set()
        if observe_backlog():
            ring.drain(agent.record, final=final, through=through)
        return observe_backlog()

    async def catch_up():
        while not stop.is_set():
            # Read through a fixed producer snapshot, yielding between batches.
            target = ring.read + observe_backlog()
            while ring.read < target and not stop.is_set():
                drain_batch(through=target)
                await asyncio.sleep(0)
            # Include records published during the catch-up before exposing a view.
            pending = drain_batch()
            if pending <= MAX_POLL_BACKLOG or stop.is_set():
                return pending
            await asyncio.sleep(0)
        return observe_backlog()

    def refresh_peer():
        pending = drain_batch()
        return None if stop.is_set() else pending

    def receipt():
        return dict(pv_worker_pid=os.getpid(), pv_worker_cpu_affinity=cpu_affinity(),
                    pv_ingress_consumed=ring.read, pv_enqueued=ring.words.load(WRITE_SEQ),
                    pv_queue_overflow=ring.words.load(OVERFLOW), pv_worker_joined=0,
                    max_ring_backlog=max_ring_backlog,
                    pv_notice_published=agent.notice_journal.end - agent.notice_journal.completed,
                    pv_witness_updates_published=agent.notice_journal.completed)

    server = await asyncio.start_server(receive, bind, 0)
    try:
        await agent.monitor(stop, bind, server.sockets[0].getsockname()[1],
                            catch_up=catch_up, final_drain=lambda: drain_batch(final=True),
                            shutdown_stats=receipt)
    finally:
        stop.set()
        server.close()
        agent.notice_journal.finish()
        if observers:
            await asyncio.wait(tuple(observers), timeout=1)
        clients = dict(handlers)
        for task, writer in clients.items():
            writer.close()
            task.cancel()
        await asyncio.gather(*clients, return_exceptions=True)
        await server.wait_closed()


def cpu_affinity():
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return []


def run_worker(run, bind, token, name, capacity, record_bytes, worker_cpu, index, options):
    ring = None
    try:
        if worker_cpu is not None:
            os.sched_setaffinity(0, {worker_cpu})
        shared = shared_memory.SharedMemory(name=name, create=False)
        try:
            ring = RecordRing(shared, capacity, record_bytes)
        except (OSError, RuntimeError):
            shared.close()
            raise
        ring.words.store(ATTACHED, 1)
        asyncio.run(serve_agent(run, bind, token, ring, options))
    except Exception as error:
        print(f"CCL-D Path-Vector worker failed: {error}", file=sys.stderr, flush=True)
        save_stats(run, index, dict(pv_worker_failed=1, pv_worker_pid=os.getpid(),
                                    pv_worker_cpu_affinity=cpu_affinity(), pv_worker_joined=0))
        raise SystemExit(1) from error
    finally:
        if ring is not None:
            ring.close()


class PathVectorWorker:
    """Publish raw telemetry to an isolated side process without blocking V2."""

    def __init__(self, run, bind, token, heartbeat, *, capacity=QUEUE_CAPACITY,
                 record_bytes=RECORD_BYTES, receiver_cpu=None, worker_cpu=None, **options):
        if capacity < 1 or record_bytes < 13:
            raise ValueError("invalid Path-Vector ring geometry")
        self.run = run
        self.heartbeat = heartbeat
        host = runtime_host(options.get("host"))
        node_id = node_identifier(host, options.get("node_id"))
        self.index = receipt_key(host, node_id)
        options.update(host=host, node_id=node_id)
        self.local_snapshots = os.environ.get("CCLD_PV_LOCAL_SNAPSHOTS") == "1"
        self.snapshots_local_only = 0
        self.terminal_directions_inline = 0
        self.enqueued = 0
        self.overflow = 0
        self.skipped = 0
        self.failed = 0
        self.joined = 0
        self.shutdown_timeout = 0
        self.closing = False
        self.worker_pid = None
        self.ring = None
        self.process = None
        self.mirror_task = None
        self.attached = False
        self.record_bytes = record_bytes
        self.receiver_affinity = cpu_affinity()
        try:
            if receiver_cpu is not None or worker_cpu is not None:
                if (receiver_cpu == worker_cpu or receiver_cpu not in self.receiver_affinity
                        or worker_cpu not in self.receiver_affinity):
                    raise RuntimeError("Path-Vector needs two distinct CPUs in the allowed affinity")
                os.sched_setaffinity(0, {receiver_cpu})
                self.receiver_affinity = cpu_affinity()
            self.ring = RecordRing.create(capacity, record_bytes)
            self.process = multiprocessing.get_context("spawn").Process(
                target=run_worker, name="ccld-pathvector", daemon=True,
                args=(run, bind, token, self.ring.shared.name, self.ring.capacity,
                      record_bytes, worker_cpu, self.index, options),
            )
        except (OSError, RuntimeError) as error:
            self.failed = 1
            print(f"CCL-D Path-Vector worker could not initialize: {error}", file=sys.stderr, flush=True)

    def offer(self, raw):
        if self.overflow or self.failed:
            self.skipped += 1
        elif not self.closing:
            if len(raw) != self.record_bytes:
                self.failed = 1
                self.skipped += 1
                self.ring.words.store(CLOSING, 1)
            elif raw[8] == 7 and raw[12] != 3:
                # Agent.record only counts these frames. V2 still gets the
                # original direction evidence for completed-step diagnosis.
                self.terminal_directions_inline += 1
            elif self.ring.offer(raw):
                self.enqueued += 1
            else:
                self.overflow = 1

        if (self.local_snapshots and len(raw) >= 13
                and (raw[8] == 3 or (raw[8] in (7, 10) and raw[12] == 3))):
            self.snapshots_local_only += 1
            return False
        return True

    def stats(self):
        return dict(pv_enqueued=self.enqueued, pv_queue_overflow=self.overflow,
                    pv_queue_skipped=self.skipped, pv_worker_failed=self.failed,
                    pv_worker_joined=self.joined, pv_worker_shutdown_timeout=self.shutdown_timeout,
                    pv_worker_pid=self.worker_pid, pv_receiver_cpu_affinity=self.receiver_affinity,
                    pv_shm_capacity=self.ring.capacity if self.ring else 0,
                    pv_shm_record_bytes=self.record_bytes,
                    snapshots_local_only=self.snapshots_local_only,
                    pv_terminal_directions_inline=self.terminal_directions_inline)

    async def watch_child(self):
        while not self.closing:
            if not self.attached and self.ring.words.load(ATTACHED):
                self.attached = True
                await asyncio.to_thread(self.ring.unlink)
            if self.process.exitcode is not None:
                if not self.overflow:
                    self.failed = 1
                return
            heartbeat = self.heartbeat
            if heartbeat is not None and heartbeat.lock.acquire(blocking=False):
                try:
                    if heartbeat.samples:
                        self.ring.words.store(HEARTBEAT_END_NS, heartbeat.samples[-1].end_ns)
                finally:
                    heartbeat.lock.release()
            await asyncio.sleep(MIRROR_SECONDS)

    def start(self):
        if self.failed:
            return
        try:
            self.process.start()
            self.worker_pid = self.process.pid
            self.mirror_task = asyncio.create_task(self.watch_child())
        except (OSError, RuntimeError) as error:
            self.failed = 1
            print(f"CCL-D Path-Vector worker could not start: {error}", file=sys.stderr, flush=True)

    async def close(self):
        if self.closing:
            return
        self.closing = True
        if self.ring is not None:
            self.ring.words.store(CLOSING, 1)
        if self.mirror_task is not None:
            self.mirror_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.mirror_task
        if self.process is not None and self.process.pid is not None:
            await asyncio.to_thread(self.process.join, SHUTDOWN_SECONDS)
            if self.process.is_alive():
                self.failed = self.shutdown_timeout = 1
                self.process.terminate()
                await asyncio.to_thread(self.process.join, 1)
                if self.process.is_alive():
                    self.process.kill()
                    await asyncio.to_thread(self.process.join, 1)
                print("CCL-D Path-Vector worker shutdown timed out", file=sys.stderr, flush=True)
            self.joined = int(not self.process.is_alive())
            if self.process.exitcode:
                self.failed = 1
        else:
            self.failed = 1
            self.joined = 1
        await asyncio.to_thread(save_stats, self.run, self.index, self.stats())
        if self.ring is not None:
            self.ring.close()
            self.ring.unlink()
