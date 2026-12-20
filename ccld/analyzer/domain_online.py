"""Optional TCP path for many concurrent communicators, without a PP layout.

One worker holds a communicator through its lifetime. The coordinator owns
all inter-communicator observations and resolves them only at a complete cut.
No decoded snapshots, mutable rank state, or untrusted pickle data cross the
network. Worker failure invalidates the analysis rather than losing a prefix.
"""
import asyncio
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
from multiprocessing import shared_memory
import os
import sys
import struct
import time
from types import SimpleNamespace

from .cross_domain import CrossDomainWaits, missing_at, waiting_at
from .live import LiveAnalysis
from ..tools.decode_async_wait import Event, RECORD_BYTES, WaitDecoder, indexed_events

_HASH = struct.Struct("<Q")
_SIZE = struct.Struct("<I")
_state = None


def input_area(workers):
    """Preallocate one reusable cut. Never risk SIGBUS on a full tmpfs."""
    if not sys.platform.startswith('linux') or not hasattr(os, 'posix_fallocate'):
        return None
    from ..tools.live_transport import MAX_PULL
    size = min(96 * 1024**2, workers * MAX_PULL * RECORD_BYTES)
    try:
        fs = os.statvfs('/dev/shm')
        size = min(size, fs.f_bavail * fs.f_frsize // 2)
        if size < MAX_PULL * RECORD_BYTES:
            return None
        area = shared_memory.SharedMemory(create=True, size=size)
        try:
            os.posix_fallocate(area._fd, 0, size)
            return area
        except BaseException:
            area.close()
            area.unlink()
            raise
    except (OSError, AttributeError):
        return None


class Owner:
    def __init__(self, cfg, name=None):
        self.area = shared_memory.SharedMemory(name=name) if name else None
        self.rows = []
        self.local = LiveAnalysis(cfg, self.rows.append)
        self.decoders = {}

    def cut(self, sources, partial, now, samples, invalid):
        a = self.local
        # A poll sees one immutable prefix of calibration at every owner.
        for ep, sample in samples:
            a.clocks.add(ep, sample)
        for host in invalid:
            a.clocks.samples.pop(host, None)
            a.clocks.endpoints[host] = None
        observations = []
        for source, payload, positions in sources:
            if not isinstance(payload, bytes):
                # Input is immutable until every owner replies. Build a
                # private byte string so no event can outlive its backing cut.
                buf = self.area.buf
                payload = b"".join(buf[start:end] for start, end in payload)
            if source not in self.decoders:
                self.decoders[source] = WaitDecoder(defer_channels=True)
            decoder = self.decoders[source]
            for offset, row in indexed_events(decoder, payload, range(0, len(payload), RECORD_BYTES)):
                if row['event'] == 'wait_observation':
                    observations.append((positions[offset], row))
                    a.events['wait_observation'] += 1
                else:
                    a.add(row)
        a.evaluate(partial, observer_ns=now, resolve=False)
        # A bare wait observation or native P2P need not create a comm.
        # Keep an owner only if a collective or a split record is still open.
        held = {key[0] for decoder in self.decoders.values()
                for table in (decoder.pending, decoder.fragments) for key in table}
        answer = (self.rows[:], observations, held, a.events, a.completed,
                  a.first_complete_ns, a.gaps, {k: bool(v.gap) for k, v in a.comms.items()})
        self.rows.clear()
        return answer

    def evidence(self, requests):
        results = {}
        for comm, op, rank in requests:
            state = self.local.comms.get(comm)
            results[comm, op, rank] = (state.last_hang[2] if missing_at(state, op, rank) else None,
                                       waiting_at(state, op, rank))
        return results

    def finish(self):
        for decoder in self.decoders.values():
            decoder.finish()


def _init(cfg, name):
    global _state
    _state = Owner(cfg, name)


def _run(operation, args):
    return getattr(_state, operation)(*args)


class DomainAnalysis:
    def __init__(self, cfg, emit, workers):
        self.emit = emit
        self.clocks = LiveAnalysis(cfg, emit).clocks
        self.sent = {}
        self.cross_domain = CrossDomainWaits()
        self.events, self.completed = Counter(), Counter()
        self.first_complete_ns = None
        self.gaps = 0
        self.comms = {}
        self.count = workers
        self.loads = [0] * workers
        self.owners = {}
        self.buffers = [[] for _ in range(workers)]
        self.position = 0
        self.area = input_area(workers)
        self.shared_bytes = self.pipe_bytes = 0
        name = self.area.name if self.area is not None else None
        self.pools = []
        try:
            for _ in range(workers):
                self.pools.append(ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"),
                                                      initializer=_init, initargs=(cfg, name)))
        except BaseException:
            self._shutdown()
            raise

    def receive(self, endpoint, records):
        if len(records) % RECORD_BYTES:
            raise ValueError('incomplete online record')
        if not records:
            return
        view = memoryview(records)
        base = self.position
        use_area = self.area is not None and base + len(records) <= self.area.size
        if use_area:
            self.area.buf[base:base + len(records)] = records
            self.shared_bytes += len(records)
        else:
            self.pipe_bytes += len(records)
        lanes = {}
        last = None
        for offset in range(0, len(records), RECORD_BYTES):
            key = _HASH.unpack_from(view, offset + Event.hash.offset)[0]
            route = self.owners.get(key)
            if route is None:
                size = _SIZE.unpack_from(view, offset + Event.nranks.offset)[0]
                lane = min(range(self.count), key=self.loads.__getitem__)
                self.loads[lane] += size
                route = self.owners[key] = (lane, size)
            lane = route[0]
            if lane not in lanes:
                lanes[lane] = [[], {}, 0]
            data, positions, length = lanes[lane]
            if records[offset + Event.type.offset] == 9:
                positions[length] = base + offset
            lanes[lane][2] += RECORD_BYTES
            if last == lane:
                data[-1][1] += RECORD_BYTES
            else:
                start = offset + base if use_area else offset
                data.append([start, start + RECORD_BYTES])
            last = lane
        self.position += len(records)
        for lane, (data, positions, _) in lanes.items():
            if not use_area:
                data = b''.join(view[start:end] for start, end in data)
            self.buffers[lane].append(((endpoint.host, endpoint.port), data, positions))

    async def _call(self, op, arguments):
        loop = asyncio.get_running_loop()
        try:
            return await asyncio.gather(*(loop.run_in_executor(pool, _run, op, args)
                                         for pool, args in zip(self.pools, arguments, strict=True)))
        except BrokenProcessPool as exc:
            raise ValueError("lost a communicator owner, coverage incomplete") from exc

    def _delta(self):
        updates, invalid = [], []
        if self.clocks is not None:
            for host, binding in self.clocks.endpoints.items():
                if binding is None:
                    invalid.append(host)
                    continue
                series = self.clocks.samples[host]
                previous = self.sent.get(host, -1)
                if self.clocks.evicted_through.get(host, -2) > previous:
                    raise ValueError("clock history overrun during online analysis")
                for sample in reversed(series):
                    if sample.agent_ns <= previous:
                        break
                    updates.append((binding[0], sample))
                self.sent[host] = series[-1].agent_ns
        updates.reverse()
        return updates, invalid

    async def process(self, allow_partial_hang):
        now = time.monotonic_ns()
        delta = self._delta()
        results = await self._call('cut', [(rows, allow_partial_hang, now, *delta) for rows in self.buffers])
        self.buffers = [[] for _ in range(self.count)]
        self.position = 0
        self.events.clear()
        self.completed.clear()
        self.gaps = 0
        waits, alarms = [], []
        self.comms.clear()
        retained = set()
        for rows, observations, held, counts, done, first, lost, broken in results:
            self.events.update(counts)
            self.completed.update(done)
            self.gaps += lost
            self.comms.update((k, SimpleNamespace(gap=v)) for k, v in broken.items())
            if first is not None and (self.first_complete_ns is None or first < self.first_complete_ns):
                self.first_complete_ns = first
            retained.update(held)
            retained.update(int(comm, 16) for comm in broken)
            waits.extend(observations)
            alarms.extend(rows)
        for comm in self.owners.keys() - retained:
            owner, cost = self.owners.pop(comm)
            self.loads[owner] -= cost
        for position, row in sorted(waits, key=lambda item: item[0]):
            self.cross_domain.add(row)
        for item in alarms:
            self.emit(item)
        if allow_partial_hang and (self.cross_domain.active or self.cross_domain.reported):
            await self._resolve()

    async def _resolve(self):
        requests = [set() for _ in self.pools]
        for (comm, op, rank, _), other in self.cross_domain.active.items():
            for point in ((comm, op, rank), other):
                route = self.owners.get(int(point[0], 16))
                if route is not None:
                    requests[route[0]].add(point)
        evidence = {}
        if any(requests):
            for reply in await self._call('evidence', [(r,) for r in requests]):
                evidence.update(reply)
        links, missing = defaultdict(set), {}
        for (comm, op, rank, _), other in self.cross_domain.active.items():
            absent = evidence.get((comm, op, rank))
            if absent and absent[0] and evidence.get(other, (None, False))[1]:
                links[comm, op].add((rank, *other))
                missing[comm, op] = absent[0]
        self.cross_domain.resolve(links, missing, self.emit, None)

    async def finish(self, endpoints):
        if any(self.buffers):
            raise ValueError("incomplete online cut")
        await self._call('finish', [()] * self.count)

    def _shutdown(self):
        try:
            for pool in self.pools:
                pool.shutdown(wait=True, cancel_futures=True)
        finally:
            if self.area is not None:
                self.area.close()
                self.area.unlink()
                self.area = None

    async def close(self):
        self._shutdown()
