"""Optional wakeup samples over the node agent's authenticated clock channel."""

import asyncio
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from itertools import islice
import struct
import threading
import time


PROTOCOL = b"CCLDH002"
REQUEST = struct.Struct("!8s32sQ")
HEADER = struct.Struct("!8s16sQQ64sI")
ROW = struct.Struct("!QQQQQQ")
RETAINED_ROWS = 128
REPLY_ROWS = 32


@dataclass(frozen=True)
class WakeupSample:
    sequence: int
    start_ns: int
    end_ns: int
    period_ns: int
    process_cpu_ns: int
    heartbeat_cpu_ns: int

    @property
    def jitter_ns(self):
        return self.end_ns - self.start_ns - self.period_ns


@dataclass(frozen=True)
class ClockReading:
    host: str
    epoch: bytes
    agent_ns: int
    lower_ns: int
    upper_ns: int
    wakeups: tuple[WakeupSample, ...]


class WakeupHeartbeat:
    def __init__(self, period_ms, test_delay_ms=0):
        if not 10 <= period_ms <= 1000:
            raise ValueError("node heartbeat interval must be between 10 and 1000 ms")
        if not 0 <= test_delay_ms <= 2000:
            raise ValueError("test-only heartbeat delay must be between 0 and 2000 ms")
        self.period_ns = period_ms * 1_000_000
        self.samples = deque(maxlen=RETAINED_ROWS)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, name="ccld-heartbeat", daemon=True)
        self.test_delay_s = test_delay_ms / 1000
        self.delay_next = threading.Event()

    def _sample(self):
        start = time.monotonic_ns()
        process_cpu = time.process_time_ns()
        sequence = 0
        while True:
            remaining = max(0, start + self.period_ns - time.monotonic_ns())
            if self.stop.wait(remaining / 1e9):
                return
            if self.delay_next.is_set():
                self.delay_next.clear()
                if self.stop.wait(self.test_delay_s):
                    return
            end = time.monotonic_ns()
            if end < start + self.period_ns:
                continue
            cpu = time.process_time_ns()
            sequence += 1
            with self.lock:
                self.samples.append(WakeupSample(sequence, start, end, self.period_ns,
                                                 cpu - process_cpu, time.thread_time_ns()))
            start, process_cpu = end, cpu

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def reply(self, epoch, received_ns, hostname, after):
        with self.lock:
            if not self.samples or after >= self.samples[-1].sequence:
                rows = ()
            else:
                start = max(0, after + 1 - self.samples[0].sequence)
                rows = tuple(islice(self.samples, start, start + REPLY_ROWS))
        payload = b"".join(ROW.pack(s.sequence, s.start_ns, s.end_ns, s.period_ns,
                                    s.process_cpu_ns, s.heartbeat_cpu_ns) for s in rows)
        return HEADER.pack(PROTOCOL, epoch, received_ns, time.monotonic_ns(),
                           hostname, len(rows)) + payload


async def sample_clock(host, port, token, timeout, after=0, *, connection=None):
    async def exchange(reader, writer):
        sent = time.monotonic_ns()
        writer.write(REQUEST.pack(PROTOCOL, token, after))
        await writer.drain()
        header = await reader.readexactly(HEADER.size)
        received = time.monotonic_ns()
        protocol, epoch, agent_in, agent_out, name, count = HEADER.unpack(header)
        name = name.split(b"\0", 1)[0].decode()
        lower, upper = sent - agent_in, received - agent_out
        if (protocol != PROTOCOL or not name or agent_out < agent_in or lower > upper
                or count > REPLY_ROWS):
            raise ValueError("invalid node heartbeat header")
        raw = await reader.readexactly(ROW.size * count)
        wakeups = tuple(WakeupSample(*row) for row in ROW.iter_unpack(raw))
        if any(s.sequence <= after or not 10_000_000 <= s.period_ns <= 1_000_000_000
               or not s.start_ns + s.period_ns <= s.end_ns <= agent_out for s in wakeups):
            raise ValueError("invalid node heartbeat sample")
        if any(b.sequence != a.sequence + 1 or b.start_ns != a.end_ns
               or b.heartbeat_cpu_ns < a.heartbeat_cpu_ns
               or b.period_ns != a.period_ns for a, b in zip(wakeups, wakeups[1:])):
            raise ValueError("noncontiguous node heartbeat history")
        return ClockReading(name, epoch, (agent_in + agent_out) // 2, lower, upper, wakeups)

    if connection is not None:
        return await connection.request(exchange, timeout)

    async def once():
        reader, writer = await asyncio.open_connection(host, port)
        try:
            return await exchange(reader, writer)
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    return await asyncio.wait_for(once(), timeout=timeout)
