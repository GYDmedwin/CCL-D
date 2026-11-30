"""Generic step progress and the native dump-pipe transport for the controlled comparison."""

import asyncio
import errno
import os
import pickle
import socket
import struct
import time

from common import read, wait_file, write


HELLO = struct.Struct("!32scI")
NUMBER = struct.Struct("!I")
DUMP = struct.Struct("!IQQI")


def connect(run, token, rank, role):
    path = run / "progress-endpoint.json"
    wait_file(path, 45)
    ep = read(path)
    sock = socket.create_connection((ep["host"], ep["port"]), timeout=5)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.sendall(HELLO.pack(token, role, rank))
    return sock


def read_request(sock):
    data = bytearray()
    while len(data) < NUMBER.size:
        part = sock.recv(NUMBER.size - len(data))
        if not part:
            raise ConnectionError("observer disconnected during native dump request")
        data.extend(part)
    return NUMBER.unpack(data)[0]


def relay_snapshot(sock, pipe, trace, request):
    """A parent process can service the PyTorch FIFO while the trainer is blocked."""
    # Each relay owns a fresh private local native output. Requests are serialized.
    trace.unlink(missing_ok=True)
    deadline = time.monotonic() + 2
    served = 0
    payload = b""
    while time.monotonic() < deadline:
        if not served:
            try:
                fd = os.open(pipe, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ENXIO):
                    raise
            else:
                try:
                    os.write(fd, b"1\n")
                    served = time.monotonic_ns()
                finally:
                    os.close(fd)
        if served and trace.is_file():
            candidate = trace.read_bytes()
            try:
                # This private file is produced by PyTorch in the current arm.
                pickle.loads(candidate)
            except (EOFError, pickle.UnpicklingError):
                pass
            else:
                payload = candidate
                break
        time.sleep(.005)
    sock.sendall(DUMP.pack(request, served, time.monotonic_ns(), len(payload)) + payload)
    return bool(payload)


class Progress:
    def __init__(self, world, token, stall_ms=300):
        if stall_ms <= 0:
            raise ValueError("positive stall interval required")
        self.stall_ns = stall_ms * 1_000_000
        self.token = token
        self.steps = [None] * world
        self.started = {}
        self.minimum = -1
        self.changed = None
        self.requested_min = None
        self.relays = {}
        self.stop = asyncio.Event()
        self.error = None

    def update(self, rank, step, now):
        previous = self.steps[rank]
        if step != (0 if previous is None else previous + 1):
            raise ValueError(f"nonconsecutive progress from rank {rank}: {previous} to {step}")
        self.steps[rank] = step
        if step == 0:
            self.started[rank] = now
        if None not in self.steps and min(self.steps) > self.minimum:
            self.minimum = min(self.steps)
            self.changed = now

    def stall(self, now, final_step):
        if (self.changed is not None and self.minimum < final_step and self.minimum != self.requested_min
                and now - self.changed >= self.stall_ns):
            self.requested_min = self.minimum
            return dict(trigger_ns=now, stall_threshold_ns=self.stall_ns, stall_interval_ns=now - self.changed,
                        min_completed=self.minimum, ranks_completed=list(self.steps))
        return None

    async def serve(self, reader, writer):
        try:
            token, role, rank = HELLO.unpack(await reader.readexactly(HELLO.size))
            if token != self.token or rank >= len(self.steps) or role not in (b"P", b"F"):
                raise ValueError("invalid progress endpoint identity")
            if role == b"F":
                if rank in self.relays:
                    raise ValueError(f"duplicate FIFO relay for rank {rank}")
                self.relays[rank] = (reader, writer)
                await self.stop.wait()
            else:
                while True:
                    data = await reader.readexactly(NUMBER.size)
                    self.update(rank, NUMBER.unpack(data)[0], time.monotonic_ns())
        except asyncio.IncompleteReadError as exc:
            if exc.partial:
                self.error = ValueError("partial progress message")
        except (ValueError, OSError) as exc:
            self.error = exc
        finally:
            writer.close()
            await writer.wait_closed()

    async def listen(self, run):
        host = os.environ.get("SLURMD_NODENAME") or socket.gethostname()
        server = await asyncio.start_server(self.serve, host, 0)
        address = server.sockets[0].getsockname()
        write(run / "progress-endpoint.json", dict(host=address[0], port=address[1]))
        return server

    async def capture(self, request):
        async def one_rank(rank):
            reader, writer = self.relays[rank]
            sent = time.monotonic_ns()
            writer.write(NUMBER.pack(request))
            await writer.drain()
            echoed, served, generated, length = DUMP.unpack(await reader.readexactly(DUMP.size))
            if echoed != request:
                raise ValueError("native dump request/reply sequence mismatch")
            payload = await reader.readexactly(length)
            receipt = dict(request_sent_ns=sent, served_rank_ns=served or None, read_rank_ns=generated,
                           received_ns=time.monotonic_ns(), bytes=length)
            return receipt, payload

        results = await asyncio.wait_for(asyncio.gather(*(one_rank(r) for r in range(len(self.steps)))), 5)
        return [r[0] for r in results], [r[1] for r in results]
