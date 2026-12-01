"""Small timing receipts shared by the two experimental arms."""

import asyncio
import json
import os
import socket
import struct
import time


CLOCK_ROUNDS = 3
CLOCK_PING = struct.Struct("!32sII")
CLOCK_PONG = struct.Struct("!32sIIQ")


def write(path, data):
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def wait_file(path, timeout):
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(str(path))
        time.sleep(.01)


def estimate_clock(samples, stamp):
    intervals = []
    for agent, sent, received in samples:
        drift = (abs(stamp - agent) + 999) // 1000
        intervals.append((sent - agent - drift, received - agent + drift))
    if intervals:
        lower = max(lo for lo, _ in intervals)
        upper = min(hi for _, hi in intervals)
        if lower <= upper:
            return stamp + lower, stamp + upper
    return None


def serve_clock(run, rank, token, ready, timeout=65):
    """Publish a listening endpoint, then answer clock challenges before starting training."""
    family = socket.getaddrinfo(ready["host"], 0, type=socket.SOCK_STREAM)[0][0]
    deadline = time.monotonic() + timeout
    with socket.socket(family, socket.SOCK_STREAM) as listener:
        listener.bind(("", 0))
        listener.listen(1)
        write(run / f"ready-{rank}.json", dict(ready, rank=rank, clock_port=listener.getsockname()[1]))
        listener.settimeout(timeout)
        connection, _ = listener.accept()
        with connection:
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for number in range(CLOCK_ROUNDS):
                request = bytearray()
                while len(request) < CLOCK_PING.size:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"clock calibration timed out on rank {rank}")
                    connection.settimeout(remaining)
                    chunk = connection.recv(CLOCK_PING.size - len(request))
                    if not chunk:
                        raise ConnectionError("incomplete clock challenge")
                    request.extend(chunk)
                if CLOCK_PING.unpack(request) != (token, rank, number):
                    raise ValueError(f"unexpected clock challenge for rank {rank}, round {number}")
                connection.sendall(CLOCK_PONG.pack(token, rank, number, time.monotonic_ns()))


async def calibrate_rank(ready, rank, token):
    if ready["rank"] != rank:
        raise ValueError(f"clock endpoint rank mismatch for rank {rank}")
    reader, writer = await asyncio.open_connection(ready["host"], ready["clock_port"])
    samples = []
    try:
        for number in range(CLOCK_ROUNDS):
            challenge = CLOCK_PING.pack(token, rank, number)
            sent = time.monotonic_ns()
            writer.write(challenge)
            await writer.drain()
            response = await reader.readexactly(CLOCK_PONG.size)
            received = time.monotonic_ns()
            identity, peer, echoed, stamp = CLOCK_PONG.unpack(response)
            if (identity, peer, echoed) != (token, rank, number):
                raise ValueError(f"unexpected clock reply for rank {rank}, round {number}")
            samples.append((stamp, sent, received))
    finally:
        writer.close()
        await writer.wait_closed()
    return samples


async def calibrate_clocks(run, world, token, timeout=10):
    endpoints = [read(run / f"ready-{r}.json") for r in range(world)]
    clocks = await asyncio.wait_for(asyncio.gather(*(calibrate_rank(ep, r, token)
                                    for r, ep in enumerate(endpoints))), timeout)
    ranks = {}
    for rank, samples in enumerate(clocks):
        anchor = samples[-1][0]
        bounds = estimate_clock(samples, anchor)
        if bounds is None:
            raise ValueError(f"inconsistent clock samples for rank {rank}")
        ranks[rank] = dict(host=endpoints[rank]["host"], reference_rank_ns=anchor,
                           reference_observer_bounds_ns=bounds,
                           samples=[dict(round=n, rank_ns=t, observer_send_ns=s, observer_recv_ns=e,
                                         rtt_ns=e-s, offset_bounds_ns=[s-t, e-t])
                                    for n, (t, s, e) in enumerate(samples)])
    write(run / "clock-calibration.json", dict(method="tcp", rounds=CLOCK_ROUNDS, drift_ppm=1000, ranks=ranks))
    return clocks
