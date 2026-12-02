"""A clock-only CCLDH002 server. Each physical training host launches its own process."""
import argparse
import asyncio
from contextlib import suppress
import ipaddress
import json
import os
from pathlib import Path
import resource
import secrets
import signal
import socket
import time

from ccld.tools.live_transport import job_token
from ccld.tools.node_heartbeat import HEADER, PROTOCOL, REQUEST, sample_clock
from ._wire import Channel, core, endpoint, host_matches, save


def numeric_peer(ip, port):
    version = ipaddress.ip_address(ip).version
    family = socket.AF_INET if version == 4 else socket.AF_INET6
    addr = (ip, port) if version == 4 else (ip, port, 0, 0)
    return [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", addr)]


async def start_server(bind_ip, port, host, token, epoch):
    """The stress fixture and physical launcher share this listener and wire format."""
    if len(token) != 32 or len(epoch) != 16 or not (0 < len(host.encode()) <= 63):
        raise ValueError("invalid job key, epoch or node name")
    family, kind, proto, _, address = numeric_peer(bind_ip, port)[0]
    name = host.encode()

    async def clock_only(reader, writer):
        try:
            while True:
                record = await reader.readexactly(REQUEST.size)
                received = time.monotonic_ns()
                magic, secret, _ = REQUEST.unpack(record)
                if magic != PROTOCOL or not secrets.compare_digest(secret, token):
                    return
                writer.write(HEADER.pack(PROTOCOL, epoch, received, time.monotonic_ns(), name, 0))
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.transport.abort()

    sock = socket.socket(family, kind, proto)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(address)
        sock.listen(128)
        sock.setblocking(False)
        return await asyncio.start_server(clock_only, sock=sock, limit=2 * REQUEST.size)
    except BaseException:
        sock.close()
        raise


def proc_identity(pid):
    # pid + kernel starttime distinguishes PID reuse and records the clock namespace.
    base = Path(f"/proc/{pid}")
    ns = base / "ns/time"
    fields = (base / "stat").read_text().rsplit(")", 1)[1].split()
    if fields[0] in {"Z", "X", "x"}:
        raise RuntimeError("data agent terminated")
    return [int(fields[19]),
            os.readlink(ns) if ns.exists() else None]


def seconds():
    u = resource.getrusage(resource.RUSAGE_SELF)
    return u.ru_utime + u.ru_stime


async def serve(a):
    a.out_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    host = socket.gethostname()
    if sorted(os.sched_getaffinity(0)) != [a.cpu]:
        raise ValueError("clock service lacks its assigned exclusive CPU")
    token = job_token()
    upstream_host, upstream_port = endpoint(a.upstream)
    rows = socket.getaddrinfo(upstream_host, upstream_port, type=socket.SOCK_STREAM)
    identity = proc_identity(a.agent_pid)
    if identity[1] != proc_identity(os.getpid())[1] or not host_matches(host, upstream_host):
        raise ValueError("data receiver is outside the clock server host/time namespace")
    chan = Channel(rows)
    try:
        reading = await sample_clock(host, upstream_port, token, 1.0, connection=chan)
        ip = chan.writer.get_extra_info("peername")[0]
    finally:
        chan.close()
    if not host_matches(host, reading.host) or proc_identity(a.agent_pid) != identity:
        raise ValueError("data agent changed during authenticated epoch handshake")
    start = time.monotonic_ns()
    meta = dict(kind="isolated-clock-v1", job=a.job_id, host=host,
                pid=os.getpid(), cpu=a.cpu, physical_core=core(a.cpu), affinity=[a.cpu],
                upstream=a.upstream, agent_pid=a.agent_pid, agent_start_ticks=identity[0],
                time_namespace=identity[1], boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                epoch=reading.epoch.hex(), instance=secrets.token_hex(16), start_ns=start,
                monotonic="CLOCK_MONOTONIC", protocol="CCLDH002", numeric_ip=ip)
    save(a.out_dir / "start.json", meta)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    fd = None
    opener = getattr(os, "pidfd_open", None)
    if opener:
        with suppress(OSError):
            fd = opener(a.agent_pid)
    upstream_exited = False
    def upstream_exit():
        nonlocal upstream_exited
        upstream_exited = True
        stop.set()
    if fd is not None:
        loop.add_reader(fd, upstream_exit)
    try:
        async with await start_server(ip, 0, host, token, reading.epoch) as server:
            port = server.sockets[0].getsockname()[1]
            save(a.out_dir / "ready.json", dict(meta, port=port, ready_ns=time.monotonic_ns()))
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), 1.0 if fd is None else 86400)
                except asyncio.TimeoutError:
                    if proc_identity(a.agent_pid) != identity:
                        raise RuntimeError("data agent lifetime changed")
            if upstream_exited or proc_identity(a.agent_pid) != identity:
                raise RuntimeError("data agent changed while calibration server was active")
    finally:
        if fd is not None:
            loop.remove_reader(fd)
            os.close(fd)
    save(a.out_dir / "complete.json", dict(meta, port=port, end_ns=time.monotonic_ns(), cpu_s=seconds()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--agent-pid", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--job-id", required=True)
    args=parser.parse_args()
    try:
        asyncio.run(serve(args))
    except BaseException as exc:
        if args.out_dir.is_dir():
            save(args.out_dir/"failed.json",dict(error=repr(exc),time_ns=time.monotonic_ns()))
        raise
