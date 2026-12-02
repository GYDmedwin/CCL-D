"""Shared helpers for authenticated four-timestamp calibration."""
import argparse
import asyncio
import json
from pathlib import Path
import socket

from ccld.tools.node_heartbeat import HEADER


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    temp.replace(path)


def host_matches(expected, returned):
    left, right = (name.lower().rstrip(".") for name in (expected, returned))
    return left == right or left == right.split(".")[0] or right == left.split(".")[0]


def endpoint(s):
    host, _, port = s.rpartition(":")
    if not host or not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise argparse.ArgumentTypeError("expected node:port")
    return host.strip("[]"), int(port)


def core(cpu):
    root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    return [(root / k).read_text().strip() for k in ("physical_package_id", "core_id")]


def validate_placement(cpu, plan, affinity, identity):
    if cpu not in affinity or plan["clock_cpu"] != cpu:
        raise ValueError("sidecar CPU is outside its allocated placement")
    used = [c for row in plan["trainer"] for c in row]
    used += [plan[k] for k in ("worker", "receiver", "observer")]
    if any(identity(c) == identity(cpu) for c in used):
        raise ValueError("sidecar shares a physical core with a training or diagnosis process")


class Channel:
    """Wrap the frozen heartbeat parser, recording its raw header on the same exchange."""
    def __init__(self, addresses):
        self.addresses = addresses
        self.reader = self.writer = self.header = None

    async def connect(self):
        loop = asyncio.get_running_loop()
        for idx, (family, kind, proto, _, address) in enumerate(self.addresses):
            sock = socket.socket(family,kind,proto)
            try:
                sock.setblocking(False)
                await loop.sock_connect(sock,address)
                self.reader,self.writer = await asyncio.open_connection(sock=sock)
                return
            except OSError:
                sock.close()
                if idx+1 == len(self.addresses):
                    raise
            except BaseException:
                sock.close()
                raise

    async def readexactly(self, size):
        packet = await self.reader.readexactly(size)
        if self.header is None:
            if size != HEADER.size:
                raise ValueError("frozen heartbeat reader changed")
            self.header = packet
        return packet

    async def request(self, operation, timeout):
        async def read():
            if self.writer is None:
                await self.connect()
            self.header = None
            return await operation(self, self.writer)
        try:
            return await asyncio.wait_for(read(), timeout)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.writer is not None:
            self.writer.transport.abort()
        self.reader = self.writer = self.header = None


def triplet(row):
    t0,r1,r2,t3 = (row[k] for k in ("send_ns","agent_in_ns","agent_out_ns","receive_ns"))
    if not (t0 <= t3 and r1 <= r2 and t0-r1 <= t3-r2):
        raise ValueError("invalid four-timestamp exchange")
    return [(r1+r2)//2, t0-r1, t3-r2]


def raw_sample(host, port, reading, header):
    _, epoch, agent_in, agent_out, name, _ = HEADER.unpack(header)
    if (epoch != reading.epoch or name.split(b"\0")[0].decode() != reading.host
        or not host_matches(host,reading.host)):
        raise ValueError(f"clock agent identity mismatch for {host}:{port}")
    # sample_clock took t0 and t3 inside the unmodified parser. Its exact offsets and
    # the original response yield the same t0 and t3 with integer nanosecond arithmetic.
    row = dict(kind="sample", endpoint=host, port=port, host=reading.host, epoch=epoch.hex(),
               send_ns=agent_in+reading.lower_ns, agent_in_ns=agent_in, agent_out_ns=agent_out,
               receive_ns=agent_out+reading.upper_ns)
    if triplet(row) != [reading.agent_ns, reading.lower_ns, reading.upper_ns]:
        raise ValueError("raw reply differs from the frozen parser")
    return row
