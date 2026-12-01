"""Forward an on-demand observer query through the authenticated node worker."""

import asyncio
from contextlib import suppress
import hmac
import json
import os
from pathlib import Path
import struct
import time

try:
    from .evidence import Registry
    from .protocol import Site
except ImportError:
    from evidence import Registry
    from protocol import Site


MAGIC = b"CCLDHO01"
BOARD = b"CCLDBD01"
HEADER = struct.Struct("!8s32sQ")
REQUEST = struct.Struct("!QQIIQ")  # communicator, op, global rank, local rank, generation
STATES = {"ready", "pending", "unknown", "unbound", "ambiguous", "stale", "destroyed", "unsupported"}
UNKNOWN = ("unknown", 0)
ADMISSIONS = {"active", "not_entered", "completed", "unknown"}


def authenticated(header, token):
    magic, supplied, version = HEADER.unpack(header)
    return magic in {MAGIC, BOARD} and version == 1 and hmac.compare_digest(supplied, token)


def decode(line):
    try:
        name, state, value = line.decode("ascii").split()
        generation = int(value)
        if name == "STATE" and state in STATES and 0 <= generation < 2**64:
            if state not in {"ready", "pending"} or generation > 0:
                return state, generation
    except (UnicodeError, ValueError):
        pass
    return UNKNOWN


async def local_query(directory, comm, op, local, generation):
    endpoint = directory / f"{comm:016x}-{local}.sock"
    reader, writer = await asyncio.open_unix_connection(str(endpoint), limit=160)
    try:
        writer.write(f"QUERY {comm:016x} {op} {generation}\n".encode("ascii"))
        await writer.drain()
        return decode(await reader.readline())
    finally:
        writer.close()


async def consume_prefix(ring, backlog, drain_batch, stopping, timeout=.1):
    """Apply every record published before this request, even with a busy producer."""
    cutoff = ring.read + backlog()
    start = time.monotonic()
    while not stopping():
        drain_batch(through=cutoff)
        if ring.read >= cutoff:
            return not stopping()
        if time.monotonic() - start >= timeout:
            break
        await asyncio.sleep(0)
    return False


async def serve(header, reader, writer, agent, refresh):
    """The worker calls this branch only after checking its usual job credential."""
    state, generation = UNKNOWN
    board_query = HEADER.unpack(header)[0] == BOARD
    admission, primitive = "unknown", False
    try:
        data = await asyncio.wait_for(reader.readexactly(REQUEST.size), 1)
        comm, op, global_rank, local, requested = REQUEST.unpack(data)
        directory = os.environ.get("CCLD_HANDOFF_DIR")
        if agent.board is not None:
            registry = agent.board.registry
            domain = registry.domains.get(comm)
            if (domain and local < len(domain.ranks) and domain.ranks[local] == global_rank
                    and registry.hosts[global_rank] == agent.host):
                if board_query:
                    # A stale host record cannot prove that a member has not entered.
                    if await refresh():
                        admission, primitive = agent.local_operation(Site(comm, op, global_rank), time.monotonic_ns())
                    else:
                        agent.counters["passive_ingress_not_current"] += 1
                elif directory:
                    state, generation = await asyncio.wait_for(
                        local_query(Path(directory), comm, op, local, requested), .25)
    except (asyncio.TimeoutError, asyncio.IncompleteReadError, OSError, ValueError):
        pass
    response = f"BOARD {admission} {int(primitive)}" if board_query else f"STATE {state} {generation}"
    writer.write((response + "\n").encode("ascii"))
    await writer.drain()


class TrainingRelay:
    def __init__(self, run, token):
        self.run = Path(run)
        self.token = token
        self.layout = None
        self.stamp = None
        self.addresses = {}

    def members(self, comm):
        try:
            path = self.run / "scope-layout.json"
            stamp = path.stat().st_mtime_ns
            if self.stamp != stamp:
                self.layout = Registry(json.loads(path.read_text()))
                self.stamp = stamp
            return self.layout.domains[comm].ranks
        except (OSError, ValueError, KeyError):
            return ()

    def address(self, rank):
        host = self.layout.hosts[rank]
        if host not in self.addresses:
            candidates = {}
            for path in self.run.glob("pv-endpoint-*.json"):
                node = json.loads(path.read_text())
                name = self.layout.resolve_host(node["name"])
                if name is not None:
                    candidates.setdefault(name, []).append((node["bind"], node["port"]))
            self.addresses = {h: a[0] for h, a in candidates.items() if len(a) == 1}
        return self.addresses[host]

    async def exchange(self, kind, comm, op, global_rank, expected_generation):
        async def request():
            members = self.members(comm)
            if global_rank not in members:
                return b""
            reader, writer = await asyncio.open_connection(*self.address(global_rank), limit=160)
            try:
                writer.write(HEADER.pack(kind, self.token, 1) + REQUEST.pack(
                    comm, op, global_rank, members.index(global_rank), expected_generation))
                await writer.drain()
                return await reader.readline()
            finally:
                writer.close()
                with suppress(OSError):
                    await writer.wait_closed()
        try:
            return await asyncio.wait_for(request(), .6)
        except (OSError, asyncio.TimeoutError, ValueError, KeyError, struct.error):
            return b""

    async def query(self, comm, op, global_rank, expected_generation=0):
        return decode(await self.exchange(MAGIC, comm, op, global_rank, expected_generation))

    async def evidence(self, comm, op, global_rank):
        line = await self.exchange(BOARD, comm, op, global_rank, 0)
        try:
            name, state, progress = line.decode("ascii").split()
            if name == "BOARD" and state in ADMISSIONS and progress in {"0", "1"}:
                return state, progress == "1"
        except (UnicodeError, ValueError):
            pass
        return "unknown", False
