"""Forward an on-demand observer query through the authenticated node worker."""

import asyncio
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

from ccld.tools.numeric_tcp import connect_tcp, resolve_tcp


MAGIC = b"CCLDHO01"
BOARD = b"CCLDBD01"
BATCH_BOARD = b"CCLDBM01"
BATCH_PROGRESS = b"CCLDBP01"
HEADER = struct.Struct("!8s32sQ")
REQUEST = struct.Struct("!QQIIQ")  # communicator, op, global rank, local rank, generation
BATCH_HEAD = struct.Struct("!QQH")
BATCH_RANK = struct.Struct("!II")
MAX_BATCH_RANKS = 256
ADMISSION_CODES = ("unknown", "active", "not_entered", "completed")
STATES = {"ready", "pending", "unknown", "unbound", "ambiguous", "stale", "destroyed", "unsupported"}
UNKNOWN = ("unknown", 0)
ADMISSIONS = {"active", "not_entered", "completed", "unknown"}


def authenticated(header, token):
    magic, supplied, version = HEADER.unpack(header)
    return magic in {MAGIC, BOARD, BATCH_BOARD, BATCH_PROGRESS} and version == 1 and hmac.compare_digest(supplied, token)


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
    magic = HEADER.unpack(header)[0]
    if magic in {BATCH_BOARD, BATCH_PROGRESS}:
        await serve_board_batch(reader, writer, agent, refresh, plateau=magic == BATCH_PROGRESS)
        return
    state, generation = UNKNOWN
    board_query = magic == BOARD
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


async def serve_board_batch(reader, writer, agent, refresh, *, plateau=False):
    try:
        comm, op, count = BATCH_HEAD.unpack(await asyncio.wait_for(reader.readexactly(BATCH_HEAD.size), 1))
        if not 0 < count <= MAX_BATCH_RANKS:
            return
        ranks = await asyncio.wait_for(reader.readexactly(count * BATCH_RANK.size), 1)
        codes = bytearray(count)
        if agent.board is not None and await refresh():
            registry = agent.board.registry
            domain = registry.domains.get(comm)
            stamp = time.monotonic_ns()
            for index, (rank, local) in enumerate(BATCH_RANK.iter_unpack(ranks)):
                if (domain and local < len(domain.ranks) and domain.ranks[local] == rank
                        and registry.hosts[rank] == agent.host):
                    site = Site(comm, op, rank)
                    state, progress = agent.local_operation(site, stamp)
                    codes[index] = ADMISSION_CODES.index(state) | (int(progress) << 2)
                    if plateau and state == "active" and agent.board.primitive_plateau(site, stamp):
                        codes[index] |= 8
        elif agent.board is not None:
            agent.counters["passive_ingress_not_current"] += count
        writer.write(codes)
        await writer.drain()
    except (asyncio.TimeoutError, asyncio.IncompleteReadError, OSError, ValueError):
        return


class TrainingRelay:
    def __init__(self, run, token):
        self.run = Path(run)
        self.token = token
        self.layout = None
        self.stamp = None
        self.addresses = {}
        self.resolved_addresses = {}
        self.next_layout_check = 0
        self.rank_positions = {}

    def pre_resolve(self, endpoints):
        self.resolved_addresses.update(endpoints)

    def members(self, comm):
        try:
            now = time.monotonic()
            if self.next_layout_check <= now:
                self.next_layout_check = now + .1
                path = self.run / "scope-layout.json"
                stamp = path.stat().st_mtime_ns
                if self.stamp != stamp:
                    self.layout = Registry(json.loads(path.read_text()))
                    self.rank_positions.clear()
                    self.stamp = stamp
            if self.layout is None:
                return ()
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
        address = self.addresses[host]
        if address not in self.resolved_addresses:
            self.resolved_addresses[address] = resolve_tcp(*address)
        return self.resolved_addresses[address]

    async def exchange(self, kind, comm, op, global_rank, expected_generation):
        async def request():
            members = self.members(comm)
            if comm not in self.rank_positions:
                if not members:
                    return b""
                self.rank_positions[comm] = {rank: index for index, rank in enumerate(members)}
            local_rank = self.rank_positions[comm][global_rank]
            reader, writer = await connect_tcp(self.address(global_rank), limit=160)
            try:
                writer.write(HEADER.pack(kind, self.token, 1) + REQUEST.pack(
                    comm, op, global_rank, local_rank, expected_generation))
                await writer.drain()
                response = await reader.readline()
            except BaseException:
                writer.transport.abort()
                raise
            else:
                writer.close()
                return response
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

    async def evidence_many(self, comm, op, ranks):
        return await self.board_batch(comm, op, ranks, BATCH_BOARD)

    async def progress_stalled(self, comm, op, ranks):
        result = await self.board_batch(comm, op, ranks, BATCH_PROGRESS)
        return bool(ranks) and all(result.get(rank) == ("active", True) for rank in ranks)

    async def board_batch(self, comm, op, ranks, protocol):
        members = self.members(comm)
        if not members:
            return dict.fromkeys(ranks, ("unknown", False))
        positions = {rank: index for index, rank in enumerate(members)}
        batches = {}
        result = dict.fromkeys(ranks, ("unknown", False))
        for rank in ranks:
            if rank in positions:
                batches.setdefault(self.layout.hosts[rank], []).append((rank, positions[rank]))

        async def exchange_batch(group):
            reader, writer = await connect_tcp(self.address(group[0][0]))
            try:
                writer.write(HEADER.pack(protocol, self.token, 1) +
                             BATCH_HEAD.pack(comm, op, len(group)) +
                             b"".join(BATCH_RANK.pack(*row) for row in group))
                await writer.drain()
                codes = await reader.readexactly(len(group))
                plateau = protocol == BATCH_PROGRESS
                if any(code >= (16 if plateau else 8) for code in codes):
                    return
                for (rank, _), code in zip(group, codes):
                    result[rank] = ADMISSION_CODES[code & 3], bool(code & (8 if plateau else 4))
            finally:
                writer.transport.abort()

        async def read(group):
            try:
                await asyncio.wait_for(exchange_batch(group), .6)
            except (OSError, asyncio.TimeoutError, KeyError, ValueError, asyncio.IncompleteReadError):
                pass

        await asyncio.gather(*(read(group[base:base + MAX_BATCH_RANKS])
                               for group in batches.values() for base in range(0, len(group), MAX_BATCH_RANKS)))
        return result
