"""Authenticated compact pulls and bounded raw detail retrieval."""

import asyncio
from contextlib import suppress
from dataclasses import dataclass
import struct

from .compact_codec import COUNTS, GROUP, MAX_PULL, RECORD_BYTES, SPAN
from .live_transport import REQUEST, RESPONSE


COMPACT = b"CCLDSP01"
DETAIL = b"CCLDRG01"
DETAIL_REQUEST = struct.Struct("!II")
KEY = struct.Struct("!QQ")
EVENT_KEY = struct.Struct("<QQ")
MAX_KEYS = 64


async def reply(reader, writer, buffer, protocol, cursor):
    if protocol == COMPACT:
        buffer.capture_waits()
        header, raw = buffer.batch(cursor, uncompressed=True)
        payload = buffer.compact_encoder(raw)
    else:
        limit, nkeys = DETAIL_REQUEST.unpack(await asyncio.wait_for(reader.readexactly(DETAIL_REQUEST.size), 2))
        if not 1 <= limit <= MAX_PULL or not 1 <= nkeys <= MAX_KEYS:
            raise ValueError("invalid detailed telemetry request")
        keys = set(KEY.iter_unpack(await asyncio.wait_for(reader.readexactly(nkeys * KEY.size), 2)))
        header, payload = buffer.snapshot(cursor, limit, lambda raw: EVENT_KEY.unpack_from(raw, 16) in keys)
    _, epoch, oldest, end, count, _, failed, active = RESPONSE.unpack(header)
    writer.write(RESPONSE.pack(protocol, epoch, oldest, end, count, len(payload), failed, active))
    writer.write(payload)


@dataclass(frozen=True)
class Receipt:
    epoch: bytes
    oldest: int
    end: int
    consumed: int
    active: int
    body: bytes


async def exchange(host, port, token, cursor, protocol=COMPACT, *, limit=MAX_PULL, keys=(), connection=None):
    async def request(reader, writer):
        writer.write(REQUEST.pack(protocol, token, cursor))
        if protocol == DETAIL:
            writer.write(DETAIL_REQUEST.pack(limit, len(keys)) + b"".join(KEY.pack(*k) for k in keys))
        await writer.drain()
        magic, epoch, oldest, end, count, size, failed, active = RESPONSE.unpack(
            await reader.readexactly(RESPONSE.size))
        expected = min(limit, end - cursor) if oldest <= cursor <= end else 0
        cap = COUNTS.size + count * (GROUP.size + SPAN.size) if protocol == COMPACT else count * RECORD_BYTES
        if (magic != protocol or failed or not oldest <= cursor <= end or count != expected
                or size > cap or (not count and size)
                or (protocol == DETAIL and size % RECORD_BYTES)):
            raise ValueError(f"{host}: incomplete compact telemetry "
                             f"cursor={cursor} oldest={oldest} end={end} "
                             f"failed={failed} count={count} expected={expected} "
                             f"size={size} cap={cap}")
        return Receipt(epoch, oldest, end, count, active, await reader.readexactly(size))

    if connection is not None:
        return await connection.request(request, 4)

    async def once():
        reader, writer = await asyncio.open_connection(host, port)
        try:
            return await request(reader, writer)
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()
    return await asyncio.wait_for(once(), 4)
