"""Bounded decompression of TCP replies inside the endpoint deadline."""
import asyncio
import threading
import unittest
from unittest.mock import AsyncMock, Mock, patch
import zlib

from ccld.tools import live_transport as net


LARGE = (net.THREADED_INFLATE_BYTES + net.RECORD_BYTES - 1) // net.RECORD_BYTES


def reply(count, payload):
    conn = net.PullConnection('local', 0)
    conn.reader = asyncio.StreamReader()
    conn.writer = Mock(drain=AsyncMock(), wait_closed=AsyncMock())
    conn.reader.feed_data(net.RESPONSE.pack(net.PROTOCOL, b'x' * 16, 0, count, count, len(payload), 0, 1))
    conn.reader.feed_data(payload)
    return conn


async def receive(conn, timeout=2):
    return await net.pull('local', 0, b'x' * 32, 0, timeout, connection=conn)


class TestPullInflate(unittest.IsolatedAsyncioTestCase):
    async def test_only_large_compressed_batches_use_executor(self):
        for count in (LARGE - 1, LARGE, net.MAX_PULL):
            data = bytes(count * net.RECORD_BYTES)
            for payload in (data, zlib.compress(data)):
                with patch.object(asyncio, 'to_thread', wraps=asyncio.to_thread) as pool:
                    batch = await receive(reply(count, payload))
                    self.assertEqual(batch.records, data)
                    self.assertEqual(batch.payload_bytes, len(payload))
                    self.assertEqual(pool.await_count, int(count >= LARGE and len(payload) < len(data)))

    async def test_independent_endpoints_can_inflate_concurrently(self):
        gate = threading.Barrier(2, timeout=2)
        inflate = net._inflate_batch
        def concurrent(data, raw_bytes):
            gate.wait()
            return inflate(data, raw_bytes)
        data = [bytes([i]) * (LARGE * net.RECORD_BYTES) for i in (1, 2)]
        with patch.object(net, '_inflate_batch', concurrent):
            results = await asyncio.gather(*(receive(reply(LARGE, zlib.compress(raw)), 4) for raw in data))
        self.assertEqual([r.records for r in results], data)

    async def test_header_checks_and_invalid_streams(self):
        with patch.object(asyncio, 'to_thread') as pool:
            with self.assertRaisesRegex(ValueError, 'invalid node-agent response'):
                await receive(reply(net.MAX_PULL + 1, b'x'))
            pool.assert_not_awaited()
        for count in (1, LARGE):
            raw = bytes(count * net.RECORD_BYTES)
            with self.assertRaisesRegex(ValueError, 'invalid compressed telemetry batch'):
                await receive(reply(count, b'not zlib'))
            stream = zlib.compress(raw)
            for payload in (stream[:-1], stream + b'x', zlib.compress(raw + b'x'), zlib.compress(raw[1:])):
                with self.assertRaisesRegex(ValueError, 'size does not match its header'):
                    await receive(reply(count, payload))

    async def test_deadline_closes_connection_during_inflate(self):
        conn = reply(LARGE, zlib.compress(bytes(LARGE * net.RECORD_BYTES)))
        writer = conn.writer
        release = threading.Event()
        try:
            with patch.object(net, '_inflate_batch', lambda *_: release.wait(1)):
                with self.assertRaises(asyncio.TimeoutError):
                    await receive(conn, timeout=.03)
        finally:
            release.set()
        writer.close.assert_called_once()
        self.assertIsNone(conn.reader)
        self.assertIsNone(conn.writer)
