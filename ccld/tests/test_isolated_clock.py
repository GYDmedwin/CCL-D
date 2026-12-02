"""Exercise the clock-only service over a real, authenticated TCP connection."""

import asyncio
import socket
import unittest
from unittest.mock import patch

from ccld.tools.clock_sync._wire import triplet
from ccld.tools.clock_sync.client import collect_peer
from ccld.tools.clock_sync.server import start_server
from ccld.tools.node_heartbeat import REQUEST


TOKEN = b"t" * 32
EPOCH = b"x" * 16


class IsolatedClock(unittest.IsolatedAsyncioTestCase):
    async def test_correlated_samples_without_reconnect_dns(self):
        host = "clock-test"
        ip = "127.0.0.1"
        stop = asyncio.Event()
        samples = []

        def receive(row):
            samples.append(row)
            if len(samples) == 2:
                stop.set()

        async with await start_server(ip, 0, host, TOKEN, EPOCH) as server:
            port = server.sockets[0].getsockname()[1]
            with patch.object(socket, "getaddrinfo", side_effect=AssertionError("runtime DNS lookup")):
                await asyncio.wait_for(collect_peer(host, port, ip, TOKEN, EPOCH, stop, receive), 2)
        self.assertTrue(all(row["kind"] == "sample" and row["epoch"] == EPOCH.hex() for row in samples))
        for row in samples:
            _, lower, upper = triplet(row)
            self.assertLessEqual(lower, upper)
        gap = (samples[1]["send_ns"] - samples[0]["send_ns"]) / 1e9
        self.assertGreaterEqual(gap, .4)

    async def test_rejects_bad_credentials_and_data_requests(self):
        ip = "127.0.0.1"
        async with await start_server(ip, 0, "clock-test", TOKEN, EPOCH) as server:
            port = server.sockets[0].getsockname()[1]
            for protocol, token in ((b"CCLDH002", b"z" * 32), (b"CCLDBD01", TOKEN)):
                reader, writer = await asyncio.open_connection(ip, port)
                try:
                    writer.write(REQUEST.pack(protocol, token, 0))
                    await writer.drain()
                    self.assertEqual(await asyncio.wait_for(reader.read(), 1), b"")
                finally:
                    writer.close()
                    await writer.wait_closed()
