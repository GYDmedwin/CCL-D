"""Regression tests using the staged runtime and real loopback sockets."""

import asyncio
from collections import Counter
from contextlib import AsyncExitStack, suppress
import errno
import json
from pathlib import Path
import socket
import tempfile
import types
import unittest
from unittest.mock import AsyncMock, Mock, patch

from ccld.analyzer.live import Endpoint
from ccld.analyzer.scope.compact_scope import CompactScope
from ccld.tools.live_transport import NodeBuffer, serve_pull
from ccld.tools.numeric_tcp import close_tcp, resolve_tcp
from ccld.tools.pathvector import passive_relay as relay
from ccld.tools.pathvector.evidence import Registry


TOKEN = b"T" * 32


class Transport(unittest.IsolatedAsyncioTestCase):
    async def test_one_board_prefix_per_host_with_authentication(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            hosts = {str(rank): f"node-{rank // 8}" for rank in range(16)}
            document = {"hosts": hosts, "communicators": {"a1": {
                "first": 1, "period": 1, "ranks": list(range(16))}}}
            (run / "scope-layout.json").write_text(json.dumps(document))
            registry = Registry(document)
            counts = Counter()

            def receiver(host):
                async def refresh():
                    counts[host] += 1
                    return True

                def operation(site, stamp):
                    return ("not_entered", False) if site.rank == 9 else ("active", site.rank % 2 == 0)

                board = types.SimpleNamespace(registry=registry, primitive_plateau=lambda site, _: site.rank in (0, 8))
                agent = types.SimpleNamespace(host=host, board=board,
                                              local_operation=operation, counters=Counter())

                async def serve(reader, writer):
                    try:
                        header = await reader.readexactly(relay.HEADER.size)
                        if relay.authenticated(header, TOKEN):
                            await relay.serve(header, reader, writer, agent, refresh)
                    finally:
                        with suppress(OSError):
                            await close_tcp(writer)

                return serve

            client = relay.TrainingRelay(run, TOKEN)
            async with AsyncExitStack() as stack:
                endpoints = {}
                for index in range(2):
                    host = f"node-{index}"
                    server = await asyncio.start_server(receiver(host), "127.0.0.1", 0)
                    await stack.enter_async_context(server)
                    port = server.sockets[0].getsockname()[1]
                    address = (host, port)
                    (run / f"pv-endpoint-{index}.json").write_text(
                        json.dumps(dict(name=host, bind=host, port=port)))
                    endpoints[address] = resolve_tcp("127.0.0.1", port)
                client.pre_resolve(endpoints)
                with patch.object(socket, "getaddrinfo", side_effect=AssertionError("runtime DNS")):
                    results = await client.evidence_many(0xA1, 32, tuple(range(16)))
                    self.assertEqual(len(results), 16)
                    self.assertEqual(results[9], ("not_entered", False))
                    self.assertEqual(results[10], ("active", True))
                    self.assertEqual(results[11], ("active", False))
                    self.assertEqual(counts, {"node-0": 1, "node-1": 1})
                    self.assertTrue(await client.progress_stalled(0xA1, 32, (0, 8)))
                    self.assertFalse(await client.progress_stalled(0xA1, 32, (0, 9)))
                    self.assertEqual(counts, {"node-0": 3, "node-1": 3})
                    client.token = b"X" * 32
                    self.assertEqual(set((await client.evidence_many(0xA1, 32, tuple(range(16)))).values()),
                                     {("unknown", False)})
                    self.assertFalse(await client.progress_stalled(0xA1, 32, (0, 8)))
                    self.assertEqual(counts, {"node-0": 3, "node-1": 3})

    async def test_temporary_route_failure_retries_same_cursor(self):
        buffer = NodeBuffer(8, compress=False)
        buffer.compact_encoder = lambda raw: b""
        address = "127.0.0.1"
        async with await asyncio.start_server(lambda r, w: serve_pull(r, w, buffer, TOKEN), address, 0) as server:
            endpoint = Endpoint(address, server.sockets[0].getsockname()[1])
            scope = CompactScope(types.SimpleNamespace(node=[endpoint], layout=None, world_size=2,
                                 period=1, first_op=1, backend="python", warmup=0, steps=1), TOKEN)
            stream = scope.connections["summary"][address]
            connect = stream.connect
            attempts = 0

            async def first_route_unavailable():
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise OSError(errno.EHOSTUNREACH, "no route to host")
                return await connect()

            with patch.object(stream, "connect", first_route_unavailable), patch.object(scope, "transport_event") as log:
                try:
                    receipt = await scope.compact_pull(endpoint, endpoint.cursor)
                    self.assertEqual((receipt.epoch, receipt.consumed, attempts), (buffer.epoch, 0, 2))
                    self.assertEqual([call.args[2:5] for call in log.call_args_list],
                                     [(0, "retry", 1), (0, "transport_recovered", 2)])
                    endpoint.epoch = b"X" * 16
                    with self.assertRaisesRegex(ValueError, "epoch changed"):
                        await scope.compact_pull(endpoint, endpoint.cursor)
                    self.assertEqual(log.call_args.args[2:5], (0, "invalid", 1))
                finally:
                    await stream.close()

    async def test_stuck_graceful_close_aborts(self):
        writer = Mock()
        writer.wait_closed = AsyncMock(side_effect=lambda: None)

        async def never_closed():
            await asyncio.Future()

        writer.wait_closed.side_effect = never_closed
        await asyncio.wait_for(close_tcp(writer), .4)
        writer.close.assert_called_once()
        writer.transport.abort.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
