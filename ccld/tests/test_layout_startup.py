"""Exercise the production observer entry point when a trainer publishes its layout after startup."""

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

from ccld.analyzer.live import Endpoint
from ccld.analyzer.scope.compact_scope import CompactScope, PREREGISTRATION_SPANS_PER_RANK
from ccld.tools.compact_codec import Encoder
from ccld.tools.live_transport import NodeBuffer, serve_pull
from ccld.tools.node_heartbeat import WakeupHeartbeat

from test_live_pull import ROOT, event


class LayoutStartup(unittest.IsolatedAsyncioTestCase):
    async def exercise_cli(self, directory, extra):
        try:
            encoder = Encoder()
        except OSError:
            self.skipTest("compact encoder is not built")

        # The rank data arriving before layout publication must be replayed.
        first_read, last_read, clock_read = (asyncio.Event() for _ in range(3))

        class Source(NodeBuffer):
            def batch(self, cursor, *args, **kwargs):
                if cursor == 4:
                    first_read.set()
                if cursor == 8:
                    last_read.set()
                return super().batch(cursor, *args, **kwargs)

        class Heartbeat(WakeupHeartbeat):
            def reply(self, epoch, received_ns, hostname, after):
                if after:
                    clock_read.set()
                return super().reply(epoch, received_ns, hostname, after)

        buf = Source(16, compress=False)
        buf.compact_encoder = encoder
        buf.heartbeat = Heartbeat(100)
        key = b"T" * 32
        address = "127.0.0.1"
        buf.hostname = address.encode()
        layout = directory / "scope-layout.json"
        report = directory / "scope-report.json"

        def publish(step):
            for rank in range(2):
                buf.append(event(2, rank, step, 10000 * step))
                buf.append(event(4, rank, step, 10000 * step + 500, 500))

        async with await asyncio.start_server(lambda r, w: serve_pull(r, w, buf, key), address, 0) as server:
            port = server.sockets[0].getsockname()[1]
            with buf.heartbeat:
                publish(1)
                child = await asyncio.create_subprocess_exec(
                    sys.executable, "-m", "ccld.analyzer.scope.compact_scope",
                    "--layout", str(layout), *extra, "--node", f"{address}:{port}",
                    "--backend", "python", "--warmup", "0", "--steps", "2", "--report", str(report),
                    cwd=ROOT, env=dict(os.environ, CCLD_PULL_TOKEN=key.hex()),
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                try:
                    ready = await asyncio.wait_for(child.stderr.readline(), 5)
                    self.assertIn(b"CCLD_ANALYZER_READY", ready)
                    await asyncio.wait_for(first_read.wait(), 5)
                    publish(2)
                    await asyncio.wait_for(last_read.wait(), 5)
                    layout.write_text(json.dumps({"hosts": {"0": address, "1": address}, "communicators": {
                        "000000000000002a": {"ranks": [0, 1], "period": 1}}}))
                    await asyncio.wait_for(clock_read.wait(), 5)
                    child.terminate()
                    _, err = await asyncio.wait_for(child.communicate(), 5)
                    self.assertEqual(child.returncode, 0, err.decode())
                finally:
                    if child.returncode is None:
                        child.kill()
                        await child.wait()
        outcome = json.loads(report.read_text())
        self.assertEqual(outcome["last_closed_step"], 2)
        self.assertEqual(outcome["wire"]["pre_registration_spans"], 4)
        self.assertEqual(outcome["wire"]["counts"], {"entered": 4, "complete": 4})

    async def test_legacy_and_sized_layout_cli(self):
        for args in ((), ("--world-size", "2")):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as temp:
                await self.exercise_cli(Path(temp), args)

    async def test_scaled_budget_rejects_incomplete_global_mapping(self):
        with tempfile.TemporaryDirectory() as temp:
            layout = Path(temp) / "layout.json"
            cfg = SimpleNamespace(node=[Endpoint("127.0.0.1", 1)], layout=layout, world_size=512,
                                  period=None, first_op=1, backend="python", warmup=0, steps=2)
            scope = CompactScope(cfg, b"T" * 32)
            self.assertEqual(scope.pre_registration_limit, 512 * PREREGISTRATION_SPANS_PER_RANK)
            layout.write_text(json.dumps({"hosts": {"0": "test"}, "communicators": {
                "000000000000002a": {"ranks": [0], "period": 1}}}))
            with self.assertRaisesRegex(ValueError, "membership differs"):
                scope.register("test", [])
