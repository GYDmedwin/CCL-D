"""Speculative network I/O must not change the active evidence cut."""
import asyncio
import contextlib
import io
import json
import unittest
from unittest.mock import patch

from ccld.analyzer import live
from ccld.tools.live_transport import Pull, RECORD_BYTES


class TestPipeline(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, fail=False, evict=False):
        endpoint = live.Endpoint("local", 7)
        stop = asyncio.Event()
        prefetched = asyncio.Event()
        done = asyncio.Event()
        reads, applied, decisions = [], [], []
        frame = bytes(RECORD_BYTES)

        async def fetch(host, port, token, cursor, timeout, connection):
            reads.append(cursor)
            if cursor:
                prefetched.set()
                try:
                    if fail:
                        await asyncio.Future()
                    stop.set()
                finally:
                    done.set()
            return Pull(b'current', 2 if evict and cursor else 0, 2, 0, 0, frame)

        class Sink:
            shared_bytes = 0

            def receive(self, ep, records):
                applied.append(ep.cursor)

            async def process(self, allow_partial_hang):
                if len(applied) == 1:
                    await asyncio.wait_for(prefetched.wait(), timeout=1)
                decisions.append((len(applied), endpoint.cursor, allow_partial_hang))
                if fail:
                    raise ValueError("failed decision")

            async def finish(self, endpoints):
                self.complete = True

        service = Sink()
        logs = io.StringIO()
        with patch.object(live, 'pull', fetch), contextlib.redirect_stderr(logs):
            call = live.monitor_streams([endpoint], None, service, .01, 1., stop, [None])
            if fail or evict:
                reason = "failed decision" if fail else "outside the retained buffer"
                with self.assertRaisesRegex(ValueError, reason):
                    await asyncio.wait_for(call, timeout=3)
                self.assertEqual(decisions, [(1, 1, False)])
                self.assertEqual(endpoint.cursor, 1)
            else:
                await asyncio.wait_for(call, timeout=3)
                self.assertTrue(service.complete)
                self.assertEqual(decisions, [(1, 1, False), (2, 2, True)])
        self.assertTrue(done.is_set())
        self.assertEqual(reads, [0, 1])
        result = json.loads(logs.getvalue().split("CCLD_PULL_STATS ")[-1])
        self.assertEqual(result['overlapping_pulls'], 1)
        self.assertEqual(result['final_pending'], None if fail or evict else 0)

    async def test_overlap_then_commit(self):
        await self.run_case()

    async def test_no_commit_on_worker_failure(self):
        await self.run_case(fail=True)

    async def test_prefetched_overrun_is_not_hidden(self):
        await self.run_case(evict=True)
