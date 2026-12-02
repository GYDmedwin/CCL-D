"""Verify that the larger registration buffer preserves binary frames in order."""

import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from ccld.tools.pathvector.agent import Agent
from ccld.tools.pathvector.evidence import HEADER
from ccld.tools.pathvector.worker import RECORD_BYTES


class StartupBuffer(unittest.IsolatedAsyncioTestCase):
    async def test_registered_board_replays_eighty_thousand_records(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
                os.environ, {"CCLD_PV_BOOTSTRAP_RECORDS": "131072"}):
            root = Path(directory)
            agent = Agent(None, root, b"x" * 32, host="test-node", node_id="0")
            frame = bytearray(RECORD_BYTES)
            struct.pack_into("<II", frame, 72, 0, 1)
            struct.pack_into("<Q", frame, 56, 1 << 20)
            count = 80_000
            for seq in range(count):
                kind = 1 if seq == 0 else (2 if seq % 2 else 4)
                stamp = (seq + 1) * 10_000
                enter = stamp - 10_000 if kind == 4 else stamp
                HEADER.pack_into(frame, 0, 0, 1, kind, 0xA1, (seq + 1) // 2, stamp, enter)
                struct.pack_into("<Q", frame, len(frame) - 8, seq)
                agent.record(bytes(frame))
            self.assertEqual(agent.counters["bootstrap_evictions"], 0)
            self.assertEqual(len(agent.bootstrap), count)

            apply_record = agent.record_on_registered_board
            seen = []

            def observe(board, raw):
                seen.append(struct.unpack_from("<Q", raw, len(raw) - 8)[0])
                return apply_record(board, raw)

            agent.record_on_registered_board = observe
            layout = {"hosts": {"0": "test-node"}, "communicators": {
                "a1": {"ranks": [0], "period": 4, "first": 1}}}
            (root / "scope-layout.json").write_text(json.dumps(layout))
            await agent.registry()
            self.assertEqual(seen, list(range(count)))
            self.assertEqual(agent.counters["bootstrap_records_at_registration"], count)
            self.assertEqual(agent.counters["pathvector_rejected_records"], 0)
            self.assertFalse(agent.bootstrap)

    async def test_small_buffer_reports_evictions(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
                os.environ, {"CCLD_PV_BOOTSTRAP_RECORDS": "2"}):
            agent = Agent(None, Path(directory), b"x" * 32, host="test-node", node_id="0")
            for mark in (b"first", b"second", b"third"):
                agent.record(mark.ljust(RECORD_BYTES, b"\0"))
            self.assertEqual(agent.counters["bootstrap_evictions"], 1)
            self.assertTrue(agent.bootstrap[0].startswith(b"second"))
