"""Exercise the same writer and decoders used by the node and offline CLI."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from ccld.analyzer.ccld_analyze import analyze, Config, load_records
from ccld.tools import trace_storage as store
from ccld.tools.decode_ccld_binary import Event, decode_file
from ccld.tools.live_transport import NodeBuffer, receive_rank, MULTIPLEXED_RANKS
from ccld.tools.trace_agent import notify, TraceSink


def event(kind, seq=1, rank=0, comm=1, duration=2_001, count=64):
    e = Event()
    e.magic, e.version, e.type = 0x444C4343, 1, kind
    e.hash, e.seq, e.rank, e.nranks = comm, seq, rank, 4
    e.nowNs = 1_000_000_000 + seq * 10000
    e.op, e.datatype = b"AllReduce", b"ncclBfloat16"
    e.bytes, e.count, e.mode, e.frameGroups = 2 * count, count, 1 << 30, 1
    if kind in (3, 4):
        e.startNs, e.nowNs = e.nowNs, e.nowNs + duration
        e.algorithm, e.protocol = b"Ring", b"Simple"
        e.nChannels, e.windowNs, e.channels[0].recv = 1, duration, 111
    return bytes(e)


def read(folder):
    return [row for file in store.sources(folder) for row in store.read_items(file)]


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, records, mode, codec="auto"):
        folder = self.root / (mode + "-" + codec)
        with store.TraceWriter(folder, store.Settings(mode, codec=codec)) as writer:
            for row in records:
                writer.append(row)
        return folder

    def test_multiplexed_socket_into_archive(self):
        async def exercise():
            class Writer:
                def close(self):
                    pass

                async def wait_closed(self):
                    pass

            node = NodeBuffer(8)
            node.trace = TraceSink(self.root / "capture", store.Settings("compact"))
            reader = asyncio.StreamReader()
            rows = [event(1), event(2), event(4), event(8)]
            reader.feed_data(MULTIPLEXED_RANKS + b"".join(rows))
            reader.feed_eof()
            with patch("ccld.tools.live_transport.peer_process", return_value=(19, "test")):
                await receive_rank(reader, Writer(), node)
            node.trace.close()
            self.assertEqual((node.end, node.failed, node.active), (4, 0, 0))
            captured = list(store.events(store.sources(node.trace.root)))
            self.assertEqual(
                [row["event"] for row in captured], ["comm_init", "entered", "complete", "comm_end"]
            )
            self.assertEqual(captured[2]["trace_detail"], "summary")

        asyncio.run(exercise())

    def test_missing_segment_fails_closed(self):
        with store.TraceWriter(self.root / "ring", store.Settings("ring", 1)) as w:
            for i in range(720):
                w.append(event(5, i))
        store.sources(w.path)[1].unlink()
        with self.assertRaises(ValueError):
            store.sources(w.path)

    def test_lossless_block_codecs_and_legacy(self):
        rows = [event(5, i) for i in range(1100)]
        legacy = self.root / "source.ccldbin"
        legacy.write_bytes(b"".join(rows))
        self.assertEqual(read(legacy), rows)
        for codec in ("none", "zlib", "auto"):
            folder = self.write(rows, "full", codec)
            self.assertEqual(read(folder), rows)
            self.assertEqual(len(list(store.events(store.sources(folder)))), len(rows))
        with patch.object(store, "zstd", None):
            self.assertEqual(store.Settings("full").compression, "zlib")
            with self.assertRaises(ValueError):
                store.Settings("full", codec="zstd")

    def test_quota_rollover_independent_snapshot(self):
        rows = [event(5, i) for i in range(1700)]
        folder = self.root / "active"
        snap = self.root / "snapshots" / "example" / "0"
        with store.TraceWriter(folder, store.Settings("ring", 1)) as w:
            for i, row in enumerate(rows):
                w.append(row)
                if i == 612:
                    w.alert(snap, 0)
                    saved = read(snap)
                    self.assertEqual(saved, rows[613 - len(saved) : 613])
        self.assertEqual(read(snap), saved)
        current = read(self.root)
        self.assertEqual(current, rows[-len(current) :])
        self.assertEqual(len(store.sources(folder)), 4)
        self.assertLessEqual(sum(p.stat().st_size for p in store.sources(folder)), 1 << 20)
        self.assertNotEqual(current, saved)

    def test_interleaved_pairs_retain_order_and_signature(self):
        rows = [event(2, 1), event(2, 2), event(4, 2), event(4, 1)]
        folder = self.write(rows, "compact", "none")
        (path,) = store.sources(folder)
        self.assertEqual(path.stat().st_size, store.FILE.size + 2 * store.BLOCK.size + 128)
        data = read(folder)
        self.assertEqual([r["op_count"] for r in data], [1, 2, 2, 1])
        self.assertEqual(data[2]["duration_ns"], 2001)
        self.assertEqual(data[2]["reduction_op"], "sum")
        self.assertEqual(data[2]["channels"], [])
        self.assertEqual(data[2]["trace_detail"], "summary")
        decoded = self.root / "output.jsonl"
        self.assertEqual(decode_file(path, decoded), 4)
        self.assertEqual([json.loads(line) for line in decoded.read_text().splitlines()], data)

    def test_incomplete_slow_snapshot_and_unrecognized_are_raw(self):
        rows = [
            event(2, 1),
            event(2, 2),
            event(4, 2, duration=160_000_000),
            event(2, 3),
            event(3, 3),
            event(4, 3),
            event(2, 4),
            event(4, 4, count=65),
            event(7, 5),
            event(11, 6),
        ]
        folder = self.write(rows, "compact")
        self.assertEqual(read(folder), rows)
        self.assertEqual(list(store.events(store.sources(folder)))[-2]["event"], "coverage_gap")

    def test_compact_alert_protects_both_sides(self):
        rows = [event(2), event(4), event(2, 2), event(4, 2)]
        with store.TraceWriter(self.root / "stream", store.Settings("compact")) as w:
            for r in rows[:2]:
                w.append(r)
            w.alert(None, 1_000_010_000)
            for r in rows[2:]:
                w.append(r)
        self.assertEqual(read(w.path), rows)

    def test_truncation_corruption_and_trailing_data(self):
        (path,) = store.sources(self.write([event(2), event(4)], "full", "zlib"))
        raw = path.read_bytes()
        for data in (raw[:-1], raw + b"!", raw[:35] + bytes([raw[35] ^ 1]) + raw[36:]):
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                read(path)
            good, errors = load_records([path])
            self.assertEqual(good, [])
            self.assertTrue(errors)

    def test_metadata_mismatch_offline_all_modes(self):
        rows = [event(k, rank=r, count=123 if r == 2 else 64) for r in range(4) for k in (2, 4)]
        for mode in store.MODES:
            events, errors = load_records([self.write(rows, mode)])
            self.assertFalse(errors)
            (finding,) = analyze(events, Config())
            self.assertEqual((finding["kind"], finding["roots"]), ("H2", [2]))

    def test_invalid_config_or_existing_path(self):
        with self.assertRaises(ValueError):
            store.Settings("ring", 0)
        with self.assertRaises(ValueError):
            store.Settings("auto")
        with self.assertRaises(FileExistsError):
            store.TraceWriter(self.root)

    def test_node_shared_quota_for_process_and_observer_notification(self):
        path = self.root / "marker"
        node = NodeBuffer(16)
        node.trace = TraceSink(self.root / "job", store.Settings("ring"), path)
        for comm, rank in ((1, 0), (2, 2)):
            node.bind_rank((99, "start"), (comm, rank, 4))
            node.append(event(5, rank=rank, comm=comm))
        notify("observer", path)
        node.trace.close()
        self.assertEqual(node.trace.written, 2)
        self.assertEqual(len(store.sources(node.trace.root)), 1)
        self.assertEqual(node.trace.snapshots, 1)
        self.assertTrue(list(node.trace.root.glob("snapshots/*-observer/SEALED")))

    def test_quiet_timeout_and_stream_loss(self):
        sink = TraceSink(self.root / "job", store.Settings("ring", timeout_ms=10))
        sink.bind((1, 2), (1, 0, 4))
        sink.append(event(2))
        for _ in range(100):
            if sink.snapshots:
                break
            time.sleep(0.01)
        sink.append(event(11))
        sink.close()
        self.assertTrue(list(sink.root.glob("snapshots/*-timeout/SEALED")))
        self.assertTrue(list(sink.root.glob("snapshots/*-loss/SEALED")))

    def test_wrapped_launcher_nonzero_exit_is_preserved(self):
        path = self.root / "marker"
        sink = TraceSink(self.root / "job", trigger=path)
        sink.bind((1, 2), (1, 0, 4))
        sink.append(event(5))
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "ccld.tools.trace_agent",
                "run",
                "--",
                sys.executable,
                "-c",
                "raise SystemExit(9)",
            ],
            env=dict(os.environ, CCLD_TRACE_TRIGGER=str(path)),
        )
        sink.close()
        self.assertEqual(result.returncode, 9)
        self.assertTrue(list(sink.root.glob("snapshots/*-exit/SEALED")))


if __name__ == "__main__":
    unittest.main()
