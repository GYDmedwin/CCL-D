"""Small deterministic tests for offline retention, no accelerator needed."""

import collections
import os
import random
import struct
import tempfile
import unittest
from pathlib import Path
import rolling as r

K = "000000000000002a"


def event(t, op, rank=0):
    payload = bytearray(r.SIZE)
    r.HEAD.pack_into(payload, 0, 0x444C4343, 1, t, 42, op, 1000 + op, rank, 2)
    return bytes(payload)


def pair(db, op, rank=0):
    db.ingest(event(2, op, rank))
    db.ingest(event(4, op, rank))


class Tests(unittest.TestCase):
    def window(self, count=0, seconds=0, cap=16):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.sec = 0
        w = r.Window(
            Path(temp.name) / "db", dict(ops=count, seconds=seconds, mib=cap), lambda: 10**9 * self.sec
        )
        self.addCleanup(w.db.close)
        w.ingest(event(1, 0))
        return w

    def test_abrupt_exit_is_retained_as_terminal_metadata(self):
        from ccld.tools.decode_ccld_binary import decode_record
        from ccld.tools.live_transport import rank_stream_lost_record

        store = self.window(count=10)
        store.ingest(event(2, 1))
        lost = rank_stream_lost_record((42, 0, 2), 1, True, b"trainer")
        store.ingest(lost)
        store.flush()
        (blob,) = store.db.execute("SELECT raw FROM meta WHERE k=? AND kind=11", (K + "/0",)).fetchone()
        self.assertEqual(list(r.unpack(blob)), [lost])
        record = decode_record(lost)
        self.assertTrue(record["process_exited"])
        self.assertEqual(record["host"], "trainer")
        report = store.finish()
        self.assertEqual(report["unfinished_streams"], 0)
        self.assertEqual(report["rank_stream_losses"], 1)

    def test_time_and_idle(self):
        w = self.window(seconds=5)
        for i in range(1, 31):
            self.sec = i
            pair(w, i)
            w.flush()
        self.assertEqual(w.drop_through[K + "/0"], 24)
        self.sec = 40
        w.flush()
        self.assertEqual(w.drop_through[K + "/0"], 30)
        self.assertEqual(w.db.execute("select count(*) from parts").fetchone()[0], 0)

    def test_disagreeing_members(self):
        w = self.window(count=4)
        w.ingest(event(1, 0, 1))
        for i in range(1, 13):
            pair(w, i)
            if i <= 10:
                pair(w, i, 1)
        w.flush()
        # Only a shared prefix is discarded. Missing ranks in the live tail remain observable.
        self.assertEqual(w.drop_through[K + "/0"], 8)
        self.assertEqual(w.drop_through[K + "/1"], 6)
        events = list(r.stream(w.db, K, {K: 8}))
        counts = collections.Counter(r.HEAD.unpack_from(b)[4] for b in events)
        self.assertEqual(counts, {0: 2, 9: 4, 10: 4, 11: 2, 12: 2})
        self.assertEqual(events.count(event(1, 0)), 1)

    def test_unfinished(self):
        w = self.window(count=3, seconds=2)
        w.ingest(event(2, 1))
        for op in range(2, 20):
            self.sec += 1
            pair(w, op)
            w.flush()
        self.assertEqual(w.drop_through[K + "/0"], 0)
        w.ingest(event(4, 1))
        w.flush()
        self.assertEqual(w.drop_through[K + "/0"], 16)

    def test_lossless_and_validation(self):
        rows = [os.urandom(r.SIZE), event(3, 1), event(4, 1)]
        data = r.zlib.compress(b"".join(r.compact(b) for b in rows), 1)
        self.assertEqual(list(r.unpack(data)), rows)
        with self.assertRaises(ValueError):
            list(r.unpack(data[:-1]))

    def test_bursts_preserve_frames_and_partial_tail(self):
        # Force a backlog, independent of scheduler speed.
        import threading
        import time
        done = threading.Event()
        src = [event(3, op) for op in range(1, 2001)]
        got = []

        class Sink:
            last = time.monotonic_ns()
            def ingest(self, raw):
                if not done.wait(3):
                    raise AssertionError("receiver blocked on storage")
                got.append(raw)

            def flush(self):
                self.last = time.monotonic_ns()

        def receive(emit):
            for raw in src:
                emit(raw)
            done.set()

        stats = r.drain(Sink(), receive)
        self.assertEqual(got, src)
        self.assertGreater(stats["receive_compressed_blocks"], 0)
        self.assertLessEqual(stats["receive_peak_bytes"], r.RECEIVE_BYTES)

    def test_receive_errors_never_seal_cleanly(self):
        from unittest.mock import patch

        def interrupted(emit):
            raise ValueError("partial stream")

        with self.assertRaisesRegex(ValueError, "partial stream"):
            r.drain(None, interrupted)
        with patch.object(r, "RECEIVE_BYTES", r.SIZE - 1):
            with self.assertRaisesRegex(ValueError, "queue exhausted"):
                r.drain(None, lambda emit: emit(event(1, 0)))

    def test_manifest_failure_cannot_leak_a_terminal_seal(self):
        store = self.window(count=10)
        pair(store, 1)
        store.ingest(event(8, 1))
        def fail(report):
            self.assertEqual(report["received"], 4)
            raise OSError("publication interrupted")
        with self.assertRaisesRegex(OSError, "publication interrupted"):
            store.finish(publish=fail)
        sealed, head = store.db.execute("select sealed,head from pulse").fetchone()
        self.assertEqual(sealed, 0)
        self.assertGreater(head, 0)

    def test_pressure(self):
        w = self.window(count=20000, cap=8)
        rng = random.Random(2026)
        for i in range(1, 4400):
            w.ingest(event(2, i))
            w.ingest(event(4, i)[:296] + rng.randbytes(1792))
        report = w.finish()
        self.assertGreater(report["pressure_evictions"], 0)
        self.assertLessEqual(report["db_bytes"], 8 * (1 << 20))
        self.assertGreater(report["cuts"][K + "/0"], 0)


if __name__ == "__main__":
    unittest.main()
