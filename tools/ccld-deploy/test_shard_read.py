"""Bounded SQLite read lanes must preserve per-source order and cut atomicity."""
import sqlite3
import threading
import unittest
from unittest.mock import patch

from follow import Overrun, ReadCut


class Source:
    def __init__(self, index):
        self.index = index
        self.pos = self.read_pos = self.evaluated = 4
        self.sealed = self.unsafe = 0
        self.unfinished = {}
        self.clock_delta = ()
        self.late = None
        self.calls = []
        self.gate = threading.Lock()
        self.failure = None
        self.open_jump = False

    def batch(self, limit, span):
        if not self.gate.acquire(False):
            raise AssertionError("concurrent access to one source")
        try:
            self.calls.append((limit, span))
            end = self.pos + 1 if limit is None else limit
            head = end if self.open_jump and len(self.calls) == 1 else 40
            self.clock_delta = (self.index, end)
            self.sealed = 0 if self.open_jump else 1
            self.unsafe = self.index + 1
            self.unfinished[self.index] = end
            self.read_pos = end
            self.late = {"comm": end}
            if self.failure is not None:
                raise self.failure
            return end, head, (self.index,), (), bool(self.sealed), 0
        finally:
            self.gate.release()

    def state(self):
        return (self.pos, self.read_pos, self.evaluated, self.sealed, self.unsafe,
                dict(self.unfinished), self.clock_delta, self.late)


class Shards(unittest.TestCase):
    def group(self, n=129):
        readers = [Source(i) for i in range(n)]
        pool = ReadCut(readers)
        self.addCleanup(pool.close)
        return pool, readers, [None]*n

    def test_lane_count_uses_observed_costs(self):
        self.assertEqual(ReadCut._lanes([(21, 20), (10, 10), (10000, 2)], 16), 1)
        self.assertEqual(ReadCut._lanes([(40, 10), (30, 10), (11, 0)], 16), 4)
        self.assertEqual(ReadCut._lanes([(600, 10)], 12), 12)

    @unittest.skipUnless(sqlite3.threadsafety, "single-threaded SQLite")
    def test_one_fanout_per_lane_not_per_source(self):
        pool, sources, limits = self.group(1280)
        limits[72] = 9
        for frame, width in enumerate((1, 7, 2)):
            before = pool.stats["read_tasks"]
            with patch.object(pool, "_lanes", return_value=width):
                rows = pool.batch({600}, limits, 17)
            self.assertEqual(pool.stats["lanes"], width)
            self.assertLessEqual(pool.stats["read_tasks"] - before, width)
            self.assertEqual([r[2][0] for r in rows], list(range(len(sources))))
            self.assertEqual((rows[600][0], rows[72][0]), (4, 9))
            self.assertTrue(all(len(r.calls) == frame + 1 for r in sources))
            self.assertTrue(all(r.pos == r.evaluated == 4 for r in sources))

    def test_busy_cannot_hide_lost_input_and_no_partial_metadata(self):
        pool, sources, limits = self.group()
        original = [r.state() for r in sources]
        sources[0].failure = sqlite3.OperationalError("busy")
        sources[-1].failure = Overrun("late loss")
        with self.assertRaisesRegex(Overrun, "late loss"):
            pool.batch(set(), limits, 50)
        self.assertEqual([r.state() for r in sources], original)
        sources[-1].failure = None
        with self.assertRaisesRegex(sqlite3.OperationalError, "busy"):
            pool.batch(set(), limits, 50)
        self.assertEqual([r.state() for r in sources], original)
        sources[0].failure = None
        pool.batch(set(), limits, 50)
        self.assertEqual(pool.stats["cuts"], 1)
        self.assertTrue(all(len(r.calls) == 3 for r in sources))

    @unittest.skipUnless(sqlite3.threadsafety, "single-threaded SQLite")
    def test_prefetch_open_head_pause_restart_and_retry(self):
        pool, sources, limits = self.group()
        sources[0].open_jump = True
        pool.stage([40]*len(sources), 16)
        limits[2] = 7
        rows = pool.batch({1}, limits, 16)
        self.assertEqual([len(r.calls) for r in sources[:4]], [2, 2, 2, 1])
        self.assertEqual((rows[0][1], rows[1][0], rows[2][0]), (40, 4, 7))
        self.assertEqual(pool.stats["prefetched"], len(sources)-3)
        self.assertEqual(pool.stats["discarded"], 3)
        self.assertTrue(all(r.late == {"comm": r.read_pos} for r in sources))
        original = [r.state() for r in sources]
        sources[37].failure = Overrun("prefetched loss")
        pool.stage([40]*len(sources), 16)
        with self.assertRaisesRegex(Overrun, "prefetched loss"):
            pool.batch({1}, limits, 16)
        self.assertEqual([r.state() for r in sources], original)
        self.assertFalse(pool.next_read)

    def test_serial_sqlite_fallback(self):
        with patch.object(sqlite3, "threadsafety", 0):
            pool, sources, limits = self.group()
            pool.stage([40]*len(sources), 16)
            self.assertFalse(pool.next_read)
            self.assertEqual(len(pool.batch(set(), limits, 16)), len(sources))
            self.assertEqual(pool.stats["read_tasks"], 0)
