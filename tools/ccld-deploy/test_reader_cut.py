"""Concurrency, ordering and error visibility at the SQLite read barrier."""
import sqlite3
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import follow


class ReadBarrierTests(unittest.TestCase):
    def test_parallel_order_and_per_node_limits(self):
        if not sqlite3.threadsafety:
            self.skipTest('single-threaded SQLite')
        barrier = threading.Barrier(3)
        gate = threading.Event()
        def one(i):
            def batch(t, span):
                barrier.wait(timeout=3)
                if i == 2:
                    gate.set()
                else:
                    self.assertTrue(gate.wait(3))
                return i,t,span
            return SimpleNamespace(pos=7+i, batch=batch)
        c = follow.ReadCut([one(i) for i in range(3)])
        self.addCleanup(c.close)
        self.assertEqual(c.batch({1}, [10,11,None], 30), [(0,10,30),(1,8,30),(2,None,30)])
        self.assertEqual(c.stats['cuts'], 1)
        self.assertTrue(c.stats['read_ms'] > 0)

    def test_busy_cannot_hide_lost_input_and_waits_for_remaining_readers(self):
        if not sqlite3.threadsafety:
            self.skipTest('single-threaded SQLite')
        done = threading.Event()
        def busy(target, span):
            raise sqlite3.OperationalError('locked')
        def gap(target, span):
            raise follow.Overrun('reader lost batch')
        def other(target, span):
            done.set()
        c = follow.ReadCut([SimpleNamespace(batch=q) for q in [busy,gap,other]])
        self.addCleanup(c.close)
        with self.assertRaisesRegex(follow.Overrun, 'reader lost batch'):
            c.batch(set(), [None]*3, 30)
        self.assertTrue(done.is_set())
        self.assertEqual(c.stats['cuts'],0)

    def test_one_reader_and_unavailable_thread_support(self):
        with patch.object(sqlite3, 'threadsafety', 0):
            for n in [1, 3]:
                c = follow.ReadCut([SimpleNamespace(batch=lambda x,y:y) for i in range(n)])
                self.addCleanup(c.close)
                self.assertIsNone(c.executor)
                self.assertEqual(c.batch(set(), [None]*n, 12), [12]*n)
