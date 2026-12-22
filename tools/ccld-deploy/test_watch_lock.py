"""Exercise the live read guard with a real file lock, not the job owner lock."""
import sqlite3
import time
import unittest
import test_follow
import follow
import rolling
import test_shard_read


class LiveLock(unittest.TestCase):
    setUp = test_follow.Tests.setUp
    start = test_follow.Tests.start
    until = test_follow.Tests.until
    pair = test_follow.Tests.pair
    seal = test_follow.Tests.seal
    rows = test_follow.Tests.rows

    def test_startup_then_active_contention(self):
        with rolling.transaction_slot(self.w.path, writer=True):
            p = self.start()
            self.until(lambda: "CCLD_WATCH_WAITING" in (self.run_dir/"monitor.log").read_text(), 10)
            self.assertIsNone(p.poll())
            self.assertFalse(self.state.exists())
        self.until(self.state.exists)
        self.pair(1)
        self.until(lambda: follow.load(self.state)["cursor"] == [self.w.part])
        with rolling.transaction_slot(self.w.path, writer=True):
            self.until(lambda: follow.load(self.state)["state"] == "waiting_for_lock", 10)
            status = follow.load(self.state)
            self.assertFalse(status["last_caught_up"])
            self.assertEqual(status["cursor"], [self.w.part])
            self.assertEqual(status["reader_load"]["waiting_on"], "node-0")
            self.assertTrue(status["coverage_ok"])
            self.assertEqual(self.start().wait(4), 2)  # watch.lock remains exclusive
        self.pair(2)
        self.seal(2)
        self.assertEqual(p.wait(8), 0)
        st = follow.load(self.state)
        self.assertEqual(st["events_since_rebuild"]["complete"], 4)
        self.assertGreaterEqual(st["reader_load"]["lock_reports"], 2)
        self.assertNotIn("waiting_on", st["reader_load"])
        self.assertTrue(st["coverage_ok"])
        self.assertFalse(self.rows())

    def test_stop_while_locked(self):
        p = self.start()
        self.until(self.state.exists)
        with rolling.transaction_slot(self.w.path, writer=True):
            time.sleep(.7)
            p.terminate()
            self.assertEqual(p.wait(4), 130)
            self.assertEqual(follow.load(self.state)["state"], "stopped")

    def test_missing_source_is_not_busy(self):
        p = self.start()
        self.until(self.state.exists)
        with rolling.transaction_slot(self.w.path, writer=True):
            (self.run_dir/"collector-failed-0").touch()
            self.assertEqual(p.wait(5), 2)
            st = follow.load(self.state)
            self.assertIn("collector stopped", st["error"])
            self.assertFalse(st["coverage_ok"])

    def test_contention_must_not_mask_loss(self):
        readers = [test_shard_read.Source(i) for i in range(4)]
        pool = follow.ReadCut(readers)
        self.addCleanup(pool.close)
        before = [r.state() for r in readers]
        readers[1].failure = rolling.TransactionSlotBusy("node-1")
        with self.assertRaises(rolling.TransactionSlotBusy):
            pool.batch(set(), [None]*4, 4)
        self.assertEqual([r.state() for r in readers], before)
        readers[3].failure = follow.Overrun("lost while waiting")
        with self.assertRaises(follow.Overrun):
            pool.batch(set(), [None]*4, 4)
        self.assertEqual([r.state() for r in readers], before)

    def test_timeout_classification(self):
        self.assertFalse(follow.read_busy(TimeoutError("worker stalled")))
        self.assertFalse(follow.read_busy(sqlite3.OperationalError("disk I/O error")))
        self.assertTrue(follow.read_busy(sqlite3.OperationalError("database is locked")))
        self.assertTrue(follow.read_busy(rolling.TransactionSlotBusy("node-1")))
        with self.assertRaises(rolling.TransactionSlotBusy):
            follow.ReadWait({}, lambda: False, False).pause(rolling.TransactionSlotBusy("node-1"), 0)
