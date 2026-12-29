"""File descriptor, partial read, overrun and supervisor guard regressions."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os
import signal
import tempfile
import sqlite3
import unittest

import ccld_run
import follow
import rolling
import test_follow
import test_shard_read


class ObserverPlacement(unittest.TestCase):
    def test_only_unallocated_physical_cores_inside_launch_mask(self):
        env = dict(CCLD_OBSERVER_PLACEMENT='1', CCLD_TRAIN_RANKS_PER_NODE='2',
                   CCLD_EP_CPU_PLAN='[[[0,1],2],[[4,5],6]]')
        with patch.dict(os.environ, env), \
             patch.object(os, 'sched_getaffinity', return_value=set(range(20)), create=True), \
             patch.object(os, 'sched_setaffinity', create=True) as bind, \
             patch('ccld.tools.affinity.physical', return_value={0:list(range(10))}):
            rolling.place_observer('watch', 3)
            bind.assert_not_called()
            rolling.place_observer('watch', 2)
            bind.assert_called_once_with(0, {3,7,8,9})
            bind.reset_mock()
            os.environ['CCLD_OBSERVER_PLACEMENT'] = '0'
            rolling.place_observer('collector')
            bind.assert_not_called()


class CheckedSource(test_shard_read.Source):
    failed = False

    def check_source(self):
        if self.failed:
            raise ValueError("source failed")


class WatchScale(unittest.TestCase):
    def test_descriptor_budget(self):
        with patch.object(follow.resource, 'getrlimit', return_value=(128, 1024)):
            self.assertTrue(follow.reader_budget(1280, 8)[0])
            self.assertLessEqual(follow.reader_budget(1280, 8)[1], 16)
        with patch.object(follow.resource, 'getrlimit', return_value=(4096, 4096)):
            self.assertFalse(follow.reader_budget(8, 8)[0])

    def readers(self, n):
        rs = [CheckedSource(i) for i in range(n)]
        cut = follow.ReadCut(rs, retry_busy=True)
        self.addCleanup(cut.close)
        return cut, rs

    def test_rotating_lock_and_open_head(self):
        cut, rs = self.readers(1280)
        rs[0].open_jump = True
        initial = [r.state() for r in rs]
        rs[-1].failure = rolling.TransactionSlotBusy("node-1279")
        with self.assertRaises(rolling.TransactionSlotBusy):
            cut.batch(set(), [None]*len(rs), 8)
        self.assertEqual([r.state() for r in rs], initial)
        rs[-1].failure = None
        rs[0].failure = rolling.TransactionSlotBusy("node-0")
        replies = cut.batch(set(), [None]*len(rs), 8)
        self.assertEqual([b[2] for b in replies], [(i,) for i in range(len(rs))])
        self.assertEqual(sum(len(r.calls) for r in rs), 1281)
        self.assertEqual(cut.stats["reused_sources"], 1279)
        self.assertTrue(cut.stale_head)
        self.assertTrue(all(r.unfinished == {r.index: 5} for r in rs))
        rs[0].failure = None
        cut.batch(set(), [None]*len(rs), 8)
        self.assertFalse(cut.stale_head)

    def test_failure_and_change_of_limits(self):
        for lost in (True, False):
            cut, rs = self.readers(3)
            rs[1].failure = rolling.TransactionSlotBusy("node-1")
            with self.assertRaises(rolling.TransactionSlotBusy):
                cut.batch(set(), [None]*3, 8)
            rs[1].failure = None
            if lost:
                rs[2].failed = True
                with self.assertRaisesRegex(ValueError, "source failed"):
                    cut.batch(set(), [None]*3, 8)
            else:
                cut.batch({0}, [None, None, 8], 8)
                self.assertEqual([r.calls[-1][0] for r in rs], [4, None, 8])

    def test_supervisor_preserves_first_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            watcher = SimpleNamespace(pid=111, poll=lambda: -signal.SIGKILL)
            ccld_run.record_watch_exit(base, watcher, 'training', 128)
            ccld_run.record_watch_exit(base, watcher, 'drain', 128)
            row = follow.load(base/'watch-exit-111.json')
            self.assertEqual((row['stage'], row['signal']), ('training', signal.SIGKILL))
            self.assertEqual(row['last_checkpoint'], {})


class LiveScale(unittest.TestCase):
    setUp = test_follow.Tests.setUp
    start = test_follow.Tests.start
    until = test_follow.Tests.until
    pair = test_follow.Tests.pair
    seal = test_follow.Tests.seal

    def test_close_transient_connection_on_failure(self):
        r = follow.Reader(self.folder, transient=True)
        r.start()
        self.assertIsNone(r.db)
        with self.assertRaisesRegex(ValueError, "interrupted"):
            with r.snapshot():
                self.assertTrue(r.db.in_transaction)
                raise ValueError("interrupted")
        self.assertIsNone(r.db)
        r.start()
        self.assertIsNone(r.db)

    def test_repeated_overrun_never_silently_discards_loss(self):
        p = self.start()
        self.until(self.state.exists)
        for i in range(5):
            with rolling.transaction_slot(self.w.path, writer=True):
                p.send_signal(signal.SIGSTOP)
                os.waitpid(p.pid, os.WUNTRACED)
            for op in range(i * 12 + 1, i * 12 + 13):
                self.pair(op)
            p.send_signal(signal.SIGCONT)
            self.until(lambda: follow.load(self.state)["resyncs"] >= i+1)
            self.until(lambda: follow.load(self.state)["cursor"] == [self.w.part])
            self.assertIsNone(p.poll())
        self.seal(60)
        self.assertEqual(p.wait(8), 2)
        st = follow.load(self.state)
        self.assertEqual(st["state"], "finished")
        self.assertTrue(st["drain_complete"])
        self.assertFalse(st["coverage_ok"])
        self.assertGreaterEqual(st["resyncs"], 5)


class WatchShutdown(unittest.TestCase):
    def test_only_advancing_checkpoints_extend_the_idle_budget(self):
        # A time change, stale checkpoint or heartbeat never extends the wait.
        for progress, end, expected in ((True, 96, 96), (False, 96, 60), (True, 240, 180)):
            now = [0.]
            class Watcher:
                def poll(self):
                    return 0 if now[0] >= end else None

                def wait(self, timeout):
                    now[0] = min(end, now[0] + timeout)
                    if self.poll() is None:
                        raise ccld_run.sp.TimeoutExpired("watch", timeout)
                    return 0

            def state(path):
                return dict(cursor=[int(now[0]) if progress else 0, 3], updated_ns=now[0])

            with patch.object(ccld_run.time, "monotonic", lambda: now[0]), \
                 patch.object(ccld_run, "load", state), patch.object(ccld_run, "say"), \
                 patch.object(ccld_run, "stop") as stop:
                ccld_run.drain_watch(Path("."), Watcher(), 180)
                self.assertAlmostEqual(now[0], expected)
                self.assertEqual(stop.called, end > expected)


class TestEndState(unittest.TestCase):
    def test_loss_details_do_not_certify_eof(self):
        from ccld.tools.live_transport import rank_stream_lost_record
        from test_rolling import event
        with tempfile.TemporaryDirectory() as d:
            w = rolling.Window(Path(d) / 'w', dict(ops=100, seconds=0, mib=16))
            try:
                for r in (0, 1):
                    w.ingest(event(1, 0, r))
                    w.ingest(event(2, 1, r))
                    if r == 0:
                        w.ingest(event(4, 1, r))
                    w.ingest(rank_stream_lost_record((42, r, 2), 1, r == 1, partial=r == 1))
                status = w.finish()
                self.assertEqual(status['rank_stream_losses'], 2)
                self.assertEqual(status['stream_terminations'], dict(
                    comm_end=0, owner_exit=1, unverified_eof=1, truncated_streams=1,
                    lost_with_open_ops=1))
            finally:
                w.db.close()

    def test_rc_two_is_not_sufficient_for_process_failure(self):
        done = dict(state="finished", drain_complete=True, coverage_ok=False)
        self.assertEqual(ccld_run.watch_outcome(done, 2), "drained_with_gaps")
        self.assertEqual(ccld_run.watch_outcome(dict(done, coverage_ok=True), 0), "complete")
        self.assertEqual(ccld_run.watch_outcome(dict(done, drain_complete=False), 2), "not_drained")
        self.assertEqual(ccld_run.watch_outcome({}, 2), "interrupted")
        self.assertEqual(ccld_run.watch_outcome(done, -9), "interrupted")

    def test_recovery_is_scoped_to_comm_and_operation_across_resume(self):
        ledger = follow.HangUpdates({})
        row = dict(category="hang", kind="H1", comm_hash="c", op_count=22)
        ledger.observe(row)
        ledger.observe(row)
        ledger = follow.HangUpdates(ledger.snapshot())
        ledger.observe(dict(row, kind="resolved", comm_hash="other"))
        ledger.observe(dict(row, kind="resolved", op_count=21))
        self.assertEqual(ledger.snapshot()["pending_count"], 1)
        for _ in range(2):
            ledger.observe(dict(row, kind="resolved"))
        self.assertEqual(ledger.snapshot()["resolved"], 1)
        self.assertEqual(ledger.snapshot()["pending_count"], 0)


class Saturation(unittest.TestCase):
    def test_cap_aggregate_input_not_number_of_nodes(self):
        readers = [SimpleNamespace(pos=2) for _ in range(1280)]
        c = follow.ReadCut(readers)
        self.addCleanup(c.close)
        c.budget(48000)
        self.assertEqual({r.part_limit for r in readers}, {1})
        def samples(size):
            return [(3, 4, (), [('x', 1, bytes(size))], False, 0)] * len(readers)
        c.budget(48000, samples(2))
        self.assertEqual({r.part_limit for r in readers}, {follow.READ_PARTS})
        c.budget(48000, samples(18))
        self.assertEqual({r.part_limit for r in readers}, {2})
        c.budget(48000, samples(40))
        self.assertEqual({r.part_limit for r in readers}, {1})
        self.assertEqual({r.pos for r in readers}, {2})

    def test_contended_backlog_respects_byte_budget_and_releases_at_head(self):
        readers = [SimpleNamespace(pos=1) for i in range(8)]
        c = follow.ReadCut(readers, retry_busy=True)
        self.addCleanup(c.close)
        def sample(head):
            return [(3, head, (), [('x', 1, bytes(10))], False, 0)] * len(readers)
        c.budget(800, sample(60))
        self.assertEqual(readers[0].part_limit, follow.READ_PARTS)
        c.stats['lock_retries'] = 10
        c.budget(800, sample(60))
        self.assertEqual(readers[0].part_limit, 2 * follow.READ_PARTS)
        c.budget(300, sample(60))
        self.assertEqual(readers[0].part_limit, 7)
        c.budget(800, sample(4))
        self.assertEqual(readers[0].part_limit, follow.READ_PARTS)

    @unittest.skipUnless(sqlite3.threadsafety, "single threaded SQLite")
    def test_slot_timeout_during_prefetch_retries_only_before_begin(self):
        from test_read_ahead import Replica
        class Busy(Replica):
            attempts = 0
            def batch(self, limit, span):
                self.attempts += 1
                if self.attempts == 1:
                    raise rolling.TransactionSlotBusy('node-0')
                return super().batch(limit, span)
        a, b = Busy(), Replica()
        c = follow.ReadCut([a,b], retry_busy=True)
        self.addCleanup(c.close)
        c.stage([50,50], 10)
        self.assertTrue(a.queried.wait(2))
        self.assertEqual((a.pos, a.read_pos, a.evaluated), (6, 6, 6))
        step = c.batch(set(), [None,None], 10)
        self.assertEqual([r[0] for r in step], [12,12])
        self.assertEqual(c.stats['speculative_retries'], 1)
        self.assertEqual(len(b.calls), 1)

    def test_progress_never_acknowledges_input_or_masks_a_silent_peer(self):
        from concurrent.futures import Future
        from watch_workers import collect_replies
        jobs = [Future(), Future()]
        links = [(None, SimpleNamespace(pid=i)) for i in (11, 22)]
        with patch("watch_workers.time.monotonic", return_value=61):
            with self.assertRaisesRegex(TimeoutError, 'workers 22 did not'):
                collect_replies(jobs, links, 60, [58, 0], 60)
        self.assertTrue(all(not j.done() for j in jobs))
        def finish(waiting, timeout, return_when):
            self.assertEqual(timeout, 57)
            for j in waiting:
                j.set_result("response")
            return set(waiting), set()
        with patch("watch_workers.time.monotonic", return_value=61), patch("watch_workers.wait", finish):
            self.assertEqual(collect_replies(jobs, links, 60, [58, 59], 60),
                             ["response", "response"])

    def test_only_increasing_progress_can_renew_a_lane(self):
        from watch_workers import exchange
        activity = [0, 0]
        replies = iter([("progress", 3), ("progress", 8), (None, "result")])
        pipe = SimpleNamespace(send=lambda _: None, recv=lambda: next(replies))
        self.assertEqual(exchange(pipe, object(), activity, 1), (None, "result"))
        self.assertEqual(activity[0], 0)
        self.assertGreater(activity[1], 0)
        replies = iter([("progress", 3), ("progress", 3)])
        with self.assertRaisesRegex(ValueError, 'Invalid worker progress'):
            exchange(pipe, object(), activity, 0)
