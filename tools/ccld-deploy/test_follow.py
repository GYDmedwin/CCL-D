"""CPU-only regression tests. Set CCLD_HOME to a matching rccl checkout."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import rolling
from follow import Reader, load

sys.path.insert(0, os.environ["CCLD_HOME"])
from ccld.tools.decode_async_wait import Event

HERE = Path(__file__).absolute().parent


def event(kind, rank, op, when, duration=0):
    e = Event()
    e.magic, e.version, e.type = 0x444C4343, 1, kind
    e.hash, e.rank, e.nranks = 42, rank, 2
    e.seq, e.nowNs, e.windowNs = op, when, 1000
    if kind in (3, 4):
        e.startNs = when - duration
    e.op, e.datatype, e.algorithm, e.protocol = b"AllReduce", b"float32", b"RING", b"SIMPLE"
    e.count, e.bytes, e.nChannels = (0 if kind == 1 else 4096), 16384, 1
    e.channels[0].send = e.channels[0].recv = 40
    if kind == 1:
        e.algorithm, e.protocol, e.datatype = b"rank_v1", str(1 + 4 * rank).encode(), b"8"
    return bytes(e)


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name)
        self.folder = self.run_dir / "rolling/node-0"
        self.folder.mkdir(parents=True)
        cfg = dict(ops=4, seconds=0, mib=16)
        rolling.post(self.run_dir / "job.json", dict(mode="offline", nodes=1))
        rolling.post(
            self.run_dir / "auto.json",
            dict(rolling=cfg, analyzer_args=["--hang-s=1", "--poll-s=.02"]),
        )
        self.w = rolling.Window(self.folder / "recent.sqlite", cfg)
        self.addCleanup(self.w.db.close)
        for r in (0, 1):
            self.w.ingest(event(1, r, 0, 1))
        self.w.flush()
        self.file = self.run_dir / "watch.jsonl"
        self.state = self.run_dir / "watch-status.json"
        self.cmd = [sys.executable, str(HERE / "follow.py"), str(self.run_dir)]

    def start(self):
        f = (self.run_dir / "monitor.log").open("ab")
        self.addCleanup(f.close)
        p = subprocess.Popen(self.cmd, stdout=f, stderr=subprocess.STDOUT)

        def close():
            if p.poll() is None:
                p.kill()
                p.wait()

        self.addCleanup(close)
        return p

    def until(self, f, seconds=6):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            if f():
                return
            time.sleep(0.025)
        self.fail(
            (self.run_dir / "monitor.log").read_text()
            + " "
            + (self.state.read_text() if self.state.exists() else "")
        )

    def rows(self):
        return (
            [json.loads(line) for line in self.file.read_text().splitlines()]
            if self.file.exists()
            else []
        )

    def pair(self, op):
        for r in (0, 1):
            self.w.ingest(event(2, r, op, op * 100))
            self.w.ingest(event(4, r, op, op * 100 + 2, 2))
        self.w.flush()

    def seal(self, op):
        for r in (0, 1):
            self.w.ingest(event(8, r, op, 4_000_000_000))
        rolling.post(self.folder / "status.json", self.w.finish())

    def test_watch_accounting_excludes_superseded_heartbeat_state(self):
        self.pair(1)
        for beat in range(5):
            for rank in (0, 1):
                self.w.ingest(event(5, rank, 1, 200 + beat))
            if beat == 2:
                self.w.flush()
        self.pair(2)
        self.seal(3)
        receipt = load(self.folder / 'status.json')
        self.assertEqual(receipt['received_heartbeats'], 10)
        self.assertEqual(self.start().wait(timeout=12), 0)
        watch = load(self.state)
        seen = watch['events_since_rebuild']
        self.assertTrue(watch['drain_complete'] and watch['coverage_ok'])
        self.assertEqual(seen['heartbeat'], 2)
        self.assertEqual(seen['entered'], 4)
        self.assertEqual(seen['complete'], 4)
        self.assertEqual(receipt['received'] - receipt['received_heartbeats'],
                         watch['records_this_process'] - seen['heartbeat'])

    def test_supervised_stop_drains_final_commit_and_seal(self):
        auto = self.run_dir / "auto.json"
        rolling.checkpoint(auto, dict(load(auto), watch=True))
        self.pair(1)
        p = self.start()
        self.until(lambda: self.state.exists() and load(self.state)["cursor"] == [2])
        p.terminate()
        self.until(lambda: load(self.state)["state"] == "draining")
        front = load(self.state)
        self.assertFalse(front["drain_complete"])
        self.assertFalse(front["coverage_ok"])
        self.assertEqual(front["coverage_issues"], ["watch_not_drained"])
        self.assertTrue(front["prefix_coverage_ok"])
        self.pair(2)
        self.seal(2)
        self.assertEqual(p.wait(timeout=8), 0)
        state = load(self.state)
        self.assertEqual(state["state"], "finished")
        self.assertTrue(state["drain_complete"])
        self.assertEqual(state["coverage_issues"], [])
        self.assertTrue(state["coverage_ok"])
        self.assertEqual(state["cursor"], [load(self.folder / "status.json")["watch_head"]])
        self.assertGreater(state["cursor"][0], front["cursor"][0])

    def test_snapshot_does_not_enter_sql_during_commit(self):
        import threading
        self.w.flush()
        r = Reader(self.folder)
        self.addCleanup(r.db.close)
        began = threading.Event()
        released = threading.Event()

        def writer():
            with rolling.transaction_slot(self.w.path, writer=True):
                began.set()
                time.sleep(.1)
                released.set()

        t = threading.Thread(target=writer)
        t.start()
        self.addCleanup(t.join)
        self.assertTrue(began.wait(2))
        with r.snapshot():
            self.assertTrue(released.is_set())
        self.assertFalse(r.db.in_transaction)
        with self.assertRaisesRegex(ValueError, "decode failure"):
            with r.snapshot():
                raise ValueError("decode failure")
        self.assertFalse(r.db.in_transaction)
        with rolling.transaction_slot(self.w.path, writer=True):
            self.assertTrue(released.is_set())

    def test_live_hang_restart_single_owner_and_drain(self):
        proc = self.start()
        self.until(self.state.exists)
        self.assertEqual(self.start().wait(5), 2)
        self.w.ingest(event(2, 0, 1, 100))
        self.w.ingest(event(3, 0, 1, 2_000_000_100, 2_000_000_000))
        self.w.flush()
        self.until(lambda: any(r.get("kind") == "H1" for r in self.rows()))
        self.assertEqual(self.rows()[0]["global_roots"], [5])
        self.assertEqual(self.rows()[0]["roots"], [1])
        proc.kill()
        proc.wait()
        proc = self.start()
        self.until(
            lambda: load(self.state)["restarts"] == 1 and load(self.state)["state"] == "watching"
        )
        self.assertEqual(len(self.rows()), 1)
        self.w.ingest(event(2, 1, 1, 2_000_000_200))
        self.w.ingest(event(4, 1, 1, 2_000_000_220, 20))
        self.w.ingest(event(4, 0, 1, 2_000_000_220, 2_000_000_120))
        self.seal(1)
        self.assertEqual(proc.wait(5), 0)
        self.assertTrue(load(self.state)["coverage_ok"])
        self.assertEqual(sum(r["kind"] == "H1" for r in self.rows()), 1)
        old = self.file.read_bytes()
        self.assertEqual(self.start().wait(5), 0)
        self.assertEqual(old, self.file.read_bytes())

    def test_unread_eviction_and_resync(self):
        p = self.start()
        self.until(self.state.exists)
        p.terminate()
        self.assertEqual(p.wait(5), 130)
        for op in range(1, 13):
            self.pair(op)
        self.seal(12)
        self.assertEqual(self.start().wait(5), 2)
        self.assertTrue(any(r["category"] == "coverage_gap" and not r["roots"] for r in self.rows()))
        state = load(self.state)
        self.assertFalse(state["coverage_ok"])
        self.assertEqual(state["state"], "finished")
        self.assertEqual(state["events_since_rebuild"]["complete"], 8)

    def test_active_reader_overrun(self):
        p = self.start()
        self.until(self.state.exists)
        import signal

        # Do not stop the reader in a shared file lock. This test simulates
        # analysis falling behind between snapshots, not lock-holder failure.
        with rolling.transaction_slot(self.w.path, writer=True):
            p.send_signal(signal.SIGSTOP)
            os.waitpid(p.pid, os.WUNTRACED)
        for op in range(1, 14):
            self.pair(op)
        p.send_signal(signal.SIGCONT)
        self.until(lambda: load(self.state)["resyncs"] >= 1)
        self.seal(13)
        self.assertEqual(p.wait(5), 2)
        self.assertFalse(load(self.state)["coverage_ok"])
        self.assertTrue(any(r["category"] == "coverage_gap" for r in self.rows()))

    def test_trim_already_read_is_safe(self):
        p = self.start()
        self.until(self.state.exists)
        for op in range(1, 13):
            self.pair(op)
            time.sleep(0.055)
        p.terminate()
        p.wait(5)
        self.assertEqual(load(self.state)["cursor"], [self.w.part])
        self.pair(13)
        self.seal(13)
        self.assertEqual(self.start().wait(5), 0)
        self.assertTrue(load(self.state)["baseline_rebuilt_after_trim"])
        self.assertTrue(load(self.state)["coverage_ok"])
        self.assertFalse(self.rows())

    def test_no_uncommitted_or_duplicate_input(self):
        r = Reader(self.folder)
        self.addCleanup(r.db.close)
        r.start()
        r.pos = r.batch()[0]
        self.w.db.execute("UPDATE pulse SET head=head+1")
        self.assertEqual(r.batch()[:2], (1, 1))
        self.w.db.rollback()
        self.pair(1)
        data = r.batch()
        self.assertEqual(len(data[3]), 2)
        r.pos = data[0]
        for _ in range(10):
            idle = r.batch()
            self.assertFalse(idle[2] or idle[3])
        sql = "EXPLAIN QUERY PLAN SELECT k,op,body FROM parts WHERE part>? AND part<=? ORDER BY part"
        self.assertIn("by_part", str(r.db.execute(sql, (0, 2)).fetchall()))
        self.assertFalse(r.db.in_transaction)

    def test_no_false_hang_during_catchup(self):
        self.w.ingest(event(2, 0, 1, 100))
        self.w.ingest(event(3, 0, 1, 2_000_000_100, 2_000_000_000))
        self.w.flush()
        self.w.ingest(event(2, 1, 1, 200))
        self.w.ingest(event(4, 1, 1, 300, 100))
        self.w.ingest(event(4, 0, 1, 2_000_000_200, 2_000_000_100))
        self.seal(1)
        self.assertEqual(self.start().wait(5), 0)
        self.assertFalse([r for r in self.rows() if r["kind"] == "H1"])

    def test_corrupt_block_does_not_commit_cursor(self):
        self.pair(1)
        with self.w.db:
            self.w.db.execute("UPDATE parts SET body=x'0012'")
        self.seal(1)
        self.assertEqual(self.start().wait(5), 2)
        self.assertEqual(load(self.state)["cursor"], [0])
        self.assertEqual(load(self.state)["evaluated_cursor"], [0])
        self.assertEqual(load(self.state)["read_cursor"], [self.w.part])
        self.assertEqual(load(self.state)["state"], "error")
        self.assertEqual(self.rows()[0]["category"], "coverage_gap")
        self.assertFalse(self.rows()[0]["roots"])

    def test_sealed_missing_member_is_not_a_live_hang(self):
        self.w.ingest(event(2, 0, 1, 100))
        self.w.ingest(event(3, 0, 1, 2_000_000_100, 2_000_000_000))
        self.seal(1)
        self.assertEqual(self.start().wait(5), 2)
        self.assertFalse(load(self.state)["coverage_ok"])
        self.assertTrue(any(r["category"] == "coverage_gap" for r in self.rows()))
        self.assertFalse(any(r.get("roots") for r in self.rows()))

    def test_crash_after_output_before_checkpoint(self):
        # Retain a complete but not checkpointed result and a torn last line.
        proc = self.start()
        self.until(self.state.exists)
        initial = load(self.state)
        self.w.ingest(event(2, 0, 1, 100))
        self.w.ingest(event(3, 0, 1, 2_000_000_100, 2_000_000_000))
        self.w.flush()
        self.until(lambda: any(r.get("kind") == "H1" for r in self.rows()))
        proc.kill()
        proc.wait()
        rolling.checkpoint(self.state, initial)
        with self.file.open("ab") as f:
            f.write(b'{"kind":')
        proc = self.start()
        self.until(lambda: load(self.state).get("cursor") == [2])
        proc.terminate()
        proc.wait(5)
        self.assertEqual([r["kind"] for r in self.rows()], ["H1"])

    def test_epoch_change_refused_on_each_retry(self):
        p = self.start()
        self.until(self.state.exists)
        p.terminate()
        p.wait(5)
        old = load(self.state)["epoch"]
        with self.w.db:
            self.w.db.execute("UPDATE pulse SET epoch='replacement'")
        for _ in range(2):
            self.assertEqual(self.start().wait(5), 2)
            self.assertEqual(load(self.state)["epoch"], old)
            self.assertFalse(load(self.state)["coverage_ok"])

    def test_watch_defers_trim_until_ack(self):
        self.w.protect_reader(self.run_dir, 0)
        for op in range(1, 15):
            self.pair(op)
        self.assertEqual(self.w.db.execute("SELECT count(*) FROM cuts").fetchone()[0], 0)
        self.assertGreater(self.w.blocked, 0)
        rolling.checkpoint(self.state, dict(epoch=["unrelated"], cursor=[self.w.part]))
        self.w._advance_reader(self.w.clock(), True)
        self.assertEqual(self.w.ack, 0)
        rolling.checkpoint(self.state, dict(epoch=[self.w.epoch], cursor=[self.w.part - 4]))
        self.w._advance_reader(self.w.clock(), True)
        self.pair(15)
        self.assertEqual(set(self.w.drop_through.values()), {10})
        rolling.checkpoint(self.state, dict(epoch=[self.w.epoch], cursor=[self.w.part]))
        self.w._advance_reader(self.w.clock(), True)
        self.pair(16)
        self.assertEqual(set(self.w.drop_through.values()), {12})

    def test_watch_handles_late_ack_and_seals(self):
        self.w.protect_reader(self.run_dir, 0)
        for op in range(1, 15):
            self.pair(op)
        proc = self.start()
        self.until(lambda: self.state.exists() and load(self.state)["cursor"] == [self.w.part])
        self.seal(14)
        self.assertEqual(proc.wait(5), 0)
        rep = load(self.folder / "status.json")
        self.assertEqual(rep["reader_ack"], rep["watch_head"])
        self.assertEqual(set(rep["cuts"].values()), {10})
        self.assertEqual(load(self.state)["events_since_rebuild"]["complete"], 28)
        self.assertTrue(load(self.state)["coverage_ok"])

    def test_watch_uses_budget_even_with_dead_reader(self):
        import random

        self.w.protect_reader(self.run_dir, 0)
        rng = random.Random(2026)
        for n in range(1, 5500):
            self.w.ingest(event(2, 0, n, n * 100))
            self.w.ingest(event(4, 0, n, n * 100 + 1, 1)[:296] + rng.randbytes(1792))
        self.w.flush()
        self.assertGreater(self.w.pressure, 0)
        self.assertGreater(self.w.unread_evictions, 0)
        self.assertGreater(self.w.db.execute("SELECT evicted FROM pulse").fetchone()[0], 0)
        self.assertLessEqual(self.w.path.stat().st_size, self.w.limit * 4096)

    def test_mixed_block_logical_gap(self):
        for n in range(1, 10):
            for r in (0, 1):
                self.w.ingest(event(2, r, n, n * 100))
                self.w.ingest(event(4, r, n, n * 100 + 1, 1))
        self.seal(9)
        self.assertEqual(self.start().wait(5), 2)
        self.assertFalse(load(self.state)["coverage_ok"])
        self.assertTrue("boundary" in self.rows()[0]["reason"])


class StaggeredReaders(unittest.TestCase):
    def replay(self, lagging, missing=False):
        from contextlib import ExitStack
        from dataclasses import asdict
        from unittest.mock import patch
        from ccld.analyzer.ccld_analyze import Config
        from ccld.analyzer.live import Communicator
        from follow import Journal, monitor

        class Delayed(Reader):
            pulls = 0

            def batch(self, target=None, span=None):
                self.pulls += 1
                if self.pulls > 9:
                    return super().batch(target, span)
                # Only the registration is visible while this node is late.
                end, _, meta, parts, _, drops = super().batch(
                    min(1, target) if target is not None else 1, span
                )
                return end, 1, meta, parts, False, drops

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            base = Path(tmp)
            readers = []
            for rank in (0, 1):
                folder = base / "rolling" / f"node-{rank}"
                folder.mkdir(parents=True)
                w = rolling.Window(folder / "recent.sqlite", dict(ops=128, seconds=0, mib=16))
                stack.callback(w.db.close)
                w.ingest(event(1, rank, 0, 1))
                w.flush()
                for op in range(1, 65):
                    if not (missing and rank == lagging and op == 5):
                        w.ingest(event(2, rank, op, op * 100))
                        w.ingest(event(4, rank, op, op * 100 + 2, 2))
                    if op % 4 == 0:
                        w.flush()
                w.ingest(event(8, rank, 64, 9000))
                w.finish()
                reader = (Delayed if rank == lagging else Reader)(folder)
                stack.callback(reader.db.close)
                readers.append(reader)
            config = Config(baseline_scope="signature")
            out = stack.enter_context((base / "watch.jsonl").open("a+b"))
            journal = Journal(base, out, asdict(config))
            deadline = time.monotonic() + 3
            with patch.object(Communicator, "MAX_PENDING", 16):
                rc = monitor(base, readers, journal, config, .001, lambda: time.monotonic() > deadline)
            out.flush()
            rows = [json.loads(s) for s in (base / "watch.jsonl").read_text().splitlines()]
            return rc, load(base / "watch-status.json"), rows

    def test_skew_keeps_unread_rows_durable_on_either_node(self):
        for lagging in (0, 1):
            with self.subTest(lagging=lagging):
                rc, status, rows = self.replay(lagging)
                self.assertEqual(rc, 0)
                self.assertTrue(status["coverage_ok"])
                self.assertEqual(status["cursor"], status["committed"])
                self.assertEqual(status["events_since_rebuild"]["complete"], 128)
                self.assertEqual(rows, [])

    def test_actual_missing_operation_still_reports_a_gap(self):
        rc, status, rows = self.replay(1, missing=True)
        self.assertEqual(rc, 2)
        self.assertFalse(status["coverage_ok"])
        self.assertTrue(any(r["category"] == "coverage_gap" for r in rows))
        self.assertTrue(all(not r.get("roots") for r in rows))


if __name__ == "__main__":
    unittest.main()
