"""Sealed replay integrity, concurrency, and snapshot ownership."""
import contextlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import rolling
from test_follow import Event, event


class SealedReplayReaders(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"
        self.root.mkdir(mode=0o700)
        self.cfg = dict(ops=0, seconds=600, mib=16)
        rolling.post(self.root / "job.json", dict(mode="offline", nodes=2))
        rolling.post(self.root / "auto.json", dict(rolling=self.cfg))
        for i in range(2):
            self.seal(i)

    def seal(self, i):
        node = self.root / "rolling" / f"node-{i}"
        node.mkdir(parents=True)
        w = rolling.Window(node / "recent.sqlite", self.cfg)
        for kind in (1, 2, 4, 8):
            e = Event.from_buffer_copy(event(kind, i % 2, int(kind != 1), kind * 100, 200 if kind == 4 else 0))
            e.hash += i // 2
            w.ingest(bytes(e))
        rolling.post(node / "status.json", w.finish())

    def read(self, n=2, **kw):
        with contextlib.ExitStack() as stack:
            dbs, cuts, world, reports = rolling.readers(self.root, n, stack, **kw)
            self.assertTrue(all(db.in_transaction for db in dbs))
            seals = [db.execute("SELECT epoch,head,sealed FROM pulse").fetchone() for db in dbs]
            rows = [list(rolling.stream(db, c, cuts)) for c in sorted(world) for db in dbs]
            return dict(cuts), world, reports, seals, rows

    @unittest.skipUnless(sqlite3.threadsafety, "single-thread SQLite")
    def test_order_and_connection_handoff(self):
        for i in range(2, 10):
            self.seal(i)
        baseline = self.read(10)
        first = threading.Barrier(2, timeout=5)
        lock = threading.Lock()
        checked = {}
        original = sqlite3.connect

        class Probe(sqlite3.Connection):
            def execute(self, sql, *args):
                if sql == "PRAGMA quick_check":
                    with lock:
                        checked[self] = [threading.get_ident()]
                        sync = len(checked) <= 2
                    if sync:
                        first.wait()
                if sql == "SELECT count(*) FROM parts" or "FROM pulse" in sql:
                    checked[self].append((threading.get_ident(), self.in_transaction))
                return super().execute(sql, *args)

        with mock.patch.object(rolling.sqlite3, "connect", lambda *a, **k: original(*a, factory=Probe, **k)), \
                mock.patch.object(rolling, "ThreadPoolExecutor", wraps=rolling.ThreadPoolExecutor) as pool:
            self.assertEqual(self.read(10, workers=100), baseline)
            self.assertEqual(pool.call_args.kwargs["max_workers"], 8)
        self.assertEqual(len(checked), 10)
        for db, (worker, count, manifest, seal) in checked.items():
            self.assertNotEqual(worker, threading.get_ident())
            self.assertEqual(count, (worker, True))
            self.assertEqual(manifest, (threading.get_ident(), True))
            self.assertEqual(seal, manifest)
            with self.assertRaises(sqlite3.ProgrammingError):
                db.execute("SELECT 1")

    def test_first_error_and_no_open_transactions(self):
        cfg = self.root / "rolling/node-0/status.json"
        info = json.loads(cfg.read_text())
        info["parts"] += 1
        rolling.post(cfg, info)
        (self.root / "rolling/node-1/status.json").unlink()
        original = sqlite3.connect
        connections = []

        def connect(*a, **kw):
            db = original(*a, **kw)
            connections.append(db)
            return db

        with mock.patch.object(rolling.sqlite3, "connect", connect):
            for workers in (1, 8):
                with contextlib.ExitStack() as stack:
                    with self.assertRaisesRegex(ValueError, "Segment count changed"):
                        rolling.readers(self.root, 2, stack, workers=workers)
                    for db in connections:
                        with self.assertRaises(sqlite3.ProgrammingError):
                            db.execute("SELECT 1")

    def test_default_and_single_thread_sqlite_stay_serial(self):
        with mock.patch.object(rolling, "ThreadPoolExecutor", side_effect=AssertionError):
            baseline = self.read()
            with mock.patch.object(rolling.sqlite3, "threadsafety", 0):
                self.assertEqual(self.read(workers=8), baseline)

    def test_two_node_cli(self):
        out = self.root.parent / "result"
        cmd = [sys.executable, "-B", str(Path(__file__).with_name("follow.py")),
               str(self.root), "--replay-to", str(out)]
        res = subprocess.run(cmd, env=dict(os.environ, CCLD_WATCH_WORKERS="1"),
                             capture_output=True, timeout=20)
        self.assertEqual(res.returncode, 0, res.stderr)
        state = json.loads((out / "watch-status.json").read_text())
        self.assertTrue(state["coverage_ok"])
        self.assertEqual(state["committed"], state["cursor"])
        self.assertEqual(state["events_since_rebuild"]["complete"], 2)
