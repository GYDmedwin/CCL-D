"""A rolling checkpoint may cover only complete cuts across all domain owners."""
import json
import sqlite3
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import rolling
from test_domain_coverage import sample


class WorkerParity(unittest.TestCase):
    def run_cut(self, owners, damage=False, length=9, bad_part=3):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = dict(ops=0, seconds=600, mib=16)
            rolling.post(root / "job.json", dict(mode="offline", nodes=2))
            rolling.post(root / "auto.json", dict(rolling=cfg, analyzer_args=[]))
            for i in range(2):
                folder = root / f"rolling/node-{i}"
                folder.mkdir(parents=True)
                w = rolling.Window(folder / "recent.sqlite", cfg)
                try:
                    for comm in (42, 77):
                        for r in range(i*4, i*4 + 4):
                            w.ingest(sample(1, r, 0, comm))
                    for op in range(1, length+1):
                        for comm in (42, 77):
                            for kind in (2, 4):
                                for r in range(i*4, i*4 + 4):
                                    w.ingest(sample(kind, r, op, comm))
                        if length > 9 or op % 3 == 0:
                            w.flush()
                    for comm in (42, 77):
                        for r in range(i*4, i*4 + 4):
                            w.ingest(sample(8, r, length, comm))
                    w.finish()
                    if i == 1 and damage:
                        with sqlite3.connect(folder / "recent.sqlite") as db:
                            db.execute("UPDATE parts SET body=? WHERE k=? AND part=?",
                                         (b"bad block", "000000000000004d/7", bad_part))
                finally:
                    w.db.close()
            result = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).with_name("follow.py")), tmp],
                env=dict(os.environ, CCLD_WATCH_WORKERS=str(owners)), capture_output=True, text=True,
                timeout=15)
            self.assertEqual(result.returncode, 2 if damage else 0, result.stderr)
            rows = [json.loads(s) for s in (root / "watch.jsonl").read_text().splitlines()]
            return json.loads((root / "watch-status.json").read_text()), rows

    def test_silent_owner_keeps_the_cut_unacknowledged(self):
        from multiprocessing import Pipe
        from types import SimpleNamespace
        from watch_workers import collect_replies
        a, b = Pipe()
        try:
            p = SimpleNamespace(pid=77)
            b.send('ready')
            with self.assertRaisesRegex(TimeoutError, '77'):
                from concurrent.futures import Future
                import time
                collect_replies([Future()], [(a, p)], time.monotonic() + .01)
        finally:
            a.close()
            b.close()

    def test_cross_node_ownership_matches_serial(self):
        for workers in (1, 2, 3):
            state, rows = self.run_cut(workers)
            self.assertEqual(state["analysis_workers"], workers)
            self.assertTrue(state["coverage_ok"])
            self.assertEqual(state["cursor"], state["committed"])
            self.assertEqual(state["events_since_rebuild"]["complete"], 144)
            self.assertEqual([(r["kind"], r["global_roots"]) for r in rows], [("H2", [1])])

    def test_corrupt_owner_cannot_advance_checkpoint(self):
        state, rows = self.run_cut(2, damage=True)
        self.assertNotEqual(state["cursor"], state["committed"])
        self.assertFalse(state["coverage_ok"])
        self.assertEqual(state["state"], "error")
        self.assertTrue(rows)
        self.assertTrue(all(r["category"] == "coverage_gap" for r in rows))
