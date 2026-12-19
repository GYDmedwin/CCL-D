"""CPU tests for retiring an acknowledged but unfinished member on restart."""
from contextlib import ExitStack
from dataclasses import asdict
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import follow
import rolling
from test_domain_coverage import sample, TARGET
from ccld.analyzer.ccld_analyze import Config


class RetainedCoverage(unittest.TestCase):
    def replay(self, workers, *, restart=True, legacy=False, delayed=True, tail=True):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, CCLD_WATCH_WORKERS=str(workers)))
            base = Path(tmp)
            cfg = Config(baseline_scope="signature")
            status, output = base / "watch-status.json", base / "watch.jsonl"
            folder = base / "rolling/node-0"
            folder.mkdir(parents=True)
            w = rolling.Window(folder / "recent.sqlite", dict(ops=1, seconds=0, mib=64))
            stack.callback(w.db.close)
            w.protect_reader(base, 0)
            for i in range(8):
                w.ingest(sample(1, i, 0))
            w.flush()

            def pair(i, op):
                for kind in (2, 4):
                    w.ingest(sample(kind, i, op))

            for op in range(1, 10):
                for i in range(8):
                    if op != 9 or i != 1 or not delayed:
                        pair(i, op)
                w.flush()

            def advance():
                w._advance_reader(w.clock(), True)
                self.assertEqual(w.ack, w.part)
                for i in range(8):
                    if i != 1 or not delayed:
                        pair(i, 10)
                w.flush()
                self.assertEqual(max(w.drop_through.values()), 9)
                self.assertEqual(w.unread_evictions, 0)

            def seal():
                if delayed:
                    if tail:
                        pair(1, 9)
                    pair(1, 10)
                for i in range(8):
                    w.ingest(sample(8, i, 10))
                # No trimming at close. Keep the identical test suffix.
                w.cfg["ops"] = 0
                w.watch = None
                w.finish()

            def attempt(resuming):
                with ExitStack() as resources:
                    reader = follow.Reader(folder)
                    resources.callback(reader.db.close)
                    stream = resources.enter_context(output.open("a+b"))
                    log = follow.Journal(base, stream, asdict(cfg))
                    stop = time.monotonic() + 10
                    sealed = False

                    def hook():
                        nonlocal sealed
                        self.assertLess(time.monotonic(), stop)
                        if sealed or log.rebuilding or reader.evaluated != w.part:
                            return False
                        if not resuming:
                            if restart:
                                return True
                            # Simulate the periodic ACK before the next write.
                            rolling.checkpoint(status, dict(epoch=[w.epoch], cursor=[w.part]))
                            advance()
                        seal()
                        sealed = True
                        return False

                    return follow.monitor(base, [reader], log, cfg, .001, hook)

            rc = attempt(False)
            if restart:
                self.assertEqual(rc, 130)
                first = follow.load(status)
                self.assertEqual(first["cursor"], first["committed"])
                if legacy:
                    del first["replay_frontiers"]
                    rolling.checkpoint(status, first)
                advance()
                rc = attempt(True)
            state = follow.load(status)
            self.assertEqual(state["cursor"], state["committed"])
            self.assertEqual(state["state"], "finished")
            import json
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            return rc, state, rows

    def test_delayed_peer_survives_normal_trimming_without_restart(self):
        rc, state, rows = self.replay(1, restart=False)
        self.assertEqual(rc, 0)
        self.assertTrue(state["coverage_ok"])
        self.assertEqual([(row["kind"], row["global_roots"]) for row in rows], [("H2", [1])])

    def test_unfinished_ordinal_is_not_an_acknowledged_decision(self):
        for workers in (1, 2):
            for tail in (False, True):
                with self.subTest(workers=workers, tail=tail):
                    rc, state, rows = self.replay(workers, tail=tail)
                    self.assertEqual(rc, 2)
                    self.assertFalse(state["coverage_ok"])
                    self.assertEqual(state["gapped_domains"], [TARGET])
                    self.assertEqual(len(rows), 1)
                    self.assertEqual((rows[0]["category"], rows[0]["roots"]), ("coverage_gap", []))
                    self.assertIn("unfinished analysis", rows[0]["reason"])

    def test_legacy_checkpoint_does_not_discard_late_peer_silently(self):
        for workers in (1, 2):
            with self.subTest(workers=workers):
                rc, state, rows = self.replay(workers, legacy=True)
                self.assertEqual(rc, 2)
                self.assertFalse(state["coverage_ok"])
                self.assertEqual(state["gapped_domains"], [TARGET])
                self.assertEqual(len(rows), 1)
                self.assertEqual((rows[0]["op_count"], rows[0]["roots"]), (9, []))
                self.assertIn("late source record", rows[0]["reason"])

    def test_already_resolved_ordinal_can_retire(self):
        for workers in (1, 2):
            with self.subTest(workers=workers):
                rc, state, rows = self.replay(workers, delayed=False)
                self.assertEqual(rc, 0)
                self.assertTrue(state["coverage_ok"])
                self.assertEqual([(row["kind"], row["global_roots"]) for row in rows], [("H2", [1])])

    def test_frontier_includes_pending_decode_and_completion_watermark(self):
        state = SimpleNamespace(gap=False, next_op=12, completed_by_time=[(8, 11, {}), (9, 10, {})])
        engine = SimpleNamespace(comms={TARGET: state})
        self.assertEqual(follow.replay_frontiers(engine), {TARGET: 10})
        decoder = SimpleNamespace(pending={}, fragments={(42, 0, 8, 999, 3): []})
        self.assertEqual(follow.replay_frontiers(engine, [decoder]), {TARGET: 8})

    def test_rebuild_and_error_retain_prior_frontier(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            with (base / "watch.jsonl").open("a+b") as stream:
                log = follow.Journal(base, stream, {})
                reader = SimpleNamespace(epoch="00"*16, pos=2, read_pos=2, evaluated=2)
                engine = SimpleNamespace(events={}, completed={}, replay_frontiers={TARGET: 17})
                log.save("watching", [reader], [3], engine, 0, force=True)
                for rebuilding, error in ((True, None), (False, "failed")):
                    log.rebuilding = rebuilding
                    reader.evaluated = 1
                    engine.replay_frontiers[TARGET] = 12
                    log.save("rebuilding" if rebuilding else "error", [reader], [3], engine, 0,
                             force=True, error=error)
                    state = follow.load(base / "watch-status.json")
                    self.assertEqual(state["cursor"], [2])
                    self.assertEqual(state["replay_frontiers"], {TARGET: 17})
