"""Clock observations follow the same SQLite cut as their training events."""
from dataclasses import asdict
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import follow
import rolling
import rolling_clock
import watch_workers
from test_follow import Event, event
from ccld.analyzer.ccld_analyze import Config


class HistorySpy:
    def __init__(self, bindings):
        self.bindings = tuple(bindings)
        self.cuts = []

    def extend(self, deltas):
        self.cuts.append(tuple(tuple(values) for values in deltas))

    def local_host(self, source, host):
        return host

    def status(self):
        return {"cuts": self.cuts}


class FollowClocks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def reader(self, rank, clock=False):
        folder = self.base / "rolling" / f"node-{rank}"
        folder.mkdir(parents=True)
        w = rolling.Window(folder / "recent.sqlite", dict(ops=32, seconds=0, mib=16))
        self.addCleanup(w.db.close)
        record = Event.from_buffer_copy(event(1, rank, 0, 1))
        if clock:
            host = f"h{rank}"
            record.host = host.encode()
            # Sample locally in each committed transaction, no network.
            sensor = SimpleNamespace(take_verified=lambda: [tuple(10 * w.part + i for i in range(1, 6))])
            with patch("socket.gethostname", return_value=host):
                w.clock_log = rolling_clock.Log(w, rank, dict(session="a" * 32), sensor)
        w.ingest(bytes(record))
        w.flush()
        for op in range(1, 4):
            w.ingest(event(2, rank, op, 100 * op))
            w.ingest(event(4, rank, op, 100 * op + 2, 2))
            w.flush()
        w.ingest(event(8, rank, 3, 500))
        w.finish()
        r = follow.Reader(folder)
        self.addCleanup(r.db.close)
        return r

    def delta(self, db, start, end):
        self.assertTrue(db.in_transaction)
        return tuple(range(start + 1, end + 1))

    def test_only_admitted_payloads_are_read(self):
        r = self.reader(0)
        r.start()
        reads = []
        # SQLite expands the original bound parameters in trace callbacks.
        r.db.set_trace_callback(lambda q: reads.append(q) if "op,body FROM parts" in q else None)
        r.pos = r.batch(span=1)[0]
        self.assertEqual(r.pos, 2)
        self.assertEqual(len(reads), 1)
        self.assertIn("part<=2 ", reads[0])
        r.pos = r.batch(span=1)[0]
        self.assertEqual(r.pos, 3)
        self.assertIn("part>2 AND part<=3 ", reads[-1])

    def test_span_limit_pause_and_resume(self):
        r = self.reader(0)
        with patch.object(rolling_clock, "binding", return_value=("node0",)), \
                patch.object(rolling_clock, "read_delta", self.delta):
            r.start()
            r.pos = r.batch(span=1)[0]
            self.assertEqual((r.pos, r.clock_delta), (2, (1, 2)))
            r.batch(target=r.pos)
            self.assertEqual(r.clock_delta, ())
            r.pos = r.batch(target=4)[0]
            self.assertEqual(r.clock_delta, (3, 4))
            r.pos = r.batch()[0]
            self.assertEqual(r.clock_delta, (5,))
            r.batch()
            self.assertEqual(r.clock_delta, ())

    def test_rebuild_does_not_import_future_observations(self):
        readers = [self.reader(i) for i in range(2)]
        cfg = Config(baseline_scope="signature")
        rolling.checkpoint(self.base / "watch-status.json", dict(cursor=[2, 3]))
        with (self.base / "watch.jsonl").open("a+b") as out, \
                patch.dict(os.environ, CCLD_WATCH_WORKERS="1"), \
                patch.object(rolling_clock, "binding", side_effect=[("a",), ("b",)]), \
                patch.object(rolling_clock, "read_delta", self.delta), \
                patch.object(rolling_clock, "History", HistorySpy):
            journal = follow.Journal(self.base, out, asdict(cfg))
            rc = follow.monitor(self.base, readers, journal, cfg, .001, lambda: False)
        self.assertEqual(rc, 0)
        state = follow.load(self.base / "watch-status.json")
        self.assertEqual(state["clock_evidence"]["cuts"],
                         [[[1, 2], [1, 2, 3]], [[3, 4, 5], [4, 5]]])
        self.assertEqual(state["cursor"], [5, 5])

    def test_worker_updates_all_node_clocks_before_first_consume(self):
        observed = []

        def record(engine, *args):
            observed.append(tuple(engine.clocks.cuts))
            return 0

        blocks = [((), ()), ((), ())]
        first, second = ((1,), (2,)), ((), (3,))
        work = iter([(blocks, (), False, set(), False, d) for d in (first, second)] + [None])
        replies = []
        pipe = SimpleNamespace(recv=lambda: next(work), send=replies.append, close=lambda: None)
        with patch.object(rolling_clock, "History", HistorySpy), patch.object(follow, "consume", record):
            watch_workers._owner(pipe, Config(), 2, {}, {}, (("a",), ("b",)))
        self.assertEqual([r[0] for r in replies], [None, None])
        self.assertEqual(observed, [(first,), (first,), (first, second), (first, second)])

    def test_unbound_keeps_live_defaults(self):
        default = object()
        engine = SimpleNamespace(clocks=default)
        self.assertIsNone(watch_workers.attach_clocks(engine, (None, None)))
        self.assertIs(engine.clocks, default)

    def test_counters_across_workers_are_cumulative_and_not_double_counted(self):
        sent = []
        pool = watch_workers.Workers.__new__(watch_workers.Workers)
        pool.nodes = pool.count = 2
        pool.activity = [0., 0.]
        pool.placement = watch_workers.Placement(2)
        pool.lanes = [SimpleNamespace(submit=lambda fn, pipe, req, activity, idx: sent.append(req))]*2
        pool.pending, pool.paused, pool.credits = [], set(), {}
        pool.queued_bytes = pool.peak = pool.overlapped = 0
        pool.assisted = pool.assisted_cuts = pool.fallback_chunks = 0
        pool.links = [(SimpleNamespace(send=sent.append), None) for _ in range(2)]
        engine = SimpleNamespace(clocks=SimpleNamespace(), events={}, completed={})
        replies = [(None, (), 0, {}, {}, {}, (set(), set()), False,
                    dict(hits=3*i, misses=2*i, conflicts=i), (0,0,()), {}, 0, 0) for i in (1, 2)]
        with patch.object(watch_workers, "collect_replies", return_value=replies):
            for delta in (((1,), (2,)), ((), ())):
                pool.cut([(0, 0, (), (), False, 0)] * 2, {}, False, set(), False, None, engine, delta)
                self.assertEqual([s[-1] for s in sent[-2:]], [delta, delta])
                self.assertEqual(vars(engine.clocks), dict(hits=9, misses=6, conflicts=3))
                self.assertEqual(engine.analysis_load['assisted_records'], 0)

    def test_bound_sqlite_worker_rebuild_matches_reader(self):
        readers = [self.reader(i, clock=True) for i in range(2)]
        cfg = Config(baseline_scope="signature", ring_wait_phases=True)
        rolling.checkpoint(self.base / "watch-status.json", dict(cursor=[2, 3]))
        with (self.base / "watch.jsonl").open("a+b") as out, \
                patch.dict(os.environ, CCLD_WATCH_WORKERS="2"):
            journal = follow.Journal(self.base, out, asdict(cfg))
            rc = follow.monitor(self.base, readers, journal, cfg, .001, lambda: False)
        self.assertEqual(rc, 0)
        state = follow.load(self.base / "watch-status.json")
        self.assertEqual(state["analysis_workers"], 2)
        self.assertEqual(state["cursor"], [5, 5])
        clocks = rolling_clock.load_history([r.db for r in readers])
        self.assertEqual(state["clock_evidence"], clocks.status())
        self.assertEqual(state["clock_evidence"]["retained"], 10)
        self.assertFalse(state["clock_evidence"]["invalid"])
