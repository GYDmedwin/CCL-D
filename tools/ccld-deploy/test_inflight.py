"""Independent workers can overlap only inside the certified reorder budget."""
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
import os
import struct
import time
from types import SimpleNamespace
import unittest

import watch_workers as ww
from test_watch_workers import WorkerParity as _Parity


def stalled_peer(peer, partial):
    try:
        if partial:
            peer.recv()
            # A readable prefix does not imply a complete reply.
            os.write(peer.fileno(), struct.pack("!i", 50000) + b"x")
        time.sleep(15)
    finally:
        peer.close()


class InFlight(unittest.TestCase):
    def test_pressure_boundary(self):
        state = SimpleNamespace(MAX_PENDING=20, gap=False, next_op=100, pending={1, 2},
                                completed_by_time=[None])
        engine = SimpleNamespace(comms={"2a": state})
        # At most six more distinct ordinals may fit below the pressure level.
        self.assertEqual(ww.credits(engine), {42: 105})
        state.completed_by_time *= 8
        self.assertIn(-1, ww.credits(engine))

    def test_data_and_control_boundaries(self):
        from unittest.mock import patch
        pool = ww.Workers.__new__(ww.Workers)
        pool.count = pool.nodes = 1
        pool.placement = ww.Placement(1)
        pool.links = [(None, None)]
        pool.activity = [0.]
        pool.lanes = [SimpleNamespace(submit=lambda *x: None)]
        pool.peak = pool.overlapped = 0
        pool.credits = {42: 105}
        pool.paused = set()
        def attempt(top, init=False, partial=False, already=0, queued=0):
            pool.pending = [None]*already
            pool.queued_bytes = queued
            part = ('000000000000002a/0', top, b'blob')
            with patch.object(pool.placement, "route", return_value=[[(42,(1,b'x'))] if init else []]):
                pool.placement.owner[42] = 0
                return pool.submit([(2, 30, (), [part], False, 0)], {}, partial,
                                   set(), False, (), advance=True)
        self.assertTrue(attempt(105))
        self.assertFalse(attempt(106))
        self.assertFalse(attempt(105, init=True))
        self.assertFalse(attempt(105, partial=True))
        self.assertFalse(attempt(105, already=pool.MAX_CUTS-1))
        self.assertFalse(attempt(105, queued=pool.MAX_QUEUED-2))
        pool.paused.add(0)
        self.assertFalse(attempt(101))

    def test_timeout_includes_blocked_writer_and_incomplete_frame(self):
        ctx = get_context("spawn")
        for partial in (False, True):
            with self.subTest(partial=partial):
                host, peer = ctx.Pipe()
                p = ctx.Process(target=stalled_peer, args=(peer, partial))
                p.start()
                peer.close()
                pool = ww.Workers.__new__(ww.Workers)
                pool.links = [(host,p)]
                pool.activity = [0.]
                pool.lanes = [ThreadPoolExecutor(max_workers=1)]
                try:
                    data = b'x' if partial else bytes(4 * 1024 * 1024)
                    task = pool.lanes[0].submit(ww.exchange, host, data, pool.activity, 0)
                    pool.pending = [([task], time.monotonic()+.3, {}, False, False)]
                    with self.assertRaises(TimeoutError):
                        pool.drain(None,None)
                finally:
                    pool.close()
                self.assertFalse(p.is_alive())

    run_cut = _Parity.run_cut

    def test_multicut_equivalence_and_late_error(self):
        with self.subTest('many cuts'):
            serial, origin = self.run_cut(1, length=58)
            state, rows = self.run_cut(3, length=58)
            self.assertGreater(state['analysis_load']['peak_inflight'], 1)
            self.assertLessEqual(state['analysis_load']['peak_inflight'], ww.Workers.MAX_CUTS)
            for key in ('cursor', 'coverage_ok', 'events_since_rebuild', 'completed_since_rebuild'):
                self.assertEqual(serial[key],state[key])
            verdict = lambda r: (r['kind'],r['comm_hash'],r['op_count'],r['global_roots'])
            self.assertTrue(origin)
            self.assertEqual(list(map(verdict, origin)),list(map(verdict, rows)))
        with self.subTest('second transfer fails'):
            state, rows = self.run_cut(3, damage=True, length=58, bad_part=15)
            self.assertFalse(state['coverage_ok'])
            self.assertEqual(state['state'],'error')
            self.assertLess(max(state['cursor']), 7)
            self.assertEqual([r['category'] for r in rows], ['coverage_gap'])

del _Parity
