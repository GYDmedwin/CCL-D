"""Exercise worker lending with native rolling blocks and real owner processes."""
import contextlib
import dataclasses
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

import follow
import rolling
import wide_decode
from test_follow import Event, event
from ccld.analyzer.ccld_analyze import Config
from ccld.tools.decode_async_wait import WaitDecoder
from ccld.tools.decode_ccld_binary import WAIT_CHANNEL_FIELDS


NODES, WORLD = 4, 32
SPLIT = 8  # First member of the first source assigned to the idle process.
SNAPSHOTS = follow.READ_PARTS - 1


def record(kind, rank, op, tick=0):
    stamp = 1_000_000_000 + op * 1_000_000 + tick * 1_000
    e = Event.from_buffer_copy(event(kind, rank, op, stamp, tick * 1_000))
    e.nranks = WORLD
    if kind == 1:
        e.protocol = str((rank + 7) % WORLD).encode()
        e.datatype = str(WORLD).encode()
    elif kind in (2, 3, 4):
        if rank == SPLIT and op == 1:
            e.count //= 2
            e.bytes //= 2
        if kind != 2:
            e.reason = b'ring_wait_v1'
    return bytes(e)


def pair(rank, op, tick):
    kind = 3 if tick <= SNAPSHOTS else 4
    progress = record(kind, rank, op, tick)
    w = Event.from_buffer_copy(progress)
    w.type, w.reserved = 7, kind
    raw = bytearray(w)
    WAIT_CHANNEL_FIELDS.pack_into(raw, Event.channels.offset, 0, (rank - 1) % WORLD,
                                  5 * tick, 3 * tick, (rank + 1) % WORLD)
    return bytes(raw), progress


class WideDecode(unittest.TestCase):
    def archive(self, split=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.folders = [self.base / 'rolling' / f'node-{i}' for i in range(NODES)]
        for i, folder in enumerate(self.folders):
            folder.mkdir(parents=True)
            w = rolling.Window(folder / 'recent.sqlite', dict(ops=0, seconds=600, mib=16))
            self.addCleanup(w.db.close)
            ranks = range(8 * i, 8 * (i + 1))
            for rank in ranks:
                w.ingest(record(1, rank, 0))
            w.flush()
            for op in (1, 2):
                for rank in ranks:
                    w.ingest(record(2, rank, op))
                w.flush()
                for tick in range(1, SNAPSHOTS + 2):
                    delayed = None
                    for rank in ranks:
                        wait, progress = pair(rank, op, tick)
                        w.ingest(wait)
                        if split and (rank, op, tick) == (SPLIT, 1, SNAPSHOTS):
                            delayed = progress
                        else:
                            w.ingest(progress)
                    w.flush()
                    # A native wait and its progress record may straddle the
                    # checkpoint. Leave all other sources available for lending.
                    if delayed:
                        w.ingest(delayed)
            for rank in ranks:
                w.ingest(record(8, rank, 3))
            w.finish()

    def replay(self, expected_rc, stop=False):
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, CCLD_WATCH_WORKERS='2'))
            readers = [follow.Reader(folder) for folder in self.folders]
            for reader in readers:
                stack.callback(reader.db.close)
            cfg = Config(baseline_scope='signature')
            out = self.base / 'watch.jsonl'
            stream = stack.enter_context(out.open('a+b'))
            journal = follow.Journal(self.base, stream, dataclasses.asdict(cfg))
            rc = follow.monitor(self.base, readers, journal, cfg, .01,
                                lambda: stop and readers[0].evaluated > 0)
        status = follow.load(self.base / 'watch-status.json')
        self.assertEqual(rc, expected_rc, status.get('error'))
        self.assertEqual(status['cursor'], [
            rolling.read_ack(self.base / 'watch.ack', i, r.epoch) for i, r in enumerate(readers)])
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        if rc == 0:
            self.assertTrue(status['coverage_ok'])
            self.assertEqual(status['cursor'], status['committed'])
            self.assertEqual(status['events_since_rebuild'], {
                'comm_init': WORLD, 'entered': WORLD * 2, 'snapshot': WORLD * 2 * SNAPSHOTS,
                'complete': WORLD * 2, 'comm_end': WORLD})
            self.assertEqual(status['records_this_process'], WORLD * (2 + 2 * (3 + 2 * SNAPSHOTS)))
            self.assertEqual([(r['kind'], r['op_count'], r['roots'], r['global_roots']) for r in rows],
                             [('H2', 1, [SPLIT], [SPLIT + 7])])
        else:
            self.assertFalse(any(r['kind'] == 'H2' for r in rows))
        return status

    def test_helper_delivers_complete_events_only_once(self):
        self.archive()
        status = self.replay(0)
        load = status['analysis_load']
        self.assertGreater(load['assisted_records'], 0)
        self.assertGreater(load['assisted_cuts'], 0)
        self.assertEqual(load['local_replay_chunks'], 0)
        self.assertEqual(sum(load['records']), status['records_this_process'])

    def test_half_pair_replayed_locally_even_after_restart(self):
        self.archive(split=True)
        status = self.replay(130, stop=True)
        self.assertEqual(status['cursor'], [1 + follow.READ_PARTS] * NODES)
        self.assertGreater(status['analysis_load']['local_replay_chunks'], 0)
        status = self.replay(0)
        self.assertEqual(status['restarts'], 1)
        self.assertGreaterEqual(status['analysis_load']['local_replay_chunks'], 2)

    def test_corrupt_helper_payload_never_acknowledged(self):
        self.archive()
        with contextlib.closing(sqlite3.connect(self.folders[1] / 'recent.sqlite')) as db, db:
            changed = db.execute('UPDATE parts SET body=? WHERE part=? AND k=?',
                                 (b'corrupt', 2 + follow.READ_PARTS, rolling.tag_for(42, SPLIT)))
            self.assertEqual(changed.rowcount, 1)
        status = self.replay(2)
        self.assertFalse(status['coverage_ok'])
        self.assertEqual(status['state'], 'error')
        self.assertLessEqual(max(status['cursor']), 1 + follow.READ_PARTS)

    def test_misordered_reply_never_reaches_attribution(self):
        for identity in ((6, 0, 0, 1), (7, 1, 0, 1), (7, 0, 1, 2),
                         (7, 0, 0, 0), (7, 0, 0, 3)):
            with self.subTest(identity=identity):
                engine, lane = Mock(), Mock()
                lane.recv.return_value = (*identity, 1, [{'event': 'complete'}])
                with self.assertRaisesRegex(ValueError, 'Out-of-order'):
                    wide_decode.merge(engine, [WaitDecoder(True)], [([], [None, None])],
                                      {}, {}, [lane], 7, {0: 0})
                engine.add.assert_not_called()
