"""Node-wide rolling budget tests independent of any model or rank layout."""
import json
import os
from pathlib import Path
import random
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import rolling
from follow import Journal, Overrun, Reader


def frame(kind, op, comm=42, payload=None):
    raw = bytearray(rolling.SIZE)
    rolling.HEAD.pack_into(raw, 0, 0x444C4343, 1, kind, comm, op, 1000 + op, 0, 2)
    if payload is not None:
        raw[296:] = payload
    return bytes(raw)


class RetentionBudget(unittest.TestCase):

    def test_commit_timer_excludes_prior_storage_wait(self):
        w = self.window()
        w.ingest(frame(1, 0))
        w.ingest(frame(2, 1))
        def latency(sql):
            if sql == 'COMMIT':
                self.sec += 2
        w.db.set_trace_callback(latency)
        w.flush()
        self.assertEqual(w.max_flush_ns, 2_000_000_000)
        self.assertEqual(w.last, w.clock())
        w.ingest(frame(4, 1))
        w.ingest(frame(8, 1))
        self.assertEqual(w.finish()['received'], 4)

    def test_catchup_uses_real_debt_and_respects_small_store(self):
        b = rolling.BATCH
        target = rolling._commit_target
        self.assertEqual(target(24, 60*b, b, b), 16*b)
        self.assertEqual(target(24, 60*b, 2*b, 20*b), 22*b)
        self.assertEqual(target(24, 60*b, 21*b, b), 22*b)
        self.assertEqual(target(24, 60*b, b, 128*b), 60*b)
        self.assertEqual(target(24, 256*b, b, 128*b), 64*b)
        self.assertEqual(target(24, 101, 1, 128*b), 101)
        self.assertEqual(target(1, 60*b, 0, 0), rolling.COMMIT_RECORDS)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.folder = self.base / 'rolling/node-0'
        self.folder.mkdir(parents=True)
        self.sec = 0

    def window(self, *, seconds=600, protect=False):
        w = rolling.Window(self.folder / 'recent.sqlite',
                           dict(ops=0, seconds=seconds, mib=8),
                           lambda: self.sec * 10**9)
        self.addCleanup(w.db.close)
        if protect:
            w.protect_reader(self.base, 0)
        return w

    def ack(self, w, pos):
        rolling.checkpoint(self.base / 'watch-status.json',
                     dict(epoch=[w.epoch], cursor=[pos], read_cursor=[w.part],
                          evaluated_cursor=[w.part], committed=[w.part]))
        w._advance_reader(w.clock(), True)

    def pair(self, w, op, comm=42):
        w.ingest(frame(2, op, comm))
        w.ingest(frame(4, op, comm))
        w.flush()

    def test_compact_hint_never_hides_late_nonzero_bytes(self):
        for kind in (2, 3, 4, 7, 10, 15):
            for end in (72, 512, 73, rolling.SIZE, 256, 257, 72, 1741):
                raw = bytearray(frame(kind, 4))
                raw[end-1] = 129
                raw = bytes(raw)
                trimmed = raw.rstrip(b"\0")
                self.assertEqual(rolling.compact(raw), rolling.LENGTH.pack(len(trimmed)) + trimmed)

    def test_pack_ahead_preserves_order_and_every_payload(self):
        w = self.window()
        expected = {c: [] for c in (42, 62)}
        def receive(emit):
            for c in expected:
                emit(frame(1, 0, c))
            for n in range(1, 1252):
                for c in expected:
                    for kind in (2, 4):
                        payload = bytearray(rolling.SIZE - 296)
                        payload[(n * c + kind) % len(payload)] = 99
                        raw = frame(kind, n, c, payload)
                        expected[c].append(raw)
                        emit(raw)
            for c in expected:
                emit(frame(8, n, c))
        rolling.drain(w, receive)
        w.flush()
        for c, ref in expected.items():
            rows = w.db.execute("SELECT body FROM parts WHERE k=? ORDER BY part",
                                (rolling.tag_for(c, 0),))
            self.assertEqual([rec for (body,) in rows for rec in rolling.unpack(body)], ref)
        self.assertEqual(w.count, 5008)

    def test_interrupted_writer_is_visible_without_directory_marker(self):
        self.folder.rmdir()
        (self.base / "auto.json").write_text("{}")
        with patch.object(rolling, "settings", return_value=dict(ops=0, seconds=600, mib=8)), \
             patch.object(rolling.signal, "signal"), \
             patch.object(rolling, "drain", side_effect=ValueError("injected failure")):
            with self.assertRaisesRegex(ValueError, "injected failure"):
                rolling.serve(self.base, 0, self.base / "collector.sock")
        reader = Reader(self.folder)
        self.addCleanup(reader.close)
        self.assertFalse(reader.failed.exists())
        self.assertEqual(reader.db.execute("SELECT sealed FROM pulse").fetchone(), (0,))
        with self.assertRaisesRegex(ValueError, "Node collector stopped unexpectedly"):
            reader.start()

    def test_ack_inode_is_stable_and_slots_bind_index_and_epoch(self):
        path = self.base / 'watch-status.json'
        hint = self.base / 'watch.ack'
        epochs = ['11' * 16, '22' * 16, '33' * 16]
        rolling.checkpoint(path, dict(epoch=epochs, cursor=[1, 2, 3]))
        # Keep the original open descriptor, so inode reuse cannot mask a rename.
        with hint.open('rb') as original:
            rolling.checkpoint(path, dict(epoch=epochs, cursor=[4, 5, 6]))
            self.assertTrue(os.path.samestat(os.fstat(original.fileno()), hint.stat()))
            self.assertEqual(os.pread(original.fileno(), rolling._SLOT, rolling._SLOT),
                             rolling._slot(epochs[1], 1, 5))
        self.assertEqual([rolling.read_ack(hint, i, e) for i, e in enumerate(epochs)], [4, 5, 6])
        self.assertEqual(rolling.read_ack(hint, 1, '44' * 16), 0)
        self.assertEqual(rolling.read_ack(hint, 3, epochs[0]), 0)
        # An otherwise valid record copied into a different slot is invalid.
        with hint.open('r+b') as fd:
            os.pwrite(fd.fileno(), rolling._slot(epochs[1], 0, 50), rolling._SLOT)
        self.assertEqual(rolling.read_ack(hint, 1, epochs[1]), 0)
        self.assertEqual(rolling.read_ack(hint, 2, epochs[2]), 6)

    def test_torn_ack_advances_only_unaffected_slots(self):
        w = self.window()
        w.protect_reader(self.base, 1)
        w.ingest(frame(1, 0))
        for op in range(1, 6):
            self.pair(w, op)
        path = self.base / 'watch-status.json'
        hint = self.base / 'watch.ack'
        epochs = ['11' * 16, w.epoch, '33' * 16]
        rolling.checkpoint(path, dict(epoch=epochs, cursor=[1, 1, 1]))
        w._advance_reader(w.clock(), True)
        self.assertEqual(w.ack, 1)
        native_write = os.pwrite

        def short_write(fd, payload, offset):
            # The first slot was written, the second has new fields and an
            # old checksum, and the third is still a valid older checkpoint.
            return native_write(fd, payload[:rolling._SLOT + rolling._ACK.size], offset)

        with patch.object(rolling.os, 'pwrite', side_effect=short_write):
            rolling.checkpoint(path, dict(epoch=epochs, cursor=[4, 4, 4]))
        self.assertEqual([rolling.read_ack(hint, i, e) for i, e in enumerate(epochs)], [4, 0, 1])
        w._advance_reader(w.clock(), True)
        self.assertEqual(w.ack, 1)
        with hint.open('r+b') as fd:
            fd.truncate(rolling._SLOT + 8)
        self.assertEqual(rolling.read_ack(hint, 1, w.epoch), 0)
        self.assertEqual(rolling.read_ack(hint, 2, epochs[2]), 0)
        rolling.checkpoint(path, dict(epoch=epochs, cursor=[5, 5, 5]))
        w._advance_reader(w.clock(), True)
        self.assertEqual(w.ack, 5)

    def test_corrupt_stale_or_out_of_range_slot_does_not_release_evidence(self):
        w = self.window(protect=True)
        w.ingest(frame(1, 0))
        for op in range(1, 8):
            self.pair(w, op)
        hint = self.base / 'watch.ack'
        self.ack(w, 1)
        pinned = dict(w.pinned)
        slot = rolling._slot(w.epoch, 0, 6)
        damaged = slot[:-1] + bytes([slot[-1] ^ 1])
        stale_epoch = ('00' if w.epoch[:2] != '00' else 'ff') + w.epoch[2:]
        for payload in (damaged, slot[:rolling._ACK.size], rolling._slot(stale_epoch, 0, 6),
                        rolling._slot(w.epoch, 1, 6), rolling._slot(w.epoch, 0, 0),
                        rolling._slot(w.epoch, 0, w.part + 1)):
            hint.write_bytes(payload)
            w._advance_reader(w.clock(), True)
            self.assertEqual(w.ack, 1)
            self.assertEqual(w.pinned, pinned)
        self.ack(w, 6)
        self.assertEqual(w.ack, 6)

    def test_failed_output_or_checkpoint_publication_keeps_previous_ack(self):
        w = self.window(protect=True)
        w.ingest(frame(1, 0))
        self.pair(w, 1)
        self.pair(w, 2)
        path = self.base / 'watch-status.json'
        reader = SimpleNamespace(epoch=w.epoch, read_pos=1, evaluated=1, pos=1)
        engine = SimpleNamespace(events={}, completed={})
        with (self.base / 'watch.jsonl').open('w+b') as stream:
            journal = Journal(self.base, stream, {})
            journal.save('watching', [reader], [2], engine, 1, force=True)
            w._advance_reader(w.clock(), True)
            self.assertEqual(w.ack, 1)
            reader.read_pos = reader.evaluated = reader.pos = 2
            journal.emit(dict(category='slow', kind='detected', roots=[]))
            for call in ('fsync', 'replace'):
                with patch.object(os, call, side_effect=OSError('publication failed')):
                    with self.assertRaisesRegex(OSError, 'publication failed'):
                        journal.save('watching', [reader], [2], engine, 2, force=True)
                self.assertEqual(json.loads(path.read_text())['cursor'], [1])
                self.assertEqual(rolling.read_ack(self.base / 'watch.ack', 0, w.epoch), 1)
            journal.save('error', [reader], [2], engine, 2, force=True, error='failed evaluation')
            self.assertEqual(json.loads(path.read_text())['cursor'], [1])
            self.assertEqual(rolling.read_ack(self.base / 'watch.ack', 0, w.epoch), 1)
            # A hint write failure can delay reclamation, never advance it via
            # a fallback to the frequently renamed status file.
            with patch.object(rolling.os, 'pwrite', side_effect=OSError('hint unavailable')):
                journal.save('watching', [reader], [2], engine, 2, force=True)
            self.assertEqual(json.loads(path.read_text())['cursor'], [2])
            w._advance_reader(w.clock(), True)
            self.assertEqual(w.ack, 1)
            journal.save('watching', [reader], [2], engine, 2, force=True)
            w._advance_reader(w.clock(), True)
            self.assertEqual(w.ack, 2)

    def test_blocked_shared_ack_read_does_not_block_sqlite_writer(self):
        w = self.window(seconds=1)
        entered, release, returned = threading.Event(), threading.Event(), threading.Event()
        caller = threading.get_ident()
        calls = []
        read = rolling.read_ack

        def stalled(*args):
            calls.append(threading.get_ident())
            if calls[-1] == caller:
                self.fail('collector attempted a blocking shared ACK read')
            entered.set()
            release.wait(5)
            result = read(*args)
            returned.set()
            return result

        with patch.object(rolling, 'read_ack', side_effect=stalled):
            w.protect_reader(self.base, 0, background=True)
            try:
                self.assertTrue(entered.wait(2))
                w.ingest(frame(1, 0))
                for op in range(1, 12):
                    self.sec += 1
                    self.pair(w, op)
                self.assertEqual(w.db.execute('SELECT head FROM pulse').fetchone(), (11,))
                self.assertEqual(w.ack, 0)
                self.assertEqual(w.db.execute('SELECT count(*) FROM cuts').fetchone(), (0,))
                self.assertEqual(calls, [w.poller.thread.ident])
                self.assertFalse(returned.is_set())
                rolling.checkpoint(self.base / 'watch-status.json',
                                   dict(epoch=[w.epoch], cursor=[w.part]))
                release.set()
                self.assertTrue(returned.wait(2))
                deadline = time.monotonic() + 2
                while w.poller.latest != w.part and time.monotonic() < deadline:
                    time.sleep(.01)
                w._advance_reader(w.clock(), True)
                self.assertEqual(w.ack, 11)
                self.sec += 2
                self.pair(w, 12)
                self.assertEqual(w.drop_through[rolling.tag_for(42, 0)], 11)
            finally:
                release.set()
                w.poller.close()
            self.assertFalse(w.poller.thread.is_alive())

    def test_poller_shutdown_never_joins_a_stuck_reader_indefinitely(self):
        entered, release, closed = threading.Event(), threading.Event(), threading.Event()

        def stalled(*args):
            entered.set()
            release.wait(5)
            return 0

        with patch.object(rolling, 'read_ack', side_effect=stalled):
            poller = rolling.AckPoller(self.base / 'watch.ack', 0, '00' * 16)
            closer = threading.Thread(target=lambda: (poller.close(), closed.set()), daemon=True)
            try:
                self.assertTrue(entered.wait(2))
                closer.start()
                self.assertTrue(closed.wait(2))
                self.assertTrue(poller.thread.daemon)
                self.assertTrue(poller.thread.is_alive())
            finally:
                release.set()
                poller.close()
                if closer.ident is not None:
                    closer.join(2)
            self.assertFalse(poller.thread.is_alive())

    def test_new_domain_keeps_its_entire_recent_prefix(self):
        w = self.window(protect=True)
        w.ingest(frame(1, 0))
        for n in range(1, 30):
            self.pair(w, n)
        w.ingest(frame(1, 0, 77))
        for n in range(1, 4):
            self.pair(w, n, 77)
        self.ack(w, w.part)
        w._reclaim(required=False)
        self.assertGreater(w.drop_through[rolling.tag_for(42, 0)], 0)
        self.assertEqual(w.drop_through[rolling.tag_for(77, 0)], 0)
        self.assertEqual(w.unread_evictions, 0)

    def test_large_watched_window_reclaims_short_acknowledged_prefixes(self):
        w = rolling.Window(self.folder / 'recent.sqlite',
                           dict(ops=0, seconds=1200, mib=1024), lambda: 0)
        self.addCleanup(w.db.close)
        w.protect_reader(self.base, 0)
        w.ingest(frame(1, 0))
        for op in range(1, 101):
            self.pair(w, op)
        self.ack(w, 96)
        k = rolling.tag_for(42, 0)
        w._reclaim(required=False)
        first = w.drop_through[k]
        self.assertGreater(first, 0)
        self.assertLess(first, 96 // 8)
        w._reclaim(required=True)
        self.assertGreater(w.drop_through[k] - first, first)
        self.assertEqual(w.unread_evictions, 0)
        self.assertEqual(w.db.execute(
            'SELECT count(*) FROM parts WHERE part>96').fetchone()[0], 4)

    def test_only_durable_acks_release_space(self):
        w = self.window(protect=True)
        w.ingest(frame(1, 0))
        for n in range(1, 18):
            self.pair(w, n)
        for ack in (0, True, w.part + 1):
            self.ack(w, ack)
            w._reclaim(required=False)
            self.assertEqual(w.pressure, 0)
        self.ack(w, 4)
        w._reclaim(required=True)
        evicted, = w.db.execute('SELECT evicted FROM pulse').fetchone()
        self.assertTrue(0 < evicted <= 4)
        self.assertEqual(w.unread_evictions, 0)
        self.ack(w, 2)
        self.assertEqual(w.ack, 4)

    def test_ack_cannot_split_an_operation(self):
        w = self.window(protect=True)
        w.ingest(frame(1, 0))
        w.ingest(frame(2, 1))
        w.flush()
        self.pair(w, 2)
        self.ack(w, w.part)
        w._reclaim(required=False)
        self.assertEqual(w.pressure, 0)
        w.ingest(frame(4, 1))
        w.flush()
        w._reclaim(required=False)
        self.assertEqual(w.pressure, 0)
        self.ack(w, w.part)
        w._reclaim(required=False)
        self.assertGreater(w.pressure, 0)
        self.assertEqual(w.unread_evictions, 0)

    def test_forced_unread_retirement_is_visible_to_the_live_reader(self):
        w = self.window(protect=True)
        w.ingest(frame(1, 0))
        for n in range(1, 15):
            self.pair(w, n)
        reader = Reader(self.folder)
        self.addCleanup(reader.db.close)
        reader.start()
        w._reclaim(required=False)
        self.assertEqual(w.pressure, 0)
        w._reclaim(required=True)
        self.assertEqual(w.unread_evictions, 1)
        with self.assertRaises(Overrun):
            reader.batch()
        self.assertEqual(reader.pos, 0)

    def test_pending_terminal_is_never_silently_discarded(self):
        w = self.window(protect=True)
        w.ingest(frame(1, 0))
        w.ingest(frame(2, 1))
        w.flush()
        self.pair(w, 2)
        self.ack(w, w.part)
        w.ingest(frame(4, 1))
        with self.assertRaisesRegex(ValueError, 'budget exhausted'):
            w._reclaim(required=True)
        w.flush()
        self.assertEqual(w.db.execute('SELECT count(*) FROM parts WHERE op=1').fetchone(), (2,))
        self.assertEqual(w.unread_evictions, 0)

    def test_uncommitted_completion_survives_emergency_reclaim(self):
        w = self.window(protect=True)
        w.ingest(frame(1, 0))
        w.ingest(frame(2, 1))
        w.flush()
        self.pair(w, 2)
        self.ack(w, w.part)
        w.ingest(frame(1, 0, 77))
        for n in range(1, 6):
            self.pair(w, n, 77)
        w.ingest(frame(4, 1))
        # Force the SQLITE_FULL reclaim path before the actual transaction. The final record
        # for op 1 is still in RAM and cannot be retired with its ACKed entry.
        with patch.object(w, '_reserve_pages', side_effect=lambda now: w._reclaim(required=True)):
            w.flush()
        key = rolling.tag_for(42, 0)
        self.assertEqual(w.drop_through[key], 0)
        self.assertEqual(w.db.execute('SELECT count(*) FROM parts WHERE k=? AND op=1',
                                      (key,)).fetchone(), (2,))
        self.assertGreater(w.db.execute('SELECT evicted FROM pulse').fetchone()[0], w.ack)
        self.assertGreater(w.unread_evictions, 0)

    def test_time_window_includes_out_of_order_completion(self):
        w = self.window(seconds=5)
        w.ingest(frame(1, 0))
        w.ingest(frame(2, 1))
        w.flush()
        self.sec = 2
        self.pair(w, 2)
        self.sec = 4
        w.ingest(frame(4, 1))
        w.flush()
        self.sec = 6
        w.flush()
        # Op 1 entered before the cutoff, but finished 2s ago, after op 2.
        self.assertEqual(w.drop_through[rolling.tag_for(42, 0)], 0)
        self.assertEqual(w.db.execute('SELECT count(*) FROM parts WHERE op=1').fetchone(), (2,))
        self.sec = 10
        w.flush()
        self.assertEqual(w.db.execute('SELECT count(*) FROM parts').fetchone(), (0,))

    def test_small_budget_can_commit_a_burst_of_interleaved_streams(self):
        w = self.window()
        rng = random.Random(31)
        # No single operation or in-flight set approaches the page limit.
        # A fixed 4096-record first commit would exceed the entire database.
        def receive(emit):
            for c in range(42, 47):
                emit(frame(1, 0, c))
            for n in range(1, 12):
                for c in range(42, 47):
                    emit(frame(2, n, c))
                    for _ in range(80):
                        emit(frame(3, n, c, rng.randbytes(1792)))
                    emit(frame(4, n, c, rng.randbytes(1792)))
            for c in range(42, 47):
                emit(frame(8, 11, c))
        # Match the writer's fake clock so a timer flush cannot conceal
        # an oversized first transaction on a slow test machine.
        with patch.object(rolling.time, "monotonic_ns", side_effect=w.clock):
            rolling.drain(w, receive)
        report = w.finish()
        self.assertGreater(report['pressure_evictions'], 0)
        self.assertLessEqual(report['db_bytes'], w.limit * rolling.PAGE_BYTES)
        self.assertEqual(report['received'], 5 * (11 * 82 + 2))
        self.assertEqual(report['source_drops'], 0)
        self.assertFalse(report['ambiguous_streams'])
        self.assertEqual(report['unfinished_streams'], 0)


if __name__ == '__main__':
    unittest.main()


class GroupedWriter(unittest.TestCase):
    def test_logical_parts_survive_one_physical_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'recent.sqlite'
            w = rolling.Window(p, dict(ops=0, seconds=1200, mib=1024))
            self.addCleanup(w.db.close)
            self.assertEqual(w.page_bytes, w.db.execute('PRAGMA page_size').fetchone()[0])
            self.assertLessEqual(w.limit * w.page_bytes, 1024 * 2**20 * .47)
            w.group_commits = True
            w.commit_records = 4 * rolling.BATCH
            w.ingest(frame(1, 0))
            payload = [frame(t, n) for n in range(1, rolling.BATCH + 4) for t in (2, 4)]
            for raw in payload:
                w.ingest(raw)
            self.assertEqual(w.db.execute("SELECT head FROM pulse").fetchone()[0], 0)
            w.ingest(frame(8, rolling.BATCH + 3))
            report = w.finish()
            self.assertEqual(report['grouped_parts'], 2)
            import sqlite3
            w.db = sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True)
            self.addCleanup(w.db.close)
            self.assertEqual(report['commit_count'], 1)
            chunks = [list(rolling.unpack(blob)) for (blob,) in
                      w.db.execute("SELECT body FROM parts ORDER BY part")]
            self.assertEqual([len(c) for c in chunks], [rolling.BATCH, rolling.BATCH, 6])
            self.assertEqual(sum(chunks, []), payload)
            self.assertEqual(w.db.execute('SELECT kind, part FROM meta ORDER BY kind').fetchall(), [(1,1),(8,3)])

    def test_reclaim_protects_every_uncommitted_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'recent.sqlite'
            w = rolling.Window(p, dict(ops=0, seconds=1200, mib=256))
            self.addCleanup(w.db.close)
            w.ingest(frame(1, 0))
            w.ingest(frame(2, 1))
            w.flush()
            w.group_commits = True
            w.ingest(frame(4, 1))
            for _ in range(rolling.BATCH - 1):
                w.ingest(frame(3, 2))
            w.ingest(frame(2, 3))
            self.assertTrue(w.staged)
            with self.assertRaisesRegex(ValueError, 'budget exhausted'):
                w._reclaim(required=True)
            w.flush()
            self.assertEqual(w.db.execute('SELECT count(*) FROM parts WHERE lo=1').fetchone(), (2,))
