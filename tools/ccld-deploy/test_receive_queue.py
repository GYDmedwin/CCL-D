"""Offline ingress remains bounded and lossless while SQLite is stalled."""
import struct
import threading
import time
import unittest
from unittest.mock import patch

import rolling as r


def record(seq):
    return struct.pack('<Q', seq).ljust(r.SIZE, b'\0')


class ReceiverTests(unittest.TestCase):
    def test_process_handle_is_a_notification_only(self):
        import contextlib
        import os
        import selectors
        with contextlib.ExitStack() as handles, selectors.DefaultSelector() as selector:
            rd, wr = os.pipe()
            handles.callback(os.close, wr)
            with patch.object(os, 'pidfd_open', return_value=rd, create=True):
                fd = r._death_notification(selector, (44, "epoch"), handles)
                self.assertIsNotNone(fd)
                self.assertFalse(selector.select(0))
                os.write(wr, b'X')
                self.assertEqual(selector.select(1)[0][0].data, 'exit')
            with patch.object(os, 'pidfd_open', side_effect=PermissionError, create=True):
                self.assertIsNone(r._death_notification(selector, (44, "epoch"), handles))
            self.assertIsNone(r._death_notification(selector, None, handles))

    def test_more_packets_than_slots_fit_the_payload_budget(self):
        finished = threading.Event()
        received = []

        class BlockedSink:
            last = time.monotonic_ns()

            def ingest(self, row):
                if not finished.wait(5):
                    raise AssertionError('socket reader waited for SQLite')
                seq, = struct.unpack_from('<Q', row)
                if row != record(seq):
                    raise AssertionError('record changed')
                received.append(seq)

            def flush(self):
                self.last = time.monotonic_ns()

        def produce(emit):
            try:
                for n in range(5000):
                    emit(record(n))
                    emit(None)  # short packet, no further peer traffic
            finally:
                finished.set()

        with patch.object(r, 'RECEIVE_BYTES', 4 << 20):
            stats = r.drain(BlockedSink(), produce)
            self.assertLessEqual(stats['receive_peak_bytes'], r.RECEIVE_BYTES)
            self.assertLessEqual(stats['receive_peak_blocks'], r.RECEIVE_BLOCKS)
            self.assertGreater(stats['receive_compressed_blocks'], 0)
            self.assertGreater(stats['receive_merged_blocks'], 0)
        self.assertEqual(received, list(range(5000)))

    def test_one_idle_record_reaches_store_before_stream_ends(self):
        delivered = threading.Event()

        class IdleSink:
            last = time.monotonic_ns()

            def ingest(self, row):
                if row == record(9):
                    delivered.set()

            def flush(self):
                self.last = time.monotonic_ns()

        def produce(emit):
            emit(record(9))
            emit(None)
            self.assertTrue(delivered.wait(3), 'idle record stranded on a partial page')

        r.drain(IdleSink(), produce)

    def test_real_budget_exhaustion_is_never_a_clean_drain(self):
        with patch.object(r, 'RECEIVE_BYTES', r.SIZE - 1):
            with self.assertRaisesRegex(ValueError, 'queue exhausted.*coverage incomplete'):
                r.drain(None, lambda emit: emit(record(1)))

    def test_incomplete_packet_is_not_delivered_as_a_record(self):
        with self.assertRaisesRegex(ValueError, 'Partial offline receive record'):
            r.drain(None, lambda emit: emit(record(9)[:-1]))

    def test_member_boundaries_and_integrity(self):
        raw = record(13)
        data = r.zlib.compress(raw, 1)
        packed = r._RECEIVE_MEMBER.pack(len(data), len(raw)) + data
        plain = r._RECEIVE_MEMBER.pack(len(raw), len(raw)) + raw
        self.assertEqual(list(r._receive_members(plain + packed)), [raw, raw])
        for damaged in (packed[:3], packed[:-1], packed + b'x',
                        r._RECEIVE_MEMBER.pack(len(data), 2 * r.SIZE) + data,
                        r._RECEIVE_MEMBER.pack(len(data) + 1, len(raw)) + data + b'x'):
            with self.assertRaises(ValueError):
                list(r._receive_members(damaged))


if __name__ == '__main__':
    unittest.main()
