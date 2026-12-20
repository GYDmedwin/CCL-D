"""Live V1 pairs have the same observation and error semantics at every cut."""

import struct
import unittest

from ccld.analyzer.ccld_analyze import carry_progress_sample
from ccld.analyzer.live import _carry_snapshot
from ccld.analyzer.ring_roles import _valid_ring_marks
from ccld.tests.test_progress_reuse import event, pair
from ccld.tools.decode_async_wait import WaitDecoder, indexed_events
from ccld.tools.decode_ccld_binary import Event


def tree(at):
    wait, progress = pair(4, stamp=at)
    wait.type, wait.nChannels, progress.nChannels = 10, 1, 1
    progress.algorithm, progress.reason = b'Tree', b'tree_wait_v1'
    payload = bytearray(bytes(wait))
    struct.pack_into('<5i9I', payload, Event.channels.offset, 0, 3, 1, 2, -1, 0,
                     10, 37, 50, 0, 2, 3, 4, 0)
    return [bytes(payload), progress]


def decode(rows, *, batch=None, defer=True):
    decoder = WaitDecoder(defer)
    result = []
    if batch is None:
        for index, row in enumerate(rows):
            item = decoder.consume(bytes(row))
            if item is not None:
                result.append((index, item))
    else:
        for i in range(0, len(rows), batch):
            raw = b''.join(map(bytes, rows[i:i + batch]))
            result.extend(indexed_events(decoder, raw, range(i, i + batch)))
    decoder.finish()
    for _, item in result:
        if 'channels' in item:
            item['channels'] = list(item['channels'])
    return result


class LivePairs(unittest.TestCase):
    def test_all_record_cuts(self):
        rows = (pair(first=30) + pair(first=40, stamp=120, window=90)
                + pair(4, stamp=150) + pair(4, seq=2, stamp=160, window=20)
                + tree(200) + tree(210))
        exact = decode(rows)
        for size in range(1, len(rows) + 1):
            with self.subTest(size=size):
                self.assertEqual(decode(rows, batch=size), exact)
        self.assertEqual(decode(rows, batch=5, defer=False), decode(rows, defer=False))

    def test_pending_interleaved_waits(self):
        a, b = pair(stamp=180)
        x, y = pair(stamp=190)
        rows = pair() + [a, x, y, b] + pair(stamp=220)
        self.assertEqual(decode(rows, batch=9), decode(rows))

    def test_changed_payload_does_not_reuse_mutable_view(self):
        rows = pair() + pair(stamp=140)
        rows[2].channels[1].parent = 2
        decoder = WaitDecoder(True)
        stream = indexed_events(decoder, b''.join(map(bytes, rows)), range(4))
        _, item = next(stream)
        item['op'] = 'edited'
        item['channels'][1]['send_count'] = -1
        _, item = next(stream)
        self.assertEqual((item['op'], item['channels'][1]['ring_prev']), ('AllReduce', 2))
        self.assertNotEqual(item['channels'][1]['send_count'], -1)

    def test_corruption_and_dangling_pairs(self):
        bad = []
        for pos, field, value in ((0, 'rank', 3), (1, 'windowNs', 0), (0, 'nowNs', 299),
                                  (1, 'version', 2), (1, 'magic', 1), (1, 'nChannels', 3)):
            rows = pair(stamp=300)
            setattr(rows[pos], field, value)
            bad.append(rows)
        records = pair(stamp=300)
        records[0].channels[1].id = 0
        bad.append(records)
        bad.extend((pair(stamp=300)[:1], pair(stamp=300)[1:], [b'bad']))
        for suffix in bad:
            rows = pair() + pair(stamp=200) + suffix
            with self.assertRaises(ValueError) as old:
                decode(rows)
            with self.assertRaises(ValueError) as new:
                decode(rows, batch=100)
            self.assertEqual(str(new.exception), str(old.exception))

    def test_unknown_cut_cannot_hide(self):
        e = decode(pair())[0][1]
        self.assertTrue(_valid_ring_marks(e, ()))
        e['channels'][0]['external_field'] = 1
        self.assertTrue(_valid_ring_marks(e, ()))
        e['channels'][0]['wait_cut_lost'] = 1
        self.assertFalse(_valid_ring_marks(e, ()))

    def test_zero_then_progress_retains_both_witnesses(self):
        rows = pair() + pair(stamp=120) + pair(stamp=180) + pair(stamp=240, first=150)
        for i in (0, 1):
            rows[1].channels[i].send = rows[1].channels[i].recv = 0
        decoder = WaitDecoder(True)
        stream = indexed_events(decoder, b''.join(map(bytes, rows)), range(len(rows)))
        _, before = next(stream)
        for _, now in stream:
            expected = carry_progress_sample(now, before)
            actual = _carry_snapshot(now, before)
            self.assertEqual(actual, expected)
            self.assertIsNot(actual, now)
            before = actual
