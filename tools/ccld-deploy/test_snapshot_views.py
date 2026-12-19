"""Prove that repeated snapshot pairs remain independently observable."""

import struct
import unittest
import zlib

import follow
import rolling
from test_follow import Event, event
from ccld.analyzer.hang_evidence import _progress
from ccld.analyzer.ccld_analyze import carry_progress_sample
from ccld.tools.decode_async_wait import WaitDecoder
from ccld.tools.decode_ccld_binary import (
    CHANNEL_FIELDS, OBSERVED_PROGRESS, TREE_WAIT_CHANNEL_FIELDS, WAIT_CHANNEL_FIELDS,
)


def pair(op, *, tree=False, send=0, recv=0, data=2, credit=5, window=1000, stamp=0,
         peer=1, progress=False):
    end = 1_000_000 + 10_000 * op + stamp
    w = Event.from_buffer_copy(event(10 if tree else 7, 0, op, end))
    e = Event.from_buffer_copy(event(3, 0, op, end, 200 + stamp))
    e.reason = b'tree_wait_v1' if tree else b'ring_wait_v1'
    if tree:
        e.algorithm = b'TREE'
    w.reserved = 3
    e.windowNs = window
    if progress:
        e.mode |= OBSERVED_PROGRESS
        e.frameBytes = end - 1
    e.nChannels = w.nChannels = 2
    raw, wait = bytearray(e), bytearray(w)
    for cid in range(e.nChannels):
        off = Event.channels.offset + cid * CHANNEL_FIELDS.size
        CHANNEL_FIELDS.pack_into(raw, off, cid, 1, send, recv, 1, 1, 8, 5)
        if tree:
            TREE_WAIT_CHANNEL_FIELDS.pack_into(
                wait, off, cid, peer, -1, -1, -1, 0, data, 0, 0, 0, credit, 0, 0, 0)
        else:
            WAIT_CHANNEL_FIELDS.pack_into(wait, off, cid, peer, data, credit, 1)
    return bytes(wait), bytes(raw)


class Sink:
    def __init__(self):
        self.events = []

    def add(self, event):
        self.events.append(event)


def stream(records, split=None):
    blocks = (records,) if split is None else (records[:split], records[split:])
    parts = [(rolling.tag_for(42, 0), 100, zlib.compress(b''.join(map(rolling.compact, b))))
             for b in blocks]
    sink, decoder = Sink(), WaitDecoder(True)
    count = follow.consume(sink, decoder, (), parts, {}, {})
    decoder.finish()
    if count != len(records):
        raise AssertionError("records disappeared")
    return sink.events


class SnapshotViews(unittest.TestCase):
    def test_repeat_with_new_stamps_rates_counters_and_wait_spins(self):
        for tree in (False, True):
            rows = [*pair(1, tree=tree), *pair(1, tree=tree, window=500, stamp=11),
                    *pair(2, tree=tree, stamp=12), *pair(2, tree=tree, send=1),
                    *pair(2, tree=tree, data=700), *pair(3, tree=tree, progress=True),
                    *pair(3, tree=tree, progress=True, stamp=15)]
            reference = WaitDecoder(False)
            wanted = [e for raw in rows if (e := reference.consume(raw))]
            reference.finish()
            for split in (None, 3):
                got = stream(rows, split)
                self.assertEqual(len(got), len(wanted))
                self.assertEqual(len({id(e['channels']) for e in got}), len(got))
                for actual, expected in zip(got, wanted):
                    self.assertEqual(_progress(actual), _progress(expected))
                    end = dict(event='complete', start_mono_ns=expected['start_mono_ns'])
                    self.assertEqual(carry_progress_sample(end, actual),
                                     carry_progress_sample(end, expected))
                    actual['channels'] = list(actual['channels'])
                    self.assertEqual(actual, expected)

    def test_cache_cannot_skip_metadata_checks(self):
        for tree in (False, True):
            with self.assertRaises(ValueError):
                stream([*pair(1, tree=tree), *pair(2, tree=tree, window=0)])
            with self.assertRaises(ValueError):
                stream([*pair(1, tree=tree), *pair(2, tree=tree, peer=3)])
            with self.assertRaises(ValueError):
                stream([*pair(1, tree=tree), pair(2, tree=tree)[0], pair(3, tree=tree)[1]])
            with self.assertRaises(ValueError):
                stream([*pair(1, tree=tree), pair(2, tree=tree)[0]])

    def test_cached_counters_cannot_alias_mutable_events(self):
        a, b = stream([*pair(1), *pair(2)])
        counts = _progress(a)
        counts[1] = (0, 1, 2)
        a['channels'][1]['send_count'] = 9
        self.assertEqual(_progress(a)[1], (1, 9, 0))
        self.assertEqual(_progress(b)[1], (1, 0, 0))
        with self.assertRaises(TypeError):
            b['channels'].counter_summary()[0][1] = (0, 1, 2)

    def test_exclusion_also_clears_prior_half_pairs_and_fragments(self):
        sink, decoder = Sink(), WaitDecoder(True)

        def submit(raw, comm, excluded=()):
            e = Event.from_buffer_copy(raw)
            e.hash = comm
            parts = [(rolling.tag_for(comm, 0), 99, zlib.compress(rolling.compact(bytes(e))))]
            return follow.consume(sink, decoder, (), parts, {}, {}, excluded=excluded)

        wait, snapshot = pair(1)
        submit(wait, 42)
        submit(wait, 77)
        fragment = Event.from_buffer_copy(event(3, 0, 2, 1000, 50))
        fragment.version, fragment.reserved, fragment.nChannels = 2, (2 << 16) | 3, 32
        submit(bytes(fragment), 77)
        self.assertEqual(len(decoder.pending), 2)
        self.assertEqual(len(decoder.fragments), 1)
        blocked = {"000000000000004d"}
        follow.consume(sink, decoder, (), (), {}, {}, excluded=blocked)
        self.assertEqual(len(decoder.pending), 1)
        self.assertEqual(len(decoder.fragments), 0)
        submit(wait, 77, blocked)
        submit(snapshot, 42, blocked)
        decoder.finish()
        self.assertEqual([e["comm_hash"] for e in sink.events], ["000000000000002a"])
        with self.assertRaisesRegex(ValueError, "type 9"):
            submit(event(9, 0, 2, 1000), 77, blocked)

    def test_duplicate_channel_invalidates_progress(self):
        raw = bytearray(event(3, 0, 1, 1000, 50))
        struct.pack_into('<I', raw, Event.nChannels.offset, 2)
        e = stream([bytes(raw)])[0]
        self.assertIsNone(_progress(e))
        self.assertIsNone(_progress(dict(e, channels=list(e['channels']))))


if __name__ == "__main__":
    unittest.main()
