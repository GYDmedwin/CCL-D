"""An incremental snapshot must still be an independent observation."""
import pickle
import struct
import unittest
import zlib
from unittest.mock import patch

import follow
import rolling
from test_snapshot_views import Sink, pair, stream
from test_follow import Event
from ccld.tools.decode_async_wait import WaitDecoder
from ccld.tools.decode_ccld_binary import CHANNEL_FIELDS, BUILTIN_REDUCTION


def plain(records):
    decoder = WaitDecoder(True)
    out = [x for x in map(decoder.consume, records) if x is not None]
    decoder.finish()
    return out


def values(events):
    return [dict(e, channels=list(e["channels"])) for e in events]


def edit(row, **kwargs):
    e = Event.from_buffer_copy(row)
    for k, v in kwargs.items():
        setattr(e, k, v)
    return bytes(e)


class IncrementalSnapshot(unittest.TestCase):
    def test_observed_progress_and_directional_cut_change_each_time(self):
        rows = []
        for i in range(8):
            w, s = pair(1, stamp=i+1, window=500+i, progress=True, send=12+i,
                        recv=2*i, data=40+i, credit=9+i)
            end = Event.from_buffer_copy(s).nowNs
            w = bytearray(w)
            struct.pack_into('<3Q', w, Event.channels.offset + 32, end-3,
                             (0x32574452 << 32) + i,
                             (((1 << 31) if i % 2 else 0) | i) + ((i+2) << 32))
            rows.extend((bytes(w), s))
        expected = values(plain(rows))
        called = []
        consume = WaitDecoder.consume

        def traced(d, raw):
            called.append(raw)
            return consume(d, raw)

        with patch.object(WaitDecoder, "consume", traced):
            result = stream(rows)
        self.assertEqual(called, rows[:2])
        self.assertEqual(values(pickle.loads(pickle.dumps(result))), expected)
        self.assertEqual(values(result), expected)
        self.assertEqual([e['channels'][0]['wait_cut_data'] for e in result], list(range(8)))
        for split in (1, 2, 5, 10, 15):
            self.assertEqual(values(stream(rows, split)), expected)

    def test_time_validated_even_on_identical_payload(self):
        w, s = pair(1, progress=True)
        snap = Event.from_buffer_copy(s)
        for bad in [edit(s, frameBytes=snap.nowNs), edit(s, frameBytes=snap.startNs-1),
                    edit(s, frameChannels=1), edit(s, windowNs=0),
                    edit(s, mode=snap.mode|BUILTIN_REDUCTION, frameGroups=99)]:
            with self.assertRaises(ValueError):
                stream([w,s,w,bad])

    def test_changed_ring_layout_uses_normal_validation(self):
        w, s = pair(1, progress=True)
        off = Event.channels.offset
        for delta,fmt,value,part in [(0,'i',1,0), (4,'i',-1,0), (24,'Q',2,0),
                                     (CHANNEL_FIELDS.size,'i',12,1)]:
            changed = [w, s]
            data = bytearray(changed[part])
            struct.pack_into('<'+fmt, data, off+delta, value)
            changed[part] = bytes(data)
            with self.assertRaises(ValueError):
                stream([w,s,*changed])
        rows = [w,s,*pair(2, progress=True,peer=0),w,s]
        self.assertEqual(values(stream(rows)),values(plain(rows)))

    def test_tree_inactive_peer_and_parent_checks(self):
        w, s = pair(1, tree=True, progress=True)
        invalid = bytearray(w)
        struct.pack_into('<I', invalid, Event.channels.offset+28, 1)
        with self.assertRaises(ValueError):
            stream([w,s,bytes(invalid),s])
        invalid = bytearray(s)
        struct.pack_into('<i', invalid, Event.channels.offset+4, -1)
        with self.assertRaises(ValueError):
            stream([w,s,w,bytes(invalid)])
        rows = [w,s,*pair(2,tree=True,progress=True,data=21,credit=32),w,s]
        self.assertEqual(values(stream(rows)),values(plain(rows)))

    def test_block_identity_still_verified_on_every_event(self):
        w, s = pair(1)
        for bad in (edit(w,hash=33),edit(w,rank=1),edit(w,seq=(1 << 63) + 1),edit(w,seq=12)):
            body = zlib.compress(b''.join(map(rolling.compact,(w,s,bad,s))))
            with self.assertRaisesRegex(ValueError,'Damaged communication key'):
                follow.consume(Sink(),WaitDecoder(True),(),[(rolling.tag_for(42,0),2,body)],{},{})

    def test_mutable_views_do_not_leak_to_subsequent_samples(self):
        a,b=stream([*pair(1,progress=True),*pair(2,progress=True)])
        a['channels'][0]['ring_prev']=42
        self.assertEqual(b['channels'][0]['ring_prev'],1)
