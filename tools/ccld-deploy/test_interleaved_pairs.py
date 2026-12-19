"""Rolling V1 templates must preserve per-event evidence and all decoder rejections."""
import pickle
import struct
import unittest
from unittest.mock import patch

from test_incremental_snapshot import edit, plain, values
from test_snapshot_views import pair, stream
from test_follow import Event
from ccld.tools.decode_async_wait import WaitDecoder


def completed(i, count=4096, op=b'AllReduce', tree=False, **kwargs):
    w, s = pair(i, tree=tree, **kwargs)
    return edit(w, reserved=4), edit(s, type=4, count=count, bytes=count*4, op=op)


class InterleavedPairs(unittest.TestCase):
    def test_alternating_workloads_keep_independent_observations(self):
        rows = []
        for i in range(1,16):
            rows.extend(completed(i, count=500 + i%3, data=i, send=2*i,
                                  window=500+i, progress=True, stamp=i))
        expected = values(plain(rows))
        calls = []
        consume = WaitDecoder.consume
        def traced(d, raw):
            calls.append(raw)
            return consume(d, raw)
        with patch.object(WaitDecoder, 'consume', traced):
            got = stream(rows)
        self.assertEqual(calls, rows[:6])
        self.assertEqual(values(pickle.loads(pickle.dumps(got))), expected)
        self.assertEqual(values(got), expected)
        for i in range(1, len(rows)):
            self.assertEqual(values(stream(rows, i)), expected)
        got[0]['channels'][0]['send_count'] = 999
        self.assertEqual(got[3]['channels'][0]['send_count'], 8)

    def test_complete_pair_cut_progress_and_bandwidth(self):
        for op in (b'AllReduce', b'AllGather'):
            rows = []
            for i in range(1, 6):
                w, s = completed(i, op=op, progress=True, stamp=i, data=i)
                w = bytearray(w)
                struct.pack_into('<3Q', w, Event.channels.offset + 32,
                                 Event.from_buffer_copy(s).nowNs-2,
                                 (0x32574452 << 32)+i, (i << 32) + (1 << 31) + i)
                rows.extend((bytes(w), s))
            self.assertEqual(values(stream(rows)), values(plain(rows)))
            zero = completed(7, op=op)
            z = edit(zero[1], startNs=Event.from_buffer_copy(zero[1]).nowNs)
            self.assertEqual(stream([*zero,zero[0],z])[-1]['busbw_gbps'],0.)

    def test_collision_changes_revalidated_and_failed_pair_is_not_hidden(self):
        for tree in (False,True):
            w,s = completed(1, tree=tree, progress=True)
            other = completed(2, count=20, tree=tree)
            early = [w,s,*other]
            now = Event.from_buffer_copy(s).nowNs
            for a,b in ((edit(w,magic=0),s),(w,edit(s,magic=0)),
                        (edit(w,reserved=3),s),(w,edit(s,windowNs=0)),
                        (w,edit(s,frameBytes=now)),(w,edit(s,startNs=now)),
                        (w,edit(s,nChannels=1)),(w,edit(s,nowNs=now+1)),
                        (w,edit(s,version=2))):
                with self.assertRaises(ValueError):
                    stream([*early,a,b])
            invalid = bytearray(w)
            if tree:
                struct.pack_into('<I', invalid, Event.channels.offset+28, 1)
            else:
                struct.pack_into('<Q', invalid, Event.channels.offset+24, 123)
            with self.assertRaises(ValueError):
                stream([*early,bytes(invalid),s])
            rows=[*early,*completed(3,op=b'AllGather',tree=tree),*completed(4,tree=tree)]
            self.assertEqual(values(stream(rows)),values(plain(rows)))

    def test_mixed_complete_snapshot_and_many_keys(self):
        rows=[]
        for i in range(1,61):
            rows.extend(pair(i, data=i))
            rows.extend(completed(i, count=i, data=i+1, stamp=7))
        self.assertEqual(values(stream(rows)), values(plain(rows)))
