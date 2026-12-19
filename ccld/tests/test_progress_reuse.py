"""Repeated V1 packets never imply repeated timestamps, rates, roots or samples."""
import pickle
import unittest

from ccld.analyzer.hang_evidence import ProgressHistory
from ccld.tools.decode_async_wait import WaitDecoder
from ccld.tools.decode_ccld_binary import Event, OBSERVED_PROGRESS, BUILTIN_REDUCTION


def event(kind, seq, stamp, *, count=4, window=1000, first=0, host=0):
    r = Event()
    r.magic, r.version, r.type = 0x444c4343, 1, kind
    r.hash, r.seq, r.nowNs = 12, seq, stamp
    r.rank, r.nranks, r.nChannels = host, 4, 2
    r.count, r.bytes, r.windowNs = count, 4 * count, window
    r.op, r.algorithm, r.protocol, r.datatype = b'AllReduce', b'RING', b'SIMPLE', b'float32'
    if kind == 7:
        r.reserved = 3
    if kind in (3, 4):
        r.reason = b'ring_wait_v1'
        r.startNs = 10
        if first:
            r.mode |= OBSERVED_PROGRESS
            r.frameBytes, r.frameChannels = first & 0xffffffff, first >> 32
    for i in range(2):
        c = r.channels[i]
        c.id, c.parent = i, 3
        c.send, c.recv = stamp + i, seq + i
        c.sendChanges, c.recvChanges = 1, 2
        c.sendDelta = stamp
        c.recvDelta = seq
    return r


def pair(kind=3, seq=1, stamp=100, **kwargs):
    a = event(7, seq, stamp)
    a.reserved = kind
    b = event(kind, seq, stamp, **kwargs)
    return [a,b]


def read(rows, defer):
    decoder = WaitDecoder(defer)
    result = []
    for row in rows:
        x = decoder.consume(bytes(row))
        if x:
            if 'channels' in x:
                x['channels'] = list(x['channels'])
            result.append(x)
    decoder.finish()
    return result


class DecoderReuse(unittest.TestCase):
    def test_interleaved_waits_dynamic_progress_and_completion(self):
        low = pair(stamp=101, first=20)
        high = pair(seq=2, stamp=2**33 + 300, first=2**33 + 10, window=4)
        end = pair(4, 1, stamp=201)
        end2 = pair(4, 2, stamp=300, window=51)
        rows = [event(2,1,15), event(2,2,19), *low, high[0], end[0], high[1], end[1], *end2]
        expected = read(rows, False)
        self.assertEqual(read(rows, True), expected)
        self.assertNotEqual(expected[-1]['busbw_gbps'], expected[-2]['busbw_gbps'])
        self.assertNotEqual(expected[-1]['channels'], expected[-2]['channels'])

    def test_repeated_header_does_not_skip_time_or_reduction_validation(self):
        good = pair(first=99)
        for field, value in [('frameBytes', 100), ('frameChannels',1),
                             ('windowNs',0), ('startNs',100),
                             ('mode',BUILTIN_REDUCTION), ('rank',5)]:
            bad = pair(first=99)
            setattr(bad[1], field, value)
            for defer in (False, True):
                with self.assertRaises(ValueError):
                    read(good + bad, defer)

    def test_duplicate_supply_and_identity_errors_still_visible(self):
        for bad in ('nxt', 'prev', 'duplicate', 'rank', 'clock', 'id'):
            rows = pair()
            if bad == 'nxt':
                rows[0].channels[0].sendChanges = 4
            elif bad == 'prev':
                rows[0].channels[1].parent = -1
            elif bad == 'duplicate':
                rows[0].channels[0].id = 1
            elif bad == 'rank':
                rows[0].rank = 2
            elif bad == 'clock':
                rows[1].nowNs += 1
            else:
                rows[1].channels[1].id = 7
            with self.assertRaises(ValueError):
                read(pair() + rows, True)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            read(pair() + [pair()[0]]*2, True)

    def test_old_template_cannot_pair_after_loss_or_decoder_restart(self):
        for restart in (True, False):
            d = WaitDecoder(True)
            for row in pair() + [pair(seq=3)[0]]:
                d.consume(bytes(row))
            if restart:
                d = WaitDecoder(True)
            else:
                lost = event(11, 3, 150)
                lost.nChannels = 0
                d.consume(bytes(lost))
            with self.assertRaisesRegex(ValueError,'missing or inconsistent'):
                d.consume(bytes(pair(seq=3)[1]))

    def test_template_does_not_retain_mutable_event_and_is_bounded(self):
        d = WaitDecoder(True)
        for i in range(1,100):
            key = i % 3 + 2
            if key == 2:
                r = d.consume(bytes(event(key,i,100,count=i)))
            else:
                w, s = pair(key,i,100,count=i)
                d.consume(bytes(w))
                r = d.consume(bytes(s))
                r['channels'][0]['send_count'] = -1
            self.assertEqual(r['count'],i)
            r['op'] = 'changed'
        self.assertLessEqual(len(d._headers),3)
        restored = pickle.loads(pickle.dumps(d))
        for _ in range(2):
            w, s = pair(3,98,100,count=97)
            restored.consume(bytes(w))
            r = restored.consume(bytes(s))
            self.assertEqual(r['op'],'AllReduce')
            self.assertEqual(r['channels'][0]['send_count'],100)
            r['channels'][0]['send_count'] = -1

    def test_queued_progress_byte_hit_checks_declared_size(self):
        d = WaitDecoder(True)
        rows = []
        for i in range(3):
            w, s = pair(stamp=100+i)
            for j in range(2):
                s.channels[j].send = 100 + j
                s.channels[j].sendDelta = 100
            d.consume(bytes(w))
            rows.append(d.consume(bytes(s)))
        h = ProgressHistory()
        h.add(rows[0],1)
        h.add(rows[1],1)
        self.assertEqual(h.current_plateau(rows[1])[:2], (100,101))
        h.add(dict(rows[2], n_channels=1),1)
        self.assertTrue(h.invalid)
        self.assertIsNone(h.current_plateau(rows[2]))
