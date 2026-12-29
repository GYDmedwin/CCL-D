"""Round-trip and mixed-phase checks, independent of ranks and model names."""
import unittest
from ccld.tests.test_live_pairs import pair, tree, decode
from ccld.tests.test_split_adversarial import episode
from ccld.tools import decode_async_wait as api


class SplitHistory(unittest.TestCase):
    def test_both_owners_visible_before_confirmation(self):
        for delay in (0, 10**6, -900000):
            rows = episode(shift=delay)
            for row in rows[:2]:
                self.assertEqual((row['kind'], row['roots']), ('undetermined', []))
                self.assertEqual((row['compute_candidates'], row['communication_candidates']), ([1], [6]))
                self.assertNotIn('confirmed_prior_ops', row)
            self.assertEqual(rows[2]['confirmed_prior_ops'], [7, 8])
            self.assertEqual(rows[2]['kind'], 'S3')
            self.assertFalse(any('confirmed_prior_ops' in r for r in rows[3:]))

    def test_no_promotion_of_short_or_interrupted_episode(self):
        for rows in (episode(ops=[7, 8]), episode(unavailable=True), episode(service=0)):
            self.assertFalse(any('confirmed_prior_ops' in r for r in rows))
        rows = episode(ops=[7, 8, 10, 11, 12, 13, 14])
        for r in rows:
            if 'confirmed_prior_ops' in r:
                self.assertNotIn(7, r['confirmed_prior_ops'])
                self.assertNotIn(8, r['confirmed_prior_ops'])

    def test_stronger_confirmation_requirement(self):
        rows = episode(repeats=5)
        self.assertEqual([r['confirmed_prior_ops'] for r in rows if 'confirmed_prior_ops' in r],
                         [[7, 8, 9, 10]])


@unittest.skipUnless(api._scan, 'optional native snapshot decoder')
class BatchIndex(unittest.TestCase):
    def test_repeat_variable_fields_and_topology(self):
        rows = pair(first=30) + pair(stamp=130, first=45, window=50) + pair(stamp=145, first=80)
        rows[2].channels[1].send += 14
        rows[3].channels[0].recv += 25
        rows[4].channels[1].parent = 2
        data = b''.join(map(bytes, rows))
        idx = api.batch_index(api.WaitDecoder(True), data, False)
        self.assertEqual(idx[4], 6)
        self.assertEqual([len(x) for x in idx[-1]], [2, 10, 2])
        self.assertEqual(decode(rows, batch=6), decode(rows))

    def test_corrupt_dynamic_fields(self):
        for field, value in [('windowNs', 0), ('frameBytes', 99999)]:
            rows = pair(first=30) + pair(stamp=120, first=40)
            setattr(rows[3], field, value)
            with self.assertRaises(ValueError):
                decode(rows, batch=4)

    def test_ambiguous_batch_refused(self):
        for rows in (tree(100) + tree(200), pair() + pair(stamp=150) + pair()[:1]):
            self.assertIsNone(api._scan(b''.join(map(bytes, rows)), False))
        for invalid in (b'\x00\x00', b'\xff\xff', b'\x01', b'\x01\x00\x00'):
            self.assertIsNone(api._scan(invalid, True))

class DynamicProof(unittest.TestCase):
    """Repeated topology is not evidence of repeated input dependencies."""
    def rows(self, invalid=False):
        import struct
        rows = []
        for seq in (1, 2, 3, 4):
            wait, end = pair(4, seq=seq, stamp=100 + seq)
            wait.reason = b'srcFree1'
            wait.count = 0 if seq == 3 and invalid else 1 + seq % 2
            wait.bytes, wait.windowNs = 10 + seq, 50 + seq
            end.op = b'AllGather'
            # Span 2 has a valid layout but the wrong operation binding.
            key = end.hash ^ end.seq ^ end.startNs ^ int(seq == 2)
            raw = bytearray(bytes(end))
            struct.pack_into('<8s5Q', raw, 248, b'hipWv2R', key, 0, 20, 0, 45 + seq)
            rows.extend([wait, bytes(raw)])
        return rows

    def test_operation_local_origin_and_link(self):
        rows = self.rows()
        expected = decode(rows, defer=False)
        for size in (2, 3, 4, 8):
            self.assertEqual(decode(rows, batch=size), expected)
        self.assertNotIn('_stream_span', expected[1][1])
        self.assertEqual(expected[2][1]['_stream_span'], (0, 20, 0, 48))
        self.assertEqual(expected[2][1]['_first_send'], (2, 13, 53))
        for size in (3, 8):
            with self.assertRaisesRegex(ValueError, 'credit-free'):
                decode(self.rows(True), batch=size)

    def test_alternating_admission_proofs(self):
        from ccld.tests.test_progress_reuse import event
        import struct
        rows = []
        for seq in (1, 2, 3):
            for mark in (b'hipInV1', b'seqSPv1'):
                begin = event(2, seq, 120 + seq)
                begin.nChannels = 0
                begin.reason = mark
                key = seq + int(seq == 2)
                if mark == b'hipInV1':
                    proof = (21, 70, 12, 1, key, begin.hash, begin.nowNs)
                else:
                    begin.op = b'AllGather'
                    proof = (key, begin.hash, begin.nowNs, begin.rank, begin.nranks, begin.count, 1)
                raw = bytearray(bytes(begin))
                struct.pack_into('<7Q', raw, 240, *proof)
                rows.append(bytes(raw))
        expected = decode(rows, defer=False)
        self.assertEqual(decode(rows, batch=6), expected)
        for i, (_, entry) in enumerate(expected):
            self.assertEqual(('_input_scope' if i % 2 == 0 else '_sequence_scope') in entry,
                             i not in (2, 3))

    @unittest.skipUnless(api._scan, 'optional native snapshot decoder')
    def test_pending_half_pair_isolated_by_stream(self):
        import struct
        decoder = api.WaitDecoder(True)
        wait, end = pair(4, seq=13)
        wait.rank = end.rank = 1
        decoder.consume(bytes(wait))
        blob = b''.join(struct.pack('<H', len(bytes(r))) + bytes(r) for r in self.rows())
        idx = api.batch_index(decoder, blob, True)
        self.assertIsNotNone(idx)
        self.assertEqual(len(list(api.batch_events(decoder, idx[-1]))), 4)
        self.assertEqual(decoder.consume(bytes(end))['op_count'], 13)
        decoder.finish()
        wait.rank = 0
        decoder.consume(bytes(wait))
        self.assertIsNone(api.batch_index(decoder, blob, True))
