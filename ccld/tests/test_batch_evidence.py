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
        self.assertEqual([len(x) for x in idx[-1]], [2, 8, 2])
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
