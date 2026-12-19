"""A repeated payload can reuse counters, not a timing or identity decision."""
import pickle
import unittest
from unittest.mock import patch

from ccld.analyzer import hang_evidence as he
from ccld.tools.decode_ccld_binary import ChannelMetrics, CHANNEL_FIELDS


def sample(at, count=2, parent=1, ids=(0, 1)):
    raw = b''.join(CHANNEL_FIELDS.pack(i, parent, count, 0, 0, 0, 0, 0) for i in ids)
    return dict(event='snapshot', comm_hash='a', rank=0, world_size=2, op_count=3,
                mono_ns=at, start_mono_ns=1, duration_ns=at-1,
                channels=ChannelMetrics(raw, at), n_channels=len(ids))


class IncrementalHistory(unittest.TestCase):
    def scales(self, seq, threshold=10):
        live, plain = he.ProgressHistory(), he.ProgressHistory()
        for event in seq:
            view = dict(event, channels=list(pickle.loads(pickle.dumps(event['channels']))))
            live.add(event, threshold)
            plain.add(view, threshold)
            for k in ('key','start','last','vector','plateau','first_timeout','invalid'):
                self.assertEqual(getattr(live,k,None),getattr(plain,k,None), k)
        return live

    def test_plateau_and_timeout_advance_on_every_repeat(self):
        points = [sample(x) for x in (2, 11, 12, 12, 15)]
        history = he.ProgressHistory()
        with patch.object(he, '_progress', wraps=he._progress) as progress:
            for e in points:
                history.add(e, 10)
            self.assertEqual(progress.call_count, 1)
        self.assertEqual(history.plateau[:2], (2,15))
        self.assertEqual(history.first_timeout, 11)
        self.assertTrue(history.matches(dict(sample(16,3),event='complete')))
        self.assertFalse(history.matches(dict(sample(16,1),event='complete')))
        history = pickle.loads(pickle.dumps(history))
        history.add(sample(16,3),10)
        history.add(sample(26,3),10)
        self.assertTrue(history.multiple)
        self.assertFalse(history.matches(dict(sample(28,4),event='complete')))
        self.assertIsNone(history.before_completion(dict(sample(28,4),event='complete')))
        self.assertEqual(history.current_plateau(sample(26,3))[:2], (16,26))

    def test_repetition_cannot_hide_regression_or_topology_change(self):
        for bad in [sample(4,1), sample(4,parent=-1), sample(4,ids=(0,2)),sample(4,ids=(0,0)),
                    sample(2),sample(3,3),dict(sample(4),n_channels=1),dict(sample(4),duration_ns=1)]:
            self.assertTrue(self.scales([sample(2), sample(3), bad]).invalid)
        self.assertTrue(self.scales([sample(2, ids=(0,0)),sample(3,ids=(0,0))]).invalid)

    def test_change_of_operation_always_invalidates(self):
        for k in ('comm_hash','op_count','rank','world_size','op','count','datatype',
                  'algorithm','protocol','reduction_op'):
            self.assertTrue(self.scales([sample(2),dict(sample(3),**{k:'changed'})]).invalid)
        changed = dict(sample(4),start_mono_ns=2,duration_ns=2)
        self.assertTrue(self.scales([sample(2),changed]).invalid)

    def test_changed_decoded_view_cannot_hit_the_byte_shortcut(self):
        a, b = sample(2), sample(3)
        h = he.ProgressHistory()
        h.add(a, 10)
        a['channels'][0]['send_count'] = 99
        h.add(b, 10)
        self.assertEqual(h.vector[0][1],2)
        c = sample(5)
        c['channels'][0]['send_count'] = 1
        h.add(c,10)
        self.assertTrue(h.invalid)

    def test_intervening_plain_or_mutable_payload_resets_identity(self):
        for mutable in (False, True):
            h = he.ProgressHistory()
            h.add(sample(2), 10)
            middle = sample(3,3)
            if mutable:
                middle['channels'].payload = bytearray(middle['channels'].payload)
            else:
                middle['channels'] = list(middle['channels'])
            h.add(middle,10)
            h.add(sample(4),10)
            self.assertTrue(h.invalid)

    def test_full_timeline_and_recovery_equivalence(self):
        h = self.scales([sample(n,1 if n < 12 else 2) for n in [2,11,12,15,17,22,27,29]])
        self.assertEqual(h.plateau[:2], (12,29))
        self.assertEqual(h.first_timeout,11)
        self.assertEqual(h.before_completion(dict(sample(30),event='complete'))[:2],(12,29))
