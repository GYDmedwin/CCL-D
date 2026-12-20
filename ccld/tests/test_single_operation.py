"""Independent call proof, inherited stalls and narrower user policies."""
from dataclasses import replace
import argparse
import unittest

from ccld.analyzer.ccld_analyze import SlowWindows, add_decision_arguments, decision_config
from ccld.tests.test_mixed_episode import CFG, HOSTS, MS, group
from ccld.tests.test_split_adversarial import Bounds


def episode(delay=0, sender=6, service=24, *, blind=False, change=None,
            repeats=1, enabled=True, clock=True, threshold=3, end=0):
    rows = []
    cfg = replace(CFG, single_operation_proof=enabled, slow_threshold=threshold)
    tracker = SlowWindows('a', cfg, rows.append)
    offsets = Bounds() if clock else None
    for op in range(1, 7):
        warm, _ = group(op, 10*op, 10*op + 4, sender=None)
        tracker.add(op, warm, len(HOSTS), HOSTS, {}, offsets)
    for i in range(repeats):
        start = (68 if blind else 64) + i*40
        states, snapshots = group(7+i, start, start+delay+service, delay=delay, sender=sender)
        if delay:
            states[2]['channels'][0]['first_data_wait_observed_mono_ns'] = (start+1)*MS
        if sender is not None:
            for r, event in states.items():
                cut = event['channels'][0]
                cut.update(wait_cut_data=1, wait_cut_credit=1,
                           wait_cut_age_ns=event['duration_ns']-(service-2)*MS,
                           wait_cut_recv_pending=True, wait_cut_send_pending=True)
        if change:
            change(states)
        tracker.add(7+i, states, len(HOSTS), HOSTS, snapshots, offsets)
    for i in range(end):
        warm, _ = group(7+repeats+i, 150+10*i,154+10*i,sender=None)
        tracker.add(7+repeats+i, warm, len(HOSTS), HOSTS, {}, offsets)
    tracker.flush()
    return [r for r in rows if r.get('roots')]


class SingleOperation(unittest.TestCase):
    def test_independent_roles_and_no_repeated_credit(self):
        for delay, sender, service, kind in ((20, None, 3, 'S1'), (0, 6, 24, 'S2'), (12, 6, 24, 'S3')):
            with self.subTest(kind=kind):
                row, = episode(delay,sender,service,end=6)
                self.assertEqual((row['kind'], row['compute_roots'], row['communication_roots']),
                                 (kind, [1] if delay else [], [6] if sender else []))
                self.assertEqual((row['detections'],row['supporting_ops'],row['anchor_ops']), (1,[7],[4,5,6]))
                self.assertFalse(row.get('confirmed_prior_ops'))
                self.assertFalse(episode(delay,sender,service,enabled=False))
                self.assertFalse(episode(delay,sender,service,clock=False))
                self.assertFalse(episode(delay,sender,service,threshold=12))

    def test_admission_continuity(self):
        self.assertEqual([(r['op_count'], r['detections']) for r in episode(20,None,3,repeats=2)],
                         [(7,1),(8,2)])
        self.assertFalse(episode(20,None,3,blind=True))
        self.assertFalse(episode(10,6,24,blind=True))
        self.assertEqual(episode(blind=True)[0]['kind'], 'S2')

    def test_shared_wait_without_new_pressure_or_with_stale_prefix(self):
        self.assertFalse(episode(sender=None))
        for field,value in [('wait_cut_credit',103), ('wait_cut_send_pending',False),
                            ('send_count',100), ('wait_credit_spins',1)]:
            with self.subTest(field=field):
                self.assertFalse(episode(12,change=lambda x:x[5]['channels'][0].update({field:value})))
        for field in ('_terminal_conflict','_phase_capacity_lost'):
            self.assertFalse(episode(change=lambda x:x[3].update({field:True})))
        self.assertFalse(episode(change=lambda x:x[3]['channels'][0].update(wait_cut_age_ns=-1)))
        self.assertFalse(episode(12,change=lambda x:x[2]['channels'][0].pop('first_data_wait_observed_mono_ns')))

    def test_unobserved_competing_prefix(self):
        def other(states):
            states[2]['channels'][0].update(wait_credit_spins=201,wait_cut_credit=200)
            states[4]['channels'][0].update(wait_data_spins=201,wait_cut_data=200)
        self.assertFalse(episode(12,change=other))

    def test_cli(self):
        p=argparse.ArgumentParser()
        add_decision_arguments(p)
        opts=['--baseline-ms','1','--baseline-scope','signature','--ring-wait-phases']
        self.assertFalse(decision_config(p,p.parse_args(opts)).single_operation_proof)
        self.assertTrue(decision_config(p,p.parse_args(opts+['--single-operation-proof'])).single_operation_proof)
