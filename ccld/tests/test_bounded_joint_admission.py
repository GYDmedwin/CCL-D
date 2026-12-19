"""The slow-service proof must not substitute for an admission proof."""
from dataclasses import replace
import unittest
from ccld.tests.test_mixed_episode import CFG, MS, HOSTS, group
from ccld.analyzer.ccld_analyze import SlowWindows
from ccld.analyzer.results import compact, RankMaps


def run(change=None, repeats=2):
    rows = []
    tracker = SlowWindows('a', replace(CFG, repeats=repeats), rows.append)
    for op in range(1, 7):
        warm, _ = group(op, op * 5, op * 5 + 1)
        tracker.add(op, warm, len(HOSTS), HOSTS if change != 'missing_bounds' else None)
    for op in range(7, 13):
        start = 40 + 50 * (op - 7)
        opts = dict(stagger=12, sample=start+20)
        if change == 'shift':
            opts.update(shift=7, stagger=19)
        if change in ('missing_edge', 'live_edge'):
            opts.update(delay=6, shift=9)
        if change == 'rotate':
            opts.update(sender=4 if op % 2 else 6)
        states, samples = group(op, start, start+30, **opts)
        if change == 'missing_tail':
            samples.clear()
        if change == 'loss':
            states[4]['_phase_capacity_lost'] = True
        if change == 'live_edge':
            for s in (states[2],samples[2][0]):
                s['channels'][0]['first_data_wait_observed_mono_ns'] = (start+1)*MS
        if change == 'terminal_flush':
            for q in (5,7):
                samples[q][0]['channels'][0].update(send_count=12,recv_count=12)
        if change == 'wrong_work':
            states[5]['channels'][0]['send_count'] -= 1
        if change == 'contradiction':
            samples[7][0]['channels'][0]['wait_data_spins']=101
        if change == 'hole' and op % 3 == 2:
            continue
        tracker.add(op, states, len(HOSTS), HOSTS, samples)
    tracker.flush()
    return [r for r in rows if r.get('group')=='ring-service']


class TestBoundedJointAdmission(unittest.TestCase):
    def test_common_wait(self):
        rows=run()
        self.assertEqual([r['op_count'] for r in rows if r.get('service_confirmed')], [9,10,11,12])
        for row in rows[2:]:
            self.assertEqual((row['kind'],row['roots'],row['compute_roots']), ('S2',[6],[]))
            self.assertEqual(row['admission_status'],'bounded')
            self.assertLessEqual(row['submission_spread_upper_ms'],row['admission_limit_ms'])
        self.assertEqual([r['op_count'] for r in run(repeats=5) if r.get('service_confirmed')],[11,12])

    def test_component_without_whole_call(self):
        for condition in ('shift','missing_edge'):
            rows = run(condition)
            self.assertTrue(rows)
            self.assertFalse(any(r['kind']=='S2' for r in rows))
            evidence=[r for r in rows if r.get('service_confirmed')]
            self.assertTrue(evidence)
            for row in evidence:
                self.assertEqual((row['kind'],row['roots'],row['communication_roots']), ('undetermined',[],[6]))
                self.assertEqual(row['admission_status'], 'unresolved')
        rm=RankMaps()
        rm.members['a']={i:2*i+7 for i in range(8)}
        rm.size['a']=8
        result=compact(rm.enrich(evidence[-1]))
        self.assertTrue(result['service_confirmed'])
        self.assertEqual(result['global_communication_roots'],[19])
        self.assertEqual(result['global_roots'],[])

    def test_live_edge_always_wins(self):
        rows=run('live_edge')
        self.assertTrue(any(r['kind']=='S3' and r['roots']==[1,6] for r in rows))
        self.assertFalse(any(r['kind']=='S2' for r in rows))

    def test_unknown_evidence(self):
        for fault in ('loss','rotate','missing_bounds','missing_tail','terminal_flush',
                      'wrong_work','contradiction','hole'):
            with self.subTest(fault=fault):
                rows=run(fault)
                self.assertFalse(any(r.get('service_confirmed') for r in rows))
