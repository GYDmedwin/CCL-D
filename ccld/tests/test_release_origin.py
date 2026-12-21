"""Adversarial cases for release-relative admission and stream service bounds."""
import unittest
from ccld.analyzer.ccld_analyze import SlowWindows
from ccld.analyzer.ring_roles import release_cohort
from ccld.analyzer.ring_wait import service_ceiling
from ccld.tests.test_mixed_episode import group, HOSTS, CFG, MS


def run(late=False, *, live_edge=True, hole=False, competing=False, missing_tail=False,
        delay=7, peer_shift=11, common=9, interrupt=None):
    rows = []
    engine = SlowWindows('a', CFG, rows.append)
    for op in range(1, 7):
        end = op * (common + 1)
        states, _ = group(op, end-1, end)
        engine.add(op, states, 8, HOSTS)
    for op in range(7, 14):
        if hole and op % 2 == 0:
            continue
        if op > 7:
            end += 40
        x = end + common
        s, samples = group(op, x, end+40, shift=peer_shift if op > 7 else 0,
                           delay=delay if late else 0, stagger=peer_shift,
                           sample=x+20, sender=4 if competing and op%2 else 6)
        if late and live_edge:
            for e in (s[2], samples[2][0]):
                e['channels'][0]['first_data_wait_observed_mono_ns'] = (x+1)*MS
        engine.add(op, s, 8, HOSTS, None if missing_tail or op == interrupt else samples)
    engine.flush()
    return [r for r in rows if r.get('admission_reference') == 'previous_completion']


class Release(unittest.TestCase):
    def test_inherited_shift_is_not_new_work(self):
        for common, shift in ((9, 11), (6, 4)):
            rows = run(common=common, peer_shift=shift)
            self.assertTrue(any(r['kind']=='S2' for r in rows))
            self.assertFalse(any(r.get('compute_roots') or r.get('compute_candidates') for r in rows))
            self.assertTrue(all(r['communication_roots']==[6] for r in rows if r.get('roots')))

    def test_independent_excess_needs_live_edge(self):
        rows = run(True)
        self.assertTrue(any(r['kind']=='S3' for r in rows))
        self.assertTrue(all((r['compute_roots'], r['communication_roots']) == ([1],[6])
                            for r in rows if r.get('roots')))
        for kw in (dict(live_edge=False), dict(hole=True), dict(competing=True), dict(missing_tail=True)):
            self.assertFalse(any(r.get('roots') for r in run(True, **kw)))

    def test_fresh_proofs_after_interruption(self):
        for mixed in (False, True):
            verified = [r for r in run(mixed, interrupt=10)
                        if r.get('roots') and r['op_count'] > 10]
            self.assertTrue(verified)
            self.assertEqual(verified[0]['op_count'], 13)
            self.assertEqual(verified[0]['supporting_ops'], [11, 12, 13])

    def test_unknown_or_queued_boundary(self):
        s = {r: dict(start_mono_ns=200*MS) for r in HOSTS}
        history = [(op,{r:((10*op-1)*MS,10*op*MS,h) for r,h in HOSTS.items()})
                   for op in (1,2,3)]
        prev = {r:(100*MS,191*MS) for r in HOSTS}
        self.assertEqual(release_cohort(s,prev,HOSTS,history,1)[0], ())
        for x in (200,201,196):
            bad = dict(prev)
            bad[0] = (100*MS, x*MS)
            self.assertIsNone(release_cohort(s,bad,HOSTS,history,1))
        self.assertIsNone(release_cohort(s,prev,HOSTS,history[:-1],1))

    def test_readiness_is_an_upper_bound_not_an_exit_time(self):
        e = dict(start_mono_ns=MS, mono_ns=50*MS, _stream_span=(0, MS, 49*MS, 50*MS))
        self.assertEqual(service_ceiling(e, 1., 3.), 1.)
        for last in (0, 2, 51):
            e['_stream_span'] = (0, MS, last*MS, 50*MS)
            self.assertIsNone(service_ceiling(e,1.,3.))
