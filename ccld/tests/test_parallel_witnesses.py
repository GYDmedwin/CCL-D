"""Multiple sufficient witnesses do not constitute additional observations."""
import unittest
from ccld.analyzer.ring_roles import RoleRun
from ccld.tests.test_mixed_episode import CFG, HOSTS


class ParallelWitnesses(unittest.TestCase):
    def test_independent_suffixes(self):
        for path in ('direct_ring_dependency', 'after_admission'):
            run = RoleRun()
            for i in (1, 2):
                run.edge = (((1,), (4,), ()), i, 0, i, [i])
                run.component = ((), i)
                r = dict(method='paired_ring_roles', comm_hash='a', op_count=i,
                         evidence_scope='after_admission', entry_scope='direct_ring_dependency',
                         kind='detected', roots=[], compute_candidates=[1],
                         communication_candidates=[4], detections=i, edge_observations=i)
                if i == 2 and path == 'direct_ring_dependency':
                    r.update(kind='undetermined', evidence_scope='whole_call', detections=0)
                if i == 2 and path == 'after_admission':
                    del r['entry_scope']
                self.assertNotIn('confirmed_prior_ops', run.confirmed_history(r, HOSTS, CFG))
            verdict = dict(method='paired_ring_roles', comm_hash='a', op_count=3,
                           evidence_scope=path, kind='S3', compute_roots=[1],
                           communication_roots=[4], detections=3, supporting_ops=[1, 2, 3])
            self.assertEqual(run.confirmed_history(verdict, HOSTS, CFG)['confirmed_prior_ops'], [1, 2])


class ReleaseFrontier(unittest.TestCase):
    def test_overlap_may_only_shorten_service(self):
        from ccld.tests.test_split_adversarial import episode, MS
        def shifted(rank, finish):
            def change(op, states):
                if op == 6:
                    e = states[rank]
                    e.update(mono_ns=finish * MS, duration_ns=finish * MS - e['start_mono_ns'])
            return episode(warm_change=change, dynamic=False)
        # A queued non-owner can still witness a fresh independent stall.
        self.assertEqual(shifted(3, 281)[0]['supporting_ops'], [7, 8, 9])
        # Occupation of the producer, a release beyond the owner's entry
        # and a release after this operation completed all break the proof.
        for rank, finish in ((1, 291), (2, 291), (3, 320)):
            self.assertFalse(any(7 in r.get('supporting_ops', []) for r in shifted(rank, finish)))

    def test_wrong_predecessor_never_explains_overlap(self):
        from ccld.analyzer.phase_reference import _release_view
        s = {0: dict(start_mono_ns=3, mono_ns=12, duration_ns=9)}
        prev = {0: (1, 6)}
        self.assertIsNone(_release_view(8, s, {0: 'a'}, prev, [(7, {0: (1, 5, 'a')})]))
        self.assertIsNone(_release_view(8, s, {0: 'a'}, prev, [(7, {0: (1, 6, 'b')})]))
        r = _release_view(8, s, {0: 'a'}, prev, [(7, {0: (1, 6, 'a')})])
        self.assertEqual(r[0]['duration_ns'], 6)
        self.assertEqual(s[0]['duration_ns'], 9)


class MatchedOwner(unittest.TestCase):
    @staticmethod
    def with_history(owner=4, spins=45):
        from ccld.tests.test_split_adversarial import episode, MS
        def skew(op, states):
            if op == 5:
                e = states[4]
                e['start_mono_ns'] += 3*MS
                e['duration_ns'] -= 3*MS
                states[owner-1]['channels'][0]['wait_credit_spins'] = spins
                states[owner+1]['channels'][0]['wait_data_spins'] = spins
        return episode(warm_change=skew)

    def test_other_edge_cannot_set_a_directional_baseline(self):
        rows = self.with_history()
        r = rows[2]
        self.assertEqual((r['kind'], r['roots']), ('S3', [1, 6]))
        self.assertEqual(r['admission_reference'], 'direct_data_wait')
        self.assertGreater(r['min_entry_margin_ms'], 0)
        self.assertEqual(r['historical_group_peak'], 45)
        self.assertEqual(r['historical_paired_peak'], 3)
        self.assertEqual(r['confirmed_prior_ops'], [7, 8])

    def test_persistent_owner_and_stronger_group_peak_are_vetoes(self):
        for owner, spins in ((6, 45), (4, 110)):
            rows = self.with_history(owner, spins)
            self.assertFalse(any(r.get('kind') == 'S3' or r.get('confirmed_prior_ops') for r in rows))
