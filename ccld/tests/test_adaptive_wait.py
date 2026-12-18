"""Candidate time is not proof of a root. All timings are observer-local."""
import unittest

from ccld.analyzer.adaptive_wait import MS, WaitProfiles
from ccld.analyzer.ccld_analyze import Config, SlowProfile
from ccld.tools.pathvector.pp_attribution import PpPairs


class WaitTests(unittest.TestCase):
    def test_isolation_and_cold(self):
        p = WaitProfiles()
        key = ('entry', ('dp', 'abc', 8, 100))
        def age(k):
            return p.age(k, 500 * MS, 200 * MS)
        for _ in range(5):
            p.learn(key, 30 * MS)
        self.assertEqual(age(key), 500 * MS)
        p.learn(key, 30 * MS)
        self.assertEqual(age(key), 200 * MS)
        for other in (('service', key[1]), ('entry', ('tp', 'abc', 8, 100)),
                      ('entry', ('dp', 'abc', 4, 100)), ('entry', ('dp', 'abc', 8, 200)),
                      ('entry', ('dp', 'def', 8, 100))):
            self.assertEqual(age(other), 500 * MS)

    def test_budget_and_outlier(self):
        p = WaitProfiles(capacity=2)
        for i in range(16):
            p.tick(i * 80 * MS)
            p.learn('one', (20 if i != 5 else 5000) * MS)
        self.assertEqual(p.age('one', 500*MS, 200*MS), 320*MS)
        for _ in range(50):
            p.learn('two', 400*MS)
        self.assertEqual(len(p.profiles['two'][0]), 31)
        self.assertEqual(p.age('two', 500*MS, 200*MS), 660*MS)
        p.learn('three', 0)
        self.assertEqual(set(p.profiles), {'two', 'three'})

    def test_directional_pp(self):
        pp = PpPairs()
        pp.timing = WaitProfiles()
        def record(n, sender, r, t, count=256):
            pp.add(dict(event='entered', op='Send' if r==sender else 'Recv', count=count,
                        bytes=2*count, rank=r, peer=1-r, peer_ordinal=n, op_count=2*n+sender,
                        comm_hash='a'), t*MS, (5, 15))
        for n in range(1, 10):
            record(n, 0, 0, n*100)
            record(n, 0, 1, n*100+5)
        record(10, 0, 0, 1000)
        self.assertFalse(list(pp.candidates(1199*MS, lambda _: True)))
        roots = list(pp.candidates(1200*MS, lambda _: True))
        self.assertEqual([(z['source_rank'],z['peer']) for z in roots], [(15,5)])
        record(10, 0, 1, 1300)
        self.assertEqual(len(next(iter(pp.timing.profiles.values()))[0]), 9)
        record(1, 1, 1, 1400)
        record(11, 0, 0, 1400, count=64)
        self.assertEqual([p.review_ns for p in pp.open.values()], [500*MS,500*MS])

    def test_no_lookahead_or_outlier_poisoning(self):
        cfg = Config(baseline_rounds=4)
        p = SlowProfile(cfg)
        def update(i, high, low):
            return p.observe(i*MS, {0:dict(duration_ns=low*MS), 1:dict(duration_ns=high*MS)}, cfg, True)
        for i in range(4):
            update(i, 10, 8)
        for i in range(4, 9):
            self.assertEqual(update(i, 22, 17), (10, 'dynamic'))
        self.assertEqual(update(9, 1300, 1000), (22, 'dynamic'))
        for i in range(10, 90):
            self.assertEqual(update(i, 1300, 1000), (22, 'dynamic'))
        self.assertEqual(p.rolling.accepted, 5)
        self.assertEqual(p.fast_reference, 17)
        for i in range(90, 140):
            update(i, 7, 6)
        self.assertEqual(update(140, 7, 6), (7, 'dynamic'))
        self.assertEqual(p.fast_reference, 6)

    def test_freeze(self):
        cfg = Config(baseline_rounds=4, rolling_baseline=False)
        p = SlowProfile(cfg)
        for i in range(50):
            base, source = p.observe(i*MS, {0:dict(duration_ns=(10 if i<4 else 25)*MS)}, cfg)
        self.assertEqual((base, source, p.rolling.accepted), (10, 'dynamic', 0))

    def test_deep_pipeline_slots_are_not_exchangeable(self):
        pp = PpPairs()
        pp.timing, pp.timing_period = WaitProfiles(), 16
        t = 0
        for i in range(16*10):
            for rank in [0,1]:
                pp.add(dict(event='entered',op='Send' if not rank else 'Recv',count=2,bytes=8,
                            rank=rank,peer=1-rank,peer_ordinal=i+1,op_count=i+1,
                            comm_hash='a'), t, (0,8))
                t += (2524 if i%16==8 else 30)*MS
        self.assertEqual(len(pp.timing.profiles),16)
        self.assertGreater(pp.pairs['a',0,8,153].review_ns, 2500*MS)
        self.assertEqual(pp.pairs['a',0,8,154].review_ns,200*MS)

    def test_pair_scale_keeps_learning_after_warmup(self):
        from ccld.analyzer.ccld_analyze import SlowWindows
        from ccld.tests.test_pair_wait import row
        cfg = Config(baseline_rounds=4, baseline_scope='signature', ring_wait_phases=True)
        windows = SlowWindows('0011',cfg,lambda event: None)
        for i in range(48):
            start = 100*i+1
            states = {r:dict(row(r,start,start+(10 if i<4 else 18)),op_count=i,event='complete')
                      for r in (0,1)}
            windows.add(i,states,2,rank_hosts={0:'a',1:'a'})
        profile, = windows.profiles.values()
        self.assertEqual(len(profile.pair_scale.samples),31)
        self.assertTrue(all(x[1]==18*MS for x in profile.pair_scale.samples))

    def test_live_ablation_is_separate_from_candidate_age(self):
        from unittest.mock import patch
        from ccld.analyzer.joint_live import LiveJoint
        with patch.dict("os.environ", {"DENSE_ROLLING_BASELINE":"0","DENSE_ADAPTIVE_WAIT":"1"}):
            self.assertFalse(LiveJoint('test',{},lambda x: None).cfg.rolling_baseline)
        with patch.dict("os.environ", {"DENSE_ROLLING_BASELINE":"1","DENSE_ADAPTIVE_WAIT":"0"}):
            self.assertTrue(LiveJoint('test',{},lambda x: None).cfg.rolling_baseline)


class MissingCandidates(unittest.IsolatedAsyncioTestCase):
    async def test_noncontiguous_rank_spaces_and_display(self):
        from ccld.tools.pathvector.passive_decision import decide
        from ccld.analyzer.rank_evidence import RankView
        reports = []
        async def lookup(c, n, rank):
            return ('not_entered' if rank in (17,41) else 'active', False)
        result = await decide('ab', 37, (9,17,25,41), None, lookup)
        self.assertEqual(result['candidate_ranks'], [1,3])
        self.assertEqual(result['candidate_global_ranks'], [17,41])
        self.assertEqual(result['ranks'], [])
        view = RankView(reports.append, aligned_dp=True)
        view.accept(dict(result,event='classification',axis='dp',comm_hash='ab',op_count=37,roots=[]), {}, 10)
        found, = reports
        self.assertEqual((found['kind'],found['candidate_global_ranks']), ('absence_snapshot',[17,41]))
        self.assertEqual((found['roots'],found['ranks'],found['comm_hash'],found['op_count']), ([],[],'ab',37))
        self.assertTrue(found['advisory'])

    async def test_unknown_blocks_attribution_and_returning_member_is_excluded(self):
        from ccld.tools.pathvector.passive_decision import decide
        for status in ('unknown','changed'):
            reads = {}
            async def lookup(c, n, rank):
                reads[rank] = reads.get(rank,0)+1
                if rank == 3:
                    if status=='unknown':
                        return 'unknown',False
                    if reads[rank]>1:
                        return 'active',True
                return ('active' if rank==0 else 'not_entered', False)
            result = await decide('ab', 37, (0,1,2,3), None, lookup)
            if status == 'unknown':
                self.assertNotIn('candidate_global_ranks', result)
            else:
                self.assertEqual(result['candidate_global_ranks'], [1,2])
            self.assertEqual(result['ranks'], [])
