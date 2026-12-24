"""Same reporting contract for online, Watch and standard replay."""
import unittest
from ccld.analyzer.results import report_roots, RankMaps, compact
from ccld.analyzer.ccld_analyze import _locate_progress
from ccld.analyzer.alltoall import ExchangeBook

class Votes(unittest.TestCase):
    def row(self, k, n=8, **kw):
        m=RankMaps()
        for i in range(n):
            m.observe(dict(event='comm_init',comm_hash='abc',world_size=n,
                           rank=i,global_rank=8+i,global_world_size=64))
        return m.enrich(dict(dict(kind=k,comm_hash='abc',op_count=9,roots=[]),**kw))

    def pick(self, row, expected, kind):
        before=dict(row)
        x=report_roots(row)
        self.assertEqual(row,before)
        self.assertEqual(x['global_roots'],expected)
        self.assertEqual(x['root_kind'],kind)
        self.assertEqual(compact(x)['global_roots'],expected)
        self.assertEqual(report_roots(x),x)
        self.assertEqual(x['kind'],row['kind'])
        return x

    def test_h1_recovery(self):
        r=self.row('resolved',late_entry_ranks=[3],confirmed_kind='H1',
             verified_condition='late_entry_timeout',admission_witnesses={'3':2})
        self.pick(r,[11],'H1')
        self.assertEqual(report_roots(dict(r,admission_witnesses={})).get('roots'),[])

    def test_h2_unique_majority_not_unanimity(self):
        r=self.row('H2',category='exchange',exchange_status='byte_mismatch',
                   mismatch_edges=[dict(src=i,dst=j,send_bytes=3,recv_bytes=7)
                                   for i,j in [(1,2),(1,4),(3,6)]],mismatch_count=3)
        x=self.pick(r,[9],'H2')
        self.assertEqual(x['inference']['roles']['participant']['support'],2)
        for bad in [dict(unknown_edges=1),dict(rank_mapping_status='conflict'),
                    dict(mismatch_edges_omitted=1)]:
            self.assertFalse(report_roots(dict(r,**bad))['roots'])

    def test_h2_partial_display(self):
        out=[]
        n=24
        b=ExchangeBook(out.append)
        for i in range(n):
            b.add(dict(event='comm_init',comm_hash='abc',rank=i,world_size=n,
                       global_rank=i+8,global_world_size=64))
        for i in range(n):
            a=[[8,8] for _ in range(n)]
            if i==1:
                for j in range(2,22):
                    a[j][0]+=1
            if i==22:a[23][0]+=1
            b.add(dict(event='exchange',op='AllToAllv',comm_hash='abc',rank=i,world_size=n,
                       op_count=9,start_mono_ns=2,mono_ns=3,phase='declared',peer_base=0,pairs=a))
        b.close()
        self.assertTrue(out[0]['mismatch_edges_omitted'])
        self.pick(out[0],[9],'H2')

    def test_h3_channels(self):
        states={i:dict(algorithm='ring',channels=[dict(id=j,send_count=x,recv_count=0)
                for j,x in enumerate(v)])for i,v in enumerate([[1,1,4],[2,2,2],[5,5,5]])}
        d={}
        _locate_progress(d,states,3,[],100)
        self.assertEqual(d['roots'],[0,1])
        r=self.row(d.pop('kind'),n=3,**d)
        self.pick(r,[8],'H3')
        self.assertEqual(report_roots(dict(r,progress_ballots=r['progress_ballots'][:1])),dict(r,progress_ballots=r['progress_ballots'][:1]))

    def test_s1(self):
        r=self.row('detected',candidate_kind='S1',compute_candidates=[5],
                   evidence_scope='local_admission_skew',supporting_ops=[8,9])
        self.pick(r,[13],'S1')
        for change in [dict(supporting_ops=[8,8]),dict(supporting_ops=[8,10]),
                       dict(rank_mapping_status='unresolved'),dict(provisional=True),
                       dict(global_compute_candidates=None),dict(evidence_scope='shared_wait')]:
            self.assertEqual(report_roots(dict(r,**change))['roots'],[])

    def test_s2_split_ballots(self):
        def vote(seq):
            return self.row('S2',communication_candidates=[1,2],
                            stalled_edges=[dict(src=i,dst=j) for i,j in seq])
        self.pick(vote([(1,4),(2,5),(1,6)]),[9],'S2')
        self.assertEqual(report_roots(vote([(1,4),(1,4),(2,5)]))['roots'],[])
        self.assertEqual(report_roots(vote([(1,4),(2,4),(2,5),(1,6)]))['roots'],[])

    def test_s3_keep_both_roles(self):
        r=self.row('S3',compute_candidates=[4],communication_candidates=[1,2],
                   matched_receivers={'4':{'receivers':[1,2,3]}},
                   stalled_edges=[dict(src=i,dst=j)for i,j in [(1,3),(1,5),(2,6)]])
        x=self.pick(r,[9,12],'S3')
        self.assertEqual(x['global_compute_roots'],[12])
        self.assertEqual(x['global_communication_roots'],[9])
        self.assertFalse(report_roots(dict(r,stalled_edges=[]))['roots'])

    def test_single_call_receiver_majority(self):
        r=self.row('undetermined',category='exchange',candidate_kind='S1',
                   exchange_status='consistent',peer_coverage='complete',
                   candidate_ranks=[3],entry_scope='fresh_admission',
                   receiver_ballots={'3':dict(receivers=[0,2,4,5],positive_peers=7,fresh_excess_ns=1)})
        # Receivers independently identify a participant, but all saw
        # one transfer. No repeated anomaly until a second fresh episode.
        seen=report_roots(r)
        self.assertEqual(seen['global_observed_late_ranks'],[11])
        self.assertEqual(seen['global_roots'],[])
        self.assertEqual(seen['attribution_status'],'observed_late_only')
        self.assertNotIn('root_kind',seen)
        self.assertEqual(report_roots(seen), seen)
        for peers in ([0,0,0,0],[0,2,4],[0,2,3,4]):
            t=dict(r,receiver_ballots={'3':dict(receivers=peers,positive_peers=7,fresh_excess_ns=1)})
            self.assertEqual(report_roots(t)['roots'],[])
        self.assertFalse(report_roots(dict(r,peer_coverage='partial'))['roots'])

    def test_distinct_entry_proofs_can_corroborate_the_same_participant(self):
        r=self.row('S1',category='exchange',entry_scope='late_admission',roots=[3],
                   compute_roots=[3],prior_receiver_vote={'rank':3,'op_count':6})
        self.assertEqual(report_roots(r)['attributed_ops'],[6,9])
        for prior in ({'rank':4,'op_count':6},{'rank':3,'op_count':9}):
            self.assertNotIn('attributed_ops',report_roots(dict(r,prior_receiver_vote=prior)))

    def test_s2_service_with_disputed_compute(self):
        r=self.row('undetermined',method='ring_service_and_local_admission',
                   service_basis='whole_group_direction',admission_status='unresolved',
                   compute_candidates=[0,2,3],communication_candidates=[1],
                   service_ballots={'0':1,'3':1,'7':6})
        x=self.pick(r,[9],'S2')
        self.assertEqual(x['communication_roots'],[1])
        self.assertFalse(x.get('compute_roots'))
        self.assertEqual(x['admission_status'],'unresolved')
        self.assertFalse(report_roots(dict(r,service_ballots={'0':1,'3':2}))['roots'])
        self.assertFalse(report_roots(dict(r,compute_candidates=[1]))['roots'])

    def test_signature_precedes_stream_loss(self):
        from ccld.analyzer.ccld_analyze import admission_mismatch
        states = {r:dict(event='snapshot', comm_hash='a', op_count=4, rank=r,
                         op='AllReduce' if r else 'AllGather', datatype='float', count=8)
                  for r in range(4)}
        def read(s):
            return admission_mismatch('a', 4, s, 4, on_stream_loss=True)
        self.assertIsNone(admission_mismatch('a', 4, states, 4))
        self.assertEqual(read(states)['roots'], [0])
        self.assertIsNone(read({r:e for r,e in states.items() if r}))
        for change in [dict(op_count=5), dict(comm_hash='b'), dict(_terminal_conflict=True),
                       dict(event='dropped'), dict(coverage='completion_only'), dict(op='Send')]:
            self.assertIsNone(read({**states, 0: dict(states[0], **change)}))
        self.assertEqual(read({**states, 2:dict(states[2], op='AllGather')})['roots'], [])

    def test_majority_over_single_minority_keeps_original(self):
        x=self.row('S2', roots=[2], communication_roots=[2], communication_candidates=[1,2],
                   stalled_edges=[dict(src=i,dst=j) for i,j in [(1,4),(2,5),(1,6)]])
        r=self.pick(x,[9],'S2')
        self.assertEqual(r['global_communication_roots'],[9])
        self.assertEqual(r['inference']['before']['global_roots'],[10])
        self.assertEqual(r['inference']['roles']['communication']['alternatives'],{'2':1})


    def test_support_is_exact_never_fills_a_gap(self):
        row=self.row('S1', roots=[3], compute_roots=[3], category='exchange',
                     matched_receivers={'3':dict(basis='fresh_admission_and_receiver_contrast',
                                                  operations=[5,9], receivers=[0,1,4])})
        out=report_roots(row)
        self.assertEqual(out['attributed_ops'], [5,9])
        self.assertEqual(out['attribution_at_op'], 9)
        for change in (dict(op_count=10),dict(provisional=True),dict(rank_mapping_status='unresolved')):
            self.assertNotIn('attributed_ops',report_roots(dict(row,**change)))

    def test_direction_identifies_service_before_repeat(self):
        row=self.row('detected',method='paired_ring_roles',supporting_ops=[9],
                     compute_candidates=[],communication_candidates=[1],
                     service_ballots={'1':1,'2':1,'3':7})
        self.pick(row,[9],'S2')
        self.assertFalse(report_roots(dict(row,service_ballots={'1':7,'2':7,'3':1}))['roots'])
        self.assertFalse(report_roots(dict(row,service_ballots={}))['roots'])
        row=self.row('S2',roots=[1],communication_roots=[1],method='paired_ring_roles',
                     service_supporting_ops=[8,9],supporting_ops=[6,7,8,9])
        self.assertEqual(report_roots(row)['attributed_ops'],[8,9])

    def test_peer_entry_and_role_separation(self):
        row=self.row('detected',candidate_kind='S1',entry_check='verified_local_entry',
                     compute_candidates=[2],entry_ballots={'5':2,'6':2},supporting_ops=[9])
        self.pick(row,[10],'S1')
        self.assertFalse(report_roots(dict(row,entry_ballots={}))['roots'])
        self.assertFalse(report_roots(dict(row,entry_check='inherited'))['roots'])
        verified=self.row('S1',roots=[2],compute_roots=[2],entry_check='verified_local_entry',
                          supporting_ops=[8,9])
        self.assertEqual(report_roots(verified)['attributed_ops'],[8,9])
        self.assertNotIn('attributed_ops',report_roots(dict(verified,communication_candidates=[3])))


    def test_group_summary_excludes_first_call_timeline(self):
        import json
        from types import SimpleNamespace
        from ccld.analyzer.results import format_rows
        args=SimpleNamespace(group_summary=True,summary_only=False,report=False)
        first=self.row('S1',category='slow',roots=[2],compute_roots=[2],
                       entry_check='verified_local_entry',supporting_ops=[8,9])
        later=dict(first,op_count=20,supporting_ops=[19,20])
        outputs=list(format_rows([first,later],RankMaps(),args))
        self.assertEqual(len(outputs),1)
        group=json.loads(outputs[0])
        self.assertEqual(group['records'],2)
        self.assertNotIn('attributed_ops',group)
        self.assertNotIn('attribution_at_op',group)

    def test_directional_nomination(self):
        first=self.row('detected',category='slow',method='paired_ring_roles',
            evidence_scope='whole_call',max_overlap_ms=0,compute_candidates=[],
            communication_candidates=[2],wait_deficit_support={'2':3},
            operation_profile={'n_channels':4},supporting_ops=[9])
        v=self.pick(first,[10],'S2')
        self.assertEqual(v['inference']['roles']['communication']['basis'],'bilateral_channels')
        for change in [dict(wait_deficit_support={'2':2}),dict(compute_candidates=[1]),
                       dict(wait_deficit_support={'3':3}),dict(communication_candidates=[1,2]),
                       dict(max_overlap_ms=10),dict(provisional=True),
                       dict(local_entry_outliers=[3]),dict(wait_deficit_support={'2':6})]:
            self.assertFalse(report_roots(dict(first,**change)).get('global_roots'))

    def test_direction_after_release(self):
        second=self.row('undetermined',category='slow',method='paired_ring_roles',
            evidence_scope='release_relative',max_overlap_ms=0,compute_candidates=[],
            communication_candidates=[2],admission_status='bounded',service_scope='after_admission',
            supporting_ops=[7,9],service_supporting_ops=[7,9])
        v=self.pick(second,[10],'S2')
        self.assertEqual(v['attributed_ops'],[7,9])
        for change in [dict(admission_status='unresolved'),dict(service_supporting_ops=[9]),
                       dict(communication_candidates=[1,2]),dict(compute_candidates=[1]),
                       dict(max_overlap_ms=1),dict(service_supporting_ops=[9,9],supporting_ops=[9,9])]:
            self.assertFalse(report_roots(dict(second,**change)).get('global_roots'))
