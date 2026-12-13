import unittest
from ccld.analyzer.joint_live import LiveJoint


class PostCompletionTests(unittest.TestCase):
    def setUp(self):
        self.out = []
        self.live = LiveJoint('unit', {'bucket': ('dp', [19, 4]), 'tp': ('tp',[19,7])},
                              self.out.append, dp_phase=True)
        self.live.hosts['bucket'] = {0:'h',1:'h'}
        self.verdict = dict(category='slow', group='ring', kind='S3', comm_hash='bucket',
                            op_count=11, roots=[0,1], compute_roots=[0], communication_roots=[1],
                            pair_entry_ns=[200000000,100000000], method='pair_post_entry_wait',
                            pair_confirmations=2)
        self.fence = dict(event='input_fence', comm_hash='bucket', op_count=11,
                          call_id=13, batch_gen=4, batch_size=1, batch_index=0, coalesced=True,
                          global_rank=19, entry_ns=200000000, enqueue_started_ns=101000000,
                          enqueue_returned_ns=199000000)

    def decisions(self):
        return [r for r in self.out if r['event']=='dp_phase_decision']

    def test_late_confirmation_and_global_coordinates(self):
        self.live.slow(self.verdict)
        self.assertFalse(self.decisions())
        self.live.native(self.fence)
        self.live.native(self.fence)
        event, = self.decisions()
        self.assertEqual(event['roots'], [4,19])
        self.assertEqual(event['compute_roots'], [19])
        self.assertEqual(event['communication_roots'], [4])
        self.assertEqual(event['phase'],'post_completion')
        self.assertEqual(self.out[0]['roots'], [0,1])
        self.assertEqual(event['parent_verdict_id'],self.out[0]['verdict_id'])

    def test_unbound_admission_never_becomes_a_source(self):
        self.live.slow(dict(self.verdict,kind='S1',roots=[0],communication_roots=[]))
        for key,value in [('call_id',None),('batch_size',2),('batch_index',1),
                          ('batch_gen',False),('op_count',10),('global_rank',4),
                          ('entry_ns',200000001),('coalesced',False)]:
            self.live.native(dict(self.fence, **{key:value}))
        self.assertFalse(self.decisions())

    def test_short_local_enqueue(self):
        self.live.native(dict(self.fence, enqueue_started_ns=185000000))
        self.live.slow(self.verdict)
        self.assertFalse(self.decisions())

    def test_verified_upstream_retracts_independent_decision(self):
        self.live.native(self.fence)
        self.live.slow(self.verdict)
        decision, = self.decisions()
        self.live.publish(dict(event='source_decision', axis='tp',comm_hash='tp',rank=7,roots=[7],op_count=8))
        self.live.publish(dict(event='chain_evidence', native=True, axis='tp',kind='tp_dp_stream',
                               comm_hash='tp',op_count=8,rank=7,waiter=19,consumer=['bucket',11],
                               tp_ns=12,wait_ns=14,dp_ns=20))
        self.assertEqual(self.out[-1]['event'],'dp_phase_withdrawn')
        self.assertEqual(self.out[-1]['parent_verdict_id'],decision['parent_verdict_id'])

    def test_duplicate_or_gapped_evidence(self):
        self.live.native(self.fence)
        self.live.native(dict(self.fence,call_id=20))
        self.live.slow(self.verdict)
        self.assertFalse(self.decisions())
        self.live.publish(dict(event='coverage_gap', comm_hash='bucket'))
        self.live.native(self.fence)
        self.assertFalse(self.decisions())

    def test_no_duplicate_live_alert(self):
        self.live.publish(dict(event='source_decision',axis='dp',comm_hash='bucket',rank=19,
                               roots=[19],op_count=11))
        self.live.native(self.fence)
        self.live.slow(self.verdict)
        self.assertFalse(self.decisions())

    def test_s2_needs_no_framework_delay(self):
        self.live.slow(dict(self.verdict,kind='S2',roots=[1],compute_roots=[]))
        self.assertEqual(self.decisions()[0]['communication_roots'], [4])
        self.live.publish(dict(event='coverage_gap',comm_hash='bucket'))
        self.assertEqual(self.out[-1]['event'],'dp_phase_withdrawn')
