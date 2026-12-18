from ccld.analyzer.joint import JointDecision, MS
from copy import deepcopy
import unittest


class ExactLinks(unittest.TestCase):
    def setUp(self):
        self.groups={'tp':('tp',[0,1,2,3]),'dp':('dp',[0,4]),'pp':('pp',[3,11]),'m':('dp',[3,7])}
        self.j=JointDecision('a',self.groups,revision_ms=100,retention_ms=500)
        self.s=dict(event='source_decision',axis='tp',rank=3,roots=[3],comm_hash='tp',op_count=2041)
        self.e=dict(event='chain_evidence',axis='tp',kind='tp_dp_stream',rank=3,comm_hash='tp',
                    op_count=2041,waiter=0,consumer=['dp',21],native=True,tp_ns=1,wait_ns=2,dp_ns=3)
        self.r=dict(category='slow',kind='S2',group='ring',comm_hash='dp',op_count=21,
                    communication_roots=[1],roots=[1])
        self.p=dict(event='source_decision',axis='pp',rank=11,roots=[11],comm_hash='pp',
                    direction='send',ordinal=144,peer=3,witness=['pp',47,0])
        self.q=dict(self.e,axis='pp',kind='pp_tp_dp_queue',comm_hash='pp',rank=11,waiter=3,
                    ordinal=144,witness=['pp',47,0],relay_rank=0,first_ns=0,tail=['tp',91],
                    missing_tp=['tp',90],missing_dp=['m',21],queue=['tp',91,0,88,11])
    def send(self,*rows,now=0):
        return [e for row in rows for e in self.j.ingest(row,now*MS,'a')]
    def test_tp_prior(self):
        original=deepcopy(self.r)
        a,b,r=self.send(self.s,self.e,self.r)
        self.assertEqual(r['presentation'],'downstream')
        self.assertEqual((r['roots'],r['communication_roots'],r['local_roots']),([],[],[1]))
        self.assertEqual((r['local_kind'],r['upstream_links'][0]['rank']),('S2',3))
        self.assertEqual((a,b,self.r),(self.s,self.e,original))
    def test_pp_both_orders(self):
        direct=self.send(self.p,self.q,self.r)[-1]
        self.setUp()
        old=self.send(self.r)[0]
        after=self.send(self.p,self.q,now=99)[-1]
        self.assertEqual(old['roots'],[1])
        self.assertEqual(after['supersedes'],old['verdict_id'])
        self.assertEqual(after['upstream_links'],direct['upstream_links'])
        ref=after['upstream_links'][0]
        self.assertEqual((ref['rank'],ref['direction'],ref['peer'],ref['ordinal'],ref['witness']),
                         (11,'send',3,144,['pp',47,0]))
    def test_reversed(self):
        first=self.send(self.r)[0]
        revision=self.send(self.s,self.e,now=100)[-1]
        self.assertEqual((revision['supersedes'],revision['roots']),(first['verdict_id'],[]))
        self.assertEqual(self.send(self.e,now=100),[self.e])
    def test_late(self):
        self.send(self.r)
        self.assertEqual(len(self.send(self.s,self.e,now=101)),2)
    def test_ttl(self):
        self.send(self.s,self.e)
        self.assertEqual(self.send(self.r,now=501)[0]['roots'],[1])
    def test_bad_pp_edges(self):
        self.send(self.p)
        for k,v in dict(ordinal=145,witness=['pp',99,0],queue=[],tail=['tp',92],
                        relay_rank=3,first_ns=3,waiter=0).items():
            self.send(dict(self.q,**{k:v}))
        self.assertEqual(self.send(self.r)[0]['roots'],[1])
    def test_tp_no_proof(self):
        self.send(self.s)
        for k,v in dict(native=False,wait_ns=4,consumer=['dp',22],rank=1,waiter=2,op_count=7).items():
            self.send(dict(self.e,**{k:v}))
        self.assertEqual(self.send(self.r)[0]['roots'],[1])
    def test_no_source(self):
        self.assertEqual(self.send(self.e,self.r)[-1]['roots'],[1])
    def test_independent_and_c4(self):
        local=dict(self.r,comm_hash='m',kind='S1')
        independent=dict(self.s,axis='dp',comm_hash='m',op_count=21)
        rows=self.send(self.s,independent,self.e,local,dict(self.r,op_count=22))
        self.assertEqual([r['roots'] for r in rows if r.get('category')=='slow'],[[1],[1]])
        self.assertEqual(rows[1],independent)
    def test_keep_mixed(self):
        s3=dict(self.r,kind='S3',roots=[0,1],compute_roots=[0])
        self.assertEqual(self.send(s3)[0]['roots'],[0,1])
    def test_detected(self):
        d=dict(self.r,kind='detected',roots=[],communication_roots=[])
        out=self.send(self.s,self.e,d)[-1]
        self.assertEqual((out['local_kind'],out['roots']),('detected',[]))
    def test_epoch_close(self):
        self.send(self.s,self.e)
        self.assertEqual(self.j.ingest(self.r,1,'b'),[])
        self.send(dict(event='comm_end',comm_hash='dp'),now=1)
        self.assertEqual(self.send(self.r,now=2)[0]['roots'],[1])
    def test_gap(self):
        gap=dict(event='coverage_gap',comm_hash='tp')
        self.assertEqual(self.send(self.p,gap,self.q,self.r)[-1]['roots'],[1])
    def test_gap_after_evidence(self):
        self.send(self.s,self.e,self.r)
        out=self.send(dict(category='coverage_gap',comm_hash='tp'))[-1]
        self.assertEqual((out['event'],out['roots']),('ring_attachment_withdrawn',[1]))
    def test_incomplete_and_wrong_kind(self):
        self.send(self.s,self.e)
        for row in (dict(self.r,group='tree'),dict(self.r,kind='H3')):
            self.assertEqual(self.send(row),[row])
    def test_bounded(self):
        self.j=JointDecision('a',self.groups,limit=2)
        for n in range(5):
            self.send(dict(self.r,op_count=n))
        self.assertEqual((len(self.j.pending),self.j.evictions),(2,3))
