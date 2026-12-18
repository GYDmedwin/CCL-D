"""Real native evidence must remain necessary for a CP host admission."""
from pathlib import Path
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ccld.analyzer.cp_admission import ContextAdmissions, ScopeSampler, cp_forward, MS


class TestHostAdmission(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        self.b=SimpleNamespace(reg={('c',0):(2,(0,31))},actor={(0,31):1},invalid=set())
        self.a=ContextAdmissions({'c':('cp',(1,3)),'p':('pp',(1,9))},self.b,{0:(0,0)},self.rows.append)
        self.x=dict(global_rank=1,serial=4,pid=31,operation='SendRecv',peer=3,ordinal=1,
                    count=512,dtype='ncclFloat32',members=[1,3],start=MS,pp_tail=[9,4,4])
        self.k=('c','SendRecv',1,3,1)
        self.op=(self.k,(1,),(512,'ncclFloat32'))
        self.part=dict(cp_reviewed=[self.op],roots=[],items=[])

    def sample(self, t=250, **changes):
        self.a.sample(dict(global_rank=1,sampled=t*MS,call=dict(self.x,**changes)))

    def cut(self,t=280,complete=True):
        self.a.review([self.part], t*MS, complete)

    def primary(self):
        return [r for r in self.rows if r['event']=='boundary_evidence']

    def prove(self):
        self.sample(220)
        self.sample(250)
        self.cut()

    def test_frontier(self):
        self.part['cp_reviewed'] += [(('c','SendRecv',3,1,i),(1,),(512,'ncclFloat32')) for i in range(1,15)]
        self.prove()
        self.cut()
        self.assertEqual(1,len(self.primary()))
        self.assertEqual(1,self.a.stats['incidents'])
        self.assertEqual([1,3],self.primary()[0]['endpoint'])
        self.part['cp_reviewed']=[]
        self.cut()
        self.assertFalse(self.a.incidents)
        self.part['cp_reviewed']=[self.op]
        self.cut()
        self.assertEqual(1,len(self.primary()))

    def test_candidate_only(self):
        self.cut()
        self.assertFalse(self.primary())
        self.assertEqual(1,self.a.stats['incidents'])

    def test_exact_ordinal(self):
        self.x.update(ordinal=2)
        self.prove()
        self.assertFalse(self.primary())

    def test_native_sequence(self):
        self.a.native(dict(event='entered',rank=0,comm_hash='c',op='Send',peer=1,peer_ordinal=1,native_p2p=True))
        self.prove()
        self.assertFalse(self.primary())

    def test_gather(self):
        self.a.native(dict(event='entered',rank=0,comm_hash='c',op='AllReduce',op_count=1))
        self.x.update(operation='AllGather',ordinal=2,peer=None)
        self.part['cp_reviewed']=[(('c','AllGather',2),(1,3),(512,'ncclFloat32'))]
        self.prove()
        self.assertEqual([1],[q['rank'] for q in self.primary()])
        self.assertEqual(2,self.a.stats['incidents'])

    def test_wrong_signature_or_process(self):
        for k,v in [('count',128),('pid',32),('dtype','ncclInt32'),('members',[3,1]),('peer',9)]:
            self.sample(210,**{k:v})
            self.sample(250,**{k:v})
            self.cut()
            self.assertFalse(self.primary())

    def test_stale(self):
        self.sample(200)
        self.sample(225)
        self.cut(400)
        self.assertFalse(self.primary())

    def test_ambiguous_clock(self):
        self.a.clocks[0]=(0,50*MS)
        self.prove()
        self.assertFalse(self.primary())

    def test_single_sample(self):
        self.sample(240)
        self.cut()
        self.assertFalse(self.primary())

    def test_ended(self):
        self.sample(200)
        self.sample(230)
        self.a.sample(dict(global_rank=1,sampled=240*MS,call={}))
        self.cut()
        self.assertFalse(self.primary())

    def test_partial(self):
        self.sample(200)
        self.sample(225)
        self.cut(250,False)
        self.cut()
        self.assertFalse(self.primary())

    def test_lost(self):
        self.a.native(dict(event='coverage_gap',comm_hash='c'))
        self.prove()
        self.assertFalse(self.primary())

    def test_pp_contract(self):
        self.a.prefix[('p',1,'Send',9)]=3
        self.part['roots']=[dict(comm='p',direction='send',source_rank=1,peer=9,ordinal=x) for x in (4,5)]
        self.prove()
        self.assertEqual('downstream',self.part['roots'][0].get('presentation'))
        self.assertNotIn('cp_predecessor',self.part['roots'][1])

    def test_atomic_reader(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ,
                NCCL_CCLD_NODE_SOCKET=str(Path(td)/'agent.sock'),DENSE_CP_CALLS='1'):
            sampler=ScopeSampler(td,0)
            with cp_forward(1,[1,3],4,'SendRecv',1,512,'ncclFloat32',3):
                samples=list(sampler.poll(MS))
                self.assertEqual(samples[0]['call']['pid'],os.getpid())
            self.assertEqual(list(sampler.poll(30*MS))[0]['call'],{})
            self.assertEqual(list(Path(td).iterdir()),[])

    def test_registration_in_later_cut(self):
        row=dict(event='entered',rank=0,comm_hash='late',op='Send',peer=1,peer_ordinal=1,native_p2p=True)
        self.a.native(row)
        self.assertEqual(1,self.a.waiting)
        self.a.groups['late']=('pp',(1,9))
        self.a.bind(['late'])
        self.a.native(dict(row,peer_ordinal=2))
        self.assertNotIn('late',self.a.disabled)
        self.assertEqual(2,self.a.prefix['late',1,'Send',9])
        self.assertEqual(0,self.a.waiting)

    def test_missing_ordinal_is_not_repaired(self):
        self.a.native(dict(event='entered',rank=0,comm_hash='p',op='Send',peer=1,peer_ordinal=3,native_p2p=True))
        self.assertIn('p',self.a.disabled)

    def test_same_rank_independent_pp_after_cp(self):
        w=('p',99,1)
        self.b.reg['p',0]=(2,(0,31))
        self.a.prefix['p',1,'Send',9]=3
        self.a.pp_seen['p',9,'Recv',1]=(4,256,'ncclFloat32',99)
        self.part.update(roots=[dict(comm='p',source_rank=1,direction='send',peer=9,
                                     witness=w,ordinal=4,endpoint_count=256)],pp_open=[w])
        self.prove()
        self.assertEqual('downstream',self.part['roots'][0]['presentation'])
        self.part.update(roots=[],cp_reviewed=[])
        self.x.update(operation='PpSend',count=256,ordinal=4,members=[1,9],peer=9,start=310*MS)
        self.sample(490)
        self.sample(540)
        self.cut(555)
        self.assertEqual(['cp','pp'],[r['axis']for r in self.primary()])
        self.cut(560)
        self.assertEqual(2,len(self.primary()))

    def test_pp_close_not_reopened(self):
        self.test_same_rank_independent_pp_after_cp()
        self.part.update(pp_open=[])
        self.cut(580)
        self.assertFalse(self.a.pp_pending)

    def test_deferred_blocker(self):
        self.a.review([self.part],280*MS,True,{(self.k,1)})
        self.assertFalse(self.a.incidents)
