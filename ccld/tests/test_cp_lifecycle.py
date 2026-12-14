"""Regression controls for causal admission, precise expiry and partial telemetry."""
from pathlib import Path
import os, sys, unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments/dense-hierarchy'))
from placement import layout, tag
from ccld.analyzer.dense_lifecycle import OperationView, CompletedWait, MS
from ccld.analyzer.context_parallel import ContextTracker
from ccld.analyzer.cp_path import ForwardDependencies


class Candidates(unittest.TestCase):
    def setUp(self):
        self.out=[];self.audit=[]
        self.v=OperationView(self.out.append,self.audit.append,True,limit=8)
        self.row=dict(event='classification',kind='H1',axis='dp',scope='host_pre_enqueue_late',
                      comm_hash='d',op_count=4,ranks=[1])
        self.v.accept(self.row,{'d':1},MS)
    def poll(self,n=500,ranks=(1,)):
        self.v.poll(n*MS,set(),active={('d',4):ranks})
    def test_active(self):
        self.poll(110)
        self.assertFalse(self.out)
        self.poll()
        self.assertEqual(self.out[0]['candidate_global_ranks'],[1])
        self.v.primary(dict(event='source_decision',axis='dp',comm_hash='d',op_count=4,roots=[1]),501*MS)
        self.assertEqual([e['kind']for e in self.out],['dp_pending','dp_resolved'])
        self.assertTrue(all(not e['roots']for e in self.out))
    def test_no_old_op_or_multi_after_terminal(self):
        self.v.native(dict(event='complete',op='AllReduce',comm_hash='d',op_count=4),20*MS)
        self.v.accept(self.row,{'d':1},30*MS)
        multi=dict(self.row,ranks=[],candidate_global_ranks=[0,1],reason='multiple_missing_upstream_unresolved')
        self.v.accept(multi,{'d':1},50*MS)
        self.poll()
        self.assertFalse(self.out)
        self.assertEqual(self.audit[0]['reason'],'completed')
        self.v.accept(dict(multi,op_count=5),{'d':1},510*MS)
        self.assertEqual(self.out[0]['candidate_global_ranks'],[0,1])
    def test_rank_change_requires_own_age(self):
        self.v.accept(dict(self.row,ranks=[2]),{'d':1},119*MS)
        self.poll(140,(2,))
        self.assertFalse(self.out)
        self.poll(350,(2,))
        self.v.invalidate('d',351*MS)
        self.assertEqual([e['kind'] for e in self.out],['dp_pending','dp_withdrawn'])
    def test_missing_cut_and_healthy_end(self):
        self.poll(500,())
        self.poll(530)
        self.v.poll(600*MS,set(),final=True)
        self.assertFalse(self.out)
        self.assertFalse(self.v.pending)


class History(unittest.TestCase):
    def run_one(self,variant):
        results=[]
        h=CompletedWait({'a':('tp',(5,6)),'b':('dp',(5,13))},{0:(0,0),1:(0,0)},results.append)
        h.note(dict(event='source_decision',axis='tp',kind='upstream_admission',rank=6,roots=[6],
            comm_hash='a',op_count=43,observed_ns=20*MS,basis='open_framework_call_and_missing_native_endpoint'))
        h.observe(dict(event='work_link',native=variant!='proxy',rank=5,src=['a',43],dst=['b',9],
                       entry_ns=10*MS,wait_ns=15*MS,dst_ns=21*MS))
        h.observe(dict(event='linked_terminal',comm_hash='a',op_count=43,rank=0,
                       start_mono_ns=(9 if variant=='identity' else 10)*MS,mono_ns=50*MS))
        if variant=='live':
            h.note(dict(event='chain_evidence',kind='tp_dp_stream',comm_hash='a',op_count=43,waiter=5,consumer=['b',9]))
        for i in (0,1):
            for event,t in [('entered',(44 if variant=='clocks' else 35) if i else 21),('complete',55)]:
                if variant=='incomplete' and i and event=='complete':continue
                h.observe(dict(event=event,op='AllReduce',rank=i,_origin=i,mono_ns=t*MS,comm_hash='b',op_count=9))
        if variant=='withdrawn':h.note(dict(event='source_withdrawn',axis='tp',comm_hash='a',op_count=43))
        if variant=='gap':h.invalidate('a')
        h.finish(80*MS,set())
        h.finish(90*MS,set())
        return results
    def test_positive_lower_bound(self):
        row,=self.run_one('positive')
        self.assertEqual((row['rank'],row['waiter'],row['overlap_lower_ns']),(6,5,5*MS))
        self.assertFalse(row['roots'] or row['active'])
    def test_no_certificate(self):
        for case in ('clocks','incomplete','proxy','identity','withdrawn','live','gap'):
            with self.subTest(case=case):self.assertFalse(self.run_one(case))


class Context(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        self.tracker=ContextTracker(self.rows.append)
        self.group=(0,1,2,3)
        self.event=dict(comm_hash='a',rank=0,peer=1,native_p2p=True,peer_ordinal=1,op='Send',
                        op_count=7,event='entered',count=8,world_size=4,datatype='float')
    def ingest(self,dt,**kw):
        self.tracker.ingest(dict(self.event,**kw),dt*MS,self.group)
    def test_markers(self):
        for inter in (True,False):
            for n,tp,pp,cp in [(16,2,2,2),(32,2,2,4),(64,4,2,2),(10240,8,16,4),(16,4,2,1)]:
                g=layout(n,tp,pp,cp,inter)
                ids=[tag(a,m)for a,gs in g.items()for m in gs]
                self.assertEqual(len(ids),len(set(ids)))
                for a,groups in g.items():
                    self.assertEqual(sorted(r for m in groups for r in m),list(range(n)))
                if cp>1:self.assertTrue(all(any(set(c)<=set(d)for d in g['dp']) for c in g['cp']))
        self.assertEqual(layout(16,4,2)['dp'][0],(0,4))
        self.assertEqual(layout(16,4,2,1,True)['dp'][0],(0,8))
    def test_coverage_loss(self):
        self.ingest(0)
        self.tracker.poll(700*MS,False)
        self.assertFalse(self.rows)
        self.tracker.poll(710*MS)
        self.ingest(750,event='frame_loss')
        self.tracker.poll(2000*MS)
        self.assertEqual([r['event'] for r in self.rows],['cp_missing','cp_withdrawn','cp_coverage_gap'])
        self.assertFalse(self.tracker.active)
    def test_changed_type_does_not_accuse(self):
        self.ingest(0)
        self.ingest(1,op='Recv',rank=1,peer=0,datatype='int')
        self.assertIn('a',self.tracker.gapped)
        self.assertTrue(all(not r['roots'] for r in self.rows))
    def test_collective_mismatch(self):
        self.ingest(0,native_p2p=False,op='AllGather')
        self.ingest(1,native_p2p=False,op='ReduceScatter',rank=1)
        self.assertEqual(self.rows[-1]['reason'],'collective_mismatch')
    def test_new_fault_after_release(self):
        self.ingest(0)
        self.ingest(1,event='cp_wait_begin',blocking=True,batch=[[0,1,1],[3,0,1]])
        self.ingest(2,rank=3,peer=0,peer_ordinal=2,op_count=8)
        self.tracker.poll(600*MS)
        self.assertEqual([r['event']for r in self.rows],['cp_missing','cp_waiting'])
        self.ingest(620,op='Recv',rank=1,peer=0)
        self.ingest(625,event='cp_wait_end',batch=[[0,1,1],[3,0,1]])
        self.tracker.poll(630*MS)
        self.tracker.poll(650*MS)
        self.assertEqual(self.rows[-1]['event'],'cp_withdrawn')
        self.tracker.poll(1250*MS)
        self.assertEqual(self.rows[-1]['candidate_global_ranks'],[0])
    def test_no_implicit_device_wait(self):
        self.ingest(0)
        self.ingest(2,rank=3,peer=0,peer_ordinal=2,op_count=8)
        self.tracker.poll(600*MS)
        self.assertEqual([r['event'] for r in self.rows],['cp_missing','cp_missing'])


class ScopedForward(unittest.TestCase):
    def test_direction_and_peer(self):
        groups={'a':('cp',(0,2)),'b':('tp',(0,1)),'c':('pp',(0,8))}
        items=[];f=ForwardDependencies(groups,items.append)
        edge=dict(event='cp_path_open',synchronous=True,comm_hash='a',cp=['a','AllGather',7],
                  rank=0,tp=['b',6],pp=['c',8,3])
        f.ingest(edge)
        x=dict(comm='c',source_rank=0,peer=8,direction='send',ordinal=3,witness=['c',8,1],review_ns=400*MS)
        part=dict(roots=[x,dict(x,direction='recv'),dict(x,ordinal=4)],cp_open=[(tuple(edge['cp']),(2,))],
                  pp_open=[tuple(x['witness'])])
        f.review([part],500*MS)
        self.assertEqual(len(part['roots']),2)
        self.assertEqual(items[0]['event'],'pp_blocked')
        part['roots']=[]
        f.ingest(dict(edge,event='cp_path_tp'))
        f.ingest(dict(edge,event='cp_path_end'))
        f.review([part],520*MS)
        f.review([part],700*MS)
        self.assertFalse(part['roots'])
        f.review([part],950*MS)
        self.assertTrue(part['roots'][0]['rechecked_after_dependency'])
    def test_no_scope_no_suppression(self):
        f=ForwardDependencies({'a':('cp',(0,2))},lambda x:None)
        f.ingest(dict(event='cp_path_open',synchronous=False,comm_hash='a',rank=0,cp=['a','AllGather',1],pp=[],tp=[]))
        self.assertFalse(f.calls)
        self.assertEqual(f.stats['untrusted_declaration'],1)

    def test_blocked_pp_input_does_not_hide_a_later_independent_cp_delay(self):
        groups={'a':('cp',(0,2)),'b':('tp',(0,1)),'c':('pp',(0,8))}
        items=[];f=ForwardDependencies(groups,items.append)
        edge=dict(event='cp_path_recv',synchronous=True,comm_hash='a',cp=['a','AllGather',7],
                  rank=0,tp=['b',6],pp=['c',8,3],receive=['c',8,0,3])
        f.ingest(edge)
        notice=dict(event='cp_missing',comm_hash='a',op='AllGather',endpoint=[],op_count=7,
                    candidate_global_ranks=[0],review_ns=400*MS)
        part=dict(roots=[],items=[notice],cp_open=[(tuple(edge['cp']),(0,))],pp_receives=[('c',8,0,3)])
        f.review([part],550*MS)
        self.assertEqual(part['items'][0]['event'],'cp_waiting_for_pp')
        self.assertFalse(part['items'][0]['candidate_global_ranks'])
        f.ingest(dict(edge,event='cp_path_open'))
        part.update(items=[],pp_receives=[])
        f.review([part],600*MS)
        f.review([part],800*MS)
        self.assertFalse(items)
        f.review([part],1010*MS)
        self.assertEqual(items[0]['candidate_global_ranks'],[0])
        self.assertTrue(items[0]['rechecked_after_dependency'])

    def test_unrelated_receive_is_not_evidence(self):
        groups={'a':('cp',(0,2)),'b':('tp',(0,1)),'c':('pp',(0,8))}
        items=[];f=ForwardDependencies(groups,items.append)
        edge=dict(event='cp_path_recv',synchronous=True,comm_hash='a',cp=['a','AllGather',7],
                  rank=0,tp=['b',6],pp=['c',8,3],receive=['c',8,0,3])
        f.ingest(edge)
        notice=dict(event='cp_missing',comm_hash='a',op='AllGather',endpoint=[],op_count=7,
                    candidate_global_ranks=[0],review_ns=400*MS)
        part=dict(roots=[],items=[notice],cp_open=[(tuple(edge['cp']),(0,))],pp_receives=[('c',8,0,4)])
        f.review([part],550*MS)
        self.assertEqual(part['items'][0]['event'],'cp_missing')
        self.assertFalse(f.deferred)

class CommunicatorClose(unittest.TestCase):
 def test_close_is_per_member(self):
  rows=[];t=ContextTracker(rows.append);g=(0,8)
  e=dict(event='entered',op='AllGather',comm_hash='a',world_size=2,rank=0,op_count=3,count=10,datatype='f32')
  t.ingest(e,1,g)
  t.ingest(dict(e,event='complete'),2,g)
  t.ingest(dict(e,event='comm_end'),3,g)
  self.assertFalse(t.gapped)
  t.ingest(dict(e,rank=1),4,g)
  t.ingest(dict(e,event='complete',rank=1),5,g)
  t.ingest(dict(e,event='comm_end',rank=1),6,g)
  self.assertFalse(t.gapped)
  self.assertEqual(t.stats['AllGather_complete'],1)
 def test_full_close_reports_incomplete(self):
  rows=[];t=ContextTracker(rows.append);g=(0,8)
  e=dict(event='entered',op='AllGather',comm_hash='a',world_size=2,rank=0,op_count=3,count=10,datatype='f32')
  t.ingest(e,1,g)
  t.ingest(dict(e,event='comm_end'),2,g)
  t.ingest(dict(e,event='comm_end',rank=1),3,g)
  self.assertEqual(rows[-1]['reason'],'incomplete_at_close')
