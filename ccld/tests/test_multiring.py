import unittest
from ccld.analyzer.multiring import MultiRing

class Clock:
    def offset(self,host,t,end):
        return (0,0) if host else None

class Observer(unittest.TestCase):
    def setUp(self):
        self.items=[]
        self.m=MultiRing(Clock(),self.items.append,hang_s=1,limit=16,max_samples=6)
        for c,m in [('a',(4,0,5,6)),('b',(0,8)),('c',(8,2,7,9))]:
            for r,g in enumerate(m): self.m.register(c,r,len(m),g,'node')

    def edge(self,c,r,pc,pr,active=True,t=40):
        self.m.ingest(dict(event='wait_observation',world_size=len(self.m.members[c]),comm_hash=c,
                           rank=r,op_count=2,producer_comm=pc,producer_rank=pr,producer_op=2,
                           wait_id=22,active=active,mono_ns=t),t)
    def get(self,c,rs):
        x=self.m.get((c,2))
        x.entered={r:dict(mono_ns=20,world_size=len(self.m.members[c]))for r in rs}
        x.last={r:dict(event='snapshot',duration_ns=1100000000)for r in rs}
        x.first=1
        self.m.done[c]=1
        return x
    def test_two_hops(self):
        self.get('a',[1,2,3]);self.get('b',[1]);d=self.get('c',[1,2,3])
        self.edge('b',0,'a',1)
        self.edge('c',0,'b',1)
        self.m.report(('c',2),d,'H1',[0],[],'prefix',87)
        self.assertEqual(self.items[0]['event'],'affected')
        self.assertEqual(self.items[0]['frontier'],[('a',2)])
    def test_member_overlap_alone(self):
        self.get('a',[1,2,3]);x=self.get('b',[1])
        self.m.report(('b',2),x,'H1',[0],[],'prefix',50)
        self.assertEqual(self.items[0]['event'],'source')
    def test_stale_and_mismatched_identity(self):
        self.get('a',[1,2,3]);x=self.get('b',[1])
        self.edge('b',0,'a',1);self.edge('b',0,'a',1,False,t=50)
        self.assertFalse(self.m.predecessor(('b',2),x,0))
        x.edges.clear();self.edge('b',0,'a',2)
        self.assertFalse(self.m.predecessor(('b',2),x,0))
    def test_incomplete_delivery_cannot_be_absence(self):
        self.get('a',[1,2,3]);self.m.tick(1500000001,{'node':50})
        self.assertEqual(self.items,[])
        self.m.tick(1500000001,{'node':1500000001})
        self.assertEqual(self.items[0]['roots'],[4])
    def test_loss_and_pressure(self):
        self.get('a',[1,2,3]);self.m.gap_at('a','loss')
        self.m.tick(1500000001,{'node':1500000001})
        self.assertEqual([x['event'] for x in self.items],['coverage_gap'])
        for i in range(50):self.m.get(('b',i))
        self.assertLessEqual(len(self.m.rounds),16)
        self.assertIn('b',self.m.invalid)
    def test_one_operation_cannot_vote_repeatedly(self):
        x=self.get('a',[0,1,2,3])
        for i in range(99):self.m.confirm(('a',2),x,('S2',None,2),'prefix',i)
        self.assertEqual(self.items,[])
    def test_gap_breaks_votes(self):
        for n in (1,3,4):
            x=self.m.get(('a',n));x.closed=True
            self.m.confirm(('a',n),x,('S2',None,1),'complete',30)
        self.assertEqual(self.items,[])
        x=self.m.get(('a',5));self.m.confirm(('a',5),x,('S2',None,1),'prefix',30)
        self.assertEqual(self.items[0]['device'],[0])
    def test_signature_change_breaks_votes(self):
        for n in (1,2,3):
            x=self.m.get(('a',n));x.closed=True;x.sig=(123 if n!=2 else 234,)
            self.m.confirm(('a',n),x,('S2',None,1),'complete',30)
        self.assertEqual(self.items,[])
    def test_no_sole_source_for_tie(self):
        x=self.get('a',[0,1,2,3])
        self.m.report(('a',2),x,'H3',[],[0,1],'prefix',10)
        self.assertEqual(self.items[0]['event'],'unresolved')
    def test_queued_train_of_calls_is_not_three_votes(self):
        for n in range(1,5):
            x=self.m.get(('a',n));x.queued={1};x.closed=True
            self.m.confirm(('a',n),x,('S2',None,0),'complete',50)
        self.assertEqual(4,self.m.stats['overlap_candidates'])
        self.assertEqual(self.items,[])
    def test_identity_conflict_degrades(self):
        self.m.register('a',3,4,0,'node')
        self.assertEqual(self.items[-1]['event'],'coverage_gap')
        self.assertIn('a',self.m.invalid)
    def test_closed_evidence_is_evicted_before_live(self):
        pinned=self.m.get(('a',1))
        for n in range(1,100):
            x=self.m.get(('b',n));x.closed=True
        self.assertIs(pinned,self.m.get(('a',1)))
        self.assertEqual(len(self.m.rounds),self.m.limit)
        self.assertEqual(self.items,[])
    def test_compaction_retains_post_entry_anchors(self):
        for r in range(4):
            self.m.ingest(dict(event='entered',comm_hash='a',op_count=2,world_size=4,
                rank=r,mono_ns=5,op='AllReduce',count=42,datatype='float32'),10)
        for t in range(10,80):
            self.m.ingest(dict(event='snapshot',comm_hash='a',op_count=2,world_size=4,
                rank=0,mono_ns=t,start_mono_ns=5,duration_ns=t-5,op='AllReduce',
                count=42,datatype='float32',protocol='Simple',algorithm='Ring',wait_probe=True),t)
        x=self.m.rounds['a',2]
        self.assertEqual([e['mono_ns']for e in x.anchor[0]],[10,11])
        self.assertEqual([e['mono_ns']for e in x.history[0]],list(range(74,80)))
    def test_progress_precludes_watchdog(self):
        x=self.get('a',range(4))
        x.history={r:[dict(mono_ns=i*100000000,start_mono_ns=3,
            channels=[dict(id=0,send_count=2,recv_count=1)])for i in range(6)]for r in range(4)}
        x.last={r:h[-1]for r,h in x.history.items()}
        scores={r:3 for r in x.last}
        self.assertTrue(self.m.stationary(x,scores))
        x.history[2][-3]['channels'][0]['recv_count']=0
        self.assertFalse(self.m.stationary(x,scores))
        x.history[2]=x.history[2][-2:]
        self.assertFalse(self.m.stationary(x,scores))
    def test_large_transfers_do_not_mask_late_entry(self):
        for n in range(1,4):
            k='a',n
            x=self.m.get(k);x.sig=(123,)
            x.entered={r:{}for r in range(4)}
            x.last={r:dict(duration_ns=240000000)for r in range(4)}
            self.m.profiles['a',x.sig]=[(230000000,5000000)]*20
            x.cutoff=1;x.spread=280000000;x.late=0;x.pre={1:2,2:3,3:8}
            self.m.slow(k,x,2,True)
            x.closed=True
        self.assertEqual([(q['kind'],q['roots'])for q in self.items],[('S1',[4])])
    def test_startup_absence_rechecks_and_promotes(self):
        x=self.get('a',[1,2,3])
        self.m.rounds['a',1]=self.m.rounds.pop(('a',2));self.m.done.clear()
        self.m.tick(1100000000,{'node':1100000000})
        self.assertTrue(x.startup)
        self.assertEqual(self.items,[])
        self.m.tick(2300000000,{'node':1900000000})
        self.assertEqual(self.items,[])
        self.m.tick(2400000000,{'node':2300000000})
        self.assertEqual(self.items[0]['roots'],[4])
    def test_explicit_relay_survives_missing_local_vote(self):
        a=self.get('a',range(4));a.vote=('S2',None,2)
        b=self.get('b',range(2));b.entered[0]['mono_ns']=60
        b.late=0;b.spread=40
        d=self.get('c',[1,2,3])
        self.edge('b',0,'a',1);self.edge('b',0,'a',1,False,t=50)
        self.edge('c',0,'b',1,t=70)
        self.m.report(('c',2),d,'H1',[0],[],'prefix',87)
        self.assertEqual(self.items[0]['frontier'],[('a',2)])
        b.spread=0
        d.posted.clear()
        self.m.report(('c',2),d,'H1',[0],[],'prefix',88)
        self.assertEqual(self.items[1]['frontier'],[('b',2)])
    def test_relay_cannot_swallow_device_evidence(self):
        self.get('a',range(4))
        b=self.get('b',range(2));b.entered[0]['mono_ns']=60
        b.late=0;b.spread=40;b.vote=('S3',0,1)
        d=self.get('c',[1,2,3])
        self.edge('b',0,'a',1);self.edge('b',0,'a',1,False,t=50)
        self.edge('c',0,'b',1,t=70)
        self.m.report(('c',2),d,'H1',[0],[],'prefix',87)
        self.assertEqual(self.items[0]['frontier'],[('b',2)])
