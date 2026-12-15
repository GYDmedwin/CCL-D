import unittest as u
from types import SimpleNamespace as NS
import struct
from ccld.analyzer.multiring import MultiRing,Round
from ccld.analyzer.clock_bounds import ClockBounds
from ccld.tools.decode_async_wait import WaitDecoder
from ccld.analyzer.dense_runtime.boot import with_bootstrap
from ccld.analyzer.dense_runtime.memoize import versioned,memoized
from ccld.analyzer.dense_runtime.coalesce import QueuedSnapshots
from ccld.tools.decode_ccld_binary import Event
from ccld.analyzer.dense_runtime.cohort import classify
def raw(kind, seq, world=16):
    e = Event()
    e.magic, e.version, e.type = 0x444c4343, 1, kind
    e.hash, e.rank, e.nranks = 31, 0, world
    e.seq, e.nowNs, e.windowNs = seq, 12, 4
    e.op, e.algorithm, e.protocol = b'AllReduce', b'Ring', b'Simple'
    e.reason = b'ring_wait_v1'
    e.nChannels = 2
    e.reserved = 3 if kind == 7 else 0
    for j in range(2):
        e.channels[j].id = j
        e.channels[j].parent = world - 1
    return bytes(e)
def streamtest(raw,wp=8):
 out=[];q=QueuedSnapshots(out.append,min_world=wp)
 for x in raw:q.append(x)
 q.flush()
 return out,q.stats
def stamp(raw,now):
 b=bytearray(raw);struct.pack_into('<Q',b,32,now);return bytes(b)
class Compress(u.TestCase):
 @classmethod
 def setUpClass(cls):
    cls.work=[raw(2,1),raw(2,2)]
    cls.idle=[raw(7,2),raw(3,2)]
 def pairs(self,start=1,end=6,delta=10):
    return [stamp(v,i*delta*1000000)for i in range(start,end)for v in self.idle]
 def test_bound(self):
    src=self.work+self.pairs(1,31)
    b,s=streamtest(src);self.assertEqual(len(b),2+2*4)
    self.assertEqual(s['coalesced_pairs'],26)
 def test_frontier(self):
    for src in [self.work[-1:]+self.pairs(),self.work+self.pairs(delta=120)]:
        self.assertEqual(streamtest(src)[0],src)
 def test_never_remove_changes(self):
    for pos in [40,48,72,104,184,232,302,306,310,314,333,440]:
        b=self.work+self.pairs(1,4)
        row=bytearray(b[-1]);row[pos]^=1;b[-1]=bytes(row)
        self.assertEqual(streamtest(b)[0],b)
 def test_break(self):
    for kind in (1,6,8,11):
        v=bytearray(self.work[0]);v[8]=kind
        b=self.work+self.pairs(1,3)+[bytes(v)]+self.pairs(3,6)
        self.assertEqual(streamtest(b)[0],b)
 def test_partial_and_backwards(self):
    b=self.work+self.pairs(1,3)+self.pairs(1,2)+self.idle[:1]
    self.assertEqual(streamtest(b)[0],b)
 def test_dp2_unchanged(self):
    src=[raw(2,1,2),raw(2,2,2)]+[raw(k,2,2)for k in (7,3)*7]
    self.assertEqual(streamtest(src)[0],src)
 def test_dynamic_refresh_and_frontier(self):
    out=[];q=QueuedSnapshots(out.append,refresh_ns=500_000_000)
    for z in self.work+self.pairs(1,9,100):q.append(z)
    self.assertEqual(q.stats['coalesced_pairs'],5)
    q.append(raw(4,1))
    tail=self.pairs(9,11,100)
    for z in tail:q.append(z)
    q.flush()
    self.assertEqual(out[-len(tail):],tail)
class TestModel(u.TestCase):
 def model(self):
    self.out=[];clock=versioned(ClockBounds)()
    m=with_bootstrap(memoized(MultiRing))(clock,self.out.append,hang_s=1)
    for r in range(2):m.register('a',r,2,r+10,'h')
    self.x=m.get(('a',1));self.x.first=1
    self.x.entered={0:{'mono_ns':123},1:{'mono_ns':124}}
    return m
 def test_recover(self):
    m=self.model()
    m.admission(('a',1),self.x);m.admission(('a',1),self.x)
    self.assertEqual(m.stats['deferred_admission'],1)
    self.assertIsNone(self.x.cutoff)
    m.clocks.add(1,NS(host='h',epoch=1,agent_ns=120,lower_ns=-1,upper_ns=1))
    m.admission(('a',1),self.x)
    self.assertIsNotNone(self.x.cutoff)
 def test_conflict(self):
    m=self.model()
    for i in (1,2):m.clocks.add(1,NS(host='h',epoch=i,agent_ns=120,lower_ns=-1,upper_ns=1))
    m.admission(('a',1),self.x);self.assertIsNone(self.x.cutoff)
 def test_cold_real_absence(self):
    m=self.model()
    m.observe_layout(dict(g=11,dp=[11,20],tp=[10,11],first=24))
    del self.x.entered[1]
    m.report(('a',1),self.x,'H1',[1],[],'prefix',1000000100)
    self.assertFalse(self.out)
    m.report(('a',1),self.x,'H1',[1],[],'prefix',2000000100)
    self.assertEqual(self.out[0]['roots'],[11])
 def test_warm(self):
    m=self.model()
    m.observe_layout(dict(g=11,dp=[11,20],tp=[10,11],first=24))
    m.observe_remote(11,2,24)
    del self.x.entered[1]
    m.report(('a',1),self.x,'H1',[1],[],'prefix',1000000100)
    self.assertEqual(self.out[0]['roots'],[11])
 def test_no_layout(self):
    m=self.model()
    del self.x.entered[1]
    m.report(('a',1),self.x,'H1',[1],[],'prefix',1000000100)
    self.assertEqual(self.out[0]['roots'],[11])
 def cold_group(self):
    m=self.model()
    for r in range(8):
        m.register('b',r,8,r,'h')
        m.observe_layout(dict(g=r,dp=[r,r+8],tp=list(range(8)),first=24))
    m.done['b']=21
    x=m.get(('b',22))
    def arrive(r,t):
        m.ingest(dict(event='entered',comm_hash='b',op_count=22,world_size=8,
                      mono_ns=t,op='AllReduce',rank=r,count=32),t)
    for r in (0,1,2,4,7):
        arrive(r,1)
    def vote(t):
        m.report(('b',22),x,'H1',sorted(set(range(8))-set(x.entered)),[],'prefix',t)
    return m,x,arrive,vote
 def test_cold_group_stagger(self):
    m,x,arrive,vote=self.cold_group()
    vote(1_010_000_000)
    arrive(3,1_120_000_000)
    arrive(5,1_130_000_000)
    vote(2_005_000_000)
    self.assertFalse(self.out)
    arrive(6,2_080_000_000)
    self.assertFalse(self.out)
    self.assertEqual(m.cold,dict(deferred=1,partial=2,arrived=1))
 def test_cold_group_true_absence(self):
    m,x,arrive,vote=self.cold_group()
    vote(1_010_000_000)
    arrive(3,1_320_000_000)
    for t in (1_350_000_000,1_510_000_000,2_310_000_000):vote(t)
    self.assertFalse(self.out)
    vote(2_320_000_000)
    self.assertEqual(self.out[0]['roots'],[5,6])
    self.assertEqual(m.cold['expired'],1)
 def test_cold_group_unmatched(self):
    for mode in ('warm','unknown','mismatch'):
        with self.subTest(mode=mode):
            m,x,arrive,vote=self.cold_group()
            if mode=='warm':m.observe_remote(5,2,24)
            if mode=='unknown':del m.layout[3]
            if mode=='mismatch':m.layout[6]['tp']=[0,1,2,3,4,5,6,12]
            vote(1_010_000_000)
            self.assertEqual(self.out[0]['roots'],[3,5,6])
 def test_cold_group_quiet_limit(self):
    m,x,arrive,vote=self.cold_group()
    vote(1_010_000_000)
    vote(2_000_000_001)
    self.assertEqual(self.out[0]['roots'],[3,5,6])
class Cohort(u.TestCase):
    def test_frontier(self):
        def make(i, moving):
            rows=[]
            for j in range(6):
                t=2_000_000_000+j*70_000_000+i*1000
                channels={k:[1,0,2048*(j+1),0] if moving else [0,0,0,0] for k in range(4)}
                rows.append([t,t,channels])
            return rows
        for sender in range(8):
            group=[dict(rank=i,via=i+8,comm=str(i),samples=make(i,i!=sender),
                    blocked=make(i,False),cutoff=1_000_000_000,error=10_000) for i in range(8)]
            self.assertEqual(classify(group,8)['rank'],sender)
        for case in ('equal','two','credit','short','late','width','mix','duplicate','different','stale','frozen','peermoved'):
            with self.subTest(case=case):
                import copy
                a=copy.deepcopy(group)
                if case=='equal':a[7]['samples']=a[5]['samples']
                if case=='two':a[2]['samples']=a[7]['samples']
                if case=='credit':a[3]['samples'][4][2][0][3]+=1
                if case=='short':a[3]['blocked'].pop()
                if case=='late':a[5]['cutoff']=a[2]['samples'][2][1]
                if case=='width':a.pop()
                if case=='mix':a[2]['samples'][2][2][0][0]+=1
                if case=='duplicate':a[0]['comm']=a[2]['comm']
                if case=='different':del a[0]['samples'][0][2][0]
                if case=='stale':a[1]['error']=26_000_000
                if case=='frozen':a[4]['samples'][3][2][0][2]=a[4]['samples'][2][2][0][2]
                if case=='peermoved':a[0]['blocked'][2][2][1][0]=1
                self.assertIsNone(classify(a,8))
