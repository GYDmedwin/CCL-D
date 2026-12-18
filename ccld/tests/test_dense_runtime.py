"""Check causal decisions independent of alarms emitted during the training run."""
import unittest
from types import SimpleNamespace as NS
from collections import OrderedDict
from ccld.analyzer.dense_runtime.chain import Chain, MS
def rnd(e):
 return NS(entered=e,bad=False,closed=False,last={},posted={'H1'})
class Cases(unittest.TestCase):
 def setUp(self):
  self.a=Chain()
  self.now=600*MS
  self.p=OrderedDict()
  self.m=NS(members={'dp':{0:6,1:14},'emb':{0:2,1:6},'pp':{0:2,1:6,2:10,3:14}},
    rounds={('dp',10):rnd({0:{'op':'AllReduce','count':256,'mono_ns':110}}),
            ('emb',11):rnd({0:{'op':'AllReduce','count':2048,'mono_ns':120}})},
    invalid=set(),done={'emb':10},hosts={('dp',0):0,('emb',0):1,('emb',1):0,('pp',1):0,('pp',0):1},
    hang=1000*MS,watermarks={0:0,1:0})
  self.row=dict(event='source',kind='H1',comm_hash='emb',op_count=11,roots=[6])
  for g in (2,6):
   self.a.notice(dict(event='layout26',g=g,node=int(g==2),tie=2048,first=256,nb=1,pp=[2,6],dp=[g,g+8]),self.m,self.now)
  self.out=[]
  self.arb=NS(paths=self.p)
 def accept(self):
  return self.a.accept(self.row,self.m,self.arb,self.now)
 def tick(self,t):self.a.tick(self.m,t*MS,self.out.append)
 def test_healthy(self):
  self.assertIsNone(self.accept());self.tick(3200);self.assertEqual([],self.out)
  x=self.m.rounds['emb',11];x.entered[1]={}
  self.tick(3500);self.assertFalse(self.a.held or self.out or x.posted)
 def test_true_late(self):
  self.assertIsNone(self.accept())
  self.m.rounds['dp',10].last[0]={'event':'complete'}
  self.tick(800);self.tick(1810);self.assertFalse(self.out)
  self.m.watermarks={0:1910*MS,1:1799*MS}
  self.tick(1910);self.assertFalse(self.out)
  self.m.watermarks[1]=1800*MS;self.tick(1911);self.tick(2000)
  self.assertEqual(len(self.out),1)
  self.assertEqual((self.out[0]['event'],self.out[0]['roots']),('source',[6]))
 def test_combined(self):
  self.assertIsNone(self.accept())
  for g in [15,14]:
   self.a.remember(dict(event='affected',comm_hash='dp',op_count=10,root_rank=g))
  self.tick(900);self.tick(1300)
  self.assertEqual(self.out[0]['upstream_roots'],[14,15])
  self.m.rounds['emb',11].closed=True;self.tick(1400)
  self.assertEqual(len(self.out),1)
 def test_unknown_predecessor(self):
  self.assertIsNone(self.accept());self.m.invalid.add('dp');self.tick(900)
  self.assertEqual(self.out[0]['event'],'unresolved')
 def test_prerequisites(self):
  for attr,v in [('nb',2),('tie',0),('first',257),('node',9)]:
   old=self.a.layout[6][attr];self.a.layout[6][attr]=v
   self.assertIs(self.accept(),self.row);self.a.layout[6][attr]=old
  self.m.done['emb']=9;self.assertIs(self.accept(),self.row);self.m.done['emb']=10
  self.m.members['dup']=self.m.members['dp'];self.m.rounds['dup',10]=self.m.rounds['dp',10]
  self.m.hosts['dup',0]=0;self.assertIs(self.accept(),self.row)
 def prepare(self):
  for g in (2,6):self.a.layout[g]['pp']=[2,6,10,14]
  self.m.members['dn']={0:2,1:10}
  self.row.update(comm_hash='dn',op_count=10,roots=[2])
  self.m.rounds['dn',10]=rnd({1:{}})
  self.key=(('tp',3360,3),('pp',20,3),10)
  self.p[self.key]=(self.now,dict(edge='pp',via=14,recv=('pp',30,2),src=('tp',3360,3),root=15))
  def send(n,r,peer,op):
   e=dict(native_p2p=True,comm_hash='pp',op_count=n,rank=r,peer=peer,op=op,peer_ordinal=40,count=512,mono_ns=25,event='entered')
   self.a.observe(e);return e
  send(20,3,2,'Send');send(30,2,3,'Recv')
  for n,r,g in [(31,1,6),(32,0,2)]:
   send(n,r,r+1,'Recv')
   self.a.notice(dict(event='pulse26',k=('pp',n,r),node=int(g==2),g=g,b=25,f=29,t=34),self.m,self.now)
  self.send=send
 def test_transit(self):
  self.prepare();a=self.accept()
  self.assertEqual((a['event'],a['root_rank'],len(a['chain'])),('affected',15,2))
  self.now+=181*MS;self.assertIs(self.accept(),self.row)
 def test_competing_send(self):
  self.prepare();self.send(42,2,1,'Send');self.assertIs(self.accept(),self.row)
 def test_broken_hop(self):
  self.prepare()
  k=('pp',31,1);u=self.a.live[k]
  self.a.live[k]=('Recv',2,41,512,25);self.assertIs(self.accept(),self.row)
  self.a.live[k]=u;self.a.pulses.pop(k);self.assertIs(self.accept(),self.row)
 def test_ambiguous(self):
  self.prepare();self.p[(('tp2',3360,3),('pp',20,3),10)]=self.p[self.key]
  self.assertIs(self.accept(),self.row)
if __name__=='__main__':unittest.main(verbosity=2)
