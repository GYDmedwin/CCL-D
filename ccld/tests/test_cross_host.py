import copy
from types import SimpleNamespace as NS
from ccld.analyzer.dense_runtime.chain import Chain
NS_PER_MS=10**6
now=5_000*NS_PER_MS
ms=NS_PER_MS
s=2**63
class Model:
    def time(self,c,r,t):return t-ms,t+ms
def trial(kind):
 a=Chain();m=Model()
 m.invalid=set()
 m.members={'p':{0:0,1:1},'t':{0:1,1:2,2:3},'d':{0:0,1:4}}
 m.hosts={('p',1):'A',('p',0):'B',('t',0):'A'}
 arb=NS(roots={('t',6):2},paths={})
 a.layout={0:dict(pp=[0,1],tp=[0],dp=[0,4]),1:dict(pp=[0,1],tp=[1,2,3],dp=[1,5])}
 q=('p',s+18,1);v=('p',s+31,0)
 a.live[q]=('Send',0,71,310,now-210*ms);a.live[v]=('Recv',1,71,310,now-390*ms)
 def pulse(v):
    a.notice(dict(event='pulse26',k=v,g=0,b=now-350*ms,f=now-320*ms,t=now-50*ms,node='B'),m,now)
 pulse(v)
 row=dict(event='remote_send',node='A',src=('t',6,0),dst=q,peer=0,ordinal=71,count=310,root=2,via=1,
     entry_ns=now-380*ms,wait_ns=now-220*ms,consumer_ns=now-210*ms,at=now-40*ms,edge='pp',remote=True)
 if kind=='wrong_peer':row['peer']=1
 if kind=='order':row['ordinal']=70
 if kind=='size':row['count']=311
 if kind=='root':row['root']=3
 if kind=='time':row['wait_ns']=now
 if kind=='old':row['at']=now-200*ms
 if kind=='no_pulse':a.pulses.clear()
 if kind=='stale_pulse':a.pulses[v][1]['t']=now-200*ms
 if kind=='ambiguous':
    k=('p',s+51,0);a.live[k]=a.live[v];pulse(k)
 if kind=='closed':del a.live[q]
 if kind=='invalid':m.invalid.add('p')
 if kind=='host':m.hosts['p',0]='A'
 if kind=='source_missing':arb.roots.clear()
 if kind=='other_group':a.layout[0]['pp']=[0,2]
 if kind=='absent_clock':m.time=lambda *a:None
 if kind=='expired':now_at=now-250*ms
 else:now_at=now
 assert a.notice(row,m,now_at)
 hit=a.trace(m,arb,'d',0,now)
 assert bool(hit)==(kind=='live'),(kind,hit)
 print(kind,'PASS')
def test_cross_host():
    for k in ('live','wrong_peer','order','size','root','time','old','no_pulse','stale_pulse','ambiguous','closed','invalid','host','source_missing','other_group','absent_clock','expired'):
        trial(k)
