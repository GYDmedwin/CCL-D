from types import SimpleNamespace as S
from ccld.analyzer.dense_runtime.execution_pair import review,stamp,MS
def run(case):
    now=10_000*MS
    rows=[]
    def e(r,j):
        c=[dict(id=k,ring_prev=1-r,ring_next=1-r,send_count=r,recv_count=0,wait_data_spins=r*(1+j)*2000,wait_credit_spins=int(case=='credit')) for k in (0,1)]
        if case=='both_zero':
            for z in c:z['send_count']=z['wait_data_spins']=0
        if case=='asymmetric' and r:c[1]['wait_data_spins']=0
        return dict(rank=r,world_size=2,op='AllReduce',count=8,op_count=1,comm_hash='a',n_channels=2,channels=c,wait_probe=True,event='snapshot',mono_ns=now-(6-j)*62*MS)
    hist={r:[e(r,j) for j in range(6)]for r in (0,1)}
    x=S(bad=False,closed=False,posted=set(),queued=False,first=MS,history=hist,last={r:z[-1]for r,z in hist.items()},entered={r:dict(op='AllReduce',count=8,mono_ns=99)for r in (0,1)})
    m=S(members={'a':{0:2,1:3},'b':{0:2,1:3,2:4}},hosts={('a',0):'h',('a',1):'g'},watermarks={'h':now,'g':now},invalid=set(),done={},rounds={('a',1):x},hang=1000*MS,time=lambda c,r,t:(t-100,t+100))
    a=S(ready={('a',1,r):dict(event='ready_input',node='hg'[r],dst=['a',1,r],rank=2+r,precursor=['b',5,r],entry=99,checked=100,begin=75,wait=81,at=102,generation=2) for r in (0,1)})
    g=S(layout={r:dict(nb=1,dp=[2,3],tp=[2,3,4],first=8)for r in [2,3]},match=lambda m,k,h:sorted(m.members[k].values())==h)
    if case=='stale':m.watermarks['h']=1
    if case=='multi':g.layout[2]['nb']=5
    if case=='late_ready':a.ready['a',1,1].update(checked=now-MS,at=now)
    if case=='one_ready':del a.ready['a',1,1]
    if case=='other_epoch':a.ready['a',1,1]['entry']=98
    if case=='queue':x.queued=True
    if case=='none':hist[0]=hist[0][2:]
    if case=='invalid':m.invalid.add('a')
    for row in a.ready.values():
        stamp(m,row)
    if case=='bad_source':a.ready['a',1,1]['precursor']=['b',5,0]
    if case=='wrong_dp':a.ready['a',1,1]['dst'][1]=2
    if case=='no_clock':del a.ready['a',1,0]['checked_bounds']
    if case=='no_live':m.time=lambda c,r,t:None
    if case=='too_wide':a.ready['a',1,0]['checked_bounds']=(1,26*MS)
    if case=='archived':
        m.time=lambda c,r,t:None if t<now-2_000*MS else (t-100,t+100)
    if case=='forgotten':
        m.time=lambda c,r,t:None
        stamp(m,a.ready['a',1,0])
        m.time=lambda c,r,t:(t-100,t+100)
    review(m,a,g,now,rows.append)
    review(m,a,g,now+MS,rows.append)
    assert (len(rows)==1 and rows[0]['roots']==[2])==(case in ['yes','archived']),(rows,case)
    print(case,'PASS')
def test_bounds():
    for k in ['yes','archived','forgotten','bad_source','wrong_dp','no_clock','no_live','too_wide','stale','multi','one_ready','late_ready','other_epoch','queue','none','invalid','both_zero','credit','asymmetric']:
        run(k)
