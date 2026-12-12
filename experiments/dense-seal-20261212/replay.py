"""Recalculate the packaged aggregate evidence with Python 3.10+ and its standard library."""
from pathlib import Path
import hashlib
import json
import math
import random
import statistics
import zipfile

HERE = Path(__file__).resolve().parent
METRICS = ('p50','mean','p95')
DRAW_COUNT = 10000
SEED = 20261212

def read(path):
    return json.loads((HERE/path).read_bytes())

def check(condition, info):
    if not condition:
        raise ValueError(info)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def quantile(ordered, q):
    pos=(len(ordered)-1)*q
    lo=int(pos)
    return ordered[lo]+(pos-lo)*(ordered[math.ceil(pos)]-ordered[lo])

def metrics(values):
    data=sorted(values)
    return (statistics.median(data),sum(data)/len(data),quantile(data,.95))

def mix(x,y,w):
    return x+(y-x)*w

def intervals(series, test, left, right, weight, block):
    # Shared indices across arms keep matched training steps together.
    # Draw eight circular blocks when block=4. Slurm weights are fixed.
    rng=random.Random(SEED+block)
    x,y,z=(series[k] for k in (test,left,right))
    diff=[[] for _ in METRICS]
    pct=[[] for _ in METRICS]
    for _ in range(DRAW_COUNT):
        ids=[(j+offset)%32 for j in (rng.randrange(32) for _ in range(32//block)) for offset in range(block)]
        xx,yy,zz=(metrics(v[i] for i in ids) for v in (x,y,z))
        for j in range(3):
            ref=mix(yy[j],zz[j],weight)
            delta=xx[j]-ref
            diff[j].append(delta)
            pct[j].append(100*delta/ref)
    def bounds(seq):
        seq.sort()
        return [quantile(seq,q) for q in (.025,.975)]
    return {name:dict(ms=bounds(diff[j]),pct=bounds(pct[j])) for j,name in enumerate(METRICS)}

def comparison(series, mids, target, left, right, blocks):
    w=(mids[target]-mids[left])/(mids[right]-mids[left])
    check(0<w<1,(target,left,right,w))
    v,a,b=(metrics(series[k]) for k in (target,left,right))
    observed={}
    for j,name in enumerate(METRICS):
        ref=mix(a[j],b[j],w)
        observed[name]=dict(value=v[j],baseline=ref,ms=v[j]-ref,pct=100*(v[j]-ref)/ref)
    ci={str(block):intervals(series,target,left,right,w,block) for block in blocks}
    return dict(left=left,right=right,weight=w,point=observed,ci=ci)

def proof(arm,n,longer):
    out={}
    for phase,rows in [('warmup',arm['evidence'][:4]),('measured',arm['evidence'][4:])]:
        check(len(rows)==(4 if phase=='warmup' else 8) and all(len(r)==n for r in rows),phase)
        flat=[item for r in rows for item in r]
        ok=[r for r in flat if r[0] in ('shadow_event','shadow_ready_latch') and r[1] and r[3] is not None and r[3]>=0]
        check(all(r[4]>=0 for r in flat),phase)
        b=arm['bindings'][phase]
        check(len(flat)==b['expected_rank_buckets']==b['native_unique']==b['native_completed'],b)
        check(len(ok)==b['valid_shadow_bound'] and sum(r[0]=='shadow_event' for r in ok)==b['shadow_event'],b)
        out[phase]=dict(expected=len(flat),bound=len(ok),by_event=b['shadow_event'],by_latch=b['shadow_ready_latch'],
            before_completion=sum(r[3]<r[4] for r in ok),paired=b['paired_shadow_group_steps'],mixed_proved=sum(r[2] for r in ok),
            completion_p50_ms=statistics.median(r[4] for r in flat)/1e6,
            margin_p50_ms=statistics.median((r[4]-r[3]) for r in ok)/1e6 if ok else None,
            query_p50_ms=statistics.median(r[3] for r in ok)/1e6 if ok else None)
    ev=arm['native']
    check(ev['entered']==ev['complete']==arm['joined']==arm['fused'] and ev['comm_init']==n*3,ev)
    check(not any(ev[k] for k in ['coverage_gap','rank_stream_lost','dropped']),ev)
    out['native']=ev
    if longer:
        check(len(arm['teardown'])==n//8,n)
        tail=[]
        for host in arm['teardown']:
            inner=host['process_ns']
            seq=[inner[k] for k in ('probe_stop_seen','probe_done','agent_stop','drain_begin','wait_socket_closed','rank_socket_closed','summary_begin','summary_done','agent_done')]
            check(seq==sorted(seq) and seq[0]==0,seq)
            t=host['timeline_ns']
            check(len(host['completed_ns'])==8 and max(host['completed_ns'])==0 and t['gate_end']>=0,t)
            keys=['gate_begin','gate_end','probe_stop','probe_reaped','agent_term','agent_reaped']
            times=[t[k] for k in keys]
            check(times==sorted(times),times)
            tail.append([t['probe_stop']/1e6,(t['agent_reaped']-t['probe_stop'])/1e6,t['agent_reaped']/1e6])
        out['shutdown_max_ms']=[max(col) for col in zip(*tail)]
    return out

def analyze(data, runtime):
    n=data['scale']
    extended=data['style']=='long'
    check(data['runtime']==runtime['binaries'],'runtime')
    train='train64/train_wide.py' if n==64 else 'train_wide.py'
    check(data['train_sha256']==runtime['tree'][train],train)
    m=data['model']
    check([m[j] for j in ['layers','width','heads','seq','microbatches']]==([32,4096,32,1024,6] if extended else [16,2048,16,1024,8]),m)
    alt=data['style']=='interleaved'
    if alt:
        check(data['off_library']!=runtime['binaries']['native/librccl.so.1.0'],'secondary control')
    series={};mids={};peaks={};loss={};result={};prev=-1
    arms=data['arms']
    ref=arms['off-a']
    for k,a in arms.items():
        w,t=a['warmup'],a['measured']
        check((w,t)==((4,8) if k=='verify' else (8,32)),k)
        check(prev<=a['begin']<a['end'],k)
        prev=a['end']
        check(a['loss']==ref['loss'][:w+t] and len(a['loss'])==w+t and all(len(y)==n//2 for y in a['loss']),k+' loss')
        loss[k]=sum(map(len,a['loss']))
        check(len(a['peak_B'])==n and all(len(p)==2 and 0<p[0]<=p[1] for p in a['peak_B']),k)
        deltas=[[x[j]-y[j] for x,y in zip(a['peak_B'],ref['peak_B'])] for j in range(2)]
        peaks[k]=[dict(low=min(v),high=max(v),changed=sum(val!=0 for val in v)) for v in deltas]
        if a['mode']!='off':
            check(a['fused']==(400 if extended else 277)*n*(w+t) and not a['drops'],k+' fused')
        if a['mode'] in ('verify','full'):
            check(a['shadow_recorded']==a['mixed_shadow_bound']==n*(w+t) and a['wait_edges_dropped']==a['shadow_unavailable']==0,k)
            if k!='verify':check(not a['actually_queried'],k+' query')
        elapsed=a['elapsed_ns']
        check(len(elapsed)==n and all(len(x)==w+t and min(x)>0 for x in elapsed),k)
        if k=='verify':
            result['verify']=proof(a,n,extended)
        else:
            series[k]=[max(x)/1e6 for x in zip(*elapsed)][w:]
            mids[k]=(a['begin']+a['end'])/2
    off=[k for k in series if k.startswith('off-')]
    result.update(wall={k:dict(zip(METRICS,metrics(v))) for k,v in series.items()},loss_rows=loss,peak_delta_B=peaks,
                  source_pass=data['qualified'],timing_peak_equal=all(not group['changed'] for k,v in peaks.items() if k!='verify' for group in v),
                  all_peak_equal=all(not group['changed'] for v in peaks.values() for group in v),treatments={})
    for target in series:
        if target in off:continue
        l=max((k for k in off if mids[k]<mids[target]),key=mids.get)
        r=min((k for k in off if mids[k]>mids[target]),key=mids.get)
        primary=comparison(series,mids,target,l,r,[4] if extended else [])
        endpoint=comparison(series,mids,target,off[0],off[-1],[4] if extended else [])
        result['treatments'][target]=dict(adjacent=primary,outer=endpoint)
    full=[result['treatments']['full-'+j] for j in 'ab']
    result['both_under_1']=all(row['adjacent']['point']['p50']['pct']<1 for row in full)
    if extended:
        result['upper95_under_1']=all(row['adjacent']['ci']['4']['p50']['pct'][1]<1 for row in full)
    return result

def bundle():
    runtime=read('runtime.json')
    archive=HERE/'runtime-local.zip'
    if archive.exists():
        check(digest(archive.read_bytes())==runtime['zip_sha256'],'runtime archive')
        with zipfile.ZipFile(archive) as z:
            for name,h in runtime['tree'].items():check(digest(z.read('runtime/'+name))==h,name)
    for k,h in runtime['binaries'].items():check(runtime['tree'][k]==h,k)
    pilot=read('pilot.json')
    check(len(pilot['rank_params'])==16 and pilot['rank_params'][:8]==pilot['rank_params'][8:],'pilot')
    check(900<=statistics.median(pilot['off_ms'][3:])<=1500 and sum(pilot['rank_params'][:8])==pilot['replica_sum'],'pilot scope')
    for n in (16,64):
        check(read(f'long{n}.json')['params_per_rank']==pilot['rank_params']*(n//16),'model mismatch')
    legacy=read('prior.json')
    o=legacy['overlap']
    check(o['status']=='passed' and o['measured']['valid']==o['expected']==1280,'overlap')
    for k,x in legacy['fault'].items():
        check(x['first']==24 and x['rank']==x['op']==x['phase']==x['total']==32 and x['edges']==8 and not any(x[z] for z in ['unexpected','merged','healthy','decoy']),k)
    return {style+str(n):analyze(read(style+str(n)+'.json'),runtime) for style in ['short','interleaved','long'] for n in (16,64)}

def check_equal(x,y):
    if isinstance(x,dict):
        check(x.keys()==y.keys(),'fields')
        for k in x:check_equal(x[k],y[k])
    elif isinstance(x,list):
        check(len(x)==len(y),'count')
        for a,b in zip(x,y):check_equal(a,b)
    elif isinstance(x,float):check(math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-8),(x,y))
    else:check(x==y,(x,y))

if __name__=='__main__':
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ',1)
        check(digest((HERE/f).read_bytes())==h,f)
    actual=bundle()
    check_equal(actual,read('summary.json'))
    for name,r in actual.items():
        print(name,'Full A / B',*(f"{r['treatments']['full-'+w]['adjacent']['point']['p50']['pct']:+.4f}%" for w in 'ab'))
    print('Recomputed matched timing, memory, loss and bucket counts. Verified historical fault and overlap summaries.')
