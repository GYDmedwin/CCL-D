"""Run Gloo separately from an online passive coordinator. No labels in the observer."""
import collections,json,os,sys,time,subprocess
from pathlib import Path
from types import SimpleNamespace
from domain_observer import PassiveCoordinator
from placement import layout,tag

def monitor(path,n,cp,workers,process):
    os.environ.update(WORLD_SIZE=str(max(16,n)),DENSE_TP='2',DENSE_PP='2',DENSE_CP=str(2 if n==cp else cp),
                      DENSE_ALIGNED_DP_BUCKETS='1',CCLD_HANDOFF_ADMISSION='0')
    grid=layout(n,2,2,cp) if n!=cp else {'cp':[tuple(range(n))]}
    primes={tag(axis,g):(axis,g) for axis,gs in grid.items() if axis!='dp_only' for g in gs}
    obs=SimpleNamespace(groups={},first_op={},primes=primes,nodes=max(2,n//8))
    with (path/'operator.jsonl').open('x',buffering=1) as sink:
        def emit(e):
            sink.write(json.dumps(dict(e,delivered_ns=time.monotonic_ns()),separators=(',',':'))+'\n')
        h=PassiveCoordinator(obs,emit,workers)
        cursor={};counts=collections.Counter();polls=0
        try:
            start=time.monotonic_ns()
            markers=[]
            # Host-side registration only. No artificially generated native progress.
            for marker,(axis,g) in primes.items():
                for i,r in enumerate(g):
                    e=dict(event='entered',comm_hash=f'{marker:016x}',rank=i,world_size=len(g),op='AllReduce',
                           op_count=1,datatype='ncclFloat32',count=marker,mono_ns=start,_origin=r//8)
                    markers.extend((e,dict(e,event='complete',mono_ns=start+1,start_mono_ns=start)))
            h.accept(time.monotonic_ns(),[('native',e)for e in markers],True)
            assert len(obs.groups)==len(primes)
            while True:
                last=process.poll() is not None
                batch=[]
                for r in range(n):
                    if r not in cursor:
                        f=path/f'live-{r}.jsonl'
                        if not f.is_file():continue
                        cursor[r]=f.open()
                    f=cursor[r]
                    while True:
                        old=f.tell();line=f.readline()
                        if not line.endswith('\n'):
                            f.seek(old);break
                        event=json.loads(line)
                        group=obs.groups[event['comm_hash']]
                        assert group[1][event['rank']]==r
                        counts[group[0]]+=1
                        batch.append(dict(event,_origin=r//8))
                batch.sort(key=lambda x:x['mono_ns'])
                if cursor:
                    h.accept(time.monotonic_ns(),[('native',e)for e in batch],len(cursor)==n)
                    polls+=1
                if last:break
                time.sleep(.01)
            assert process.wait()==0 and len(cursor)==n
            stats=sum((collections.Counter(p['cp'])for p in h.last),collections.Counter())
            assert h.forward is not None
            return dict(paths=dict(h.forward.stats,open_calls=len(h.forward.calls),open_suspects=len(h.forward.held),open_cp=len(h.forward.deferred)),
                        events=counts,registered=len(obs.groups),cuts=polls,owners=workers,stats=stats,
                        outstanding=sum(p['active']for p in h.last),evictions=sum(p['evictions']for p in h.last))
        finally:
            for f in cursor.values():f.close()
            if h.initialized:h.pool.close()

def grade(path,summary):
    log=[json.loads(x)for x in (path/'operator.jsonl').read_text().splitlines()]
    truth=[json.loads(x.read_text())for x in path.glob('truth-*.json')]
    start=min((x['start']for x in truth),default=0)
    deadline=min((x['end']for x in truth),default=0)
    expected=sorted(x['rank']for x in truth)
    hits={};outside=[]
    for e in log:
        if e['event']!='cp_missing':continue
        if start<=e['delivered_ns']<deadline:
            for rank in e['candidate_global_ranks']:hits.setdefault(rank,e['delivered_ns'])
        else:outside.append(e['candidate_global_ranks'])
    scores=[s for p in path.glob('rank-*.json')for s in json.loads(p.read_text())['scores']]
    alerts=[(e['event'],e.get('axis'),e.get('roots'))for e in log if e.get('roots')]
    pp=[json.loads(x.read_text()) for x in path.glob('pp-truth-*.json')]
    pp_hits=[e for e in log if e['event']=='pp_root']
    pp_exact=(len(pp_hits)==len(pp) and all(any(x['rank']==e['source_rank'] and
              x['start']<=e['delivered_ns']<x['end'] and e['direction']=='send' for x in pp)
              for e in pp_hits))
    summary.update(pp_expected=sorted(x['rank'] for x in pp),pp_exact=pp_exact,truth=expected,cp_candidates=sorted(hits),outside=outside,cp_exact=sorted(hits)==expected and not outside,
        delivered_lead_ms=(deadline-max(hits.values()))/1e6 if hits else None,alerts=alerts,
        max_error=max(max(s['grad_error'],s['output_error'])for s in scores),
        counts=collections.Counter(e.get('event')for e in log))
    (path/'result.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)
if __name__=='__main__':
    d=Path(sys.argv[1]).resolve()
    assert not d.exists()
    p=subprocess.Popen([sys.executable,'-B',str(Path(__file__).with_name('cp_cpu_check.py'))]+sys.argv[1:6],
                       env=dict(os.environ,CP_CPU_LIVE='1'))
    try:
        while not d.is_dir() and p.poll() is None:time.sleep(.02)
        result=monitor(d,int(sys.argv[4]),int(sys.argv[3]),int(sys.argv[6]),p)
    finally:p.wait()
    grade(d,result)
