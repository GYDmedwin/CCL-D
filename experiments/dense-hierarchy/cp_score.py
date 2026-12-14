"""Replay real Gloo entry/return times as a prefix, holding truth files out until grading."""
import os,sys,json,collections
from pathlib import Path
from placement import layout,tag
from fault_observer import Observer

def run(path,witness=True,period_ms=10,offset_ms=0,save=True):
    records=[json.loads(f.read_text()) for f in path.glob('rank-*.json')]
    n=len(records)
    os.environ.update(WORLD_SIZE='16',DENSE_TP='2',DENSE_PP='2',DENSE_CP='2')
    o=Observer.__new__(Observer)
    o.init_state()
    assert n in (4,16) and set(r['rank'] for r in records)==set(range(n))
    if n==4:
        c=f"{tag('cp',range(n)):016x}"
        o.groups[c]=('cp',tuple(range(n)));o.first_op[c]=1
    else:
        for axis,sets in layout(16,2,2,2).items():
            for members in sets:
                count=tag(axis,members);c=f'{count:016x}'
                o.ingest(dict(event='entered',op='AllReduce',comm_hash=c,rank=0,world_size=len(members),op_count=1,datatype='ncclFloat32',count=count),10)
                assert o.groups[c]==(axis,members)
    rows=sorted([e for r in records for e in r['events']],key=lambda x:x['mono_ns'])
    tick=rows[0]['mono_ns']+int(offset_ms*1e6);period=int(period_ms*1e6)
    for e in rows:
        while tick<e['mono_ns']:
            o.cp.poll(tick)
            tick+=period
        if witness or not e['event'].startswith('cp_wait_'):
            o.ingest(e,e['mono_ns'])
    o.cp.poll(tick)
    assert not o.cp.active and not o.cp.gapped and not o.p2p.open and not any(o.unmapped.values())
    assert all(k[0] in o.groups and o.groups[k[0]][0]=='pp' and not v.uncertain for k,v in o.p2p.pairs.items())
    truth=[json.loads(f.read_bytes())for f in path.glob('truth*.json')]
    pending=[r for r in o.notices if r['event']=='cp_missing']
    hits=[r for r in pending if any(z['start']<r['observed_ns']<z['end']for z in truth)]
    wanted=sorted(z['rank']for z in truth)
    deadline=min((z['end'] for z in truth),default=0)
    first=min((z['start'] for z in truth),default=0)
    seen={}
    for e in pending:
        if not first<=e['observed_ns']<deadline:continue
        for r in e['candidate_global_ranks']:
            seen.setdefault(r,e['observed_ns'])
    assert not o.cp.waits
    lead=(deadline-max(seen.values()))/1e6 if seen else None
    data=dict(N=n,group_count=len(o.groups),mode=path.name,blocking_evidence=witness,steps=len(records[0]['scores']),
              output_max=max(x['output_error']for r in records for x in r['scores']),
              grad_max=max(x['grad_error']for r in records for x in r['scores']),
              cp=dict(o.cp.stats),pp=len(o.p2p.pairs),candidates=len(pending),outside=len(pending)-len(hits),
              truth=wanted,candidate_set=sorted(seen),exact=sorted(seen)==wanted and len(pending)==len(hits),
              candidate_lead_ms=lead)
    if save:
        print(data)
        (path/('observations.json' if witness else 'no-wait.json')).write_text(json.dumps(o.notices,indent=2))
    return data
if __name__=='__main__':
    p=Path(sys.argv[1])
    out=[run(p/k,flag)for k in sys.argv[2:] for flag in (False,True)]
    (p/'cpu-summary.json').write_text(json.dumps(out,indent=2)+'\n')
