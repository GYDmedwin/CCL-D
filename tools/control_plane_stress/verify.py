"""Independent frozen-gate recheck from per-source receipts, logs and raw clock exchanges."""
import collections,gzip,hashlib,json,math,statistics,sys
from pathlib import Path
d=Path(sys.argv[1]).resolve();r=json.loads((d/'report.json').read_text());cfg=json.loads((d/'config.json').read_text());begin=json.loads((d/'begin.json').read_text())
world=cfg['world'];nodes=cfg['nodes'];seconds=cfg['seconds'];frequency=cfg['ops_per_rank_s'];assert seconds>=300 and (world,nodes)==(512,64)
def read(name):return json.loads((d/name).read_text())
measure=[read(p+'-observer.json') for p in ('data','clock')]
with gzip.open(d/'clock-samples.json.gz','rt') as f: samples=json.load(f)
assert len(samples)==64
left,right=round(begin['start']*1e9),round((begin['start']+seconds)*1e9)
ages=[];perhost={}
for host,rows in samples.items():
    assert len(rows)>seconds*1.85 and all(len(row)==4 for row in rows)
    for a,b in zip(rows,rows[1:]):assert a[3]<=b[0] and a[2]<b[1]
    initial=[s for s in rows if s[3]<=left]
    assert initial
    p=initial[-1];gaps=[];counts=0
    for q in rows:
        l,rin,rout,u=q
        assert l<=u and rin<=rout and l-rin<=u-rout
        if left<u<=right:
            gaps.append(u-p[0]);p=q;counts+=1
    assert counts>seconds*1.85
    gaps.append(right-p[0]);perhost[host]=(counts,max(gaps)/1e9);ages+=gaps
assert all(measure[1]['by_host'][h]=={'count':cnt,'max_age_s':worst} for h,(cnt,worst) in perhost.items())
max_age=max(ages)/1e9;assert abs(max_age-r['max_sample_age_s'])<1e-10
cpu=sum(s['cpu_s']/s['wall_s'] for s in measure);assert abs(r['observer_cpu_cores']-cpu)<1e-10
sources=[read(f'data-result-{i}.json') for i in range(4)]
totals=collections.Counter()
for s in sources:totals.update(s['stats'])
assert dict(totals)==r['data_rpc']
evs=[json.loads(l.split(' ',1)[1]) for l in (d/'data-observer.log').read_text().splitlines() if l.startswith('CCLD_OBSERVER_PULL ')]
per=collections.Counter((e['role'],e['state']) for e in evs);assert {'.'.join(k):v for k,v in per.items()}==r['retries']
# Multiple retries on a cursor are possible. Every opened summary/detail retry group must close.
open_reads=set(); data_errors=collections.Counter()
for e in evs:
    if e['role'] in ('summary','detail'):
        key=e['role'],e['host'],e['port'],e['cursor']
        if e['state']=='retry':
            open_reads.add(key);data_errors[e['error']]+=1
        if e['state']=='transport_recovered':
            assert key in open_reads
            open_reads.remove(key)
assert not open_reads and list(r['exits'].values())==[0]*7
# The main runner injects request-level timeouts. An external controller may
# also pause a whole synthetic server shard and supply its measured receipts.
pause_receipt = d / 'forced-full-pauses.json'
pauses = read(pause_receipt.name) if pause_receipt.is_file() else []
blocked_clock=[e['elapsed_ms']/1000 for e in evs if e['role']=='clock' and e['state']=='transport_recovered']
slow_data=[e for e in evs if e['role']=='summary' and e.get('error')=='TimeoutError']
longest_shared_clock_gap = max(blocked_clock, default=None)
assert slow_data
if pause_receipt.is_file():
    assert len(pauses) == 2 and all(p['actual_paused_s'] > 4 for p in pauses)
    assert len(slow_data) >= 16 and longest_shared_clock_gap is not None and longest_shared_clock_gap > 1.5
counts=r['raw_counts'];assert counts['complete']==counts['entered']==world*seconds*frequency
assert counts['snapshot']==nodes*5*seconds*frequency and counts['heartbeat']==nodes*seconds*frequency
assert sum(s['records'] for s in sources)==sum(counts.values())
assert measure[0]['closed']==seconds and measure[0]['remaining']==0
board=r['board'];assert board['sweeps']*world==board['known']+board['unknown']+board['wrong'] and board['wrong']==0
checks=dict(zero_uncaught=r['unhandled']=={},five_minutes=min(s['wall_s'] for s in measure)>=300,under_one_observer_core=cpu<1,all_nodes_under_1_5_s=max_age<1.5,all_raw_events_delivered=sum(s['records'] for s in sources)==sum(counts.values()),fully_scored_virtual_steps=measure[0]['closed']==seconds,all_rank_answers_conservative=board['wrong']==0,all_summary_and_detail_retries_recovered=not open_reads)
assert r['formal_5min_pass']==all(checks.values()) and all(checks.values())
winp=d/'observer-cpu-windows.json';windows={}
if winp.is_file():
    items=read(winp.name);values=sorted(v['combined_cores'] for v in items)
    windows=dict(covered_begin_s=items[0]['begin_rel_s'],covered_end_s=items[-1]['end_rel_s'],count=len(items),p95_cores=values[math.ceil(.95*len(values))-1],max_cores=max(values),over_one=sum(v>1 for v in values))
out=dict(actual_full_shard_pauses_s=[p["actual_paused_s"] for p in pauses],summary_real_timeouts=len(slow_data),shared_clock_longest_contiguous_failure_lower_bound_s=longest_shared_clock_gap,gate=checks,data_rpc_errors_before_success=dict(data_errors),maximum_exact_age_s=max_age,most_aged_host=max(perhost,key=lambda h:perhost[h][1]),min_clock_samples=min(v[0] for v in perhost.values()),max_clock_samples=max(v[0] for v in perhost.values()),elapsed_each_s=[m['wall_s'] for m in measure],cpu_each_s=[m['cpu_s'] for m in measure],total_cores=cpu,window_cpu=windows,verified_raw_records=sum(counts.values()),covered_ranks=world,all_children=r['exits'])
(d/'verified.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
