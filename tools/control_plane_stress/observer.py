import asyncio,collections,argparse,gzip,json,os,resource,socket,sys,time
from pathlib import Path
from types import SimpleNamespace
from common import *
from ccld.analyzer.live import Endpoint
from ccld.analyzer.scope.compact_scope import CompactScope
from ccld.tools.compact_transport import DETAIL
from ccld.tools.compact_codec import RECORD_BYTES
from ccld.tools.clock_sync.client import collect_peer
import board_fixture
def loopback_catalogue(names):
    actual=socket.getaddrinfo
    def lookup(name,port,*a,**kw):
        return actual(LOOP if name in names else name,port,*a,**kw)
    socket.getaddrinfo=lookup
async def meter(plan):
    await asyncio.sleep(max(0,plan['start']-time.monotonic()))
    before=time.process_time();wall=time.monotonic()
    await asyncio.sleep(max(0,plan['start']+plan['seconds']-time.monotonic()))
    return dict(cpu_s=time.process_time()-before,wall_s=time.monotonic()-wall)
async def data(d,token):
    map_={}
    for i in range(4):map_.update(await wait(d/f'servers-{i}.json'))
    loopback_catalogue(map_)
    endpoint=[Endpoint(h,map_[h]) for h in sorted(map_)]
    cfg=get(d/'config.json'); period=HZ
    layout=d/'layout.json'
    put(layout,board_fixture.layout());put(d/'scope-layout.json',board_fixture.layout())
    args=SimpleNamespace(node=endpoint,layout=layout,world_size=WORLD,period=period,first_op=1,backend='native',warmup=0,steps=cfg['seconds'])
    collector=CompactScope(args,token)
    halt=asyncio.Event();done=asyncio.Event()
    clocks=asyncio.create_task(collector.read_clocks(halt));work=asyncio.create_task(collector.monitor(halt,.010))
    async def detail():
        counts=0;data=0
        while not done.is_set():
            # A control-plane detail pull is independent of the summary cursor.
            async def read(e):
                if not e.epoch or e.cursor<RECORDS_PER_NODE_OP:return 0
                start=(e.cursor//RECORDS_PER_NODE_OP-1)*RECORDS_PER_NODE_OP;op=start//RECORDS_PER_NODE_OP+1
                result=await collector.compact_pull(e,start,DETAIL,limit=RECORDS_PER_NODE_OP,keys=[(COMM,op)])
                if result.consumed!=RECORDS_PER_NODE_OP or len(result.body)!=RECORDS_PER_NODE_OP*RECORD_BYTES:raise ValueError('incomplete raw detail roundtrip')
                return len(result.body)
            vals=await asyncio.gather(*(read(e) for e in endpoint))
            data+=sum(vals);counts+=sum(bool(v) for v in vals)
            try:await asyncio.wait_for(done.wait(),2)
            except TimeoutError:pass
        return counts,data
    extra=asyncio.create_task(detail());boards=asyncio.create_task(board_fixture.sweep(d,token,done))
    put(d/'data-observer-ready.json',{'pid':os.getpid()})
    plan=await wait(d/'begin.json')
    used=await meter(plan)
    for idx in range(4):await wait(d/f'data-finished-{idx}.json',15)
    done.set();n_detail,raw_detail=await extra;boardstats=await boards
    halt.set();await asyncio.wait_for(work,26);await clocks
    for role in collector.connections.values():
        await asyncio.gather(*(stream.close() for stream in role.values()))
    report=collector.stream.report()
    put(d/'data-observer.json',dict(**used,backend=collector.stream.backend,closed=report['last_closed_step'],
        board=boardstats,remaining=len(collector.pending),raw_counts=collector.raw_counts,payload=collector.payload,header=collector.header_bytes,
        peak_queue=collector.peak_queue,folded=collector.folded,scopes=len(collector.stream.decisions),scoring_cpu_s=collector.stream.score_cpu_ns/1e9,
        cursors={e.host:e.cursor for e in endpoint},extra_detail_pulls=n_detail,extra_detail_bytes=raw_detail))
async def witness(d,token):
    ends=await wait(d/'clock-endpoints.json')
    rows={h:[] for h in ends};errors=collections.Counter()
    def submit(e):
        h=e['endpoint']
        if e['kind']=='error':errors[h]+=1
        else:rows[h].append([e[k] for k in ('send_ns','agent_in_ns','agent_out_ns','receive_ns')])
    halt=asyncio.Event()
    threads=[asyncio.create_task(collect_peer(host(n),ends[host(n)],LOOP,token,epoch(token,n),halt,submit,phase=.5*n/NODES)) for n in range(NODES)]
    for _ in range(350):
        if all(rows.values()):break
        if any(t.done() for t in threads):
            for t in threads:
                if t.done():t.result()
        await asyncio.sleep(.02)
    if not all(rows.values()):raise TimeoutError('64 clock peers not all ready')
    put(d/'clock-observer-ready.json',{'pid':os.getpid()});plan=await wait(d/'begin.json')
    used=await meter(plan);halt.set();await asyncio.gather(*threads)
    start,end=[round(v*1e9) for v in (plan['start'],plan['start']+plan['seconds'])]
    result={};gaps=[];samples=0
    for h,history in rows.items():
        prev=None;ngap=[];nr=0
        for t0,r1,r2,t3 in history:
            if t0>t3 or r1>r2 or t0-r1>t3-r2: raise ValueError('invalid four-timestamp sample')
            if t3<=start:prev=t0;continue
            if t3>end:continue
            if prev is None:raise ValueError('no initial sample at window boundary')
            ngap.append((t3-prev)/1e9);prev=t0;nr+=1
        if not nr:raise ValueError('no clock progress in measured window')
        ngap.append((end-prev)/1e9);samples+=nr;gaps.extend(ngap)
        result[h]=dict(count=nr,max_age_s=max(ngap))
    with gzip.open(d/'clock-samples.json.gz','wt',compresslevel=3) as fd:json.dump(rows,fd,separators=(',',':'))
    put(d/'clock-observer.json',dict(**used,max_age_s=max(gaps),p99_age_s=sorted(gaps)[int(len(gaps)*.99)],samples=samples,errors=errors,by_host=result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind');p.add_argument('directory',type=Path);a=p.parse_args();token=bytes.fromhex(os.environ['CCLD_PULL_TOKEN'])
    asyncio.run((witness if a.kind=='clock' else data)(a.directory,token))
