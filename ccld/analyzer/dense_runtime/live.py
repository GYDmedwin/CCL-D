"""Eight node-agent validation harness. No case plan, rank stdout or injection settings."""
import io, asyncio, sys, socket, os, time, struct, json, signal, statistics
from pathlib import Path
from .chain import Chain
from .coalesce import QueuedSnapshots
from .memoize import memoized, versioned
from .boot import with_bootstrap
from .execution_pair import review, stamp
from .backward import send_queue
from .cadence import Published
from .transport import (serve_pull, NodeBuffer, receive_rank, pull,
    sample_clock, PullConnection, job_token, RECORD_BYTES, RECORD_HEADER)
from ccld.tools.wait_observation import evidence_record, peer_process
from ccld.tools.decode_async_wait import WaitDecoder
from ccld.analyzer.clock_bounds import ClockBounds
from .impact import ImpactRing as MultiRing

from .wait import receive_wait
from .join import Join
from ccld.tools.decode_ccld_binary import Event
from collections import OrderedDict,Counter
from ccld.analyzer.ccld_analyze import count_score
from ccld.analyzer.ring_wait import graph_wait_scores,phase_vote
from ccld.tools.decode_ccld_binary import decode_event

from .fanout import NodeLinks
from .renew import Renew as Review
from .routing import Registration
clock=time.monotonic_ns
LocalModel=with_bootstrap(MultiRing)
CentralModel=memoized(MultiRing)
VersionedBounds=versioned(ClockBounds)

REG=struct.Struct('<8sQiii')
WAIT=struct.Struct('<6q')
def publish(path,line):
    path.write_text(line+'\n')

class LocalBase(NodeBuffer):
    def __init__(self,g,agent):
        super().__init__(1)
        self.g,self.agent=g,agent
        self.setup_join()
        self.registry={}
        self.lost=0
    def bind_rank(self, proc, identity):
        super().bind_rank(proc,identity)
        comm,r,w=identity
        self.agent.append(REG.pack(b'REGISTER',comm,r,w,self.g).ljust(RECORD_BYTES,b'\0'))
        key=proc,w
        # A known producer/consumer world is only sufficient with a unique handle.
        self.registry[key]=None if key in self.registry else (comm,r)
    def append(self,raw):
        self.agent.append(raw)
    def native_edge(self,consumer,producer,world,began,observed,host):
        # receive_wait has already checked SO_PEERCRED, comm membership and time.
        src,dst=[(f'{c:016x}',n,r) for c,n,r in (producer,consumer)]
        self.agent.link(self.g,src,dst,began,observed,host)
        return True
    async def describe(self,reader,writer):
        try:
            if not peer_process(writer):return
            row=json.loads(await asyncio.wait_for(reader.readline(),1))
            if row.get("g")==self.g and all(k in row for k in ("dp","pp","tie","nb","first")):
                self.agent.live.observe_layout(row)
                self.agent.notice(dict(row,event="layout26"))
        except (ValueError,OSError,asyncio.TimeoutError):
            self.agent.na["layout_failed"]+=1
        finally:writer.close()
    async def pulse(self,reader,writer):
        proc=peer_process(writer)
        try:
            while True:
                c,n,r,b,t=struct.unpack('<5Q',await reader.readexactly(40))
                if proc and (c,r) in self.binding_since.get(proc,{}) and self.binding_since[proc][c,r]<=b<t<=clock():
                    self.agent.barrier(self.g,(f'{c:016x}',n,r),b,t)
        except asyncio.IncompleteReadError as e:
            if e.partial:self.lost+=1
        finally:writer.close()
class Local(Join,LocalBase):pass

class HostClock:
    def offset(self,h,t,e):return 0,0

class Routed(NodeBuffer):
    """Local membership must be complete before routing a single operation.
    The route is sticky. Unknown or cross-node communicators go to the center.
    Registration and operator-visible alerts always reach the coordinator.
    """
    def __init__(self,host):
        super().__init__(65536,compress=True)
        # Only entries behind an open local predecessor can use the long refresh.
        # A frontier transition cancels it, even if the counters are still zero.
        heartbeat_ns=min(500_000_000,max(1,int(float(os.getenv("GUARD_S","1"))*5e8)))
        self.sparse=QueuedSnapshots(super().append,refresh_ns=heartbeat_ns)
        self.host=host
        self.dec=WaitDecoder(defer_channels=True)
        self.reg={}
        self.route={}
        self.startup=Registration(asyncio.get_running_loop(),self.route,self.dispatch)
        self.total=0
        self.raw_count=0
        self.sizes={}
        self.ledger=OrderedDict()
        self.hops=OrderedDict()
        self.na=Counter()
        self.audit=[]
        self.tasks=set()
        self.pp=Counter()
        self.pp_keys=OrderedDict()
        # Preserve the PP interval as long as the directed ordinal itself.
        # High-rate TP traffic may evict its reference from the shared ledger.
        self.pp_intervals={}
        self.pulses=[]
        self.sampled=OrderedDict()
        self.last_flow={}
        self.query_slots=[asyncio.Semaphore(12)for _ in range(8)]
        self.reviews=[]
        self.checked={}
        self.links=NodeLinks(self)
        self.queue_check=0


        self.live=LocalModel(HostClock(),self.notice,hang_s=float(os.getenv('GUARD_S','1')),limit=1024)
        self.start=None
        self.worst=0
        self.counts={}
        self.enabled=os.getenv("SPLIT_LOCAL","0")=="1"
    def barrier(self,g,k,b,t):
        self.links.pulse(g,k,b,t)
        rec=self.pp_keys.get(k)
        if not rec or rec[0]!="Recv":return
        j=self.sampled.get(k)
        if not j or b!=j[0]:
            self.sampled[k]=[b,t,0]
            if len(self.sampled)>4096:self.sampled.popitem(last=False)
            return
        if j[1]>=t:return
        if j[2]==0 and len(self.pulses)<24576:
            self.pulses.extend([[g,k,b,j[1]],[g,k,b,t]])
            j[2]=t
        if t-b>=self.live.hang//5 and t-j[2]>=50000000:
            j[2]=t
            self.notice(dict(event="pulse26",g=g,k=k,b=b,f=j[1],t=t))
    def link(self,g,src,dst,began,observed,host):
        k=src,dst,began,observed
        if k in self.hops:return
        self.hops[k]=None
        if len(self.hops)>8192:self.hops.popitem(last=False)
        self.na["native"]+=1
        task=asyncio.create_task(self.check(g,src,dst,began,observed,host))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def check(self,g,src,dst,began,observed,host):
        try:
            for i in range(20):
                if src in self.ledger and dst in self.ledger:break
                await asyncio.sleep(.001)
            p=self.ledger.get(src);q=self.ledger.get(dst)
            if not p or not q:
                self.na["missing"]+=1
                if self.na["missing"]<=15:self.audit.append([g,src,dst,began,observed,host,p,q,[]])
                return
            self.na["linked"]+=1
            x=[g,src,dst,began,observed,host,p,q,[]]
            self.links.add(x)
            if len(self.audit)<24000:self.audit.append(x)
            if dst[1]>>63 or self.route.get(int(dst[0],16)):return
            self.na["cross_node"]+=1
            gen=0
            pair=self.sizes.get(dst[0])==2
            while not q[1] and len(x[-1])<(250 if pair else 90):
                async with self.query_slots[g%8]:
                    if q[1] and x[-1]:break
                    before=clock()
                    for attempt in range(2):
                        try:
                            reader,writer=await asyncio.wait_for(asyncio.open_unix_connection(str(Path(os.environ["HANDOFF"])/f"{dst[0]}-{dst[2]}.sock")),0.06)
                            try:
                                writer.write(f"QUERY_SHADOW {dst[0]} {dst[1]} {gen}\n".encode())
                                await writer.drain()
                                _,state,val=(await asyncio.wait_for(reader.readline(),0.06)).decode().split()
                                now=clock()
                            finally:writer.close()
                            break
                        except asyncio.TimeoutError:
                            if attempt:raise
                            self.na["query_retry"]+=1
                            await asyncio.sleep(.002)
                x[-1].append([before,now,state,int(val)])
                self.na[state]+=1
                if gen and gen!=int(val):break
                if state=="ready" and int(val)>0 and not host and not src[1]>>63 and p[0]<=began<=q[0]<=observed and not q[1]:
                    # Send a retained immutable receipt only on a long operation.
                    await asyncio.sleep(.20)
                    if not q[1] and self.ledger.get(dst) is q:
                        self.notice(dict(event="ready_input",rank=g,dst=dst,entry=q[0],generation=int(val),checked=now,at=clock(),precursor=src,begin=p[0],wait=began))
                    break
                if state!="pending":break
                gen=int(val)
                await asyncio.sleep(.10 if len(x[-1])>=90 else .04)
        except (OSError,TimeoutError,ValueError,asyncio.IncompleteReadError) as exc:
            self.na[type(exc).__name__]+=1
        except Exception:
            self.na["observer_error"]+=1
            raise

    def notice(self,row):
        payload=b'L1NOTICE'+json.dumps(dict(row,node=self.host),separators=(',',':')).encode()
        if len(payload)>RECORD_BYTES: raise ValueError('oversized node alert')
        self.sparse.flush()
        super().append(payload.ljust(RECORD_BYTES,b'\x00'))
    def append(self,raw):
        self.total+=1
        if raw[:8]==b'REGISTER':
            _,c,r,w,g=REG.unpack_from(raw)
            self.reg[c,r]=g
            self.sparse.append(raw)
            return
        if not self.enabled:return self.sparse.append(raw)
        _,_,kind,c,n,r,w=RECORD_HEADER.unpack_from(raw)
        key=f'{c:016x}'
        if kind==1:
            self.sizes[key]=w
            self.live.register(key,r,w,self.reg[c,r],self.host)
            self.sparse.append(raw)
            if len(self.live.members.get(key,{}))==w:self.startup.resolve(c,key not in self.live.invalid and 3<=w<=8)
            return
        if kind in (2,4):
            ident=(key,n,r)
            if n>>63:
                self.pp[kind]+=1
                if kind==2:
                    e=decode_event(Event.from_buffer_copy(raw),raw)
                    self.pp_keys[ident]=[e['op'],e['peer'],e['peer_ordinal'],e['count']]
                    if len(self.pp_keys)>4096:
                        old,_=self.pp_keys.popitem(last=False)
                        self.pp_intervals.pop(old,None)
            if True:
                t=struct.unpack_from('<Q',raw,32)[0]
                if kind==2:
                    self.ledger[ident]=[t,0,struct.unpack_from('<Q',raw,48)[0]]
                    if ident in self.pp_keys:self.pp_intervals[ident]=self.ledger[ident]
                    if len(self.ledger)>16384:self.ledger.popitem(last=False)
                elif ident in self.ledger:
                    self.ledger[ident][1]=t
                elif ident in self.pp_intervals:
                    self.pp_intervals[ident][1]=t
        if kind in (5,8,9):
            self.startup.resolve(c)
            return self.sparse.append(raw)
        if c not in self.route and self.startup.offer(c,raw,kind,key,w,len(self.live.members.get(key,{}))):return
        self.dispatch(raw,c,kind,key)
    def dispatch(self,raw,c,kind,key):
        if self.cadence and kind in (2,4):
            _,_,_,_,n,r,w=RECORD_HEADER.unpack_from(raw)
            if not n>>63 and w>=3:
                if kind==2:
                    if not self.route[c] or c not in self.cadence.slots:
                        self.cadence.enter(c,n,r,w,self.route[c],struct.unpack_from('<Q',raw,32)[0])
                elif not self.route[c]:self.cadence.finish(c,n,r)
        if not self.route[c]:
            if kind==4 and raw[168:184].split(b'\0',1)[0]==b'AllReduce':
                *_,r,w=RECORD_HEADER.unpack_from(raw)
                g=self.reg.get((c,r))
                if g is not None:self.live.observe_remote(g,w,struct.unpack_from('<Q',raw,48)[0])
            return self.sparse.append(raw)
        self.raw_count+=1
        e=self.dec.consume(raw)
        if e is not None:
            if kind==4:self.counts[key]=self.counts.get(key,0)+1
            self.live.ingest(e,clock())
    async def watch(self):
        while True:
            now=clock()
            if self.cadence:self.cadence.tick(now)
            self.links.check(now)
            if now-self.queue_check>=50_000_000:
                send_queue(self.links,now)
                self.queue_check=now
            self.live.tick(now,{self.host:now})
            for k,x in reversed(self.live.rounds.items()):
                if x.closed or not x.first or now-x.first<90000000 or now-self.checked.get(k,0)<160000000:continue
                if len(x.last)!=4:continue
                self.checked[k]=now
                try:
                    g=graph_wait_scores(x.last)
                    a=phase_vote(x.last,(None,x.anchor),self.live.gap)
                    counts=[count_score(x.last[r],None)for r in range(len(x.last))]
                    self.reviews.append([k,now,sorted(x.queued),self.live.done.get(k[0],-1),counts,g['forced_top_ranks'],g['top_gap'],a,x.timing,x.spread,x.vote])
                except (IndexError,KeyError,ValueError):pass
            await asyncio.sleep(.01)

async def node(root,idx,path):
    stop=asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM,stop.set)
    agent=Routed(socket.gethostname())
    agent.cadence=Published(path/"control",int(os.environ["CAD_NODES"])) if os.environ["CAD_MODE"]=="auto" else None
    heartbeat=asyncio.create_task(agent.watch())
    servers=[];bindings=[]
    for r in range(8):
        g=idx*8+r
        local=Local(g,agent)
        bindings.append(local)
        servers.append(await asyncio.start_unix_server(local.describe,str(path/f'r{r}.graph')))
        servers.append(await asyncio.start_unix_server(lambda a,b,local=local:receive_rank(a,b,local),str(path/f'r{r}')))
        servers.append(await asyncio.start_unix_server(local.pulse,str(path/f'r{r}.pp')))
        servers.append(await asyncio.start_unix_server(lambda a,b,local=local:receive_wait(a,b,local),str(path/f'r{r}.wait')))
    host=socket.gethostname()
    addr=socket.gethostbyname(host)
    token=job_token()
    net=await asyncio.start_server(lambda a,b:serve_pull(a,b,agent,token),addr,0)
    servers.append(net)
    port=net.sockets[0].getsockname()[1]
    publish(root/f'endpoint{idx}',f'{addr} {port} {host}')
    await stop.wait()
    heartbeat.cancel()
    agent.startup.flush()
    agent.sparse.flush()
    if agent.cadence: agent.cadence.finish_page(root/f"policy{idx}.json")
    (root/f'auto{idx}.json').write_text(json.dumps(dict(bootstrap=dict(agent.live.cold),warmed=len(agent.live.dp_complete),coalescing=dict(agent.sparse.stats),route_local=agent.startup.local,route_center=agent.startup.center,edges=agent.audit,summary=dict(agent.na),pp=agent.pp,pulses=agent.pulses,checks=agent.reviews,pp_records=[(k,v,agent.pp_intervals.get(k))for k,v in agent.pp_keys.items()])))

    for s in servers:s.close()
    print(json.dumps(dict(frames=agent.end,received=agent.total,local_raw=agent.raw_count,
        local_completions=agent.counts,local_stats=dict(agent.live.stats),unpaired=len(agent.dec.pending),cpu=time.process_time(),lost=sum(b.lost for b in bindings),failed=sum(b.failed for b in bindings))))
    for sock in path.iterdir():
        if sock.is_socket():sock.unlink()
    if not any(path.iterdir()):path.rmdir()
async def central(root):
    N=int(os.environ["CAD_NODES"])
    token=job_token()
    for i in range(500):
        if all(len((root/f'endpoint{j}').read_text().split())==3 for j in range(N)):break
        await asyncio.sleep(.05)
    ends=[(root/f'endpoint{j}').read_text().split() for j in range(N)]
    stop=asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM,stop.set)
    streams=[PullConnection(h,int(p)) for h,p,_ in ends]
    curs=[0]*N
    dec=WaitDecoder(defer_channels=True)
    clocks=VersionedBounds()
    reg={};watermarks={}
    out=open(root/'alerts.jsonl','x',buffering=1)
    cal=open(root/'clock.jsonl','x',buffering=1)
    raw=io.BytesIO() if os.getenv('SAVE_RAW')=='1' else None
    from .cohort import PeerReview
    peers=PeerReview()
    arbiter=Review()
    graph=Chain()
    def emit(x):
        now=clock()
        if graph.notice(x,model,now):return
        stamp(model,x)
        x=arbiter.accept(x,now,model)
        if x is not None:x=graph.accept(x,model,arbiter,now)
        if x is None:return
        write(x)
    def write(x):
        graph.remember(x)
        x['emitted_ns']=clock()
        out.write(json.dumps(x,separators=(',',':'))+'\n')
    model=CentralModel(clocks,emit,hang_s=float(os.getenv('GUARD_S','1')),limit=4096)
    async def sync(j):
        s=streams[j]
        v=await sample_clock(s.host,s.port,token,5,connection=s)
        assert v.host==ends[j][2]
        clocks.add(j,v)
        cal.write(json.dumps([j,v.host,v.agent_ns,v.lower_ns,v.upper_ns])+'\n')
    async def fetch(j):
        s=streams[j]
        t=clock()
        data=await pull(s.host,s.port,token,curs[j],5,connection=s)
        if data.oldest>curs[j] or data.failed:raise RuntimeError(f'coverage gap on {j} cursor={curs[j]} oldest={data.oldest} failed={data.failed}')
        curs[j]+=data.count
        if curs[j]==data.end:watermarks[ends[j][2]]=t
        return data
    first=clock();depth=[0]*N
    prof=Counter();last_report=first
    for i in range(4):await asyncio.gather(*(sync(j) for j in range(N)))
    publish(root/'central.ready',str(clock()))
    last=last_tick=0;periods=[];size=0;idle=0
    while True:
        start=clock()
        if start-last>100000000:
            await asyncio.gather(*(sync(j) for j in range(N)))
            last=start
        begin=clock()
        prof["sync"]+=begin-start
        batch=await asyncio.gather(*(fetch(j) for j in range(N)))
        fetched=clock()
        prof["pull"]+=fetched-begin
        # Drain a complete pull cut before declaring a rank absent.
        for j,item in enumerate(batch):
            depth[j]=max(depth[j],item.count+item.end-curs[j])
            size+=item.payload_bytes
            b=item.records
            if raw and b:
                raw.write(struct.pack('<qii',clock(),j,len(b)))
                raw.write(b)
            for pos in range(0,len(b),RECORD_BYTES):
                field=b[pos:pos+RECORD_BYTES]
                if field[:8]==b'REGISTER':
                    _,c,r,w,g=REG.unpack_from(field)
                    reg[f'{c:016x}',r]=g
                    continue
                if field[:8]==b'L1NOTICE':
                    notice=json.loads(field[8:].rstrip(b'\x00'))
                    if notice['node']!=ends[j][2]:raise ValueError('node notice binding')
                    emit(notice)
                    continue
                measure=not (pos//RECORD_BYTES % 32)
                if measure:tic=clock()
                e=dec.consume(field)
                if measure:
                    prof['sample_decode']+=clock()-tic
                    prof['decode_n']+=1
                if e is None:continue
                if e['event']=='comm_init':
                    c,r=e['comm_hash'],e['rank']
                    if e['host']!=ends[j][2]:raise ValueError((e['host'],ends[j][2]))
                    model.register(c,r,e['world_size'],reg[c,r],e['host'])
                if e["event"] in ("entered", "complete"):
                    graph.pipeline.observe(graph, model, e)
                if e.get("native_p2p"):graph.observe(e)
                tic=clock()
                model.ingest(e,tic)
                if measure:
                    prof['sample_ingest']+=clock()-tic
                    prof['ingest_n']+=1
        now=clock()
        prof["process"]+=now-fetched
        if now-last_tick>10000000:
            arbiter.renew(model,now,write)
            arbiter.check(model,now,emit)
            model.tick(now,watermarks)
            peers.check(model,arbiter,graph,now,emit)
            review(model,arbiter,graph,now,emit)
            graph.tick(model,now,write)
            last_tick=now
        ended=clock()
        prof['review']+=ended-now
        prof['batches']+=1
        prof['records']+=sum(x.count for x in batch)
        prof['peak_ns']=max(prof['peak_ns'],ended-start)
        if ended-last_report>=1_000_000_000:
            print(json.dumps(dict(retries=model.stats["deferred_admission"],s=(ended-first)/1e9,peak=max(depth),unread=max(x.end-curs[j] for j,x in enumerate(batch)),cpu=time.process_time(),profile=dict(prof))),flush=True)
            last_report=ended
        periods.append(ended-start)
        idle=idle+1 if not any(x.count for x in batch) else 0
        if stop.is_set() and idle>4:break
        await asyncio.sleep(.001)
    await asyncio.gather(*(sync(j) for j in range(N)))
    arbiter.renew(model,clock()+model.hang,write)
    graph.tick(model,clock(),write)
    stats=dict(profile=dict(prof),peer_review=dict(peers.stats),graph26=graph.summary(),review=arbiter.stats,residual=list(arbiter.log.items()),peak_unread=depth,cursors=curs,stats=dict(model.stats),members=model.members,hosts=[e[-1] for e in ends],
           profiles=len(model.profiles),pending=len(dec.pending),partial=sum(bool(v.entered and not v.closed)for v in model.rounds.values()),
           p50_us=statistics.median(periods)/1e3,p99_us=sorted(periods)[int(.99*len(periods))]/1e3,
           elapsed_s=(clock()-first)/1e9,cpu_s=time.process_time(),wire=size)
    if raw:
        (root/'raw.bin').write_bytes(raw.getbuffer())
        raw.close()
    out.close();cal.close()
    await asyncio.gather(*(s.close() for s in streams))
    publish(root/'monitor.json',json.dumps(stats))
if __name__=='__main__':
    d=Path.cwd()
    asyncio.run(node(d,int(sys.argv[2]),Path(sys.argv[3])) if sys.argv[1]=='node' else central(d))
