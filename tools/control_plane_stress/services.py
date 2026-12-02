import argparse,asyncio,collections,os,secrets,sys,time
from contextlib import suppress
from common import *
from ccld.tools.compact_codec import Encoder
from ccld.tools.compact_transport import COMPACT,DETAIL
from ccld.tools.decode_ccld_binary import Event
from ccld.tools.live_transport import NodeBuffer,REQUEST,RESPONSE,serve_pull
from ccld.tools.node_heartbeat import WakeupHeartbeat
from ccld.tools.clock_sync.server import start_server
import board_fixture
import clock_fault_proxy
class Shape:
    def __init__(self,n,run):
        self.n=n;self.run=run;self.start=0;self.delay=set();self.truncated=set();self.stats=collections.Counter()
    def inject(self,proto):
        if not self.start or proto not in (COMPACT,DETAIL):return None
        t=time.monotonic()-self.start
        if t<0:return None
        cycle,at=divmod(t,53)
        key=(int(cycle),proto)
        # Every 53 s, four deterministic victims lose the final 60 bytes of a response header.
        if 2<at<10 and self.n%16==int(cycle)%16 and key not in self.truncated:
            self.truncated.add(key);return 'short_header'
        # One endpoint in the whole deployment exceeds the stock four second read deadline.
        if proto==COMPACT and 14<at<23 and self.n==(int(cycle)*9)%64 and key not in self.delay:
            self.delay.add(key);return 'timeout'
class WireReader:
    def __init__(self,r,w,s):self.reader,self.writer,self.s=r,w,s
    async def readexactly(self,n):
        raw=await self.reader.readexactly(n)
        if n!=REQUEST.size:return raw
        protocol,_,cursor=REQUEST.unpack(raw)
        if protocol in (COMPACT,DETAIL):
            role='summary' if protocol==COMPACT else 'detail'
            self.s.stats[role+'_rpc']+=1
            event=self.s.inject(protocol)
            if event:
                self.s.stats[role+'_'+event]+=1
                if event=='short_header': self.writer.truncate=True
                else: await asyncio.sleep(4.25)
        return raw
class WireWriter:
    def __init__(self,w):self.original=w;self.transport=w.transport;self.truncate=False;self.done=False
    def write(self,buf):
        if self.done:return
        if self.truncate:
            self.original.write(buf[:4]); self.done=True
        else:self.original.write(buf)
    async def drain(self):
        await self.original.drain()
        if self.done:
            self.original.close()
            raise ConnectionResetError('synthetic short header')
    def close(self):self.original.close()
    async def wait_closed(self):await self.original.wait_closed()
def append_record(b,n,ordinal,start):
    profile=(b'AllReduce',b'AllGather',b'ReduceScatter',b'AllToAll')[(ordinal-1)%4]
    ev=Event();ev.magic=0x444c4343;ev.version=1;ev.hash=COMM;ev.seq=ordinal;ev.count=1048576;ev.bytes=2097152
    ev.nranks=WORLD;ev.nChannels=1;ev.op=profile;ev.algorithm=b'Ring';ev.protocol=b'Simple';ev.datatype=b'bfloat16';ev.host=b.hostname
    ev.frameChannels=1;ev.channels[0].parent=-1
    for local in range(RANKS):
        ev.rank=n*RANKS+local;ev.startNs=start+((ev.rank*7)%13)*100
        ev.type=2;ev.nowNs=ev.startNs;b.append(bytes(ev))
        if (local+ordinal)%RANKS<5:
            ev.type=3;ev.nowNs=ev.startNs+430000;b.append(bytes(ev))
        if (local+ordinal)%RANKS==0:
            ev.type=5;ev.nowNs=ev.startNs+500000;b.append(bytes(ev))
        ev.type=4;ev.nowNs=ev.startNs+920000;b.append(bytes(ev))
async def data(d,idx,token):
    encoder=Encoder(); serving=[];buffers=[]; shapes=[];listeners={}
    heartbeat=WakeupHeartbeat(50);heartbeat.__enter__()
    for n in range(idx*16,idx*16+16):
        b=NodeBuffer(4096,compress=False);b.compact_encoder=encoder;b.epoch=epoch(token,n);b.hostname=host(n).encode();b.heartbeat=heartbeat
        s=Shape(n,d);buffers.append(b);shapes.append(s)
        async def accept(r,w,buf=b,shape=s):
            w=WireWriter(w)
            await serve_pull(WireReader(r,w,shape),w,buf,token)
        a=await asyncio.start_server(accept,LOOP,0)
        listeners[host(n)]=a.sockets[0].getsockname()[1];serving.append(a)
        board,port=await board_fixture.endpoint(d,n,token,s.stats);serving.append(board)
        put(d/f'pv-endpoint-{n}.json',dict(name=host(n),bind=host(n),port=port))
    put(d/f'servers-{idx}.json',listeners)
    plan=await wait(d/'begin.json');start=plan['start'];end=start+plan['seconds']
    for s in shapes:s.start=start
    sent=0; last_block=-1;stall_count=0
    while True:
        now=time.monotonic();elapsed=max(0,min(plan['seconds'],now-start))
        goal=min(round(plan['seconds']*HZ),int(elapsed*HZ))
        for ordinal in range(sent+1,goal+1):
            stamp=int((start+(ordinal-1)/HZ)*1e9)
            for n,b in enumerate(buffers,idx*16):append_record(b,n,ordinal,stamp)
        sent=goal
        if now>=end:break
        # Force a node-side CPU/event-loop stall during every 19 s cycle. Clock servers live outside this process.
        cycle=int(elapsed//19)
        if elapsed%19>5+idx*.08 and last_block!=cycle:
            last_block=cycle;stall_count+=1;time.sleep(.57+idx*.03)
        await asyncio.sleep(.009)
    put(d/f'data-finished-{idx}.json',{'nodes':len(buffers),'operations_per_node':sent,'records':sum(b.end for b in buffers),'stalls':stall_count})
    await wait(d/'shutdown.json')
    for a in serving:a.close();await a.wait_closed()
    heartbeat.__exit__(None,None,None)
    stats=collections.Counter()
    for s in shapes:stats.update(s.stats)
    put(d/f'data-result-{idx}.json',dict(stats=stats,records=sum(b.end for b in buffers),operations=sent,stalls=stall_count))
async def clock(d,token):
    services=[]
    for n in range(NODES):services.append(await start_server(LOOP,0,host(n),token,epoch(token,n)))
    addresses={host(i):s.sockets[0].getsockname()[1] for i,s in enumerate(services)};stats=collections.Counter()
    for n in range(0,NODES,8):
        proxy=await clock_fault_proxy.link(d,n,addresses[host(n)],stats)
        services.append(proxy);addresses[host(n)]=proxy.sockets[0].getsockname()[1]
    put(d/'clock-endpoints.json',addresses)
    await wait(d/'begin.json');await wait(d/'shutdown.json',1200)
    for s in services:s.close();await s.wait_closed()
    put(d/'clock-faults.json',dict(stats))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind');p.add_argument('directory',type=Path);p.add_argument('--index',type=int,default=0);a=p.parse_args()
    token=bytes.fromhex(os.environ['CCLD_PULL_TOKEN'])
    asyncio.run(clock(a.directory,token) if a.kind=='clock' else data(a.directory,a.index,token))
