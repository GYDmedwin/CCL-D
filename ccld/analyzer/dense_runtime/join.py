"""Recover only the first binding of a delayed consumer, under authenticated process ownership."""
from ccld.tools.wait_observation import parse_operation,process_groups
import asyncio,time
class Join:
    def setup_join(self):
        self.epochs={}
        self.inflight=0
    def bind_rank(self,proc,identity):
        k=identity[:2]
        self.epochs[k]=self.epochs.get(k,0)+1
        super().bind_rank(proc,identity)
    def unbind_rank(self,proc,identity):
        self.epochs[identity[:2]]=2
        super().unbind_rank(proc,identity)
    def defer_first(self,proc,request):
        if not isinstance(request,dict) or request.get('command')!='native_edge' or request.get('host') is not False:return False
        src,dst=(parse_operation(request.get(field)) for field in ('producer','consumer'))
        b,t=request.get('began'),request.get('observed')
        if (src[0]==dst[0] or dst[1]!=1 or type(b)!=int or type(t)!=int or
              not 0<b<=t<=time.monotonic_ns() or self.inflight>=8):return False
        p,q=((src[0],src[2]),(dst[0],dst[2]))
        since=self.binding_since.get(proc,{})
        epoch=since.get(p)
        if epoch is None or epoch>b or self.epochs.get(q,0)>1 or q in since and since[q]<=t:return False
        if p not in process_groups(self.process_streams.get(proc,{})):return False
        self.inflight+=1
        task=asyncio.create_task(self.complete_first(proc,src,dst,b,t,p,q,epoch))
        self.agent.tasks.add(task)
        task.add_done_callback(self.agent.tasks.discard)
        return True
    async def complete_first(self,proc,src,dst,b,t,p,q,epoch):
        stats=self.agent.na
        stats['first_deferred']+=1
        deadline=time.monotonic()+.080
        def key(v):return (f'{v[0]:016x}',v[1],v[2])
        try:
            while time.monotonic()<deadline:
                groups=process_groups(self.process_streams.get(proc,{}))
                since=self.binding_since.get(proc,{})
                if p not in groups or since.get(p)!=epoch or self.epochs.get(q,0)>1:break
                a=self.agent.ledger.get(key(src))
                z=self.agent.ledger.get(key(dst))
                if a and z and q in groups:
                    if (self.epochs.get(q)==1 and since.get(q,0)>t and 0<a[0]<=b<=z[0]<=t
                         and self.native_edge(dst,src,groups[q],b,t,False)):
                        stats['first_recovered']+=1
                        return
                    break
                await asyncio.sleep(.001)
            stats['first_rejected']+=1
        finally:
            self.inflight-=1
