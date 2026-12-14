"""CPU integration exercise for CP transport and numerical checks, independent of the GPU backend.
Run under __main__ with a fresh, private directory. All times are local monotonic.
"""
import os,sys,json,time,math,datetime,collections
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from placement import layout,tag

def launch(rank,path,tp,cp,dp,pp,mode,steps,inject):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    root=Path(path)
    n=tp*cp*dp*pp
    dist.init_process_group('gloo',init_method=(root/'store').as_uri(),world_size=n,rank=rank,
                            timeout=datetime.timedelta(seconds=70))
    grid=layout(n,tp,pp,cp) if tp>1 else {'cp':[tuple(range(n))]}
    groups={}; ids={};members={}
    for axis,subsets in grid.items():
        if axis=='dp_only':continue
        for ranks in subsets:
            pg=dist.new_group(list(ranks),timeout=datetime.timedelta(seconds=65))
            if rank in ranks:
                groups[axis]=pg;members[axis]=ranks;ids[axis]=f'{tag(axis,ranks):016x}'
    t=rank%tp;c=rank//tp%cp;d=rank//(tp*cp)%dp;p=rank//(tp*cp*dp)
    assert (tp==1 and pp==dp==1) or (tp==pp==2 and dp==2)
    class Journal(list):
        def append(self,event):
            super().append(event)
            if sink:
                sink.write(json.dumps(event,separators=(',',':'))+'\n')
    sink=(root/f'live-{rank}.jsonl').open('x',buffering=1) if os.getenv('CP_CPU_LIVE') else None
    out=Journal();cn=collections.Counter();scores=[]
    def event(key,op,x,peer=None):
        r=members[key].index(rank);c0=ids[key]
        info=dict(op=op,comm_hash=c0,rank=r,world_size=len(members[key]),count=x.numel(),
                  datatype='float64',bytes=x.numel()*8)
        cn[key]+=1
        if peer is not None:
            cn[key,op,peer]+=1
            info.update(native_p2p=True,peer=members[key].index(peer),
                        peer_ordinal=cn[key,op,peer],op_count=(1<<63)+cn[key])
        else:info.update(op_count=cn[key]+1)
        out.append(dict(info,event='entered',mono_ns=time.monotonic_ns()))
        return info
    def finish(info):
        out.append(dict(info,event='complete',mono_ns=time.monotonic_ns()))
    def allreduce(axis,x):
        a=event(axis,'AllReduce',x) if sink else None
        dist.all_reduce(x,group=groups[axis])
        if a:finish(a)
    def p2p(axis,data,other,send):
        ev=event(axis,'Send' if send else 'Recv',data,other)
        (dist.isend if send else dist.irecv)(data,other,group=groups[axis]).wait()
        finish(ev)
    def exchange(x):
        nxt,prev=members['cp'][(c+1)%cp],members['cp'][(c-1)%cp]
        y=torch.empty_like(x)
        x=x.contiguous()
        if scope is not None and not scope.get('finished'):
            update=dict(scope,cp=[ids['cp'],'SendRecv',rank,nxt,cn['cp','Send',nxt]+1])
            if update['cp']!=scope['cp']:
                out.append(dict(update,event='cp_path_next',mono_ns=time.monotonic_ns()))
                scope.update(update)
        a=event('cp','Send',x,nxt);b=event('cp','Recv',y,prev)
        reqs=dist.batch_isend_irecv([dist.P2POp(dist.isend,x,nxt,groups['cp']),
                                     dist.P2POp(dist.irecv,y,prev,groups['cp'])])
        witness=dict(comm_hash=ids['cp'],rank=c,world_size=cp,blocking=True,
                     batch=[[rank,nxt,a['peer_ordinal']],[prev,rank,b['peer_ordinal']]])
        out.append(dict(witness,event='cp_wait_begin',mono_ns=time.monotonic_ns()))
        for req in reqs:req.wait()
        out.append(dict(witness,event='cp_wait_end',mono_ns=time.monotonic_ns()))
        finish(a);finish(b)
        return y
    class KV(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):
            if mode=='ring':
                pieces=[None]*cp;pieces[c]=x
                for k in range(1,cp):pieces[(c-k)%cp]=exchange(pieces[(c-k+1)%cp])
            else:
                pieces=[torch.empty_like(x)for _ in range(cp)]
                ev=event('cp','AllGather',x)
                dist.all_gather(pieces,x.contiguous(),group=groups['cp'])
                finish(ev)
            return torch.cat(pieces,0)
        @staticmethod
        def backward(ctx,g):
            if mode=='ring':
                parts=[x.clone().contiguous()for x in g.chunk(cp,0)]
                for k in range(cp-1):
                    send=(c-1-k)%cp
                    parts[(send-1)%cp].add_(exchange(parts[send]))
                return parts[c]
            y=torch.empty_like(g.chunk(cp,0)[0]).contiguous()
            ev=event('cp','ReduceScatter',y)
            dist.reduce_scatter_tensor(y,g.contiguous(),group=groups['cp'])
            finish(ev)
            return y
    class Sum(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):
            y=x.clone()
            path_event('cp_path_tp')
            if tp>1:allreduce('tp',y)
            return y
        @staticmethod
        def backward(ctx,g):return g
    tokens=int(os.getenv('CP_CPU_TOKENS_PER_RANK','8'))
    if not 1<=tokens<=1024:raise ValueError('invalid CPU test length')
    length=cp*tokens;block=slice(c*tokens,(c+1)*tokens)
    def sample(seed,shape):return torch.randn(shape,generator=torch.Generator().manual_seed(seed))
    def attention(x,w,split):
        q,k,v=(x@w).chunk(3,dim=-1);kv=torch.cat((k,v),dim=-1).contiguous()
        if split:kv=KV.apply(kv)
        k,v=kv.chunk(2,dim=-1)
        pos=torch.arange(length)[block] if split else torch.arange(length)
        scores=(q@k.T)/math.sqrt(8)
        mask=torch.arange(length)[None,:]>pos[:,None]
        return scores.masked_fill(mask,float('-inf')).softmax(-1)@v
    def path_event(kind):
        if scope is not None:
            out.append(dict(scope,event=kind,mono_ns=time.monotonic_ns()))
    ref=(sample(817,(pp,tp,8,24))*.13).requires_grad_()
    weight=ref[p,t].detach().clone().requires_grad_()
    for step in range(steps):
        ref.grad=None;weight.grad=None
        loss=0;ys=[]
        for batch in range(dp):
            x=sample(400*step+30+batch,(length,8))
            for stage in range(pp):
                x=sum(attention(x,ref[stage,j],False)for j in range(tp))
                if batch==d:ys.append(x.detach())
            loss=loss+x.square().sum()/dp
        loss.backward()
        x=sample(400*step+30+d,(length,8))[block].clone()
        dist.barrier()
        scope=None
        if sink and pp==2 and os.getenv('CP_CPU_SCOPE')=='1':
            # Synchronous, single-thread, no virtual pipeline. This call returns
            # an activation that is consumed by exactly this PP send.
            nxt=members['cp'][(c+1)%cp];peer=members['pp'][1-p]
            key=([ids['cp'],'SendRecv',rank,nxt,cn['cp','Send',nxt]+1] if mode=='ring'
                 else [ids['cp'],'AllGather',cn['cp']+2])
            scope=dict(comm_hash=ids['cp'],rank=c,world_size=cp,synchronous=True,simple_ring=mode=='ring',
                       cp=key,tp=[ids['tp'],cn['tp']+2],pp=[ids['pp'],peer,cn['pp','Send',peer]+1])
            if p:
                scope['receive']=[ids['pp'],peer,rank,cn['pp','Recv',peer]+1]
                path_event('cp_path_recv')
        if p:
            p2p('pp',x,members['pp'][0],False)
        x.requires_grad_(True)
        path_event('cp_path_open')
        if step==steps-1 and rank in inject:
            a=time.monotonic_ns();time.sleep(.85);b=time.monotonic_ns()
            (root/f'truth-{rank}.json').write_text(json.dumps(dict(rank=rank,start=a,end=b)))
        y=Sum.apply(attention(x,weight,True))
        path_event('cp_path_end')
        if scope is not None:scope['finished']=True
        if p+1<pp:
            if step==steps-1 and str(rank) in os.getenv('CP_CPU_SLOW_PP','').split(','):
                a=time.monotonic_ns();time.sleep(1.15);b=time.monotonic_ns()
                (root/f'pp-truth-{rank}.json').write_text(json.dumps(dict(rank=rank,start=a,end=b)))
            peer=members['pp'][1];p2p('pp',y.detach().contiguous(),peer,True)
            grad=torch.empty_like(y)
            p2p('pp',grad,peer,False)
            y.backward(grad)
        else:(y.square().sum()/dp).backward()
        if p:
            allreduce('tp',x.grad)
            p2p('pp',x.grad.contiguous(),members['pp'][0],True)
        if dp>1:allreduce('dp',weight.grad)
        else:dist.all_reduce(weight.grad,group=groups['cp'])
        scores.append(dict(step=step,output_error=(y.detach()-ys[p][block]).abs().max().item(),
                           grad_error=(weight.grad-ref.grad[p,t]).abs().max().item()))
        assert max(scores[-1]['grad_error'],scores[-1]['output_error'])<1e-9,scores
        with torch.no_grad():
            weight.add_(weight.grad,alpha=-.001);ref.add_(ref.grad,alpha=-.001)
    (root/f'rank-{rank}.json').write_text(json.dumps(dict(rank=rank,groups=members,events=out,scores=scores)))
    if sink:sink.close()
    dist.destroy_process_group()

if __name__=='__main__':
    path=Path(sys.argv[1]).resolve()
    path.mkdir(exist_ok=False)
    mode=sys.argv[2];cp=int(sys.argv[3]);n=int(sys.argv[4])
    tp=pp=dp=1 if cp==n else 2
    assert n==tp*pp*dp*cp and mode in ('ring','ag')
    inject=[] if len(sys.argv)>5 and sys.argv[5]=='none' else [int(k)for k in (sys.argv[5]if len(sys.argv)>5 else '1').split(',')]
    mp.spawn(launch,args=(str(path),tp,cp,dp,pp,mode,4,inject),nprocs=n,join=True)
    print('completed',n,mode,cp)
