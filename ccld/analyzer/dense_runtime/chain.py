"""Job-local dependencies. Only native handles identify operations; layouts give admissible transitions."""
from collections import OrderedDict,Counter
from .backward import Backward
from .eligibility import PipelineAdmission
MS=10**6

class Chain:
    def __init__(self):
        self.back=Backward()
        self.pipeline=PipelineAdmission()
        self.remote=OrderedDict()
        self.layout={};self.stats=Counter()
        self.live={};self.pulses={};self.impacts=OrderedDict()
        self.held={};self.log=[];self.model=None
    def audit(self,what,**data):
        self.stats[what]+=1
        if len(self.log)<8192:self.log.append(dict(what=what,**data))
    def summary(self):return dict(layout=len(self.layout),stats=dict(self.stats),pending=len(self.held)+len(self.pipeline.pending),trace=self.log)
    def observe(self,e):
        if not e.get('native_p2p'):return
        k=e['comm_hash'],e['op_count'],e['rank']
        if e['event']=='entered':
            if len(self.live)<8192:
                self.live[k]=(e['op'],e['peer'],e['peer_ordinal'],e['count'],e['mono_ns'])
                self.back.observe(k,self.live[k])
            else:self.stats['pp_overflow']+=1
        if e['event']=='complete':
            self.live.pop(k,None);self.pulses.pop(k,None)
    def notice(self,a,m,now):
        tag=a.get('event')
        if tag=='remote_send':
            src,dst=tuple(a['src']),tuple(a['dst'])
            key=src,dst
            self.remote[key]=(now,a)
            self.remote.move_to_end(key)
            if len(self.remote)>1024:self.remote.popitem(last=False)
            return True
        if tag=='tp_queue':
            self.back.queue(a,m,now)
            return True
        if tag=='layout26':
            g=a['g']
            if (g in a['dp'] and g in a['pp'] and a['nb']>0 and a['first']>0 and g not in self.layout):
                self.layout[g]=a
            else:self.stats['bad_layout']+=1
            return True
        if tag=='pulse26':
            c,n,r=a['k'];k=c,n,r
            v=self.live.get(k)
            if (v and v[0]=='Recv' and v[4]<=a['b']<=a['f']<a['t'] and
                m.hosts.get((c,r))==a['node'] and m.members.get(c,{}).get(r)==a['g']):
                self.pulses[k]=(now,a)
            return True
        return False
    def remember(self,row):
        self.back.remember(row)
        if row['event'] not in ('affected','source'):return
        c,n=row.get('comm_hash'),row.get('op_count')
        if row.get('node') or not c or not n:return
        if row['event']=='source' and row.get('kind') not in ('H2','H3'):return
        v=self.impacts.setdefault((c,n),[])
        root=row.get('root_rank')
        if len(v)<16:v.append((row.get('frontier',[[c,n]]),[root] if root is not None else row.get('roots',[])))
        if len(self.impacts)>4096:self.impacts.popitem(last=False)
    @staticmethod
    def match(m,c,group):
        return c not in m.invalid and sorted(m.members.get(c,{}).values())==sorted(group)
    def predecessor(self,m,k,g):
        # Dense, non-interleaved tied head. Initialization is operation 1. A single
        # last-stage DP bucket N must finish before the weight reduction N+1.
        c,n=k;z=self.layout.get(g)
        if not z or not z['tie'] or n<2 or z['nb']!=1 or z['pp'][-1]!=g:return
        first=z['pp'][0];peer=self.layout.get(first)
        if not peer or peer['tie']!=z['tie'] or peer['pp']!=z['pp']:return
        x=m.rounds.get(k)
        if not x or x.bad or x.closed or not self.match(m,c,[first,g]) or len(x.entered)!=1:return
        r,e=next(iter(x.entered.items()))
        if m.members[c][r]!=first or e.get('count')!=z['tie'] or e.get('op')!='AllReduce':return
        origin=m.rounds.get((c,1))
        if origin and (not origin.closed or origin.bad or any(t['count']!=z['tie'] for t in origin.entered.values())):return
        if m.done.get(c)!=n-1:return
        candidates=[]
        for a,group in m.members.items():
            if a==c or not self.match(m,a,z['dp']):continue
            j=next((r for r,h in group.items() if h==g),None)
            y=m.rounds.get((a,n-1))
            if j is None or not y or y.bad or y.closed or j not in y.entered:continue
            u=y.entered[j]
            if u.get('op')!='AllReduce' or u.get('count')!=z['first'] or m.hosts.get((a,j))!=z['node']:continue
            if y.last.get(j,{}).get('event')=='complete':continue
            candidates.append((a,n-1,j,u['mono_ns']))
        if len(candidates)==1:return candidates[0]
    def cross_host(self,m,arb,now):
        # Join only during review. The sender cannot certify the remote peer.
        for (p,q),(at,a) in reversed(self.remote.items()):
            if now-at>180*MS:break
            pc=q[0];u=a['via'];peer=a['peer']
            if p[0] in m.invalid or pc in m.invalid or arb.roots.get(p[:2])!=a['root']:continue
            if not a['entry_ns']<=a['wait_ns']<=a['consumer_ns']<=a['at']:continue
            if p[1]>>63 or not q[1]>>63 or not a['ordinal'] or not a['count']:continue
            if any(m.members.get(k[0],{}).get(k[2])!=u or
                   m.hosts.get((k[0],k[2]))!=a['node'] for k in (p,q)):continue
            v=m.members[pc].get(peer)
            if v is None or u==v or m.hosts.get((pc,peer)) in (None,a['node']):continue
            z=self.layout.get(u);y=self.layout.get(v)
            if (not z or not y or z['pp']!=y['pp'] or not self.match(m,pc,z['pp'])
                or not self.match(m,p[0],z['tp']) or a['root'] not in z['tp']
                or z['pp'].index(u)!=z['pp'].index(v)+1):continue
            if self.live.get(q)!=('Send',peer,a['ordinal'],a['count'],a['consumer_ns']):continue
            iv=m.time(pc,q[2],a['at'])
            if not iv or not 0<=now-iv[0]<180*MS:continue
            hits=[]
            for k,(seen,b) in self.pulses.items():
                if k[0]!=pc or k[2]!=peer or b['g']!=v or not 0<=now-seen<180*MS:continue
                rec=self.live.get(k)
                if not rec or rec[:4]!=('Recv',q[2],a['ordinal'],a['count']):continue
                recv=m.time(pc,peer,b['t'])
                if recv and 0<=now-recv[0]<180*MS:
                    hits.append((k,[b['b'],b['f'],b['t']]))
            if len(hits)==1:
                key,pulse=hits[0]
                yield (p,q,v),(at,dict(a,target=v,recv=key,remote_pulse=pulse))

    def trace(self,m,arb,c,g,now):
        # A matched send/receive seed must be followed by current receive barriers
        # on the same PP communicator, lane, direction, ordinal and message shape.
        z=self.layout.get(g)
        if not z or not self.match(m,c,z['dp']):return
        candidates=[]
        from itertools import chain
        for (src,dst,h),(at,b) in chain(self.cross_host(m,arb,now),reversed(arb.paths.items())):
            if now-at>180*MS:break
            if b['edge']!='pp' or src[0] in m.invalid or dst[0] in m.invalid:continue
            pc=dst[0];recv=tuple(b['recv']);start=self.live.get(dst);end=self.live.get(recv)
            if not start or not end or start[0]!='Send' or end[0]!='Recv' or recv[0]!=pc:continue
            if start[1]!=recv[2] or end[1]!=dst[2] or start[2:4]!=end[2:4]:continue
            pp=z['pp']
            if not self.match(m,pc,pp) or h not in pp or b['via'] not in pp:continue
            if pp.index(b['via'])!=pp.index(h)+1 or pp.index(g)>pp.index(h):continue
            if g==h and not b.get('remote'):continue
            if pp.index(h)-pp.index(g)>16:continue
            trail=[];parent=h
            for target in reversed(pp[pp.index(g):pp.index(h)]):
                y=self.layout.get(target)
                if not y or y['pp']!=pp:break
                hits=[]
                for k,(seen,v) in self.pulses.items():
                    if k[0]!=pc or v['g']!=target or now-seen>180*MS:continue
                    if b.get('remote'):
                        fresh=m.time(pc,k[2],v['t'])
                        if not fresh or not 0<=now-fresh[0]<180*MS:continue
                    u=self.live.get(k)
                    if not u or u[2:4]!=start[2:4] or m.members[pc].get(u[1])!=parent:continue
                    # A matching active send could itself have stalled. Do not fold it.
                    if any(s[0]==pc and s[2]==u[1] and a[:4]==('Send',k[2],u[2],u[3]) for s,a in self.live.items()):continue
                    hits.append(dict(receiver=target,sender=parent,recv=k,ordinal=u[2],count=u[3],pulse=[v['b'],v['f'],v['t']]))
                if len(hits)!=1:break
                trail.append(hits[0]);parent=target
            if parent==g:candidates.append((b,trail))
        if len(candidates)==1:return candidates[0]
    def accept(self,row,m,arb,now):
        inherited=self.back.path(self,m,row,now,getattr(arb,'ready',{}))
        if inherited:return inherited
        if (row.get('event')!='source' or row.get('node') or row.get('kind')!='H1' or len(row.get('roots',[]))!=1):return row
        g=row['roots'][0];k=row['comm_hash'],row['op_count'];x=m.rounds.get(k)
        if not x or x.closed or x.bad:return row
        pred=self.predecessor(m,k,g)
        if pred:
            if len(self.held)>=1024:
                return dict(row,event='unresolved',reason='upstream_queue_full')
            self.held[k]=[row,pred,now,None,False]
            self.audit('hold',dest=k,g=g,pred=pred,at=now)
            return
        hop=self.trace(m,arb,k[0],g,now)
        if hop:
            b,trail=hop
            self.audit('multihop',target=g,src=b['src'],trail=trail)
            if b.get('remote'):
                # The first outstanding DP bucket must be missing just this rank.
                if self.back.first_bucket(self,m,k[0],k[1],g,{g}) is None:return row
            return dict(row,event='affected',root_rank=b['root'],frontier=[b['src'][:2]],witness=b,
                        chain=trail,relation='tp_pp_chain_dp' if trail else 'tp_pp_dp')
        if self.pipeline.hold(self,m,row,now):
            return
        return row
    def tick(self,m,now,write):
        self.pipeline.tick(self,m,now,write)
        for k,item in list(self.held.items()):
            row,pred,start,release,sent=item;g=row['roots'][0]
            c,n=k;x=m.rounds.get(k)
            if not x or x.bad or c in m.invalid or pred[0] in m.invalid:
                self.audit('uncertain',dest=k)
                if not sent:write(dict(row,event='unresolved',reason='predecessor_evidence_gap'))
                del self.held[k];continue
            if x.closed or len(x.entered)==len(m.members[c]):
                x.posted.discard('H1')
                self.audit('resolved',dest=k,held_ns=now-start)
                del self.held[k];continue
            match=self.predecessor(m,k,g)
            if match==pred:
                reasons=self.impacts.get(pred[:2])
                if reasons and not sent:
                    frontier=sorted({tuple(p) for f,rs in reasons for p in f})
                    origins=sorted({a for f,rs in reasons for a in rs})
                    write(dict(row,event='affected',relation='dp_shared_embedding',predecessor=pred,
                       upstream_roots=origins,frontier=frontier,observed_ns=now,first_candidate_ns=start))
                    item[4]=True
                    self.audit('inherited',dest=k,pred=pred,at=now)
                continue
            if release is None:item[3]=now;continue
            if now-release<m.hang:continue
            if any(m.watermarks.get(m.hosts.get((c,r)),0)<release+m.hang for r in m.members[c]):continue
            write(dict(row,stage='after_required_input',observed_ns=now,first_candidate_ns=start))
            self.audit('rearmed',dest=k,at=now)
            del self.held[k]
