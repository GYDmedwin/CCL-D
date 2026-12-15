"""Live TP frontier attribution and exact TP→DP / TP→PP→DP descendants."""
from collections import OrderedDict
from ccld.analyzer.ccld_analyze import count_score
from ccld.analyzer.ring_wait import graph_wait_scores,phase_vote
MS=10**6

def put(d,k,v,n):
    d[k]=v;d.move_to_end(k)
    if len(d)>n:d.popitem(last=False)

def ready_pair(probes,now):
    if len(probes)<2:return False
    a,b=probes[-2:]
    return a[2]=='pending' and b[2]=='pending' and a[3]==b[3] and a[3]>0 and a[1]<b[0] and 0<=now-b[1]<150*MS

def frontier(live,k,x,now):
    c,n=k
    if (x.bad or x.closed or c in live.invalid or not x.first or now-x.first<150*MS
        or live.done.get(c)!=n-1 or len(x.last)<3 or set(x.last)!=set(live.members[c])
        or any(v['event']!='snapshot' or now-v['mono_ns']>150*MS for v in x.last.values())):return
    try:
        scores=graph_wait_scores(x.last)
        winner=phase_vote(x.last,(None,x.anchor),live.gap)
    except (ValueError,KeyError,IndexError):return
    if winner is None or scores['forced_top_ranks']!=[winner] or scores['top_gap']<live.gap:return
    counts={r:count_score(v,None) for r,v in x.last.items()}
    if (counts[winner]!=0 or any(v is None or v<=0 for r,v in counts.items() if r!=winner)
        or not live.stationary(x,counts)):return
    return winner,list(counts[r]for r in sorted(counts)),scores['top_gap']

class NodeLinks:
    def __init__(self,agent):
        self.remote_sent=OrderedDict()
        self.agent=agent
        self.direct=OrderedDict();self.signals=OrderedDict();self.active=OrderedDict()
        self.seen=OrderedDict()
    def add(self,e):
        g,p,q,b,t,h,i,j,probes=e
        a=self.agent
        if (h or p[1]>>63 or not a.route.get(int(p[0],16)) or i[0]>b or b>j[0] or j[0]>t or
            a.reg.get((int(p[0],16),p[2]))!=g or a.reg.get((int(q[0],16),q[2]))!=g or
            p[0]==q[0] or a.route.get(int(q[0],16))):return
        put(self.direct,(p,q),e,4096)
    def pulse(self,g,k,b,t):
        previous=self.signals.get(k)
        first=previous[2] if previous and previous[0:2]==(g,b) else t
        put(self.signals,k,(g,b,first,t),512)
    def send(self,x):self.agent.notice(x)
    def peers(self,g,src,dst,now):
        a=self.agent
        spec=a.pp_keys.get(dst)
        if not spec or spec[0]!='Send':return
        op,peer,seq,count=spec
        matches=[]
        for k,(r,b,f,t) in reversed(self.signals.items()):
            if (k[0]!=dst[0] or k[2]!=peer or a.pp_keys.get(k)!=['Recv',dst[2],seq,count]
                or a.reg.get((int(k[0],16),peer))!=r or not f<t or not 0<=now-t<140*MS):continue
            if k not in a.ledger or a.ledger[k][1] or not a.ledger[k][0]<=b<=f:continue
            matches.append((r,k))
        if len(matches)==1:return matches[0],seq
    def check(self,now):
        a=self.agent
        for k,x in reversed(a.live.rounds.items()):
            if x.closed or not x.first or now-x.first<150*MS:continue
            candidate=frontier(a.live,k,x,now)
            if candidate is None:continue
            w,counts,score=candidate
            c,n=k
            rank=a.live.members[c][w]
            # A current in-flight producer can fan out into several independent
            # buckets. Accept only edges observed while both endpoints are open.
            paths=[]
            for (p,q),e in reversed(self.direct.items()):
                if p[:2]!=k:continue
                g,src,dst,b,t,h,i,j,probes=e
                if i[1] or j[1] or i[0]!=x.entered[p[2]]['mono_ns']:continue
                path=dict(src=p,dst=q,via=g,wait_ns=b,entry_ns=i[0],consumer_ns=j[0])
                if q[1]>>63:
                    peer=self.peers(g,p,q,now)
                    if peer:
                        (r,recv),ordinal=peer
                        paths.append(dict(path,edge='pp',target=r,recv=recv,ordinal=ordinal))
                    else:
                        # A remote receive is invisible here. Offer only the
                        # still-open producer and its exact outgoing endpoint.
                        spec=a.pp_keys.get(q)
                        if (spec and spec[0]=='Send' and (int(q[0],16),spec[1]) not in a.reg
                            and now-self.remote_sent.get((p,q),0)>=40*MS):
                            put(self.remote_sent,(p,q),now,1024)
                            paths.append(dict(path,edge='pp',remote=True,peer=spec[1],
                                              ordinal=spec[2],count=spec[3]))
                elif ready_pair(probes,now):
                    paths.append(dict(path,edge='dp',target=g,generation=probes[-1][3]))
            if not paths:continue
            if k not in self.active:
                put(self.active,k,(rank,now),512)
                if not x.posted:
                    self.send(dict(event='source',comm_hash=c,op_count=n,kind='H3',axis='tp',
                         stage='live_ring_frontier',roots=[rank],device=[rank],admission=[],
                         observed_ns=now,counts=counts,gap=score,prior_complete=n-1))
                    x.posted.add('H3')
            if self.active[k][0]!=rank:continue
            for p in paths:
                self.send(dict(event='remote_send' if p.get('remote') else 'binding',
                               root=rank,at=now,**p))

class Join:
    """Do not infer causality from a shared rank or elapsed time."""
    def __init__(self):
        self.paths=OrderedDict()
        self.roots=OrderedDict()
    def accept(self,row,now,model):
        kind=row.get('event')
        if kind=='binding':
            p=tuple(row['src']);q=tuple(row['dst'])
            node=row['node'];r=row['target'];g=row['via']
            def valid(k,member):
                return (k[0] not in model.invalid and model.hosts.get((k[0],k[2]))==node
                    and model.members.get(k[0],{}).get(k[2])==member)
            if (not valid(p,g) or not valid(q,g) or self.roots.get(p[:2])!=row['root'] or
                not row['entry_ns']<=row['wait_ns']<=row['consumer_ns']<=row['at']):return
            if row['edge']=='pp':
                recv=row['recv']
                if not valid(recv,r) or recv[0]!=q[0] or r==g:return
            elif r!=g:return
            put(self.paths,(p,q,r),(now,row),2048)
            return
        if kind=='source' and row.get('node'):
            if len(row['roots'])==1:put(self.roots,(row['comm_hash'],row['op_count']),row['roots'][0],512)
        elif kind=='source' and row['kind'] in ('H3','H1') and len(row['roots'])==1:
            r=row['roots'][0]; c,n=row['comm_hash'],row['op_count'];x=model.rounds[c,n]
            possible=[]
            for (p,q,target),(t,b) in self.paths.items():
                if target!=r or now-t>180*MS or c in model.invalid or p[0] in model.invalid:continue
                if row['kind']=='H3':
                    if b['edge']!='dp' or q[:2]!=(c,n) or x.entered[q[2]]['mono_ns']!=b['consumer_ns']:continue
                else:
                    if b['edge']!='pp' or q[0]==c:continue
                    missing=set(model.members[c])-set(x.entered)
                    if len(missing)!=1 or model.members[c][next(iter(missing))]!=r:continue
                    if model.hosts[c,next(iter(missing))]!=b['node'] or model.done.get(c)!=n-1:continue
                possible.append(b)
            if len(possible)==1:
                witness=possible[0]
                row=dict(row,event='affected',frontier=[witness['src'][:2]],
                         root_rank=witness['root'],relation='tp_pp_dp' if witness['edge']=='pp' else 'tp_dp',
                         witness=witness)
            elif possible:row=dict(row,event='unresolved',reason='multiple_active_producers')
        return row
