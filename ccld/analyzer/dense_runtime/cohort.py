"""Disambiguate coincident DP2 and TP stalls before the second input becomes ready."""
from collections import Counter,defaultdict
from ccld.analyzer.ring_wait import _pair_row
from .execution_pair import _collect,FRESH,MAX_UNCERTAINTY,MS

def classify(witnesses, width):
    """Use a whole peer cohort. Every noncandidate must send its first block
    and keep waiting for data on every channel in both three-sample windows."""
    if not 4<=width<=64 or len(witnesses)!=width:return
    if len({z['via'] for z in witnesses})!=width or len({z['rank']for z in witnesses})!=width:return
    if len({z['comm'] for z in witnesses})!=width:return
    channels=None
    stalled=[]
    left=0;right=1<<64
    for z in witnesses:
        rows=z['samples'];blocked=z['blocked']
        if len(rows)!=6 or len(blocked)!=6:return
        err=z['error']
        if not 0<=err<=MAX_UNCERTAINTY:return
        if rows[0][1]<=z['cutoff']+err:return
        left=max(left,rows[0][1]+err,blocked[0][1]+err)
        right=min(right,rows[-1][1],blocked[-1][1])
        for series in (rows,blocked):
            if any(b[1]-a[1]<50*MS for a,b in zip(series,series[1:])):return
            for _,_,counters in series:
                if channels is None:channels=set(counters)
                if len(channels)<2 or channels!=set(counters):return
        if any(any(v)for _,_,counters in blocked for v in counters.values()):return
        if not any(any(v)for _,_,counters in rows for v in counters.values()):
            stalled.append(z);continue
        for _,_,counters in rows:
            if any(s!=1 or r or w<=0 or c for s,r,w,c in counters.values()):return
        for a,b in zip(rows,rows[1:]):
            if any(b[2][j][2]-a[2][j][2]<1024 for j in channels):return
    if len(stalled)==1 and right-left>=150*MS:return stalled[0]

def collect(m,g,a,now,p,q,b):
    c,n,r=q;other=1-r
    if r not in (0,1) or set(m.members.get(c,{}))!={0,1} or c in m.invalid:return
    if n!=m.done.get(c,0)+1 or q in a.ready:return
    x=m.rounds.get((c,n))
    if (not x or x.bad or x.closed or x.queued or x.posted or not x.first or now-x.first<m.hang
        or set(x.last)!={0,1} or set(x.entered)!={0,1}):return
    via=m.members[c][r];rank=m.members[c][other]
    ready=a.ready.get((c,n,other))
    if not ready or b['via']!=via or x.entered[r]['mono_ns']!=b['consumer_ns']:return
    if b.get('generation',0)<=0 or b['root']!=a.roots.get(p[:2]):return
    own=g.layout.get(rank);peer=g.layout.get(via)
    if not own or not peer or peer['nb']!=1 or not g.match(m,p[0],peer['tp']):return
    if not g.match(m,c,peer['dp']) or own['first']!=peer['first']:return
    if len(peer['tp'])!=len(own['tp']) or set(peer['tp']) & set(own['tp']):return
    if rank not in own['tp'] or via not in peer['tp'] or own['tp'].index(rank)!=peer['tp'].index(via):return
    if not ready.get('precursor') or ready['precursor'][1]!=p[1]:return
    host=m.hosts[c,r];bound=m.time(c,r,b['at']);end=x.last[r]
    if (not bound or not 0<=now-bound[0]<FRESH or not 0<=now-m.watermarks.get(host,0)<FRESH
        or end['event']!='snapshot'):return
    z=_collect(m,g,now,c,n,x,other,ready)
    if not z:return
    samples,cutoff,err=z
    if now-cutoff<m.hang:return
    blocked=[]
    for e in reversed(x.history.get(r,())):
        t=e['mono_ns']
        if blocked and blocked[-1][0]-t<55*MS:continue
        counters=_pair_row(e,r,end)
        iv=m.time(c,r,t)
        if not counters or not iv or not blocked and not 0<=now-iv[0]<FRESH:return
        blocked.append((t,iv[0],counters));err=max(err,iv[1]-iv[0])
        if len(blocked)==6:break
    if len(blocked)!=6:return
    key=(p[:2],b['root'],tuple(peer['tp']),tuple(own['tp']),ready['precursor'][0],n,x.sig)
    return key,dict(comm=c,rank=rank,via=via,samples=samples,blocked=blocked[::-1],
                    cutoff=cutoff,error=max(err,bound[1]-bound[0]),ready=ready,binding=b)

class PeerReview:
    def __init__(self):
        self.stats=Counter();self.last=0;self.examples=[]
    def check(self,m,a,g,now,emit):
        if now-self.last<45*MS:return
        self.last=now
        groups=defaultdict(list)
        for (p,q,via),(t,b) in reversed(a.paths.items()):
            if now-t>FRESH:break
            if b['edge']!='dp' or p[0] in m.invalid:continue
            self.stats['paths']+=1
            sample=collect(m,g,a,now,p,q,b)
            if sample:
                k,z=sample;groups[k].append(z);self.stats['valid']+=1
        for (p,root,peer,own,src,n,sig),group in groups.items():
            if set(own)!={z['rank']for z in group} or set(peer)!={z['via']for z in group}:continue
            self.stats['full']+=1
            win=classify(group,len(own))
            if not win:continue
            c=win['comm'];target=win['rank']
            x=m.rounds[c,n]
            if x.closed or x.posted:continue
            x.posted.add('H3');self.stats['confirmed']+=1
            emit(dict(event='source',kind='H3',axis='dp',stage='dp2_parallel_frontier',
                      comm_hash=c,op_count=n,roots=[target],admission=[],device=[target],
                      observed_ns=now,peer_root=root,upstream=p,witnesses=group))
