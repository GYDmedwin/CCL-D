from .adjacent import adjacent
"""Only separate a second stalled Ring member with a proven-ready input."""
from .fanout import Join, MS, put, OrderedDict, count_score, graph_wait_scores

def isolate(counts, scores, inherited, ready, gap):
    if not scores or len(counts)<4 or any(v is None or v<0 for v in counts.values()):return
    zeros={r for r,v in counts.items() if v==0}
    if len(inherited)!=1 or len(zeros)!=2 or not inherited<zeros or ready&inherited:return
    r,=zeros-inherited
    # Require support on both of the actual Ring cuts. A positive score
    # alone, an unqueried producer or an all-waiting rank set cannot suffice.
    if r not in ready or not all(scores[str(k)]>0 for k in zeros):return
    if min(scores[str(k)]for k in zeros)-max(scores[str(k)]for k in counts if k not in zeros)<gap:return
    return r

class Review(Join):
    def __init__(self):
        super().__init__()
        self.ready=OrderedDict()
        self.log=OrderedDict()
    def accept(self,row,now,model):
        if row.get('event')=='ready_input':
            c,n,r=row['dst']
            x=model.rounds.get((c,n))
            if (c in model.invalid or model.hosts.get((c,r))!=row['node']
                or model.members.get(c,{}).get(r)!=row['rank'] or not x or x.closed or x.bad
                or r not in x.entered or x.entered[r]['mono_ns']!=row['entry']
                or not row['entry']<=row['checked']<=row['at'] or row['generation']<=0):return
            key=c,n,r
            old=self.ready.get(key,row)
            put(self.ready,key,row if old and old['generation']==row['generation'] else None,4096)
            return
        return super().accept(row,now,model)
    def check(self,model,now,emit):
        paths={}
        for (src,dst,g),(when,b) in reversed(self.paths.items()):
            if now-when>180*MS:break
            if b['edge']!='dp' or src[0] in model.invalid:continue
            paths.setdefault(dst[:2],[]).append(b)
        for k,arr in paths.items():
            c,n=k
            x=model.rounds.get(k)
            members=model.members.get(c,{})
            if (len(arr)!=1 or not x or x.closed or x.bad or x.posted or c in model.invalid or not x.first
                or model.done.get(c)!=n-1 or now-x.first<model.hang or set(x.entered)!=set(members)
                or set(x.last)!=set(members) or len(members)<4 or x.queued):continue
            b=arr[0]
            down=b['dst'][2]
            if x.entered[down]['mono_ns']!=b['consumer_ns']:continue
            def fresh(r):
                e=x.last[r];a=model.time(c,r,e['mono_ns'])
                return e['event']=='snapshot' and a and now-a[0]<180*MS and a[0]<=now
            if not all(fresh(r) for r in members):continue
            counts={r:count_score(x.last[r],None)for r in members}
            if not model.stationary(x,counts) or None in counts.values():continue
            try:score=graph_wait_scores(x.last)['scores']
            except (ValueError,KeyError):continue
            ready={r for r in members if self.ready.get((c,n,r))}
            r=isolate(counts,score,{down},ready,model.gap)
            mode='two_cuts'
            if r is None and list(counts.values()).count(0)==2:
                mode='adjacent'
                r=adjacent(x,counts,score,down,ready,{u:self.ready[c,n,u]['checked'] for u in ready},model.gap)
            put(self.log,k,dict(mode=mode,when=now,counts=counts,scores=score,blocked=down,ready=sorted(ready),pick=r),512)
            if r is None:continue
            proof=self.ready[c,n,r]
            if proof['checked']>=x.last[r]['mono_ns']:continue
            x.posted.add('H3')
            def record(loc):
                return dict(event='source',comm_hash=c,op_count=n,kind='H3',stage='mixed_inputs',
                    admission=[],device=[members[loc]],roots=[members[loc]],observed_ns=now,
                    counts=counts,scores=score,ready_input=proof,basis=mode)
            # Existing Join independently requires a live exact binding for
            # the affected member. The second member is a separate root.
            emit(record(down))
            emit(record(r))
