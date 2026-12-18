"""A blocking forward call may prevent a particular PP send from being issued.

Only explicit, synchronous, rank-local dependency declarations are eligible.
Asynchronous CUDA/HIP Work.wait is not a blocking host call. Never turn a
local missing endpoint or a declaration by itself into a source decision.
"""
from collections import Counter


class ForwardDependencies:
    def __init__(self,groups,emit,limit=4096):
        self.groups=groups
        self.emit=emit
        self.limit=limit
        self.calls={}
        self.held={}
        self.stats=Counter()
        self.invalid=set()
        self.deferred={}

    def ingest(self,row):
        e=row['event']
        if e in ('coverage_gap','rank_stream_lost','frame_loss','dropped','comm_end'):
            c=row.get('comm_hash')
            if c in self.groups:
                self.calls={k:v for k,v in self.calls.items() if c not in (k[0],v[0][0],v[1][0])}
            return False
        if e not in ('cp_path_recv','cp_path_next','cp_path_open','cp_path_tp','cp_path_end'):return False
        try:
            c=row['comm_hash']
            axis,members=self.groups[c]
            i=row['rank']
            if axis!='cp' or not 0<=i<len(members):raise ValueError
            r=members[i]
            pc,peer,ordinal=row['pp']
            dest=(pc,r,peer,ordinal)
            tp=tuple(row['tp'])
            cp=tuple(row['cp'])
            if (not row.get('synchronous') or row.get('_origin',0)!=r//8 or
                self.groups[pc][0]!='pp' or peer not in self.groups[pc][1] or
                peer==r or r not in self.groups[pc][1] or type(ordinal)!=int or ordinal<1 or
                len(tp)!=2 or self.groups[tp[0]][0]!='tp' or r not in self.groups[tp[0]][1] or
                type(tp[-1])!=int or tp[-1]<1 or cp[0]!=c or type(cp[-1])!=int or cp[-1]<1 or
                not ((len(cp)==3 and cp[1]=='AllGather') or (len(cp)==5 and cp[1]=='SendRecv'
                     and cp[2]==r and cp[3] in members and cp[3]!=r))):
                raise ValueError
            if cp[1]=='SendRecv' and len(members)>2 and (
                not row.get('simple_ring') or cp[3]!=members[(i+1)%len(members)]):
                raise ValueError
            if r in self.invalid:return True
            recv=tuple(row.get('receive',()))
            if recv and (len(recv)!=4 or recv[:3]!=(pc,peer,r) or type(recv[3])!=int or recv[3]<1):
                raise ValueError
            if e=='cp_path_recv':
                if recv and dest not in self.calls and len(self.calls)<self.limit:
                    self.calls[dest]=(cp,tp,recv)
                    return True
            elif e=='cp_path_open':
                if ((recv and self.calls.get(dest)==(cp,tp,recv)) or
                    (not recv and dest not in self.calls and len(self.calls)<self.limit)):
                    self.calls[dest]=(cp,tp,'cp')
                    return True
            elif e=='cp_path_next' and cp[1]=='SendRecv':
                prior=(*cp[:-1],cp[-1]-1)
                if self.calls.get(dest)==(prior,tp,'cp'):
                    self.calls[dest]=(cp,tp,'cp')
                    return True
            elif e=='cp_path_tp' and self.calls.get(dest)==(cp,tp,'cp'):
                self.calls[dest]=(cp,tp,'tp')
                return True
            elif e=='cp_path_end' and self.calls.get(dest)==(cp,tp,'tp'):
                del self.calls[dest]
                return True
            self.invalid.add(r)
            self.calls={k:v for k,v in self.calls.items() if k[1]!=r}
            self.stats['order_conflict']+=1
        except (ValueError,TypeError,KeyError,IndexError):
            self.calls.clear()
            self.stats['untrusted_declaration']+=1
        return True

    def evidence(self,parts):
        cp={k:missing for p in parts for k,missing in p.get('cp_open',())}
        tp={tuple(v['key']):v for p in parts for v in p.get('live',())
            if v['axis']=='tp' and v['scope']=='host_pre_enqueue_late' and len(v['ranks'])==1}
        for part in parts:
            for row in part.get('tp_open',()):
                tp.setdefault(tuple(row['key']),row)
        receives={k for p in parts for k in p.get('pp_receives',())}
        direct={}
        proofs={}
        arrivals={}
        for dest,(context,tensor,stage) in self.calls.items():
            incoming=None
            if context[1]=='SendRecv':
                group=self.groups[context[0]][1]
                incoming=(*context[:2],group[group.index(dest[1])-1],dest[1],context[-1])
            if stage=='cp' and (context in cp or incoming in cp):
                witness=context if context in cp else incoming
                proof=dict(context=list(witness),missing=list(cp[witness]),waiter=dest[1])
            elif isinstance(stage,tuple) and stage in receives:
                proof=dict(context=list(context),receive=list(stage),waiter=dest[1])
                arrivals[context,dest[1]]=stage
                if incoming:arrivals[incoming,dest[1]]=stage
            else:continue
            proofs[dest]=proof
            key=(tensor,dest[1])
            direct[key]=proof if key not in direct else None
        for dest,(context,tensor,stage) in self.calls.items():
            if stage!='tp' or tensor not in tp:continue
            row=tp[tensor]
            late=row['ranks'][0]
            proof=direct.get((tensor,late))
            if proof and dest[1] in row['entries'] and dest[1]!=late:
                proofs[dest]=dict(proof,tensor=list(tensor),tensor_waiter=dest[1])
        return proofs,cp,arrivals

    def review_context(self,parts,now,cp,arrivals):
        # Missing CP admissions blocked at a synchronous receive remain
        # visible as waiters. Re-evaluate independently after that receive.
        for key,(row,since) in list(self.deferred.items()):
            op,r=key
            if r not in cp.get(op,()):
                del self.deferred[key]
            elif key in arrivals:
                self.deferred[key]=(row,None)
            elif since is None:
                self.deferred[key]=(row,now)
            elif now-since>=row['review_ns']:
                del self.deferred[key]
                self.emit(dict(row,event='cp_missing',kind='cp_missing',candidate_global_ranks=[r],
                               observed_ns=now,eligible_ns=since,rechecked_after_dependency=True))
                self.stats['context_rechecked']+=1
        for part in parts:
            for i,row in enumerate(part.get('items',())):
                if row.get('event')!='cp_missing':continue
                op=(row['comm_hash'],row['op'],*row['endpoint'],row['op_count'])
                keep=[];waits=[]
                for r in row['candidate_global_ranks']:
                    if (op,r) in arrivals and len(self.deferred)<self.limit:
                        self.deferred[op,r]=(row.copy(),None)
                        self.stats['context_waiting']+=1
                        waits.append(dict(rank=r,receive=list(arrivals[op,r])))
                    else:
                        keep.append(r)
                if waits:
                    event='cp_missing' if keep else 'cp_waiting_for_pp'
                    part['items'][i]=dict(row,event=event,kind=event,
                                      candidate_global_ranks=keep,blocked_receives=waits)

    def review(self,parts,now):
        if not self.calls and not self.held and not self.deferred:return
        proofs,cp,arrivals=self.evidence(parts)
        self.review_context(parts,now,cp,arrivals)
        unresolved={w for p in parts for w in p.get('pp_open',())}
        for w,(root,since) in tuple(self.held.items()):
            dest=(root['comm'],root['source_rank'],root['peer'],root['ordinal'])
            if w not in unresolved:
                del self.held[w]
                self.stats['retired']+=1
                self.emit(dict(event='pp_watch_closed',category='telemetry_status',axis='pp',
                               observed_ns=now,roots=[],witness=list(w),destination=list(dest)))
            elif dest in proofs:
                self.held[w]=(root,None)
            elif since is None:
                self.held[w]=(root,now)
            elif now-since>=root['review_ns']:
                del self.held[w]
                parts[0]['roots'].append(dict(root,observed_ns=now,rechecked_after_dependency=True))
                self.stats['rechecked']+=1
        for p in parts:
            kept=[]
            for row in p['roots']:
                key=(row['comm'],row['source_rank'],row['peer'],row['ordinal'])
                w=tuple(row['witness'])
                if (row['direction']!='send' or key not in proofs or w not in unresolved or
                        len(self.held)>=self.limit or row.get('rechecked_after_dependency')):
                    kept.append(row)
                    continue
                self.held[w]=(row,None)
                self.stats['guarded']+=1
                self.emit(dict(event='pp_blocked',category='cross_domain',axis='pp',roots=[],
                               destination=list(key),witness=list(w),prior=proofs[key],
                               basis='synchronous_forward_scope_and_open_endpoints',
                               observed_ns=now,advisory=True))
            p['roots']=kept
