"""CP native endpoint matching. Never infer a root from an absent peer alone."""
from collections import OrderedDict,Counter,defaultdict
from .adaptive_wait import WaitProfiles,MS


class ContextTracker:
    def __init__(self,emit,limit=8192):
        self.emit=emit
        self.limit=limit
        self.active=OrderedDict()
        self.closed=OrderedDict()
        self.gapped=set()
        self.sealed=defaultdict(set)
        self.waits={}
        self.collectives={}
        self.timing=WaitProfiles()
        self.stats=Counter()

    def output(self,key,now,kind,**fields):
        self.emit(dict(event=kind,kind=kind,category='cp_observation',axis='cp',advisory=True,
                       comm_hash=key[0],op_count=key[-1],op=key[1],observed_ns=now,
                       endpoint=list(key[2:-1]),roots=[],**fields))

    def gap(self,c,now,reason):
        if c in self.gapped:return
        self.gapped.add(c)
        self.stats['coverage_gap']+=1
        for k in list(self.collectives):
            if k[0]==c:del self.collectives[k]
        for k in list(self.waits):
            if k[0]==c:del self.waits[k]
        for k in list(self.active):
            if k[0]==c:
                if self.active[k]['sent']:self.output(k,now,'cp_withdrawn',reason=reason)
                del self.active[k]
        self.emit(dict(event='cp_coverage_gap',axis='cp',category='telemetry_status',comm_hash=c,
                       reason=reason,observed_ns=now,roots=[]))

    def ingest(self,row,now,members):
        c=row['comm_hash'];e=row['event']
        if e in ('dropped','coverage_gap','rank_stream_lost','frame_loss'):
            self.gap(c,now,e);return
        if c in self.gapped:return
        if e in ('cp_wait_begin','cp_wait_end'):
            # Explicit blocking batch interval, not a generic CUDA stream wait.
            # Without this optional record, preserve every candidate.
            i=row['rank']
            if not 0<=i<len(members) or row.get('world_size')!=len(members):
                self.gap(c,now,'wait_membership');return
            key=c,members[i]
            batch=row.get('batch')
            if (not isinstance(batch,(tuple,list)) or len(batch)!=2 or
                not all(isinstance(k,(tuple,list)) and len(k)==3 and
                        all(type(x) is int for x in k) and k[0] in members and k[1] in members and
                        k[0]!=k[1] and k[2]>0 for k in batch)
                or sum(k[0]==members[i] for k in batch)!=1 or sum(k[1]==members[i] for k in batch)!=1):
                self.gap(c,now,'invalid_wait_batch');return
            batch=tuple(map(tuple,batch))
            if e=='cp_wait_end':
                if self.waits.pop(key,None)!=batch:
                    self.gap(c,now,'unpaired_wait_end')
                return
            if key in self.waits or len(self.waits)>=self.limit or not row.get('blocking'):
                self.gap(c,now,'ambiguous_batch_wait');return
            self.waits[key]=batch
            return
        if e=='comm_end':
            i=row.get('rank')
            if (type(i) is not int or not 0<=i<len(members) or row.get('world_size')!=len(members)):
                self.gap(c,now,'close_membership');return
            self.sealed[c].add(members[i])
            if len(self.sealed[c])==len(members) and (any(k[0]==c for k in self.active) or
                                                     any(k[0]==c for k in self.waits)):
                self.gap(c,now,'incomplete_at_close')
            return
        if e not in ('entered','complete'):return
        op=row.get('op');i=row.get('rank',-1)
        if not 0<=i<len(members) or row.get('world_size')!=len(members):
            self.gap(c,now,'membership');return
        r=members[i]
        if r in self.sealed.get(c,()):
            self.gap(c,now,'entry_after_close');return
        if row.get('native_p2p'):
            j=row.get('peer',-1);ord_=row.get('peer_ordinal',0)
            if op not in ('Send','Recv') or j==i or not 0<=j<len(members) or ord_<1:
                self.gap(c,now,'invalid_endpoint');return
            src,dst=(r,members[j]) if op=='Send' else (members[j],r)
            key=(c,'SendRecv',src,dst,ord_)
            expected=(src,dst)
        elif op in ('AllGather','ReduceScatter'):
            key=(c,op,row['op_count'])
            if self.collectives.setdefault((c,key[-1]),op)!=op:
                self.gap(c,now,'collective_mismatch');return
            expected=tuple(members)
        else:
            self.gap(c,now,'unhandled_'+str(op));return
        if key in self.closed:
            self.gap(c,now,'ordinal_reused');return
        if key not in self.active:
            if e!='entered':
                self.gap(c,now,'orphan_terminal');return
            if len(self.active)>=self.limit:
                self.gap(c,now,'capacity');return
            self.active[key]=dict(first=now,want=expected,seen={},done=set(),sent=None,
                                  signature=(row.get('count'),row.get('datatype')),matched=False)
        slot=self.active[key]
        if e=='entered':
            if r in slot['seen']:
                self.gap(c,now,'duplicate_entry');return
            if slot['signature']!=(row.get('count'),row.get('datatype')):
                self.output(key,now,'cp_mismatch',candidate_global_ranks=list(expected))
                self.gap(c,now,'mismatch');return
            slot['seen'][r]=row['op_count']
            if len(slot['seen'])==len(expected):
                slot['matched']=True
                self.stats[key[1]+'_matched']+=1
                if slot['sent']:
                    missing,previous=slot['sent']
                    self.output(key,now,'cp_arrived',candidate_global_ranks=[] if previous else list(missing),
                                waiting_global_ranks=list(missing) if previous else [])
                    slot['sent']=None
                elif not slot.get("interrupted"):
                    self.timing.learn((key[:-1],slot['signature']),now-slot['first'])
        else:
            if slot['seen'].get(r)!=row['op_count'] or r in slot['done']:
                self.gap(c,now,'terminal_identity');return
            if slot['sent']:
                self.output(key,now,'cp_withdrawn',reason='local_completion')
                slot['sent']=None
            slot['done'].add(r)
            if len(slot['done'])==len(expected):
                del self.active[key]
                if key[1]!='SendRecv':self.collectives.pop((c,key[-1]),None)
                self.closed[key]=None
                if len(self.closed)>self.limit:self.closed.popitem(last=False)
                self.stats[key[1]+'_complete']+=1

    def upstream_wait(self,key,r):
        if key[1]!='SendRecv':return None
        batch=self.waits.get((key[0],r))
        if not batch or (key[2],key[3],key[-1]-1) not in batch:return None
        # A later round is a symptom only with a current blocking pair
        # and the exact, still absent endpoint of its preceding exchange.
        for src,dst,ordinal in batch:
            u=(key[0],'SendRecv',src,dst,ordinal)
            old=self.active.get(u)
            if (not old or old['matched'] or old['done'] or ordinal+1!=key[-1]
                    or r not in old['seen'] or r not in (src,dst)):
                continue
            peer=dst if r==src else src
            if peer in old['seen']:continue
            return dict(source=src,target=dst,missing_peer=peer,ordinal=ordinal)
        return None

    def poll(self,now,complete=True):
        if not complete:return
        self.timing.tick(now)
        for key,s in self.active.items():
            if s['matched'] or s['done']:continue
            age=self.timing.age((key[:-1],s['signature']),500*MS,2*self.timing.period)
            missing=tuple(x for x in s['want'] if x not in s['seen'])
            previous=self.upstream_wait(key,missing[0]) if len(missing)==1 else None
            # Never charge an already proven blocking interval to the next
            # exchange. Re-evaluate a new, independent delay after release.
            if previous:
                s['interrupted']=True
                s['blocked']=True
            elif s.pop('blocked',False):
                if s['sent']:
                    self.output(key,now,'cp_withdrawn',reason='prior_block_released')
                    s['sent']=None
                s['eligible']=now
            if now-s.get('eligible',s['first'])<age:continue
            if (missing,previous)!=s['sent']:
                if s['sent']:
                    self.output(key,now,'cp_withdrawn',reason='evidence_changed')
                label='cp_waiting' if previous else 'cp_missing'
                self.output(key,now,label,candidate_global_ranks=[] if previous else list(missing),
                            waiting_global_ranks=list(missing) if previous else [],prior_exchange=previous,
                            direction=('send' if key[1]=='SendRecv'and key[2] in missing
                                      else 'recv' if key[1]=='SendRecv' else 'collective'),
                            review_ns=age,earliest_observed_ns=s['first'],
                            eligible_ns=s.get('eligible',s['first']))
                self.stats['waiting' if previous else 'candidates']+=1
                s['sent']=(missing,previous)
