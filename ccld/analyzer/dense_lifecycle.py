"""Separate operation-scoped diagnostics from reversible display candidates."""
from collections import OrderedDict, Counter
from .rank_evidence import RankView
from .adaptive_wait import WaitProfiles

MS = 1_000_000


class OperationView(RankView):
    """Close auxiliary DP hypotheses on actual evidence, not at a later step.

    A single local endpoint is a symptom, not a rank accusation. Independent
    primary decisions pass through unchanged. Keep competing live hypotheses
    visible, and report completed ambiguity to the audit sink only.
    """
    def __init__(self, emit, audit, aligned_dp=False, limit=4096):
        super().__init__(emit, aligned_dp=aligned_dp, limit=limit)
        self.audit = audit
        self.pending = OrderedDict()
        self.finished = OrderedDict()
        self.stats = Counter()
        self.service = WaitProfiles(warmup=3)
        self.running = OrderedDict()

    def native(self,row,now):
        if not self.aligned_dp or row.get('op')!='AllReduce':return
        key=(row['comm_hash'],row['op_count'])
        if row['event']=='entered' and key not in self.finished:
            if len(self.running)>=self.limit and key not in self.running:
                old,_=self.running.popitem(last=False)
                self._end(old, now, 'capacity')
            self.running.setdefault(key,(now,(key[0],row.get('count'),row.get('datatype'))))
        elif row['event']=='complete':
            rec=self.running.pop(key,None)
            if rec and key not in self.finished and key not in self.pending:
                self.service.learn(rec[1],now-rec[0])
            self.terminal(*key,now)

    def invalidate(self,c,now):
        for key in list(self.running):
            if key[0]==c:
                del self.running[key]
                self._end(key,now,'coverage_gap')
        for key in list(self.service.profiles):
            if key[0]==c:del self.service.profiles[key]
        for key in list(self.pending):
            if key[0]==c:self._end(key,now,'coverage_gap')


    def _end(self, key, now, why):
        self.finished[key] = None
        self.finished.move_to_end(key)
        if len(self.finished) > self.limit:
            self.finished.popitem(last=False)
        old = self.pending.pop(key, None)
        if old is None:
            return
        c, n = key
        self.stats[why] += 1
        if old['sent']:
            self.send('dp_resolved' if why in ('primary','completed') else 'dp_withdrawn',
                      now, [], axis='dp', comm_hash=c, op_count=n, relative=old['relative'],
                      reason=why, previous=old['sent'])
        self.audit(dict(event='dp_candidate_closed',category='telemetry_status',
                        comm_hash=c,op_count=n,axis='dp',scope='history',roots=[],
                        candidates=list(old['ranks']), reason=why, observed_ns=now,
                        age_ns=max(0,now-old['start']),displayed=bool(old['sent'])))

    def terminal(self, comm, n, now):
        # A completed AllReduce witness rules out an outstanding missing input.
        # It does not imply all members completed or retire the main detector.
        if self.aligned_dp:
            self._end((comm,n), now, 'completed')

    def primary(self, row, now):
        if (self.aligned_dp and row.get('event')=='source_decision' and
                row.get('axis')=='dp' and row.get('roots') and row.get('op_count') is not None):
            self._end((row['comm_hash'],row['op_count']), now, 'primary')

    def accept(self, row, first_op, now):
        if (row['event']!='classification' or row.get('axis')!='dp' or not self.aligned_dp):
            return super().accept(row, first_op, now)
        c = row.get('comm_hash') or row.get('comm')
        n = row.get('op_count',row.get('op'))
        key = c,n
        if c not in first_op or n is None or key in self.finished:
            return
        if row.get('presentation')=='downstream':
            self._end(key,now,'downstream')
            return
        if row.get('reason')=='multiple_missing_upstream_unresolved':
            old=self.pending.pop(key,None)
            if old and old['sent']:
                self.send('dp_withdrawn',now,[],axis='dp',comm_hash=c,op_count=n,
                          relative=old['relative'],previous=old['sent'],reason='multiple_missing')
            return super().accept(row,first_op,now)
        scope = row.get('scope')
        ranks = tuple(sorted(set(row.get('ranks') or row.get('candidate_global_ranks') or ())))
        # A local pending input, missing device start or a late sample
        # carries no independent rank evidence. Only promote sustained
        # missing admissions. Multi-absence snapshots use the base path.
        if scope!='host_pre_enqueue_late' or row.get('kind')!='H1' or not ranks:
            if key in self.pending:
                self._end(key,now,'inputs_ready')
            return
        if key not in self.pending and len(self.pending)>=self.limit:
            self._end(next(iter(self.pending)),now,'capacity')
            self.send('dp_history_capacity',now,[])
        slot=self.pending.setdefault(key,dict(relative=n-first_op[c],start=now,sent=None))
        if 'ranks' in slot and (ranks!=slot['ranks'] or scope!=slot['scope']):
            if slot['sent']:
                self.send('dp_withdrawn',now,[],axis='dp',comm_hash=c,op_count=n,
                          relative=slot['relative'],previous=slot['sent'],reason='revised')
            slot.update(start=now,sent=None)
        minimum=max(self.settle_ns,int(row.get('review_ns') or 0))
        profile=self.running.get(key,(None,(c,row.get('count'),row.get('datatype'))))[1]
        slot.update(scope=scope,ranks=ranks,review=self.service.age(profile,minimum,minimum))

    def poll(self,now,gaps,final=False,active=None):
        self.service.tick(now)
        for (c,n),s in list(self.pending.items()):
            if c in gaps or final:
                self._end((c,n),now,'coverage_gap' if c in gaps else 'stream_ended')
                continue
            if active is not None and active.get((c,n))!=s['ranks']:
                if s['sent']:
                    self._end((c,n),now,'no_active_evidence')
                else:
                    s['start']=now
                continue
            if s['sent'] or now-s['start'] < s['review']:
                continue
            s['sent']=now
            self.send('dp_pending',now,[],axis='dp',comm_hash=c,op_count=n,
                      relative=s['relative'],scope=s['scope'],candidate_global_ranks=list(s['ranks']),
                      basis='local_observation_only',advisory=True)


class CompletedWait:
    """Emit a separate, retrospective certificate. Never feeds source selection.

    Requires explicit native wait and matching producer terminal on the same
    rank. All DP entries and completions must be known. A positive lower bound
    on overlap is necessary. A previously reported live edge takes precedence.
    """
    def __init__(self, groups, clocks, audit, limit=4096):
        self.groups, self.clocks, self.audit, self.limit = groups,clocks,audit,limit
        self.buckets, self.terminals, self.sources = OrderedDict(),OrderedDict(),OrderedDict()
        self.ready=set()
        self.stats=Counter()

    def put(self, tab, key, value):
        if key not in tab and len(tab)>=self.limit:
            expired,_=tab.popitem(last=False)
            if tab is self.buckets:
                self.ready.discard(expired)
            self.stats['capacity']+=1
        tab[key]=value
        return value

    def bucket(self, dst):
        if dst not in self.buckets:
            return self.put(self.buckets,dst,dict(entries={},ends={},links={},live=set(),bad=False))
        return self.buckets[dst]

    def note(self,row):
        event=row.get('event')
        if event=='source_decision' and row.get('axis')=='tp' and row.get('kind')=='upstream_admission':
            key=(row['comm_hash'],row['op_count'])
            if row.get('roots')==[row.get('rank')] and row.get('basis')=='open_framework_call_and_missing_native_endpoint':
                value=(row['rank'],row['observed_ns'])
                if self.sources.get(key,value)!=value:
                    value=None
                self.put(self.sources,key,value)
        elif event=='source_withdrawn' and row.get('axis')=='tp':
            self.put(self.sources,(row.get('comm_hash'),row.get('op_count')),None)
        elif event=='chain_evidence' and row.get('kind')=='tp_dp_stream':
            key=tuple(row['consumer'])
            if key in self.buckets:
                self.buckets[key]['live'].add((row['comm_hash'],row['op_count'],row['waiter']))

    def invalidate(self,c):
        for table in (self.terminals,self.sources):
            for key in tuple(table):
                if key[0]==c:
                    del table[key]
        for dst,b in list(self.buckets.items()):
            if dst[0]==c or any(key[0]==c for key in b['links']):
                self.buckets.pop(dst)
                self.ready.discard(dst)

    def observe(self,row):
        event=row['event']
        if event=='work_link':
            if not row.get('native'):return
            src,dst,r=tuple(row['src']),tuple(row['dst']),row['rank']
            if (r//8!=row.get('_origin',0) or self.groups.get(src[0],('',))[0]!='tp'
                    or self.groups.get(dst[0],('',))[0]!='dp' or r not in self.groups[src[0]][1]
                    or r not in self.groups[dst[0]][1]):return
            b=self.bucket(dst)
            key=(*src,r)
            interval=(row['entry_ns'],row['wait_ns'],row['dst_ns'])
            if b['links'].setdefault(key,interval)!=interval:
                b['bad']=True
            return
        if event not in ('entered','complete','linked_terminal'):return
        c=row['comm_hash']
        axis,members=self.groups.get(c,(None,()))
        if event=='linked_terminal':
            if axis!='tp':return
        elif axis!='dp' or row.get('op')!='AllReduce':return
        i,n=row['rank'],row['op_count']
        if not 0<=i<len(members) or members[i]//8!=row.get('_origin',0):return
        rank=members[i]
        if event=='linked_terminal':
            key=(c,n,rank)
            val=row['start_mono_ns'],row['mono_ns']
            if self.terminals.get(key,val)!=val:val=None
            self.put(self.terminals,key,val)
            return
        b=self.bucket((c,n))
        tab=b['entries'] if event=='entered' else b['ends']
        if tab.setdefault(rank,row['mono_ns'])!=row['mono_ns']:
            b['bad']=True
        if len(b['ends'])==len(members):
            self.ready.add((c,n))

    def offset(self,r):
        node=r//8
        v=self.clocks.get(node)
        if not v or len(v)!=2 or not 0<=v[1]-v[0]<=MS:return None
        margin=10*MS if node else 0
        return v[0]-margin,v[1]+margin

    def finish(self,now,gaps):
        for dst in sorted(self.ready):
            b=self.buckets.pop(dst,None)
            if not b or not b['links'] or dst[0] in gaps or b['bad']:continue
            arrivals=b['entries']
            if arrivals.keys()!=b['ends'].keys() or any(b['ends'][r]<=t for r,t in arrivals.items()):
                self.stats['incomplete']+=1
                continue
            offsets={r:self.offset(r) for r in arrivals}
            if not all(offsets.values()):
                self.stats['uncalibrated']+=1
                continue
            for key,(start,wait,down) in b['links'].items():
                if key in b['live'] or key[0] in gaps:continue
                proof=self.terminals.get(key)
                src=self.sources.get(key[:2]);r=key[2]
                if not src or not proof or src[0]==r or src[0] not in self.groups[key[0]][1]:continue
                if (start!=proof[0] or down!=arrivals.get(r)
                        or not 0<start<=wait<=down<proof[1]<=b['ends'][r]):continue
                # Intervals on a common node use the same monotonic clock.
                span=min(proof[1]-t+(offsets[r][0]-offsets[m][1] if m//8!=r//8 else 0)
                         for m,t in arrivals.items())
                if span<=0 or not start+offsets[r][1]<=src[1]<proof[1]+offsets[r][0]:
                    self.stats['no_certified_overlap']+=1
                    continue
                self.audit(dict(event='historical_wait',kind='tp_dp_stream',scope='history',
                    category='cross_domain',roots=[],active=False,observed_ns=now,
                    rank=src[0],waiter=r,comm_hash=key[0],op_count=key[1],consumer=list(dst),
                    tp_ns=start,wait_ns=wait,dp_ns=down,terminal_ns=proof[1],
                    overlap_lower_ns=span,source_decision_ns=src[1]))
                self.stats['certified']+=1
        self.ready.clear()
