"""Bounded online evidence for registered Ring operations and observed host waits.

One instance per job epoch. No wall-clock comparisons between machines.
Local findings and actionable source notifications use separate event types.
"""
from collections import OrderedDict, Counter, deque
from dataclasses import dataclass, field
from statistics import median
from .cross_domain import trace_frontier
from .ccld_analyze import admission_mismatch, count_score, slow_settings
from .ring_wait import phase_vote, graph_wait_scores

MS = 1_000_000

@dataclass
class Round:
    entered: dict = field(default_factory=dict)
    last: dict = field(default_factory=dict)
    history: dict = field(default_factory=dict)
    anchor: dict = field(default_factory=dict)
    pre: dict = field(default_factory=dict)
    edges: dict = field(default_factory=dict)
    posted: set = field(default_factory=set)
    vote: tuple | None = None
    full_vote: bool = False
    cutoff: int | None = None
    late: int | None = None
    spread: int = 0
    last_lower: int = 0
    timing: tuple | None = None
    stall: tuple | None = None
    closed: bool = False
    bad: bool = False
    first: int = 0
    sig: tuple | None = None
    queued: set = field(default_factory=set)
    startup: bool = False

class MultiRing:
    """Prefix votes count distinct consecutive operations, never poll ticks."""
    def __init__(self, clocks, emit, *, hang_s=300., limit=1024, max_samples=96,
                 corroborate=3, gap=.2, multiplier=None, startup_factor=2.):
        self.clocks, self.emit = clocks, emit
        self.limit, self.max_samples = limit, max_samples
        self.repeat = corroborate
        self.factor = 1 + slow_settings()[0] if multiplier is None else multiplier
        if min(limit, max_samples) < 6 or corroborate < 2 or self.factor <= 1 or hang_s <= 0 or startup_factor < 1:
            raise ValueError("invalid evidence budgets")
        self.hang, self.gap = int(hang_s*1e9), gap
        self.startup_ns=int(startup_factor*self.hang)
        self.members, self.hosts, self.rounds = {}, {}, OrderedDict()
        self.profiles, self.invalid = OrderedDict(), set()
        self.stats = Counter()
        self.watermarks = {}
        self.done = {}
        self.previous_endpoint = {}
        self.worlds = {}

    def gap_at(self, comm, reason):
        self.stats[reason] += 1
        if comm not in self.invalid:
            self.invalid.add(comm)
            self.emit(dict(event='coverage_gap',comm_hash=comm,reason=reason))

    def register(self, c, r, world, global_rank, host):
        if not 0 <= r < world or min(global_rank,world) < 0 or not host or self.worlds.setdefault(c,world)!=world:
            return self.gap_at(c,'registration')
        members = self.members.setdefault(c, {})
        if (members.get(r,global_rank) != global_rank or self.hosts.get((c,r),host) != host
                or any(v == global_rank and k != r for k,v in members.items())):
            return self.gap_at(c,'conflicting_identity')
        members[r] = global_rank
        self.hosts[c,r] = host

    def get(self, key):
        if key not in self.rounds:
            if len(self.rounds) >= self.limit:
                old = next((k for k,x in self.rounds.items() if x.closed), None)
                if old is None:
                    self.gap_at(key[0],'active_capacity')
                    return None
                del self.rounds[old]
            self.rounds[key] = Round()
        self.rounds.move_to_end(key)
        return self.rounds[key]

    def time(self, c, r, t):
        host = self.hosts.get((c,r))
        if not host: return
        off = self.clocks.offset(host,t,t)
        if off: return t + off[0], t + off[1]

    def ingest(self, e, now):
        c,n,r,t,tag = (e[k] for k in ('comm_hash','op_count','rank','mono_ns','event'))
        self.stats[tag] += 1
        if tag in ('coverage_gap','dropped','rank_stream_lost'):
            return self.gap_at(c,'missing_telemetry')
        if c in self.invalid or tag not in ('entered','snapshot','complete','wait_observation'): return
        if e.get('native_p2p') or not n: return
        if tag!='wait_observation' and e.get('op')!='AllReduce': return
        k = c,n
        if n <= self.done.get(c,0) and k not in self.rounds:
            if tag!='wait_observation': self.gap_at(c,'stale_native')
            return
        x = self.get(k)
        if x is None: return
        w = e['world_size']
        if self.worlds.get(c)!=w or r not in self.members.get(c,{}):
            return self.gap_at(c,'unregistered_or_wrong_world')
        if tag == 'wait_observation':
            target = e['producer_comm'], e['producer_op'], e['producer_rank']
            ident = r,e['wait_id']
            if e['active']:
                if ident in x.edges or len(x.edges) >= 2*w:
                    x.bad = True
                    return self.gap_at(c,'conflicting_wait')
                x.edges[ident] = [target,t,None]
            elif ident in x.edges and target == x.edges[ident][0] and t>=x.edges[ident][1]:
                x.edges[ident][2] = t
            else: return self.gap_at(c,'invalid_wait_end')
            return
        if e.get('op') != 'AllReduce': return
        if r not in self.members.get(c,{}) or x.closed:
            return self.gap_at(c,'unregistered_or_duplicate')
        if tag == 'entered':
            if r in x.entered: return self.gap_at(c,'duplicate_entry')
            x.entered[r] = e
            previous=self.previous_endpoint.get((c,r))
            if previous is not None and (previous[1] is None or previous[1]>t):
                x.queued.add(r)
            self.previous_endpoint[c,r]=n,None
            if not x.first: x.first = now
            if len(x.entered)==w:
                if x.startup and 'H1' not in x.posted:
                    self.stats['startup_resolved']+=1
                mismatch = admission_mismatch(c,n,x.entered,w)
                if mismatch:
                    x.bad = True
                    self.report(k,x,'H2',[],mismatch['roots'],'signature',now)
                    return
                x.sig = tuple(e.get(k) for k in ('op','count','datatype','reduction_op'))
                self.admission(k,x)
            return
        if r not in x.entered or x.last.get(r,{}).get('event')=='complete':
            return self.gap_at(c,'noncontiguous_native')
        if e.get('algorithm')!='Ring' or e.get('protocol')!='Simple' or not e.get('wait_probe'):
            x.bad=True
        x.last[r]=e
        if tag=='complete' and self.previous_endpoint.get((c,r),(None,))[0]==n:
            self.previous_endpoint[c,r]=n,t
        if not x.bad and tag=='snapshot':
            history=x.history.setdefault(r,deque())
            if x.cutoff is not None and len(x.anchor.setdefault(r,[]))<2:
                interval=self.time(c,r,t)
                if interval and interval[1]<x.last_lower: x.pre[r]=x.pre.get(r,0)+1
                if interval and interval[0]>x.cutoff: x.anchor[r].append(e)
            if len(history)>=self.max_samples:
                # Keep early post-admission evidence and a sliding suffix.
                history.popleft()
                self.stats['sample_compactions']+=1
            history.append(e)
        if len(x.last)!=w: return
        complete=tag=='complete' and all(v['event']=='complete' for v in x.last.values())
        if not x.bad and (complete or tag=='snapshot'):
            if x.cutoff is None: self.admission(k,x)
            self.slow(k,x,now,complete)
        if complete:
            x.closed=True
            self.done[c]=max(n,self.done.get(c,0))
            if x.queued: self.stats['overlap_rounds']+=1
            x.history.clear(); x.anchor.clear(); x.pre.clear()
            self.stats['rounds']+=1
            if x.bad: self.stats['ineligible']+=1
            else: self.learn(k,x)
            # Closed operations only need their identity, votes and wait intervals.
            x.last.clear()

    def admission(self,k,x):
        c,n=k
        bounds={r:self.time(c,r,e['mono_ns']) for r,e in x.entered.items()}
        if None in bounds.values() or len(bounds)<2: return
        late=max(bounds,key=lambda r:bounds[r][0])
        x.cutoff=max(b[1] for b in bounds.values())
        x.spread=max(0,bounds[late][0]-max(b[1] for r,b in bounds.items() if r!=late))
        x.last_lower=bounds[late][0]
        x.late=late
        for u,h in x.history.items():
            intervals=[(v,self.time(c,u,v['mono_ns'])) for v in h]
            x.pre[u]=sum(1 for v,b in intervals if b and b[1]<bounds[late][0])
            x.anchor[u]=[v for v,b in intervals if b and b[0]>x.cutoff][:2]

    def learn(self,k,x):
        key=k[0],x.sig
        if key not in self.profiles:
            if len(self.profiles)>=2048: self.profiles.popitem(last=False)
            self.profiles[key]=deque(maxlen=41)
        self.profiles.move_to_end(key)
        duration=min(v['duration_ns'] for v in x.last.values())
        if duration>0 and x.cutoff is not None:
            self.profiles[key].append((duration,x.spread))

    def slow(self,k,x,now,complete):
        if x.cutoff is None or (x.posted and (not complete or not x.posted.intersection(('S2','S3')))): return
        c,n=k
        hist=self.profiles.get((c,x.sig))
        if not hist or len(hist)<8: return
        if x.timing is None:
            base=median(v[0] for v in hist)
            # Repeated episodes have two independent completed witnesses.
            # Before a third completion only reuse a direction if the current
            # duration is also outside the robust healthy envelope.
            tail=base+6*1.4826*median(abs(v[0]-base) for v in hist)
            entry=median(v[1] for v in hist)
            # Use the last-versus-penultimate entry distribution. Large tensors
            # have long transfer times but may have very tightly aligned entry.
            entry_tail=entry+6*1.4826*median(abs(v[1]-entry) for v in hist)
            x.timing=base,max(self.factor*entry,entry_tail),tail
        base,entry_gate,tail=x.timing
        if not base: return
        late=x.late if x.spread > entry_gate else None
        dur=min(v['duration_ns'] for v in x.last.values())
        # An entry-time outlier alone is not a missing-rank witness. Require
        # independent pre-arrival progress reports from the waiting members.
        if late is not None and not all(x.pre.get(r,0)>=2 for r in x.entered if r!=late):
            if dur <= base*self.factor: return
            if x.spread > 2*self.factor*base: return
            late=None
        if dur <= base*self.factor:
            if complete and late is not None:
                self.confirm(k,x,('S1',late,None),'complete',now)
            if complete or dur<=tail or len(hist)<16: return
            prev=self.rounds.get((c,n-1))
            if not prev or not prev.closed or not prev.vote or prev.vote[0] not in ('S2','S3'): return
        if len(x.last)<3 or min(len(x.history.get(r,())) for r in x.last)<2: return
        if not complete and any(v['event']=='complete' for v in x.last.values()): return
        bounds=x.anchor
        if any(len(bounds.get(r,()))!=2 or bounds[r][-1]['mono_ns']>=v['mono_ns'] or
               any(b.get('start_mono_ns')!=v['start_mono_ns'] for b in bounds[r])
               for r,v in x.last.items()): return
        try: sender=phase_vote(x.last,(None,bounds),self.gap)
        except (KeyError,ValueError): return
        if sender is None: return
        # Pre-watchdog diagnosis needs a stricter witness than a slow transfer.
        # A single unstarted transmitter, every peer making positive progress,
        # two directional subtractions and persistent, unchanged primitive counts.
        if not x.queued and not complete and dur>self.factor**2 * base:
            counts=tuple(count_score(x.last[r],None) for r in range(len(x.last)))
            if (counts[sender]==0 and all(v is not None and v>0 for r,v in enumerate(counts) if r!=sender)):
                times=tuple(x.last[r]['mono_ns'] for r in range(len(counts)))
                if not x.stall or x.stall[:2]!=(sender,counts):
                    x.stall=sender,counts,times
                elif all(t-u>=self.factor*base for t,u in zip(times,x.stall[2])):
                    self.report(k,x,'H3',[],[sender],'stationary_prefix',now)
                    return
            else: x.stall=None
        proposed=('S3' if late is not None else 'S2',late,sender)
        if dur<=base*self.factor and any(
            not (q:=self.rounds.get((c,n-i))) or q.vote!=proposed or not q.closed or not q.full_vote
            for i in range(1,self.repeat)): return
        if dur>base*self.factor and complete: x.full_vote=True
        self.confirm(k,x,proposed,
                     'complete' if complete else 'prefix',now)

    def confirm(self,k,x,vote,stage,now):
        c,n=k
        if x.queued:
            # Multiple host-issued calls behind the same unfinished frontier
            # are not independent votes. Preserve local evidence for review.
            if stage=='complete':
                self.stats['overlap_candidates']+=1
                self.stats['overlap_'+vote[0]]+=1
            return
        if x.posted:
            if x.vote!=vote:
                self.stats['prefix_disagreement']+=1
                x.full_vote=False
            return
        x.vote=vote
        kind,host,device=vote
        # Never count snapshots from the same operation as repeated episodes.
        if not all((p:=self.rounds.get((c,n-j))) and p.closed and not p.bad and
                   p.sig==x.sig and p.vote==vote for j in range(1,self.repeat)): return
        self.report(k,x,kind,[] if host is None else [host],[] if device is None else [device],stage,now)

    def predecessor(self,k,x,r):
        c,n=k
        srcs=set()
        for (member,_),(target,b,e) in x.edges.items():
            if member!=r: continue
            sc,sn,sr=target
            y=self.rounds.get((sc,sn))
            if (sc==c or sc in self.invalid or not y or sr not in y.entered or
                self.members[sc].get(sr)!=self.members[c].get(r) or
                self.hosts.get((sc,sr))!=self.hosts.get((c,r)) or
                y.entered[sr]['mono_ns']>b): continue
            if r not in x.entered:
                if e is not None or y.closed or y.last.get(sr,{}).get('event')=='complete': continue
            else:
                if e is None or e>x.entered[r]['mono_ns']: continue
                sync_end=self.time(c,r,e)
                peers=[self.time(c,u,v['mono_ns']) for u,v in x.entered.items() if u!=r]
                if not sync_end or not any(p and p[1]<sync_end[0] for p in peers): continue
            srcs.add((sc,sn))
        return srcs

    def report(self,k,x,kind,admission,device,stage,now):
        c,n=k
        if kind in x.posted or c in self.invalid: return
        members=self.members[c]
        loc=set(admission+device)
        if any(r not in members for r in loc): return
        row=dict(event='source',comm_hash=c,op_count=n,kind=kind,stage=stage,
                 roots=sorted(members[r] for r in loc),admission=[members[r] for r in admission],
                 device=[members[r] for r in device],observed_ns=now)
        if kind=='H2':
            row['mismatch']=row['device']
            row['device']=[]
        if not loc or (not admission and len(device)!=1):
            row['event']='unresolved'
        if admission:
            links={k:set()}
            covered=0
            for r in admission:
                deps=self.predecessor(k,x,r)
                if deps: covered+=1
                links[k].update(deps)
            stack=list(links[k])
            while stack:
                up=stack.pop()
                if up in links: continue
                y=self.rounds[up]
                missing=set(self.members[up[0]])-set(y.entered)
                # A relay can lack two pre-entry snapshots, or have no
                # independently repeated slow verdict. Its actual blocking
                # wait is still usable. Require non-overlapping clock bounds
                # and the same-host, same-rank synchronization in predecessor.
                # Never replace an upstream device diagnosis by a relay.
                if not missing and not y.bad:
                    if y.vote and y.vote[1] is not None and y.vote[2] is None:
                        missing={y.vote[1]}
                    elif (not y.vote and y.late is not None and y.spread>0
                          and not y.queued and not y.posted):
                        missing={y.late}
                links[up]=set().union(*(self.predecessor(up,y,r) for r in missing))
                stack.extend(links[up])
            if links[k]:
                roots,cycle=trace_frontier(k,links)
                row.update(event='affected' if not cycle and covered==len(admission) and len(roots)==1
                           and not device else 'unresolved',predecessors=sorted(links[k]),frontier=roots)
        x.posted.add(kind)
        self.stats[row['event']]+=1
        self.emit(row)

    def stationary(self,x,counts):
        # An overdue operation can still be transferring. Require continuous
        # lack of primitive progress on every rank over a common minimum span.
        # Use per-rank monotonic intervals, independent of transport latency.
        window=self.hang//4
        if x.timing:
            window=min(window,max(self.hang//16,int(x.timing[0])))
        for r,end in x.last.items():
            seen=0
            for snap in reversed(x.history.get(r,())):
                if (snap.get('start_mono_ns')!=end.get('start_mono_ns')
                        or count_score(snap,None)!=counts[r]): return False
                seen+=1
                if seen>=3 and end['mono_ns']-snap['mono_ns']>=window: break
            else: return False
        return True

    def tick(self,now,watermarks):
        """A nonresponding agent must never be interpreted as a missing rank."""
        self.watermarks=watermarks
        for k,x in list(self.rounds.items()):
            if x.closed or x.bad or not x.first or now-x.first<self.hang or x.posted: continue
            c,n=k
            if c in self.invalid: continue
            m=self.members[c]
            if len(m)!=next(iter(x.entered.values()))['world_size']: continue
            # The H3 prefix gate already excludes queued calls. Only skip
            # a fully entered one; it cannot be an H1 missing-member case.
            if x.queued and len(x.entered)==len(m): continue
            if any(watermarks.get(self.hosts[c,r],0)<x.first+self.hang for r in m): continue
            if not x.last or not any(e.get('duration_ns',0)>=self.hang for e in x.last.values()): continue
            missing=sorted(set(m)-set(x.entered))
            if missing:
                if self.done.get(c,0)!=n-1: continue
                # No completed frontier yet. A peer may still be creating a
                # second communicator. Keep its evidence through another
                # full delivery window; persistent startup hangs still fire.
                if c not in self.done:
                    if not x.startup:
                        x.startup=True
                        self.stats['startup_pending']+=1
                    if (now-x.first < self.startup_ns or
                            any(watermarks.get(self.hosts[c,r],0)<x.first+self.startup_ns for r in m)):
                        continue
                self.report(k,x,'H1',missing,[],'prefix',now)
            elif len(m)>=3 and set(x.last)==set(m) and all(e['event']=='snapshot' for e in x.last.values()):
                counts={r:count_score(e,None) for r,e in x.last.items()}
                if None in counts.values(): continue
                lowest=[r for r,v in counts.items() if v==min(counts.values())]
                if len(lowest)!=1: continue
                try: score=graph_wait_scores(x.last)
                except ValueError: continue
                if (score['forced_top_ranks']==lowest and score['top_gap']>=self.gap
                        and self.stationary(x,counts)):
                    self.report(k,x,'H3',[],lowest,'prefix',now)
