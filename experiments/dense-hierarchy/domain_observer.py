"""Dense passive handoff adapter for the two-phase HPDC domain coordinator."""
import asyncio
from collections import Counter, defaultdict
import json
import os
from queue import Empty, Queue
import threading
import time

from ccld.analyzer.ccld_analyze import Config
from ccld.analyzer.adaptive_wait import MS
from ccld.analyzer.joint_live import LiveJoint
from ccld.analyzer.frame_coverage import Rejoin, HARD
from ccld.analyzer.admission_order import OrderCheck
from ccld.analyzer.call_boundary import BoundaryJoin
from ccld.analyzer.stream_chain import StreamChain
from ccld.analyzer.rank_evidence import RankEvidence
from ccld.analyzer.cp_path import ForwardDependencies
from ccld.analyzer.cp_admission import ContextAdmissions
from ccld.analyzer.communicator_bindings import CommunicatorBindings
from ccld.analyzer.dense_lifecycle import OperationView, CompletedWait
from ccld.analyzer.hierarchy import HierarchicalAnalysis, PhaseDelta
from ccld.analyzer.cross_domain import CrossDomainWaits
from ccld.analyzer.wait_history import WaitHistory, TRANSPARENT
from ccld.tools.pathvector.evidence import Registry
from ccld.tools.pathvector.pp_evidence import confirmed_waiters
from fault_observer import Observer, WAIT_NS, DWELL_NS, FRESH_NS, dump

STARTUP_LIMIT = 30_000_000_000


class PassiveRegion(Observer):
    def __init__(self, index, size, cfg, layout, warmup):
        slots = os.environ.get("DENSE_OWNER_CPUS")
        if slots and size > 1:
            cpu = int(slots.split(",")[index])
            os.sched_setaffinity(0, {cpu})
            print("OWNER_CPU", index, min(os.sched_getaffinity(0)), flush=True)
        self.index, self.size = index, size
        self.track_cp=int(os.getenv("DENSE_CP","1"))>1
        self.init_state()
        self.p2p.phases = PhaseDelta()
        self.p2p.retire_terminal = True
        self.p2p.track_releases = True
        self.cross = CrossDomainWaits()
        self.history = WaitHistory()
        self.pulses = []
        self.tracked = set()
        self.events = Counter()
        self.peak = 0
        self.waiters = {}
        self.p2p.collective_wait = self.waiters.get

    def allow(self, key, *_):
        return key in self.grants

    def apply(self, sequence, command):
        if sequence % 2:
            return self.prepare(*command)
        return self.prove(*command)

    def prepare(self, now, enabled, additions, batch, primed):
        self.now, self.enabled = now, enabled
        self.begin_cut(now, enabled)
        for c, (axis, members, op) in additions.items():
            self.groups[c] = axis, members
            self.first_op[c] = op
            if axis=='pp':
                self.p2p.families[c]=','.join(str(self.tp_owners[r])for r in members)
                for pending in self.unmapped.pop(c,()):
                    self.ingest(pending,now)
        for channel, row in batch:
            c = row['key'][0] if channel == 'phase' else row['comm_hash']
            if int(c, 16) % self.size != self.index:
                raise ValueError('incorrect domain owner')
            if channel == 'phase':
                self.probe(row, now)
                self.events['probe'] += 1
                continue
            if row['event']=='cp_vector':
                if c not in self.groups or self.groups[c][0]!='cp':raise ValueError("unknown CP vector")
                members=self.groups[c][1]
                for e,op,i,size,n,count,dt,ts in row['items']:
                    self.cp.ingest(dict(comm_hash=c,event=e,op=op,rank=i,world_size=size,op_count=n,
                                        count=count,datatype=dt,mono_ns=ts),now,members)
                self.events['cp_native']+=len(row['items'])
                continue
            self.events[row['event']] += 1
            if c in self.groups and self.groups[c][0] in ('cp','dp_only'):
                self.ingest(row,now)
                continue
            if row["event"] == "frame_loss":
                # Drop only open work for this domain. Do not let a missing
                # terminal grow into a late-admission diagnosis on a later cut.
                for key in list(self.operations):
                    if key[0] == c:
                        self.links.forget(key)
                        self.history.invalidate(*key)
                        del self.operations[key]
                self.tp_waiters = {r:k for r,k in self.tp_waiters.items() if k[0] != c}
                for k,v in list(self.cross.active.items()):
                    if c in (k[0], v[0]):
                        del self.cross.active[k]
                continue
            if row['event']=='linked_terminal':
                if c in self.groups and self.groups[c][0]=='tp' and c not in self.links.gapped:
                    self.history.retain_linked((c,row['op_count'],row['rank']),
                                               row['start_mono_ns'],row['mono_ns'],now)
                continue
            if row['event']=='input_fence':
                op=self.operations.get((c,row['op_count']))
                who=row['global_rank']
                if op and op.axis=='dp' and op.starts.get(who)==row['entry_ns']:
                    op.fences[who]=row
                    self.events['dp_at_owner'] += 1
                    if not op.completed:
                        self.events['dp_before_any_completion'] += 1
                    if who not in op.completed:
                        self.events['dp_before_member_completion'] += 1
                else:
                    self.events['dp_owner_miss'] += 1
                continue
            if row['event'] in ('dropped','coverage_gap','rank_stream_lost'):
                self.links.gap(c, row.get('op_count',0), row['event'], now)
            if self.history.tickets and row['event'] in ('entered','complete','wait_observation'):
                self.history.observe(row, now)
            if row['event'] == 'wait_observation':
                if row.get('wait_source') in TRANSPARENT:
                    continue
                if not row['producer_op'] & (1 << 63):
                    self.cross.add(row)
                    continue
                if row['active'] and (c, row['op_count']) in self.tracked:
                    if len(self.pulses) >= self.p2p.capacity:
                        self.links.gap(c, row['op_count'], 'pulse_capacity', now)
                    else:
                        self.pulses.append(row)
            self.ingest(row, now)
        if self.cp.active:
            self.cp.poll(now,enabled)
        self.absent = {}
        self.learn_cut(enabled)
        self.items = []
        self.live = []
        if enabled:
            asyncio.run(self.diagnose(primed))
        for key, op in list(self.operations.items()):
            if len(op.completed) == len(op.members):
                del self.operations[key]
        keys = self.tracked | self.absent.keys()
        needs, missing = [], {}
        for (c, n, rank, _), (up, op, pos) in self.cross.active.items():
            if self.absent.get((c,n)) == rank:
                needs.append((c, n, rank, up, op, pos))
                missing[c, n] = (rank,)
        phases = {}
        for pair in self.p2p.open.values():
            if (enabled and not pair.reported and not pair.uncertain and not pair.terminal
                    and now - pair.first_arrival_ns >= (pair.review_ns or WAIT_NS)):
                phases[pair.phase] = min(pair.first_arrival_ns, phases.get(pair.phase, now))
        counts, self.p2p.phases.counts = self.p2p.phases.counts, {}
        self.peak = max(self.peak, len(self.p2p.open))
        waiters = {r: proof for r in self.tp_waiters if (proof := self.active_tp(r))}
        for notice in self.notices:
            if notice.get('kind') in ('H2','H3'):
                self.history.invalidate(notice['comm_hash'], notice['op_count'])
        ready = self.history.cut(self.absent, now, self.links.gapped, self.notices.append) if enabled else ()
        return dict(counts=counts, phases=phases, waiters=waiters, queries=needs, history=ready,
                    missing=missing, gaps=self.links.gapped, track=set(self.absent),
                    released=self.p2p.drain_released(), ends=self.p2p.drain_ends(), absent=self.absent,
                    edges={key:self.links.edges[key] for key in keys if key in self.links.edges})

    async def diagnose(self, primed):
        now = self.now
        for key, op in self.operations.items():
            c, n = key
            if (op.completed or not op.entered or c in self.links.gapped or
                    len(set(op.signatures.values())) != 1 or not self.due(op, now)):
                continue
            meta = dict(comm=c, op=n, comm_hash=c, op_count=n, axis=op.axis, count=op.count,
                        members=op.members, earliest_observed_ns=op.first_ns, observed_ns=now)
            cold = (n == self.first_op[c]+1 if op.axis == 'dp' else not set(op.members) <= primed)
            cold = cold and now - op.first_ns < STARTUP_LIMIT
            if 'candidate' not in op.reported:
                op.reported.add('candidate')
                self.events[f'{op.axis}_review_{op.review_ns//MS}ms'] += 1
                meta['review_ns'] = op.review_ns
                self.items.append(dict(meta, event='candidate', kind='candidate',
                                       entered=sorted(op.entered), roots=[]))
            answer = await self.classify(c, n, op, now)
            self.record_review(op, answer)
            scope, ranks = answer['scope'], answer['ranks']
            if not cold and (op.axis=='tp' or (len(ranks)==1 and scope in ('compute_input_pending','gpu_start_not_observed','host_pre_enqueue_late'))):
                self.live.append(dict(key=(c,n),axis=op.axis,scope=scope,ranks=list(ranks),entries=op.starts.copy()))
            if scope == 'host_pre_enqueue_late' and len(ranks) == 1:
                self.absent[key] = op.members.index(ranks[0])
                if op.axis == 'tp':
                    proof = answer['evidence']
                    for rank in confirmed_waiters(op.members, proof.get('admission', {}),
                                                   proof.get('last_admission', {}), ranks):
                        self.tp_waiters[rank] = key
            if not cold and op.axis=='dp' and scope=='compute_input_pending' and len(ranks)==1:
                r=ranks[0]
                proof=op.checks.get(r)
                if proof and proof[2]-proof[1]>=DWELL_NS and now-proof[3]<FRESH_NS and 'input_bound' not in op.reported:
                    op.reported.add('input_bound')
                    self.items.append(dict(meta,event='boundary_evidence',kind='upstream_input',
                        category='rank_evidence',roots=[],rank=r,ranks=[r],call_id=op.fences[r]['call_id'],
                        basis='framework_ready_then_same_shadow_pending',ready_ns=op.fences[r]['ready_ns'],
                        first_sample_ns=proof[1],last_sample_ns=proof[2],generation=proof[0]))
            signature = cold, scope, tuple(ranks), answer['reason'], tuple(answer.get('candidate_ranks', ()))
            if signature in op.reported:
                continue
            op.reported.add(signature)
            if cold:
                self.items.append(dict(meta, event='startup_evidence', kind='startup_evidence',
                                       roots=[], **answer))
            else:
                kind = 'H1' if key in self.absent else 'passive'
                self.items.append(dict(meta, event='classification', kind=kind,
                                       missing_ranks=[self.absent[key]] if kind == 'H1' else answer.get('candidate_ranks', []),
                                       roots=[], **answer))

    def prove(self, grants, waiters, requests, track):
        self.grants, self.tracked = grants, track
        self.waiters.clear()
        self.waiters.update(waiters)
        verified = []
        intervals = {}
        for query in requests:
            c, n, rank = query[:3]
            item = self.operations.get((c,n))
            if len(query) == 4:
                proof = self.history.completed(query[:3], self.now)
                if not proof and item and 0 <= rank < len(item.members):
                    who = item.members[rank]
                    if who in item.entered and who not in item.completed:
                        proof = item.starts.get(who, 0), 0
                if c not in self.links.gapped:
                    intervals[query[:3]] = proof
                continue
            if item and not item.completed and 0 <= rank < len(item.members) and item.members[rank] in item.entered:
                verified.append((c,n,rank))
        roots = []
        if self.enabled:
            for root in self.p2p.candidates(self.now, lambda _:True, gate=self):
                if root['ordinal'] <= self.startup_pairs and self.now-root['earliest_observed_ns'] < STARTUP_LIMIT:
                    self.items.append(dict(root, event='startup_wait', kind='startup_wait', roots=[]))
                    k = self.p2p.by_endpoint[tuple(root['witness'])]
                    pair = self.p2p.pairs[k]
                    if getattr(pair, 'cold_seen', False):
                        self.items.pop()
                    pair.cold_seen, pair.reported = True, False
                else:
                    self.events[f"pp_review_{root['review_ns']//MS}ms"] += 1
                    roots.append(root)
        results = dict(cp=dict(self.cp.stats,active=len(self.cp.active),waiting_batches=len(self.cp.waits)),
                       live=self.live, roots=roots, verified=verified, intervals=intervals, items=self.items + self.notices,
                       pulses=self.pulses[:] if self.enabled else [], events=self.events,
                       completed={}, first=None, active=len(self.operations), gaps=len(self.links.gapped),
                       peak=self.peak, evictions=self.p2p.evicted_open, waits=self.links.n_edges,
                       unmapped={c:len(v) for c,v in self.unmapped.items() if v})
        if self.track_cp:
            results['cp_open']=[(k,tuple(x for x in v['want'] if x not in v['seen']))
                                for k,v in self.cp.active.items() if not v['matched'] and not v['done']]
            results['cp_reviewed']=[(k,v['sent'][0],v['signature']) for k,v in self.cp.active.items()
                                    if v['sent'] and not v['sent'][1] and not v['done'] and not v['matched']]
            results['pp_receives']=[k for k,v in self.p2p.open.items()
                if len(v.matched)==1 and k[2] in v.matched and not v.uncertain and not v.terminal
                and k[0] not in self.p2p.gapped]
            results['tp_open']=[dict(key=k,entries=tuple(op.entered),ranks=list(set(op.members)-op.entered))
                for k,op in self.operations.items() if op.axis=='tp' and not op.completed
                and len(op.entered)+1==len(op.members) and len(set(op.signatures.values()))==1
                and k[0] not in self.links.gapped]
            results['pp_open']=[w for v in self.p2p.open.values()
                                if v.reported and not v.uncertain and not v.terminal and len(v.matched)==1
                                for w in v.matched.values() if w[0] not in self.p2p.gapped]
        self.notices.clear()
        if self.enabled:
            self.pulses.clear()
        return results


class PassiveCoordinator(HierarchicalAnalysis):
    def __init__(self, observer, emit, workers):
        self.observer, self.output, self.n_roots = observer, emit, 0
        self.joint=LiveJoint(str(time.monotonic_ns()), observer.groups, self.decision, dp_phase=True)
        self.sealed=defaultdict(set)
        self.primed = set()
        self.registry_rows = {}
        self.initialized = False
        self.buffer = []
        self.invalid_bindings=set()
        self.nworkers = workers
        self.order = OrderCheck()
        self.prefix = self.joint.prefix
        self.rejoin = Rejoin() if os.getenv("DENSE_FRAME_RECOVERY") == "1" else None
        self.node_clocks = getattr(getattr(observer, 'remote', None), 'bounds', {})
        self.boundary = BoundaryJoin()
        self.chain = StreamChain()
        self.rank_evidence = RankEvidence(self.publish)
        self.bindings=CommunicatorBindings(observer.primes,capacity=max(16384,16*int(os.environ["WORLD_SIZE"]))) if int(os.getenv("DENSE_CP","1"))>1 else None
        self.forward = ForwardDependencies(observer.groups,emit) if int(os.getenv("DENSE_CP","1"))>1 else None
        self.cp_admission = (ContextAdmissions(observer.groups,self.bindings,self.node_clocks,self.publish,
                                               max(4096,16*int(os.environ['WORLD_SIZE'])))
                             if self.bindings else None)
        self.history_view = CompletedWait(observer.groups, self.node_clocks, emit)
        self.view = OperationView(self.publish_view,emit,aligned_dp=os.environ.get('DENSE_ALIGNED_DP_BUCKETS') == '1')

    def pause_frame(self, row, now):
        c = row["comm_hash"]
        # Cross-domain edges can point into this communicator from another
        # owner. Retire working joins on a loss, retain the published audit.
        self.chain.invalidate(c)
        self.history_view.invalidate(c)
        self.rank_evidence.poll(now, {c})
        self.view.invalidate(c,now)
        joint = self.joint
        self.prefix.pause(c)
        joint.windows.pop(c, None)
        for table in (joint.active, joint.samples, self.prefix.live, self.prefix.issued,
                      joint.phase.admission, self.boundary.pending, joint.policy.sources):
            for k in tuple(table):
                if k[0] == c:
                    del table[k]
        for uid, (_, record) in tuple(joint.policy.pending.items()):
            if record["target"][0] == c:
                del joint.policy.pending[uid]
        for dst, (_, links) in tuple(joint.policy.edges.items()):
            for k, (path, _) in tuple(links.items()):
                if c in path:
                    del links[k]
            for revision in joint.policy._revise(dst):
                self.output(revision)
        self.output(dict(event="coverage_paused", category="telemetry_status", comm_hash=c,
                         op_count=row["op_count"], reason=row["reason"], roots=[], observed_ns=now))

    def accept(self, now, rows, complete):
        self.profile=[]
        trace=os.getenv('DENSE_BIND_AUDIT')=='1' and os.getenv('DENSE_RELAY_VECTOR')=='1'
        if trace:
            for channel,item in rows:
                if channel!='native': continue
                if item['event']=='call_boundary' and item.get('active'):
                    k=item['key']
                    if item['sampled_ns']-item['started_ns']>=150_000_000:
                        print('CALL',now,*k,item['sampled_ns'],item['started_ns'],flush=True)
                if item['event']=='cp_call_sample' and item.get('call'):
                    a=item['call']
                    if item['sampled']-a['start']>=150_000_000:
                        print('CP_CALL',now,a['global_rank'],a['ordinal'],item['sampled'],a['start'],flush=True)
        obs = self.observer
        additions = self.bindings.feed(rows) if self.bindings else {}
        if self.bindings:
            lost=self.bindings.invalid-self.invalid_bindings
            rows=rows+[('native',dict(event='coverage_gap',comm_hash=c,op_count=0,reason='publisher_identity_conflict')) for c in lost]
            self.invalid_bindings.update(lost)
        calibrated={r['comm_hash'] for ch,r in rows if ch=='native' and r.get('event')=='entered'
                    and r.get('op')=='AllReduce' and r.get('datatype')=='ncclFloat32' and r.get('count') in obs.primes}
        for c,(axis,members,first) in list(additions.items()):
            if c in calibrated:
                del additions[c]
                continue
            if c in obs.groups:
                if obs.groups[c]!=(axis,members):
                    raise ValueError('publisher identity disagrees with communicator calibration')
                del additions[c]
                continue
            obs.groups[c]=axis,members
            obs.first_op[c]=first
            self.registry_rows[c]=dict(axis=axis,ranks=members,period=1)
        for channel, row in rows:
            if channel != 'native' or row.get('event') != 'entered':
                continue
            if row.get('datatype') != 'ncclFloat32' or row.get('op') != 'AllReduce':
                continue
            info = obs.primes.get(row['count'])
            if not info:
                continue
            c = row['comm_hash']
            if len(info[1]) != row['world_size'] or obs.groups.setdefault(c, info) != info:
                raise ValueError('conflicting prime membership')
            if c not in self.registry_rows:
                obs.first_op[c] = row['op_count']
                additions[c] = (*info, row['op_count'])
                self.registry_rows[c] = dict(axis=info[0], ranks=info[1], period=1)
        if not self.registry_rows:
            self.buffer.extend(rows)
            if len(self.buffer) > 32768:
                raise ValueError('missing calibration')
            return
        if additions:
            layout = dict(hosts={str(i):'n%d'%(i//8) for i in range(obs.nodes*8)},
                          communicators=self.registry_rows,
                          recovery_spare=os.environ.get('DENSE_RECOVERY_SPARE')=='1')
            if not self.initialized:
                super().__init__(Config(), self.publish, self.nworkers, layout, region_factory=PassiveRegion)
                self.initialized = True
            else:
                self.pipeline.registry = Registry(layout)
        if self.cp_admission and self.cp_admission.enabled:
            self.cp_admission.bind(additions)
        batches = [[] for _ in range(self.workers)]
        for channel, row in self.buffer + rows:
            if channel=='native' and row['event']=='cp_vector':
                c=row['comm_hash']
                origin=row.get('_origin',0)
                if obs.groups.get(c,('',))[0]!='cp' or not (1<=len(row['items'])<=256):
                    raise ValueError('CP vector lacks calibration')
                members=obs.groups[c][1]
                for e,op,i,size,n,count,dt,ts in row['items']:
                    if (e not in ('entered','complete') or op not in ('AllGather','ReduceScatter')
                        or size!=len(members) or type(i)!=int or not 0<=i<size or members[i]//8!=origin):
                        raise ValueError('invalid CP vector')
                    if e=='entered':
                        entry=dict(comm_hash=c,event=e,rank=i,op_count=n,mono_ns=ts,_origin=origin)
                        if self.cp_admission and self.cp_admission.enabled:self.cp_admission.native(entry)
                        if self.rank_evidence.pending:self.rank_evidence.entry(entry,members)
                batches[self.owner(c)].append((channel,row))
                continue
            if channel=='native' and self.cp_admission:
                if row['event']=='cp_call_sample':
                    if self.cp_admission.enabled:
                        self.cp_admission.sample(row)
                    continue
                if self.cp_admission.enabled:
                    self.cp_admission.native(row)
            if channel=='native' and self.forward and self.forward.ingest(row):
                continue
            if self.rejoin:
                guard = self.rejoin
                if channel == "phase":
                    if guard.stale(*row["key"][:2]):
                        continue
                else:
                    kind, c = row["event"], row.get("comm_hash")
                    if kind == "frame_loss":
                        first_loss = c not in guard.pending
                        if (c not in self.pipeline.gapped and c not in self.joint.policy.invalid
                                and guard.pause(row, obs.groups.get(c))):
                            if first_loss:
                                self.pause_frame(row, now)
                                batches[self.owner(c)].append((channel, row))
                            continue
                        row = dict(row, event="dropped")
                        kind = "dropped"
                    if kind in HARD:
                        guard.permanent(c)
                    elif guard.pending or guard.floor:
                        if c in guard.pending:
                            guard.observe(row, obs.groups[c][1])
                            if c in guard.blocked:
                                row = dict(row, event="coverage_gap", reason="invalid_rejoin")
                            else:
                                continue
                        elif c in guard.floor and kind != "comm_init" and guard.stale(c, row.get("op_count")):
                            continue
                        if (guard.stale(row.get("producer_comm"), row.get("producer_op"))
                                or any(isinstance(row.get(k), (tuple,list)) and len(row[k])>=2
                                       and guard.stale(*row[k][:2]) for k in ("src","dst","key"))):
                            continue
            if channel == 'native':
                if row['event'] in ('comm_init', 'input_fence'):
                    self.joint.native(row)
                    if row['event'] == 'input_fence':
                        self.prefix.observe(row,now)
                    if row['event'] == 'comm_init':
                        node = row.get('_origin', 0)
                        self.prefix.register(row, node, self.node_clocks.get(node))
                if row['event'] == 'entered' and row.get('world_size') == 2:
                    self.prefix.observe(row, now)
                if 'ring_channels' in row:
                    channels=row.pop('ring_channels')
                    native = dict(row, channels=channels)
                    self.joint.native(native)
                    self.prefix.observe(native, now)
                if row['event'] in ('coverage_gap','rank_stream_lost','dropped'):
                    self.joint.publish(dict(row,event='coverage_gap'))
                if row['event']=='comm_end':
                    self.sealed[row['comm_hash']].add(row['rank'])
                if row['event'] in ('work_link','linked_terminal','entered','complete'):
                    self.history_view.observe(row)
                if self.chain.ingest(row,now):
                    continue
                if row['event'] == 'call_boundary':
                    self.prefix.call(row, now)
                    self.boundary.update(row, now)
                    continue
                if row['event'] == 'schedule_cursor':
                    self.order.update(row)
                    continue
                c = row['comm_hash']
                if row['event'] == 'entered' and c in obs.groups:
                    self.rank_evidence.entry(row, obs.groups[c][1])
                if row['event'] in ('entered','complete') and c in obs.groups and obs.groups[c][0]=='dp' and row['op_count']>obs.first_op[c]:
                    self.view.native(row,now)
                if row['event'] == 'complete' and c in obs.groups and obs.groups[c][0]=='dp':
                    if row['op_count'] > obs.first_op[c]:
                        self.primed.add(obs.groups[c][1][row['rank']])
            else:
                c = row['key'][0]
                self.prefix.phase(row)
                if row.get('state') == 'admission':
                    group = obs.groups.get(c)
                    node = row.get('_origin', 0)
                    interval = self.node_clocks.get(node, (0, 0) if node == 0 else None)
                    local = row['key'][2]
                    if (not group or not interval or not 0 <= local < len(group[1])
                            or group[1][local] // 8 != node):
                        continue
                    lo, hi = interval
                    if not 0 <= hi-lo <= 10*MS:
                        continue
                    row = dict(row, verified_since=row['query_begin_ns']+lo,
                               verified_until=row['ns']+hi)
            batches[self.owner(c)].append((channel, row))
        self.buffer.clear()
        self.stats['partial_cuts'] += int(not complete)
        routed=time.monotonic_ns()
        parts = self.pool.exchange([(now, complete, additions, b, self.primed) for b in batches])
        prepared=time.monotonic_ns()
        commands, evidence = self.decisions(now, complete, parts)
        decided=time.monotonic_ns()
        self.last = self.pool.exchange(commands)
        proved=time.monotonic_ns()
        self.profile=[(routed-now)//1000,(prepared-routed)//1000,(decided-prepared)//1000,(proved-decided)//1000]
        self.epoch += 1
        self.last_ns = now
        if complete and self.forward:
            self.forward.review(self.last,now)
        if self.cp_admission:
            self.cp_admission.review(self.last,time.monotonic_ns(),complete,self.forward.deferred)
        self.commit(now, complete, self.last, evidence)
        if complete:
            if trace and self.boundary.pending:
                for k,(first,last,at,began) in self.boundary.pending.items():
                    if last-began<150*MS:continue
                    r,ser,a,c,d,peer,n,count=k
                    e=self.pipeline.evidence
                    pend=e.pending.get((c,n))
                    roots=sum(1 for u,root in self.pipeline.roots.items() if root['source_rank']==r and root['comm']==c and root['ordinal']==n)
                    print('CHECK',now,r,a,n,(last-first)//MS,(now-at)//MS,getattr(pend,'rank',-1),int((c,n) in e.pending_deadlines),roots,flush=True)
            self.boundary.resolve(self.pipeline, now, self.publish)
            self.chain.resolve(self.last,self.pipeline.gapped,now,self.publish,
                               lambda key:key in self.pipeline.roots and key not in self.pipeline.evidence.root_deadlines)
            self.rank_evidence.poll(now, self.pipeline.gapped)
            active = {tuple(v['key']):tuple(v['ranks']) for part in self.last for v in part.get('live',())
                      if v['axis']=='dp' and v['scope']=='host_pre_enqueue_late'} if self.view.pending else {}
            self.view.poll(now, self.pipeline.gapped,active=active)
            self.history_view.finish(now,self.pipeline.gapped)
            for comm,members in list(self.sealed.items()):
                if comm in obs.groups and len(members)==len(obs.groups[comm][1]):
                    self.prefix.seal(comm, self.pipeline.gapped)
                    self.joint.close(comm)
                    del self.sealed[comm]

        self.prefix.poll(now, complete, self.pipeline.gapped)
        if self.rejoin and self.rejoin.pending:
            for c in tuple(self.rejoin.pending):
                if c in self.pipeline.gapped or c in self.joint.policy.invalid:
                    self.rejoin.permanent(c)
            for c, high in self.rejoin.seal(complete):
                # During quarantine, DP completions feed only the rejoin
                # verifier. Its full-member certificate also proves startup
                # for downstream TP review. Do not replay old operations.
                axis, members = obs.groups[c]
                if axis == "dp" and high > obs.first_op[c]:
                    self.primed.update(members)
                self.prefix.latest[c] = high
                self.output(dict(event="coverage_restored", category="telemetry_status", comm_hash=c,
                                 through=high, first_eligible=high+1, roots=[], observed_ns=now))

    def decision(self,row):
        self.view.primary(row,row.get('observed_ns',getattr(self,'last_ns',0)))
        self.history_view.note(row)
        self.output(row)

    def publish_view(self, row):
        row = dict(self.order.resolve(row, self.pipeline.gapped),advisory=True)
        self.output(dict(row, cut_ns=row['observed_ns'], observed_ns=time.monotonic_ns()))

    def publish(self, result):
        row = result.copy()
        if self.rejoin and self.rejoin.stale(row.get('comm_hash', row.get('comm')),
                                             row.get('op_count', row.get('op'))):
            if row.get("category") not in ("coverage_gap","telemetry_status"):
                return
        if row.get('kind') == 'pp_peer_late':
            self.n_roots += int(not row.get('cp_predecessor'))
            row['event'] = 'pp_root'
            if row.get('cp_predecessor'):
                row['local_roots'], row['roots'] = row['roots'], []
                row['event'] = 'pp_local_wait'
                row['advisory'] = True
        row.setdefault('event', row.get('kind'))
        row.setdefault('comm', row.get('comm_hash'))
        row.setdefault('op', row.get('op_count'))
        if row['event'] == 'classification':
            row.setdefault('presentation', 'independent')
            row['explicit_pp_parents'] = row.get('pp_witnesses', [])
        if 'observed_ns' in row:
            row['cut_ns'] = row['observed_ns']
        row['observed_ns'] = time.monotonic_ns()
        if row['event'] in ('pp_root','classification') or (
                row['event']=='boundary_evidence' and row.get('axis')=='cp'):
            self.rank_evidence.notice(row, self.last_ns)
        if row.get('axis')!='cp':
            self.chain.note(row,self.last_ns)
        self.view.accept(row, self.observer.first_op, self.last_ns)
        self.joint.publish(row)
        if row['event']=='boundary_evidence':
            # Separate source alerts from hypotheses and downstream symptoms.
            # Each keyed endpoint is independent, even in a single bucket.
            self.joint.publish(dict(row,event='source_decision',category='diagnosis',
                             roots=[row['rank']],observed_ns=time.monotonic_ns()))


class LocalRelay:
    """Single writer on node zero, independent of the coordinator's cut.

    Never reorder an end marker or reopen a terminal domain. A full queue or
    failed reader invalidates the run instead of losing records silently.
    """
    def __init__(self, obs):
        self.obs = obs
        self.pending = Queue(maxsize=256)
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        try:
            if os.environ.get("DENSE_READER_CPU"):
                os.sched_setaffinity(0, {int(os.environ["DENSE_READER_CPU"])})
                print("READER_CPU", min(os.sched_getaffinity(0)), flush=True)
            while True:
                closing = self.obs.local_done.is_file()
                batch = self.obs.local_tp.update(self.obs.native.raw())
                if batch:
                    self.pending.put_nowait(batch)
                if closing or self.stop.wait(0.004):
                    return
        except BaseException as exc:
            self.error = exc

    def read(self):
        if self.error is not None:
            raise RuntimeError('node 0 relay failed') from self.error
        while True:
            try:
                yield from self.pending.get_nowait()
            except Empty:
                return

    def drained(self):
        return (not self.thread.is_alive() and self.error is None and self.pending.empty())

    def close(self):
        self.stop.set()
        self.thread.join()
        if self.error is not None:
            raise RuntimeError('node 0 relay failed') from self.error


async def run(obs):
    out = obs.root / 'diagnosis'
    buffered = defaultdict(list)
    with (out / 'online.jsonl').open('x', buffering=1) as fd:
        h = PassiveCoordinator(obs, lambda item: dump(fd,item), int(os.environ['DENSE_DOMAIN_OWNERS']))
        local = LocalRelay(obs)
        try:
            (out / 'observer.ready').touch(exist_ok=False)
            settled = None
            samples = []
            previous = time.monotonic_ns()
            while True:
                now = time.monotonic_ns()
                obs.loop_gaps_ns.append(now-previous)
                previous = now
                rows = [('native', r) for r in local.read()]
                rows.extend(('phase', r) for r in obs.phase.read())
                gotlocal=time.monotonic_ns()
                for _ in range(obs.remote.rows.qsize()):
                    try:
                        node, kind, row = obs.remote.rows.get_nowait()
                    except Empty:
                        break
                    obs.remote_counts[kind] += 1
                    if kind=='vector':
                        native,phase,received=row
                        obs.remote_counts['native']+=len(native)
                        obs.remote_counts['phase']+=len(phase)
                        obs.remote_alive_ns[node]=min(received,now)
                        for k,records in (('native',native),('phase',phase)):
                            for item in records:
                                item['_origin']=node
                                rows.append((k,item))
                    elif kind in ('native','phase'):
                        row['_origin'] = node
                        buffered[node].append((kind, row))
                    elif kind in ('alive','sealed'):
                        rows.extend(buffered.pop(node, []))
                        obs.remote_alive_ns[node] = now
                        if kind == 'sealed':
                            obs.remote_done.add(node)
                    else:
                        raise RuntimeError(row)
                complete = all(n in obs.remote_done or now-obs.remote_alive_ns.get(n,0)<300_000_000
                               for n in range(1,obs.nodes))
                drained=time.monotonic_ns()
                live = h.initialized
                if h.nworkers == 1:
                    # The inline classifier owns its own event loop. Keep it off
                    # the running relay loop, with exactly one cut in flight.
                    await asyncio.to_thread(h.accept, now, rows, complete)
                else:
                    h.accept(now, rows, complete)
                if live:
                    elapsed=time.monotonic_ns()-now
                    if elapsed>80000000:
                        print("LONG_CUT",now,len(rows),obs.remote.rows.qsize(),(gotlocal-now)//1000,(drained-gotlocal)//1000,*h.profile,elapsed//1000,flush=True)
                    samples.append((elapsed, len(rows)))
                if local.drained() and len(obs.remote_done)==obs.nodes-1:
                    settled = settled or now
                    if now-settled > 300_000_000:
                        break
                await asyncio.sleep(.03)
            if not h.initialized or not set(obs.primes.values()).issubset(obs.groups.values()) or buffered:
                raise ValueError('incomplete registration or stream drain')
            h.rank_evidence.poll(now, h.pipeline.gapped, drain=True)
            h.view.poll(now, h.pipeline.gapped, final=True)
            result = dict(joint=h.joint.finish(),unmatched_comm={k:v for part in h.last for k,v in part['unmapped'].items()},
                          roots=h.n_roots, linked_waits=sum(part['waits'] for part in h.last),
                          evicted_open=h.stats['open_evictions'], held=h.phases.held)
            if h.rejoin:
                result["recovery"] = dict(h.rejoin.stats, unresolved=len(h.rejoin.pending))
            if h.bindings:
                result['cp_admission']=dict(h.cp_admission.stats,outstanding=len(h.cp_admission.incidents),
                                            unbound=h.cp_admission.waiting,pp_pending=len(h.cp_admission.pp_pending))
                result['communicator_bindings']=dict(h.bindings.stats,invalid=len(h.bindings.invalid))
            result['cp'] = dict(sum((Counter(part.get('cp',{})) for part in h.last),Counter()))
            if h.forward:
                result['cp_dependencies']=dict(h.forward.stats,outstanding=len(h.forward.held),calls=len(h.forward.calls))
            result['dp_advisory'] = dict(h.view.stats)
            result['wait_history'] = dict(h.history_view.stats,pending=len(h.history_view.buckets))
            result['dp_owner'] = {k:sum(part['events'].get(k, 0) for part in h.last)
                                  for k in ('input_fence','dp_at_owner','dp_before_any_completion',
                                            'dp_before_member_completion','dp_owner_miss')}
            result['review_ages'] = dict(sum((Counter({k:v for k,v in part['events'].items()
                                                       if '_review_' in k}) for part in h.last), Counter()))
            result['safeguards'] = dict(sum((Counter({k:v for k,v in part['events'].items()
                                                       if k.startswith('guard_')}) for part in h.last), Counter()))
            relay = dict(events=obs.remote_counts, sealed_remote_nodes=sorted(obs.remote_done),
                         local_tp=obs.local_tp.stats, loop_gaps_ns=sorted(obs.loop_gaps_ns)[-20:])
            groups = {c:dict(axis=a, members=r, prime_op=obs.first_op[c]) for c,(a,r) in obs.groups.items()}
            samples.sort()
            h.stats.update(dict(p95_loop_us=samples[int(len(samples)*.95)][0]//1000,
                        p99_loop_us=samples[int(len(samples)*.99)][0]//1000,
                        max_loop_us=samples[-1][0]//1000, peak_rows=max(r for t,r in samples),
                        over_30ms=sum(t>30_000_000 for t,r in samples)))
            for c, group in groups.items():
                if group['axis']=='dp':
                    group['semantic_axis']='dp_cp' if int(os.getenv('DENSE_CP','1'))>1 else 'dp'
            for name, data in [('p2p-registry',result), ('relay',relay), ('groups',groups),
                               ('hierarchy',h.hierarchy_stats())]:
                (out / (name+'.json')).write_text(json.dumps(data, indent=2)+'\n')
        finally:
            try:
                local.close()
            finally:
                if h.initialized:
                    h.pool.close()
