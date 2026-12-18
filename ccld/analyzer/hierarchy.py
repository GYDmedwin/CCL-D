"""Hierarchical Dense attribution over complete cuts of the native stream.

One owner per communicator. Odd messages ingest the next cut, even messages
answer exact evidence queries without accepting any additional training rows.
"""
import asyncio
from copy import deepcopy
from collections import Counter, defaultdict
import json
import struct
import time

from .clock_bounds import ClockBounds
from .cross_domain import CrossDomainWaits, missing_at, waiting_at
from .live import LiveAnalysis
from .wait_history import WaitHistory, TRANSPARENT
from .owner_pool import InlinePool, Pool
from ..tools.decode_async_wait import Event, RECORD_BYTES, WaitDecoder
from ..tools.pathvector.pp_attribution import PipelineLive
from ..tools.pathvector.pp_evidence import PhaseProgress

HASH = struct.Struct('<Q')


class PhaseDelta:
    def __init__(self):
        self.counts = {}

    def update(self, phase, seen, matched, now):
        total = self.counts.setdefault(phase, [0, 0])
        total[0] += seen
        total[1] += matched


class Region:
    def __init__(self, index, size, cfg, layout, warmup):
        self.index, self.size = index, size
        self.items = []
        self.local = LiveAnalysis(cfg, self.items.append)
        self.pipeline = PipelineLive(layout, self.items.append, warmup)
        self.pipeline.tp_groups = {c: v for c, v in self.pipeline.tp_groups.items()
                                   if int(c, 16) % size == index}
        self.pairs = self.pipeline.pairs
        self.pairs.phases = PhaseDelta()
        self.pairs.retire_terminal = True
        self.decoders = {}
        self.tracked = set()
        self.open_peak = 0
        self.known_gaps = set()
        self.pulses = []
        self.closed = set()
        self.ledger = None
        self.fold_busy = layout.get('aggregate_concurrent_pp',False)
        self.busy_notice = False
        self.total = layout.get('pp_review_total',0)
        self.limit = self.total or layout.get('pp_review_limit',0)
        self.queue_notice = False
        self.expired = 0
        if layout.get('dense_batch_v1'):
            from .dense_batch import Ledger
            domains = {c:(self.pairs.families.get(f'{c:016x}', len(group.ranks)),len(group.ranks))
                       for c,group in self.pipeline.registry.domains.items() if c % size == index}
            self.ledger = Ledger(domains,self.pairs.capacity)

    def ingest(self, row):
        c, kind = row['comm_hash'], row['event']
        if int(c, 16) % self.size != self.index:
            raise ValueError('record assigned to wrong communicator owner')
        if kind == 'wait_observation' and row.get('wait_source') in TRANSPARENT:
            self.local.add(row)
            return
        if self.ledger and ((row.get('native_p2p') and kind in ('complete','entered')) or
                            (kind=='wait_observation' and row['producer_op'] & (1 << 63))):
            raise ValueError('mixed compact and ordinary PP streams')
        if kind == 'wait_observation' and row['producer_op'] & (1 << 63):
            if (c, row['op_count']) in self.tracked and row['active']:
                if len(self.pulses) >= self.pairs.capacity:
                    self.pipeline.evidence.gap(c, row['op_count'], 'pulse_capacity', self.now)
                else:
                    self.pulses.append(row)
            self.pipeline.add(row, self.now)
            self.local.events[kind] += 1
            return
        if kind in ('comm_end', 'rank_stream_lost'):
            self.closed.add(c)
        if row.get('native_p2p') or kind in ('comm_init', 'comm_end', 'dropped', 'coverage_gap', 'rank_stream_lost'):
            self.pipeline.add(row, self.now)
        if kind == 'complete' and not row.get('native_p2p') and self.local.first_complete_ns is None:
            self.local.first_complete_ns = self.now
        self.local.add(row)

    def apply(self, sequence, payload):
        if payload[0] == 'finish':
            for decoder in self.decoders.values():
                decoder.finish()
            return None
        if sequence % 2:
            return self.prepare(*payload)
        return self.prove(*payload)

    def prepare(self, now, enabled, blocks, rows, clocks):
        self.now, self.enabled = now, enabled
        p, local = self.pipeline, self.local
        local.cut_time = now
        if p.timing is not None:
            p.timing.tick(now)
            self.pairs.timing = p.timing if enabled else None
            if not enabled:
                for pair in self.pairs.open.values():
                    pair.review_ns = 0
        if clocks is not None:
            local.clocks.__dict__.update(clocks.__dict__)
        if self.ledger:
            self.ledger.start(self.tracked, blocks.pop(None, b''), now, self.index,self.size)
        for endpoint, raw in blocks.items():
            decoder = self.decoders.setdefault(endpoint, WaitDecoder(defer_channels=True))
            for offset in range(0, len(raw), RECORD_BYTES):
                event = decoder.consume(raw[offset:offset + RECORD_BYTES])
                if event is not None:
                    self.ingest(event)
        for row in rows:
            self.ingest(row)
        if enabled:
            p.observe_tp(local.comms)
        else:
            p.tp_frontier.clear()
            p.waiters.clear()
        cross = local.cross_domain
        local.evaluate(enabled, observer_ns=now, resolve=False)
        for item in self.items:
            if item['category'] == 'coverage_gap' and item.get('comm_hash'):
                p.gapped.add(item['comm_hash'])
        needed = set(self.tracked)
        missing, queries = {}, []
        if enabled:
            for c, state in local.comms.items():
                if state.last_hang and state.last_hang[:2] == (state.next_op, 'H1'):
                    needed.add((c, state.next_op))
            for (c, n, rank, _), (up, op, pos) in cross.active.items():
                state = local.comms.get(c)
                if (missing_at(state, n, rank) and p.same_rank(c, rank, up, pos)
                        and c not in p.gapped):
                    missing[c, n] = state.last_hang[2]
                    queries.append((c, n, rank, up, op, pos))
        if self.ledger:
            self.ledger.finish(self, needed)
        # Snapshot just the current H1 consumers. No healthy edge stream is exported.
        edges = {k: p.edges[k] for k in needed if k in p.edges} if enabled else {}
        floor = self.pairs.minimum_age_ns
        phases = self.ledger.queries() if self.ledger and enabled else {}
        for pair in (() if self.ledger else self.pairs.open.values()):
            if (enabled and not pair.reported and not pair.uncertain and not pair.terminal
                    and now - pair.first_arrival_ns >= (pair.review_ns or floor)):
                phases[pair.phase] = min(pair.first_arrival_ns, phases.get(pair.phase, now))
        self.open_peak = max(self.open_peak, len(self.pairs.open))
        counts, self.pairs.phases.counts = self.pairs.phases.counts, {}
        gaps = p.gapped - self.known_gaps
        self.known_gaps.update(gaps)
        closed, self.closed = self.closed, set()
        ready = local.history.cut(local.absent, now, p.gapped | closed, self.items.append) if enabled else ()
        return dict(counts=counts, phases=phases, waiters=p.waiters, queries=queries, history=ready,
                    released=self.pairs.drain_released(), ends=self.pairs.drain_ends(), closed=closed, absent=local.absent,
                    track=[k for k in needed if k not in self.tracked],
                    missing=missing, gaps=gaps, edges=edges,
                    demand=self.ledger.demand() if self.total and phases else {},
                    urgent=[(r['producer_comm'],r['producer_op'],r['producer_rank'])
                            for r in self.pulses] if self.limit else [])

    def allow(self, phase, *_):
        return phase in self.grants

    def prove(self, grants, waiters, requests, track, priority=(), quota=None):
        p, local = self.pipeline, self.local
        self.grants = grants
        p.waiters.clear()
        p.waiters.update(waiters)
        self.tracked = track
        intervals = {k[:3]:local.history.proof(k[:3], self.now, local.comms)
                     for k in requests if len(k) == 4 and k[0] not in p.gapped}
        proofs = [k for k in requests if len(k) == 3 and k[0] not in p.gapped and
                  waiting_at(local.comms.get(k[0]), k[1], k[2])]
        def live(comm, rank):
            return comm not in p.gapped and (comm, rank) in p.active
        self.review = {}
        if self.ledger and grants:
            self.ledger.materialize(self, priority, self.limit if quota is None else quota)
        roots = list(self.pairs.candidates(self.now, lambda _: True, live, self)) if self.enabled and grants else []
        if self.ledger and roots:
            self.ledger.mark_notified(self, roots)
        if self.fold_busy and self.enabled:
            held = self.review.get('busy',0)+self.review.get('quiet',0)
            if bool(held) != self.busy_notice:
                self.items.append(dict(category='pipeline_status', roots=[], owner=self.index,
                                       kind='concurrent_hold' if held else 'concurrent_hold_ended',
                                       held=held, observed_ns=self.now))
                self.busy_notice = bool(held)
        if self.limit:
            queued = self.review.get('deferred',0)
            if self.enabled and bool(queued) != self.queue_notice:
                self.items.append(dict(category='telemetry_status',roots=[],owner=self.index,
                                       kind='pp_review_deferred' if queued else 'pp_review_resumed',
                                       deferred=queued,observed_ns=self.now))
                self.queue_notice=bool(queued)
            if self.expired:
                self.review['expired']=self.expired
                self.items.append(dict(category='coverage_gap',kind='undetermined',roots=[],
                                       reason='pp_closed_before_review',owner=self.index,
                                       count=self.expired,observed_ns=self.now))
        result = dict(roots=roots, verified=proofs, intervals=intervals, items=self.items[:], review=self.review,
                      pulses=self.pulses[:] if self.enabled else [], events=local.events,
                      completed=local.completed, first=local.first_complete_ns,
                      active=len(local.comms), gaps=local.gaps + sum(v.gap for v in local.comms.values()),
                      peak=self.open_peak, evictions=self.pairs.evicted_open)
        self.items.clear()
        if self.enabled:
            self.pulses.clear()
        return result


class HierarchicalAnalysis:
    def __init__(self, cfg, emit, workers, layout_file, warmup=0, region_factory=Region):
        layout = json.loads(layout_file.read_text()) if not isinstance(layout_file, dict) else layout_file
        physical=workers
        self.controller=None
        prewarm = layout.get('recovery_spare',False)
        if type(prewarm) is not bool or (prewarm and layout.get('elastic_v1') is not None):
            raise ValueError('recovery_spare requires a fixed pool and a boolean value')
        self.elastic=layout.get('elastic_v1')
        if self.elastic is not None:
            if not isinstance(self.elastic,dict) or type(self.elastic.get('shards')) is not int:
                raise ValueError('elastic_v1 requires a shard count')
            workers=self.elastic['shards']
            if not 1<=physical<=workers<=64:
                raise ValueError('invalid worker or shard count')
        self.total = layout.get('pp_review_total',0)
        self.limit = self.total or layout.get('pp_review_limit',0)
        if (type(self.total) is not int or (self.total and
                (self.total<workers or layout.get('pp_review_limit',0)))):
            raise ValueError('pp_review_total must cover every owner and excludes pp_review_limit')
        if (type(self.limit) is not int or not 0 <= self.limit <= 2**31-1 or
                (self.limit and not layout.get('aggregate_concurrent_pp'))):
            raise ValueError('pp_review_limit requires aggregate_concurrent_pp and a nonnegative integer')
        if layout.get('aggregate_concurrent_pp') and not layout.get('dense_batch_v1'):
            raise ValueError('aggregate_concurrent_pp requires dense_batch_v1')
        self.cfg, self.emit, self.workers = cfg, emit, workers
        self.router = None
        if layout.get('dense_batch_v1'):
            from .dense_batch import Router
            self.router = Router(workers)
        self.pipeline = PipelineLive(layout, emit, warmup)
        self.phases = PhaseProgress(self.pipeline.pairs.capacity, self.pipeline.pairs._phase_notice)
        self.cross = CrossDomainWaits()
        self.history = WaitHistory()
        self.clocks = ClockBounds() if (cfg.tree_cross_host_phases or cfg.ring_wait_phases) else None
        self.events, self.completed = Counter(), Counter()
        self.first_complete_ns, self.gaps, self.incomplete = None, 0, 0
        self.stats = Counter()
        self.epoch = 0
        self.clock_snapshot = None
        self.last_ns = -1
        self.recovering = set()
        if self.elastic is not None:
            from .elastic import ElasticPool
            self.pool=ElasticPool(workers,physical,region_factory,(workers,cfg,layout,warmup),
                                  self.on_loss,self.elastic.get('max_bytes',128*1024**2))
        else:
            pool_type = InlinePool if workers == 1 else Pool
            self.pool = pool_type(workers, region_factory, workers, cfg, layout, warmup,
                                  **({'prewarm':True} if prewarm and workers>1 else {}))
        if workers > 1 and self.elastic is None:
            for owner in self.pool.owners:
                owner.notice = self.on_loss
        self.reset()

    def on_loss(self, owner, sequence):
        self.recovering.add(owner)
        self.emit(dict(category='telemetry_status', kind='owner_recovering', roots=[],
                       owner=owner, command=sequence))

    def reset(self):
        self.blocks = [defaultdict(bytearray) for _ in range(self.workers)]
        self.rows = [[] for _ in range(self.workers)]

    def owner(self, comm):
        return int(comm, 16) % self.workers

    def receive(self, endpoint, records):
        if len(records) % RECORD_BYTES:
            raise ValueError('partial native record')
        key = endpoint.host, endpoint.port, endpoint.epoch
        self.stats['native_bytes'] += len(records)
        if self.router:
            self._split(records, RECORD_BYTES, key)
            return
        for offset in range(0, len(records), RECORD_BYTES):
            h, = HASH.unpack_from(records, offset + Event.hash.offset)
            self.blocks[h % self.workers][key].extend(records[offset:offset + RECORD_BYTES])

    def _split(self, raw, stride, key):
        for idx, packed, ordinary in self.router.split(raw,stride):
            if packed:
                self.blocks[idx][None].extend(packed)
            if ordinary:
                self.blocks[idx][key].extend(ordinary)

    def receive_local_batch(self, records):
        if self.router is None:
            raise ValueError('compact owner mode is not enabled')
        self._split(records,64,None)

    def add(self, row):
        self.rows[self.owner(row['comm_hash'])].append(row)

    def decisions(self, now, active, summaries):
        p = self.pipeline
        delta, waiters, missing, queries, edges = {}, {}, {}, [], {}
        for summary in summaries:
            p.gapped.update(summary['gaps'])
            waiters.update(summary['waiters'])
            missing.update(summary['missing'])
            queries.extend(summary['queries'])
            edges.update(summary['edges'])
            self.stats['phase_deltas'] += len(summary['counts'])
            for key, (a, b) in summary['counts'].items():
                total = delta.setdefault(key, [0, 0])
                total[0] += a
                total[1] += b
        for key, (a, b) in delta.items():
            self.phases.update(key, a, b, now)
        requests = [set() for _ in summaries]
        for _, _, _, up, op, pos in queries:
            requests[self.owner(up)].add((up, op, pos))
        if active:
            ready = (q for part in summaries for q in part.get('history', ()))
            for src in self.history.request(ready, now, p, self.emit):
                requests[self.owner(src[0])].add((*src, 'history'))
                self.stats['history_queries'] += 1
        self.stats['collective_queries'] += sum(map(len, requests))
        self.stats['exported_wait_tokens'] += sum(map(len, edges.values()))
        track = [set() for _ in summaries]
        for summary in summaries:
            for key in summary.get('track', ()):
                track[self.owner(key[0])].add(key)
        for key in p.evidence.pending:
            track[self.owner(key[0])].add(key)
        priority = [set() for _ in summaries]
        if self.limit and active:
            for tokens in edges.values():
                for _, _, source in tokens:
                    priority[self.owner(source[0])].add(source)
            for summary in summaries:
                for source in summary.get('urgent',()):
                    priority[self.owner(source[0])].add(source)
        replies = []
        for index, summary in enumerate(summaries):
            grants = {key for key, first in summary['phases'].items()
                      if active and self.phases.allow(key, now, first, p.pairs.minimum_age_ns)}
            self.stats['phase_queries'] += len(summary['phases'])
            cmd = (grants, waiters, requests[index], track[index])
            replies.append(cmd+(priority[index],) if self.limit else cmd)
        if self.total:
            from .capacity import apportion
            demand = [sum(summary['demand'][key] for key in cmd[0])
                      for summary,cmd in zip(summaries,replies)]
            quotas = apportion(self.total,demand)
            replies = [cmd+(q,) for cmd,q in zip(replies,quotas)]
            self.stats['review_peak_owner_demand'] = max(self.stats['review_peak_owner_demand'],max(demand))
            self.stats['review_peak_owner_quota'] = max(self.stats['review_peak_owner_quota'],max(quotas))
        absent = {key:rank for part in summaries for key,rank in part.get('absent', {}).items()}
        released = {s for part in summaries for s in part.get('released', ())}
        closed = {c for part in summaries for c in part.get('closed', ())}
        ends = {s:t for part in summaries for s,t in part.get('ends', {}).items()}
        return replies, (edges, missing, queries, absent, released, closed, ends)

    def commit(self, now, active, results, evidence):
        if self.recovering:
            self.emit(dict(category='telemetry_status', kind='owner_recovered', roots=[],
                           owners=sorted(self.recovering), epoch=self.epoch))
            self.recovering.clear()
        p = self.pipeline
        edges, missing, queries, absent, released, closed, ends = evidence
        if closed or p.gapped:
            released.update(s for s in p.roots if s[0] in closed or s[0] in p.gapped)
        p.evidence.release(released, now)
        p.evidence.finish(ends)
        self.events.clear()
        self.completed.clear()
        count = self.gaps = 0
        verified = set()
        for result in results:
            self.events.update(result['events'])
            for name, number in result.get('review',{}).items():
                if name.startswith('max_'):
                    self.stats['review_'+name] = max(number,self.stats['review_'+name])
                else:
                    self.stats['review_'+name] += number
            self.completed.update(result['completed'])
            self.stats['peak_open'] = max(self.stats['peak_open'], result['peak'])
            self.gaps += result['gaps']
            count += result['active']
            verified.update(result['verified'])
            first = result['first']
            if first is not None:
                self.first_complete_ns = min(first, self.first_complete_ns or first)
        self.stats['open_evictions'] = sum(r['evictions'] for r in results)
        self.incomplete = count
        if active:
            # Retain a short pulse only when the exact prior H1 was already open.
            for result in results:
                for row in result['pulses']:
                    p.add(row, now)
            p.edges.clear()
            for key, values in edges.items():
                p.edges[key] = values
                p.evidence._cap(p.edges, 'pipeline_wait_capacity', now)
            for result in results:
                for row in result['roots']:
                    p.evidence.root(row, live=True)
                    self.emit(dict(row, category='cross_domain', kind='pp_peer_late',
                                   comm_hash=row['comm'], roots=row['ranks'], root_scope='pipeline'))
        for result in results:
            for item in result['items']:
                p.annotate(item, now)
        if active:
            p.evidence.sync(p.global_absent(absent), now)
            p.evidence.poll(now)
            links = defaultdict(set)
            for c, n, rank, up, op, pos in queries:
                if ((up, op, pos) in verified and p.same_rank(c, rank, up, pos)
                        and not {c, up}.intersection(p.gapped)):
                    links[c, n].add((rank, up, op, pos))
            self.cross.resolve(links, missing, self.emit, p)
            if self.history.pending:
                proofs = {k:v for result in results for k,v in result.get('intervals', {}).items()}
                self.history.commit(proofs, now, p, self.emit)

    def tick(self, stamp_ns, caught_up=True):
        if stamp_ns < self.last_ns:
            raise ValueError('observer time moved backwards')
        start=time.perf_counter_ns() if self.controller else None
        self.last_ns = stamp_ns
        self.stats['partial_cuts'] += int(not caught_up)
        clocks = self.clock_snapshot if self.clock_snapshot is not None else self.clocks
        parts = self.pool.exchange([(stamp_ns, caught_up, b, r, clocks)
                                    for b, r in zip(self.blocks, self.rows)])
        self.reset()
        commands, evidence = self.decisions(stamp_ns, caught_up, parts)
        results = self.pool.exchange(commands)
        self.epoch += 1
        self.commit(stamp_ns, caught_up, results, evidence)
        if self.controller:
            from .elastic import control
            blocked=bool(self.pipeline.evidence.pending or self.cross.reported or any(
                s['phases'] or s['queries'] or s['track'] or s['waiters'] for s in parts))
            valid=caught_up and not self.gaps and not self.pipeline.gapped and not self.stats['review_expired']
            control(self,(time.perf_counter_ns()-start)/1e6,valid,blocked)

    def enable_control(self,counts,period_ms,costs=None):
        from .elastic import Controller
        if self.elastic is None or any(c<1 or c>self.workers for c in counts):
            raise ValueError('controller needs valid calibrated shard counts')
        self.controller=Controller(counts,self.pool.count,period_ms,self.elastic.get('window',32),costs)

    def hierarchy_stats(self):
        return dict(self.stats + self.pool.stats, epochs=self.epoch, workers=getattr(self.pool,"count",self.workers),
                    logical_shards=self.workers, history_pending=len(self.history.pending),
                    history_peak_deferred=self.history.peak_deferred,
                    phase_holds=self.phases.held, input_rows=sum(self.events.values()))

    async def process(self, allow_partial_hang):
        self.clock_snapshot = deepcopy(self.clocks)
        try:
            await asyncio.to_thread(self.tick, time.monotonic_ns(), allow_partial_hang)
        finally:
            self.clock_snapshot = None

    async def finish(self, endpoints):
        await asyncio.to_thread(self.pool.exchange, [('finish',)] * self.workers)

    async def close(self):
        await asyncio.to_thread(self.pool.close)
