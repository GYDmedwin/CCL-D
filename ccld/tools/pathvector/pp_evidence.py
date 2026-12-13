"""Bounded PP progress and exact, rank-scoped attribution for both online paths."""
from collections import OrderedDict
from dataclasses import dataclass, field

MS = 1_000_000


@dataclass
class Phase:
    seen: int = 0
    matched: int = 0
    majority_ns: int = 0
    notified: bool = False

    def update(self, seen, matched, now):
        self.seen += seen
        self.matched += matched
        if self.matched * 2 < self.seen:
            self.majority_ns = 0
        elif not self.majority_ns:
            self.majority_ns = now

    def ready(self, now, floor):
        # Isolated streams retain the original timeout. A lagging stage shared
        # by many PP lanes cannot identify one missing participant.
        return self.seen < 4 or (self.matched * 2 >= self.seen and
                                now - self.majority_ns >= min(floor // 5, 75 * MS))


class PhaseProgress:
    def __init__(self, capacity, report):
        self.capacity = capacity
        self.report = report
        self.windows = OrderedDict()
        self.held = 0
        self.finished = OrderedDict()

    def update(self, key, seen, matched, now):
        item = self.windows.setdefault(key, Phase())
        item.update(seen, matched, now)
        self.windows.move_to_end(key)
        if item.seen == item.matched:
            self.finished[key] = None
        else:
            self.finished.pop(key, None)
        if len(self.windows) > self.capacity:
            old_key = next(iter(self.finished or self.windows))
            self.finished.pop(old_key, None)
            old = self.windows.pop(old_key)
            if old.seen != old.matched:
                self.report('pipeline_phase_capacity', old_key, now)

    def allow(self, key, now, first, floor):
        phase = self.windows.get(key)
        if phase is not None and phase.ready(now, floor):
            return True
        self.held += 1
        if phase and not phase.notified and now - first >= max(4 * floor, 2000 * MS):
            self.report('pipeline_collective_wait', key, now)
            phase.notified = True
        return False


@dataclass
class Pending:
    rank: int
    start: int
    supports: dict = field(default_factory=dict)
    signature: tuple = ()
    live_signature: tuple = ()
    count: int = 0


class Evidence:
    """Never use a local rank as a global rank. Producer IDs include the
    communicator, operation and local endpoint. Each consumer has its own
    bounded revision window, independent of pair-history eviction.
    """
    def __init__(self, capacity, emit, ttl_ns=3_000 * MS):
        self.capacity = capacity
        self.emit = emit
        self.ttl_ns = ttl_ns
        self.roots = OrderedDict()
        self.edges = OrderedDict()
        self.pending = OrderedDict()
        self.gapped = set()
        self.n_edges = 0

        # An absent deadline means that an owner still holds the identity.
        # Every retired entry has exactly one deadline, ordered by observer time.
        self.retired = set()
        self.root_deadlines = OrderedDict()
        self.pending_deadlines = OrderedDict()

    def _cap(self, table, reason, now):
        if len(table) <= self.capacity:
            return
        deadlines = (self.root_deadlines if table is self.roots else
                     self.pending_deadlines if table is self.pending else None)
        if deadlines:
            key, _ = deadlines.popitem(last=False)
            table.pop(key)
            self.retired.discard(key)
            # Eviction during the historical join window is still measurable.
            self.emit(dict(category='telemetry_status', kind='history_capacity', roots=[],
                           reason=reason + '_history', comm_hash=key[0], op_count=key[1],
                           observed_ns=now, scope='history'))
        else:
            k, _ = table.popitem(last=False)
            self.gap(k[0], k[1], reason, now)

    def release(self, sources, now):
        for key in sources:
            if key in self.roots:
                self.root_deadlines.setdefault(key, now + self.ttl_ns)
                self.retired.add(key)

    def finish(self, ends):
        for src, end in ends.items():
            if src in self.roots:
                self.roots[src] = dict(self.roots[src], witness_end_ns=end)

    def forget(self, key):
        self.pending.pop(key, None)
        self.pending_deadlines.pop(key, None)

    def sync(self, absent, now):
        for key, item in self.pending.items():
            if key[0] not in self.gapped and absent.get(key) == item.rank:
                self.pending_deadlines.pop(key, None)
            else:
                self.pending_deadlines.setdefault(key, now + self.ttl_ns)
        self.prune(now)

    def live_sources(self, key):
        # A past pulse can explain a previous decision. Only a still-open pair
        # and an explicit, still-open scope can extend a live path.
        p = self.pending.get(key)
        if not p or key in self.pending_deadlines or key[0] in self.gapped:
            return set()
        return {src for rank, _, src in self.edges.get(key, ())
                if rank == p.rank and src in p.supports and src in self.roots
                and src not in self.root_deadlines and src[0] not in self.gapped}

    def gap(self, comm, op, reason, now):
        if comm in self.gapped:
            return
        self.gapped.add(comm)
        self.emit(dict(category='coverage_gap', kind='undetermined', comm_hash=comm,
                       op_count=op, reason=reason, observed_ns=now, roots=[]))

    def prune(self, now):
        for table, deadlines in ((self.pending, self.pending_deadlines),
                                 (self.roots, self.root_deadlines)):
            while deadlines and next(iter(deadlines.values())) < now:
                key, _ = deadlines.popitem(last=False)
                table.pop(key, None)
                self.retired.discard(key)

    def root(self, row, live=False):
        now = row['observed_ns']
        self.prune(now)
        src = tuple(row['witness'])
        self.roots[src] = row
        self.roots.move_to_end(src)
        self.root_deadlines.pop(src, None)
        self.retired.discard(src)
        if not live:
            self.root_deadlines[src] = now + self.ttl_ns
        self._cap(self.roots, 'pipeline_root_capacity', now)

    def wait(self, row, waiter, now):
        if row.get('wait_source') in ('transparent_host', 'transparent_device'):
            return
        if not row['producer_op'] & (1 << 63):
            return
        key = row['comm_hash'], row['op_count']
        src = row['producer_comm'], row['producer_op'], row['producer_rank']
        token = (waiter, row.get('wait_id', 0), src)
        if not row['active']:
            bucket = self.edges.get(key)
            if bucket:
                bucket.pop(token, None)
                if not bucket:
                    self.edges.pop(key)
            return
        if src[0] in self.gapped or key[0] in self.gapped:
            return
        bucket = self.edges.setdefault(key, {})
        if len(bucket) >= 256 and token not in bucket:
            self.gap(*key, 'pipeline_fan_in', now)
            return
        self.n_edges += 1
        bucket[token] = now
        self.edges.move_to_end(key)
        self._cap(self.edges, 'pipeline_wait_capacity', now)
        # Native enter and close can arrive in a single read. Bind while active.
        if key in self.pending:
            self.match(key, self.pending[key], now)

    def match(self, key, pending, now):
        if key[0] in self.gapped or self.pending_deadlines.get(key, now) < now:
            return {}
        for (waiter, _, source), since in self.edges.get(key, {}).items():
            root = self.roots.get(source)
            if (root and root['peer'] == waiter == pending.rank and
                    source[0] not in self.gapped and source not in self.retired and
                    self.root_deadlines.get(source, now) >= now):
                if source not in pending.supports and len(pending.supports) >= 256:
                    self.gap(*key, 'pipeline_support_capacity', now)
                    return {}
                pending.supports[source] = root
        if any(src[0] in self.gapped for src in pending.supports):
            return {}
        return self.describe(list(pending.supports.values()))

    @staticmethod
    def describe(rows):
        ranks = sorted({p['source_rank'] for p in rows})
        if not ranks:
            return {}
        result = dict(pp_source_ranks=ranks, pp_witnesses=[p['witness'] for p in rows])
        if len(ranks) == 1:
            result.update(presentation='downstream', pp_root=rows[0])
        else:
            result.update(presentation='multiple_sources')
        return result

    def begin(self, key, waiter, now, live=False):
        self.prune(now)
        p = Pending(waiter, now)
        self.pending[key] = p
        self.pending.move_to_end(key)
        self.pending_deadlines.pop(key, None)
        if not live:
            self.pending_deadlines[key] = now + self.ttl_ns
        self._cap(self.pending, 'pipeline_revision_capacity', now)
        result = self.match(key, p, now)
        p.signature = tuple(result.get('pp_source_ranks', ()))
        p.live_signature = tuple(sorted(self.live_sources(key))) if result else ()
        return result

    def revisit(self, key, now):
        p = self.pending[key]
        result = self.match(key, p, now)
        signature = tuple(result.get('pp_source_ranks', ()))
        live = tuple(sorted(self.live_sources(key))) if result else ()
        if signature == p.signature and live == p.live_signature:
            return
        previous, previous_live = p.signature, p.live_signature
        p.signature, p.live_signature = signature, live
        item = dict(category='cross_domain', comm_hash=key[0], op_count=key[1],
                    waiter_global_rank=p.rank, observed_ns=now, first_decision_ns=p.start, roots=[])
        if previous_live and not live:
            self.emit(dict(item, kind='pp_attribution_cleared', scope='live',
                           presentation='unresolved', pp_source_ranks=[]))
        if live and live != previous_live:
            self.emit(dict(item, kind='pp_attribution_update', scope='live',
                           **self.describe([p.supports[k] for k in live])))
        if result and signature != previous and set(live) != set(p.supports):
            self.emit(dict(item, kind='pp_attribution_update', scope='history', **result))

    def poll(self, now):
        self.prune(now)
        for key in list(self.pending):
            self.revisit(key, now)


def confirmed_waiters(members, admission, recheck, missing):
    """Require stable admission and observed kernel progress on each waiter.
    Multiple absentees, changed membership and a lost stream cannot certify it.
    """
    if (len(missing) != 1 or missing[0] not in members or set(admission) != set(members)
            or set(recheck) != set(members)):
        return ()
    for view in (admission, recheck):
        for rank in members:
            expected = 'not_entered' if rank == missing[0] else 'active'
            if view[rank][0] != expected:
                return ()
    return tuple(r for r in members if r != missing[0] and admission[r][1] and recheck[r][1])
