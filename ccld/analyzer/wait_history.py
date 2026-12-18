"""Bounded historical evidence. Only a prior single-absence decision arms a join.

Observer clocks govern retention. The producer, binding and consumer timestamps
belong to the same global participant and are never subtracted across hosts.
"""
from collections import OrderedDict
from dataclasses import dataclass, field

HI = 1 << 63
TRANSPARENT = frozenset(('transparent_host', 'transparent_device'))


def interval(row):
    if not row:
        return None
    if row['event'] == 'entered':
        return row.get('mono_ns', 0), 0
    if row['event'] in ('complete', 'snapshot'):
        return row.get('start_mono_ns', 0), row['mono_ns'] if row['event'] == 'complete' else 0


@dataclass
class Ticket:
    first: int
    entry: int = 0
    expires: int = 0
    waits: dict = field(default_factory=dict)


class WaitHistory:
    def __init__(self, capacity=4096, grace=3_000_000_000):
        self.capacity, self.grace = capacity, grace
        self.tickets = {}
        self.watched = set()
        self.terminal = OrderedDict()
        self.pending = OrderedDict()
        self.retries = {}
        self.budget = 256
        self.peak_deferred = 0
        self.lost = 0
        self.first_loss = None

    def overflow(self, key):
        if not self.lost:
            self.first_loss = key[:2]
        self.lost += 1

    def retain_linked(self, key, start, end, now):
        if not 0<start<end:
            return
        previous=self.terminal.get(key)
        if previous and previous[1]!=(start,end):
            self.terminal[key]=now+self.grace,None
            self.terminal.move_to_end(key)
            self.overflow(key)
            return
        if key not in self.terminal and len(self.terminal)>=self.capacity:
            self.overflow(self.terminal.popitem(last=False)[0])
        self.terminal[key]=now+self.grace,(start,end)
        self.terminal.move_to_end(key)

    def observe(self, row, now):
        c, n, r = key = row['comm_hash'], row['op_count'], row['rank']
        kind = row['event']
        if kind == 'complete' and (c, n) in self.watched:
            # Additional terminals for previously diagnosed source operations.
            if key not in self.terminal and len(self.terminal) >= self.capacity:
                self.overflow(self.terminal.popitem(last=False)[0])
            self.terminal[key] = now + self.grace, interval(row)
            self.terminal.move_to_end(key)
        ticket = self.tickets.get(key)
        if ticket is None:
            return
        if kind == 'entered':
            ticket.entry = row.get('mono_ns', 0)
        elif kind == 'wait_observation' and row['active'] and row.get('wait_source') in TRANSPARENT:
            source = row['producer_comm'], row['producer_op'], row['producer_rank']
            proof = (row.get('wait_began_ns', 0), row['mono_ns'], row.get('wait_source'))
            if source in ticket.waits:
                # Replayed opens are idempotent. Ambiguous timestamps never upgrade.
                if ticket.waits[source] not in (proof, None):
                    ticket.waits[source] = None
            elif len(ticket.waits) >= 32:
                self.overflow(key)
            elif 0 <= proof[0] <= proof[1]:
                ticket.waits[source] = proof

    def cut(self, absent, now, invalid, emit):
        ready = []
        while self.terminal and next(iter(self.terminal.values()))[0] < now:
            self.terminal.popitem(last=False)
        for key, ticket in list(self.tickets.items()):
            c, n, r = key
            if (c in invalid or (ticket.expires and ticket.expires < now)
                    or ((c, n) in absent and absent[c, n] != r)):
                del self.tickets[key]
                continue
            if not ticket.expires and (c, n) not in absent:
                ticket.expires = now + self.grace
            if ticket.entry:
                for source, proof in ticket.waits.items():
                    if proof and proof[0] < ticket.entry and source[0] != c:
                        ready.append((key, source, proof, ticket.entry, ticket.first))
                        ticket.waits[source] = None
        for (c, n), r in absent.items():
            key = c, n, r
            if c in invalid or key in self.tickets:
                continue
            if len(self.tickets) >= self.capacity:
                self.overflow(key)
                continue
            self.tickets[key] = Ticket(now)
        self.watched = {(c, n) for c, n, _ in self.tickets}
        if self.lost:
            c, n = self.first_loss
            emit(dict(category='telemetry_status', kind='history_capacity', scope='history',
                      comm_hash=c, op_count=n, count=self.lost, observed_ns=now, roots=[]))
            self.lost = 0
        return ready

    def invalidate(self, c, n):
        if (c, n) in self.watched:
            for key in tuple(self.tickets):
                if key[:2] == (c, n):
                    del self.tickets[key]
            self.watched.discard((c, n))

    def proof(self, key, now, comms):
        c, n, rank = key
        comm = comms.get(c)
        if comm is None or comm.gap or comm.ended or len(comm.observed) != comm.world:
            return None
        value = interval(comm.pending.get(n, {}).get(rank))
        if value is not None:
            return value
        return self.completed(key, now)

    def completed(self, key, now):
        value = self.terminal.get(key)
        if value and value[0] >= now:
            return value[1]

    def request(self, ready, now, pipeline, emit):
        overflow = 0
        for dst, src, proof, entry, first in ready:
            if not pipeline.same_rank(dst[0], dst[2], src[0], src[2]):
                continue
            if not proof[0]:
                # Legacy records bind two endpoints but do not date the wait.
                emit(dict(category='telemetry_status', kind='history_incomplete', scope='history',
                          reason='wait_start_unavailable', comm_hash=dst[0], op_count=dst[1],
                          waiter_global_rank=pipeline.registry.domains[int(dst[0],16)].ranks[dst[2]],
                          producer_comm=src[0], producer_op=src[1], producer_rank=src[2],
                          observed_ns=now, roots=[]))
                continue
            if len(self.pending) >= self.capacity:
                overflow += 1
                continue
            self.pending.setdefault((dst, src), (proof, entry, first, now + self.grace))
        if overflow:
            emit(dict(category='telemetry_status', kind='history_capacity', scope='history',
                      count=overflow, observed_ns=now, roots=[]))
        # Separate budget for delayed proofs. A missing source cannot occupy
        # the live query queue on every 25 ms poll until the deadline.
        selected, deferred, expired = set(), 0, 0
        expired_pp=0
        for key, value in list(self.pending.items()):
            dst, src = key
            if value[-1] < now or dst[0] in pipeline.gapped or src[0] in pipeline.gapped:
                del self.pending[key]
                self.retries.pop(key, None)
                expired += 1
                expired_pp += bool(src[1] & HI)
                continue
            due, delay = self.retries.get(key, (now, 25_000_000))
            if src[1] & HI or due > now:
                continue
            if src not in selected and len(selected) >= self.budget:
                deferred += 1
                continue
            selected.add(src)
            self.retries[key] = min(now + delay, value[-1]), min(800_000_000, 2*delay)
            self.pending.move_to_end(key)
        self.peak_deferred = max(self.peak_deferred, deferred)
        if expired:
            emit(dict(category='telemetry_status', kind='history_incomplete', scope='history',
                      reason='expired_or_uncovered', count=expired, pp=expired_pp,
                      collective=expired-expired_pp, observed_ns=now, roots=[]))
        return selected

    def commit(self, verified, now, pipeline, emit):
        for key, value in list(self.pending.items()):
            dst, src = key
            (began, bound, source), entry, first, _ = value
            c, n, r = dst
            extra = {}
            if c in pipeline.gapped or src[0] in pipeline.gapped:
                del self.pending[key]
                self.retries.pop(key, None)
                continue
            if src[1] & HI:
                root = pipeline.roots.get(src)
                if root is None:
                    continue
                start, end = root.get('witness_start_ns', 0), root.get('witness_end_ns', 0)
                extra['pp_source_ranks'] = [root['source_rank']]
            else:
                proof = verified.get(src)
                if not proof:
                    continue
                start, end = proof
            del self.pending[key]
            self.retries.pop(key, None)
            if not 0 < start <= began < entry or (end and end <= began):
                continue
            waiter = pipeline.registry.domains[int(c, 16)].ranks[r]
            emit(dict(category='cross_domain', kind='wait_history', scope='history', roots=[],
                      comm_hash=c, op_count=n, waiter_rank=r, waiter_global_rank=waiter,
                      producer_comm=src[0], producer_op=src[1], producer_rank=src[2],
                      producer_start_ns=start, producer_end_ns=end or None,
                      wait_source=source, wait_began_ns=began, bound_ns=bound, entry_ns=entry,
                      first_decision_ns=first, observed_ns=now, **extra))
