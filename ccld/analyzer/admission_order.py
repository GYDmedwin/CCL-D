"""Predict the next missing admission from the observed local schedule.

No training plan or synchronized clock is required. Only a stable prefix of
an exact, repeated TP/PP schedule can disambiguate two existing candidates.
"""
from collections import Counter, deque

MS = 1_000_000


class Schedule:
    def __init__(self, rank, repetitions=3, capacity=32768):
        self.rank, self.capacity = rank, capacity
        self.history = deque(maxlen=repetitions)
        self.rows = []
        self.dp = None
        self.boundary = -1
        self.ordinal = {}
        self.broken = False
        self.changed = 0
        self.sent = False
        self.revision = 0

    def invalidate(self):
        self.history.clear()
        self.broken = True

    def enter(self, ts, arrival, axis, key, seq, signature):
        self.changed = arrival
        if ts <= self.boundary:
            self.invalidate()
        if axis != 'dp':
            if len(self.rows) >= self.capacity:
                self.invalidate()
                return
            self.rows.append((ts,key,seq,signature))
            return
        if self.dp is not None and (self.dp[0] != key or self.dp[1]+1 != seq):
            self.invalidate()
        self.dp = key,seq
        self.boundary = ts
        rows = sorted(self.rows)
        self.rows = []
        if not rows or len({r[0] for r in rows}) != len(rows) or rows[-1][0] >= ts:
            self.invalidate()
        for _, k, n, _ in rows:
            if n != self.ordinal.get(k,n-1)+1:
                self.invalidate()
            self.ordinal[k] = n
        if not self.broken:
            self.history.append(tuple((k, sig) for _, k, _, sig in rows))
        self.broken = False

    def prediction(self):
        if (self.broken or len(self.history) < self.history.maxlen or
                any(s != self.history[0] for s in self.history)):
            return None
        template = self.history[0]
        prefix = sorted(self.rows)
        if len(prefix) >= len(template) or len({r[0] for r in prefix}) != len(prefix):
            return None
        last = self.ordinal.copy()
        for i, (_, key, seq, sig) in enumerate(prefix):
            if (key,sig) != template[i] or key not in last or seq != last[key]+1:
                return None
            last[key] = seq
        # The frontier of each domain must match a still missing endpoint.
        upcoming = {}
        for key,_ in template[len(prefix):]:
            upcoming.setdefault(key[0], list(key[1:])+[last[key]+1])
            if len(upcoming) == 2:
                break
        if set(upcoming) != {'tp','pp'}:
            return None
        return dict(upcoming=upcoming, first=template[len(prefix)][0][0],
                    prefix=len(prefix), support=len(self.history), boundary=self.dp[1])

    def poll(self, now, dwell=160*MS):
        if self.sent and self.sent != (self.changed, self.revision):
            self.sent = False
            return dict(event='schedule_cursor', global_rank=self.rank, valid=False)
        if not self.sent and self.changed and now - self.changed >= dwell:
            hypothesis = self.prediction()
            if hypothesis:
                self.sent = (self.changed,self.revision)
                return dict(event='schedule_cursor',global_rank=self.rank,valid=True,**hypothesis)
        return None


class AdmissionOrder:
    """Node-local, unfiltered native stream. A DP entry delimits this workload."""
    def __init__(self, primes):
        self.primes = primes
        self.groups = {}
        self.ranks = {}
        self.lost = set()
        self.stats = Counter()

    def observe(self, row):
        c, kind = row['comm_hash'],row['event']
        if kind in ('coverage_gap','rank_stream_lost','dropped'):
            self.lost.add(c)
            for r in self.groups.get(c, ('', ()))[1]:
                if r in self.ranks:
                    self.ranks[r].invalidate()
                    self.ranks[r].revision += 1
            return
        if kind != 'entered':
            return
        if row.get('datatype')=='ncclFloat32' and row.get('op')=='AllReduce':
            marker = self.primes.get(row.get('count'))
            if marker and len(marker[1])==row['world_size']:
                if self.groups.setdefault(c,marker) != marker:
                    raise ValueError('conflicting schedule registration')
                return
        if c not in self.groups:
            return
        axis, members = self.groups[c]
        if axis in ('cp','dp_only'):
            return
        if not 0 <= row['rank'] < len(members):
            self.observe(dict(row,event='coverage_gap'))
            return
        rank = members[row['rank']]
        if rank not in self.ranks:
            self.ranks[rank] = Schedule(rank)
        cursor = self.ranks[rank]
        cursor.revision += 1
        if c in self.lost or row['world_size'] != len(members):
            cursor.invalidate()
            return
        if axis == 'pp':
            if (not row.get('native_p2p') or not 0<=row['peer']<len(members)
                    or row['rank']==row['peer']):
                cursor.invalidate()
                return
            key = (axis,c,row['op'].lower(),members[row['peer']])
            seq = row['peer_ordinal']
        else:
            key, seq = (axis,c), row['op_count']
        cursor.enter(row['mono_ns'], row['receipt_ns'], axis, key, seq,
                     (row['op'],row['datatype'],row['count']))

    def poll(self, now):
        for cursor in self.ranks.values():
            update = cursor.poll(now)
            if update:
                self.stats['published' if update['valid'] else 'cleared'] += 1
                yield update


class OrderCheck:
    def __init__(self):
        self.cursors = {}

    def update(self, row):
        rank = row['global_rank']
        if row['valid']:
            self.cursors[rank] = row
        else:
            self.cursors.pop(rank,None)

    def resolve(self, row, gaps):
        if row['kind'] != 'same_rank_late' or len(row['ranks']) != 1:
            return row
        hint = self.cursors.get(row['ranks'][0])
        if not hint or hint['support'] < 3 or len(row['candidates']) != 2:
            return row
        observed = {item['axis']:list(item['key']) for item in row['candidates']}
        if (set(observed) != {'tp','pp'} or observed != hint['upcoming'] or
                any(k[0] in gaps for k in observed.values())):
            return row
        return dict(row,domain=hint['first'],domain_basis='repeated_schedule_prefix',
                    support=hint['support'],prefix=hint['prefix'],dp_boundary=hint['boundary'],
                    tentative=True)
