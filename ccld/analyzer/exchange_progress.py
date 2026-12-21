"""Intra-communicator exchange observations. No inter-host clock subtraction."""
from collections import defaultdict, deque
from statistics import median, quantiles


def validate(e):
    """Validate both the peer identity and partition state before folding."""
    if e['phase'] == 'declared':
        prev = e.get('previous_exchange')
        if prev is not None and (type(prev) is not int or prev <= 0 or
                                 prev+1 != e['op_count'] or e['op'] == 'GroupedP2P'):
            raise ValueError('invalid preceding exchange')
        return
    if 'peer_progress' not in e and e['phase'] != 'peer_snapshot':
        return
    if e['phase'] not in ('plan_seen', 'peer_snapshot') or not e.get('peer_progress'):
        raise ValueError('invalid peer summary')
    base, mask = e['peer_base']*2, e['mask']
    for sample in e['peer_progress']:
        if len(sample) != 6:
            raise ValueError('invalid peer counters')
        idx, stage, parts, done, wait, local = sample
        # Keep validation linear, including untrusted JSON replay.
        if (type(idx) is not int or type(stage) is not int or type(parts) is not int or
                type(done) is not int or type(wait) is not int or type(local) is not int or
                not 0 <= (done | wait | local) < 1 << 64 or
                not 0 <= idx-base < 64 or not mask & (1 << (idx-base)) or
                not 1 <= parts <= 255 or not 0 <= stage <= 2 or
                e['phase'] == 'plan_seen' and stage != 2 or
                stage == 0 and (done or wait or local)):
            raise ValueError('invalid peer identity or state')
        mask ^= 1 << (idx-base)
    if mask:
        raise ValueError('partial peer summary')


def _cut(values, floor=0):
    """An upper fence for a contemporaneous cohort, robust to sparse tails."""
    if not values:
        return floor
    center = median(values)
    mad = median(abs(v-center) for v in values)
    return max(floor, center + 6*mad)


def _admission_fence(values, world_size):
    """Upper bound on median + 6 MAD for *all* possible missing gaps.

    A previous completion can be observed after the next submission on
    an unrelated lane. There is no FIFO edge and no measurable idle gap
    for that rank. Keep its vote as an interval [0, infinity], never
    treat it as an on-time member or let it accuse a peer on its own.
    """
    unknown = world_size - len(values)
    if not unknown:
        return _cut(values)
    if 2*unknown >= world_size:
        return float('inf')
    lo = median(values + [0]*unknown)
    hi = median(values + [float('inf')]*unknown)
    # Median is monotone in each coordinate. The largest possible
    # deviation of a known sample occurs at one of the center bounds.
    deviations = [max(abs(v-lo), abs(v-hi)) for v in values]
    return hi + 6*median(deviations + [float('inf')]*unknown)


def _history(values, floor=0):
    """An asymmetric upper tail is common with changing traffic matrices.

    A tightly packed majority may have tiny or zero MAD even when the
    ordinary upper quartile varies. Require separation from both estimates.
    """
    fence = _cut(values, floor)
    if len(values) < 4:
        return fence
    q1, _, q3 = quantiles(values, n=4, method='inclusive')
    return max(fence, q3 + 3*(q3-q1))


class Observations:
    def __init__(self):
        self.terminal = {}
        self.ends = {}
        self.previous = {}
        self.pending = {}
        self.announced = set()
        self.active = {}
        self.queued = {}
        self.bad_clock = False

    def add(self, e):
        r, stamp = e['rank'], e['mono_ns']
        if e['phase'] == 'declared':
            prev = e.get('previous_exchange')
            return self.previous.setdefault(r, prev) != prev
        if e['phase'] == 'plan_seen':
            self.ends[r] = max(self.ends.get(r, 0), stamp)
        if not e.get('peer_progress'):
            return False
        terminal = e['phase'] == 'plan_seen'
        latest = None
        for idx, stage, parts, done, wait, local in e['peer_progress']:
            if wait >> 63 or local >> 63:
                self.bad_clock = True
            if not terminal:
                latest = max(latest or 0, stage)
                if stage == 1:
                    self.active[r] = max(self.active.get(r, 0), stamp)
                if stage != 1:
                    continue
            key = (r, idx)
            if terminal:
                val = (done, wait, local, parts)
                if self.terminal.setdefault(key, val) != val:
                    return True
            elif stage == 1:
                # A held endpoint requires repeated snapshots without byte
                # progress. Arrival order and identical duplicates are immaterial.
                period = self.pending.get(key)
                if not period or done > period[0]:
                    self.pending[key] = [done,stamp,stamp,wait,wait]
                elif done == period[0]:
                    if stamp < period[1]:
                        period[1], period[3] = stamp, wait
                    if stamp > period[2]:
                        period[2], period[4] = stamp, wait
        if latest == 0:
            self.queued[r] = max(self.queued.get(r, 0), stamp)
        return False

    @property
    def cells(self):
        return len(self.terminal) + len(self.pending)

    def validate_final(self, x):
        if self.bad_clock:
            return 'counter_discontinuity'
        if not self.terminal:
            return 'legacy'
        if len(self.terminal) != 2*x.n*(x.n-1):
            return 'partial'
        for (r, idx), (done, _, _, _) in self.terminal.items():
            b, i = divmod(idx,224)
            pending = self.pending.get((r,idx))
            if (x.rows[r,b*112][i] != done or pending and pending[0] > done):
                return 'inconsistent'
        return 'complete'

    def held(self, limit, missing, live=False):
        data, service = defaultdict(set), set()
        for (r, idx), (done, first, last, w0, w1) in self.pending.items():
            if idx%2 == 0 or last-first < limit or w1 <= w0:
                continue
            p = idx//2
            if live and (r,idx) in self.terminal:
                continue
            if p in missing:
                data[p].add(r)
                continue
            other = self.pending.get((p,2*r))
            if other and other[2]-other[1] >= limit and other[3] == other[4] and (
                    not live or (p,2*r) not in self.terminal):
                service.add((p,r))
        return data,service


def _row(kind, comp, edges, evidence, *, provisional=False):
    service = {p for p,_ in edges}
    return dict(kind=kind, roots=sorted(service | set(comp)), compute_roots=sorted(comp),
                communication_roots=sorted(service),
                stalled_edges=[dict(src=p,dst=r) for p,r in sorted(edges)],
                confirmation_basis=evidence, provisional=provisional)


class ExchangeTracker:
    """State is scoped to one communicator generation."""
    def __init__(self,cfg):
        self.hang = getattr(cfg,'hang_s',300)*1e9
        self.factor = 1 + getattr(cfg,'slow_threshold',3)
        self.floor = getattr(cfg,'baseline_ms',1)*1e6
        self.width = max(1,getattr(cfg,'baseline_rounds',100))
        self.baselines = {}
        self.last = None

    def in_flight(self,x):
        o = x.probe
        if o.bad_clock or not o.pending or x.gaps or x.conflict or x.unknown or x.mismatches:
            return
        missing = set(range(x.n)) - set(o.previous)
        if len(missing) > 1 or missing.intersection(x.starts):
            return
        if len(x.rows) != (x.n-len(missing))*((x.n+111)//112):
            return
        data, edges = o.held(self.hang, missing, live=True)
        if (missing and missing == set(data) and all(len(a) >= min(2,x.n-1) for a in data.values())
                and self.last and self.last['seq']+1 == x.seq):
            kind = 'H1'
        elif not missing and edges and x.complete_rows():
            edges = {(p,r) for p,r in edges if x.rows[p,r//112*112][2*(r%112)]}
            if not edges:
                return
            kind, data = 'H3', {}
        else:
            return
        if kind not in o.announced:
            o.announced.add(kind)
            return _row(kind,data,edges,'unchanged bytes and growing opposite data wait',provisional=True)


    def finish(self, x):
        n, obs = x.n, x.probe
        baseline = self.baselines.setdefault(x.op, deque(maxlen=self.width))
        spans = {r: obs.ends[r]-x.starts[r] for r in x.starts}
        prev = self.last
        if prev and prev['seq']+1 != x.seq:
            prev = None
        self.last = dict(seq=x.seq, ends=obs.ends, path=[], roots=[], active=obs.active,
                         queued=obs.queued, lanes=set(range(n)), truncated=False)

        # The cost of a normal exchange varies with the load matrix. Reference
        # the historical upper tail, not the fastest rank in this operation.
        duration = max(spans.values())
        tails = self._tails(obs)
        # A local completion is a conservative release bound, even when a
        # different host thread issued the preceding exchange. This is a
        # reference interval, NOT a dependency edge. Never subtract remote
        # timestamps, or compare consecutive entries of a repeated straggler.
        gaps = {}
        if prev:
            gaps = {r:max(0,s-prev['ends'][r]) for r,s in x.starts.items()
                    if r in prev['ends'] and (s >= prev['ends'][r] or
                    obs.previous.get(r) == prev['seq'])}
        excess = {}
        fence = _admission_fence(list(gaps.values()), n)
        if n >= 3 and fence < float('inf'):
            excess = {r:max(0,g-fence) for r,g in gaps.items()}
        queue = {r:max(0,prev['ends'][r]-s) for r,s in x.starts.items()
                 if prev and obs.previous.get(r) == prev['seq']}
        # A partial cohort gives a lower bound on excess, not a training
        # sample. Its other measurements remain usable.
        admission = max(excess.values(),default=None) if len(gaps) == n else None
        profile = (duration,tails,admission,max(queue.values(),default=0))
        if not baseline:
            baseline.append(profile)
            return
        # Admission, service and queueing must not share a duration fence.
        # Otherwise one deeply queued consumer hides independent sender stalls.
        typical = [_history([z[1][i] for z in baseline]) for i in range(3)]
        admissions = [v[2] for v in baseline if v[2] is not None]
        entry = self.factor*_history(admissions,self.floor) if admissions else float('inf')
        def exceptional(value,i):
            return value > self.factor*typical[i] and value > 0
        late = {}
        for src,gap in excess.items():
            if gap <= entry or gaps[src] <= self.factor*fence:
                continue
            peers = [r for r in gaps if r != src and
                     exceptional(obs.terminal[r,2*src+1][1],1) and
                     spans[r] > entry]
            if len(peers) >= 2:
                late[src] = gap
        edges = set()
        # Require two independent observations on the SAME directed edge.
        # Waiting for credits is inherited cost, never sender service.
        for (r,idx),(size,credit,service,parts) in obs.terminal.items():
            if idx%2 or not size or not exceptional(service,0):
                continue
            dst = idx//2
            receive = obs.terminal[dst,2*r+1]
            if (exceptional(receive[1],1) and min(spans[r],spans[dst]) > self.factor*self.floor
                    and service > credit):
                edges.add((r,dst))
        _,stuck = obs.held(self.hang,set())
        stuck.intersection_update(edges)
        if late or edges:
            if stuck:
                kind = 'H3'
            elif late and max(late.values()) >= self.hang:
                kind = 'H1'
            else:
                kind = 'S3' if late and edges else 'S1' if late else 'S2'
            result = _row(kind,late,edges,'rank-local admission and paired directional evidence')
            result['reason'] = 'independent admission delay' if not edges else (
                'late admission plus independent sender stall' if late else
                'sender service residual with reciprocal data wait')
            if late and len(gaps) < n:
                result['admission_unknown_ranks'] = sorted(set(range(n)) - set(gaps))
                result['entry_excess_is_lower_bound'] = True
            result['entry_excess_ms'] = {str(k):v/1e6 for k,v in late.items()}
            self.last.update(path=[x.seq],roots=result['roots'])
            return result
        if prev and prev['path']:
            # Follow only a contiguous stream path on the SAME participant.
            # An active predecessor observed after enqueue is stronger evidence
            # than an overlapping host fence, which may include polling delay.
            queue_limit = self.factor*_history([v[3] for v in baseline],self.floor)
            overlap = sorted(r for r,q in queue.items() if r in prev['lanes'] and
                             q > queue_limit and spans[r] > queue_limit)
            if overlap:
                observed = [r for r in overlap if
                            prev['active'].get(r,0) > x.starts[r] or
                            prev['queued'].get(r,0) > x.starts[r] and
                            obs.queued.get(r,0) > x.starts[r]]
                path = prev['path']+[x.seq]
                cut = prev['truncated'] or len(path)>32
                self.last.update(path=path[:1]+path[-31:] if cut else path,
                                 roots=prev['roots'],lanes=set(overlap),truncated=cut)
                return dict(kind='propagation', roots=[], upstream_roots=prev['roots'],
                            upstream_op_count=path[0],chain=self.last['path'],
                            chain_truncated=cut,
                            reason='same-stream predecessor outstanding at submission',
                            overlap_ranks=overlap,observed_overlap_ranks=observed,
                            provisional=True)
        baseline.append(profile)

    @staticmethod
    def _tails(obs):
        tx = rx = credit = 0
        for (_,idx),(_,w,t,_) in obs.terminal.items():
            if idx%2:
                rx = max(rx,w)
            else:
                tx = max(tx,t)
                credit = max(credit,w)
        return tx,rx,credit
