"""Intra-communicator exchange observations. No inter-host clock subtraction."""
import struct
from collections import OrderedDict, defaultdict, deque, namedtuple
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


def _idle_bounds(starts, previous):
    """Bound cohort idle, including late host polls, without constructing an edge.

    Start A <= actual release A <= observed completion A, on one rank.
    For max(0,start B - release A) the two endpoint differences give an
    enclosing interval. Median is monotone. MAD is bounded using the
    maximum distance to either possible median. No inter-host subtraction.
    """
    if not previous or len(starts) < 3:
        return None
    lower, upper = {}, []
    for r, stamp in starts.items():
        begin = previous['starts'].get(r)
        end = previous['ends'].get(r)
        if not begin or not end or end < begin or stamp < begin:
            return None
        lower[r] = max(0, stamp-end)
        upper.append(stamp-begin)
    lo, hi = median(lower.values()), median(upper)
    deviation = median(max(hi-a, b-lo) for a,b in zip(lower.values(),upper))
    return lower, hi, 6*deviation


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


_MIN_SUPPORT = 5  # inclusive Q3 must not touch the largest replacement


def _admission_support(values):
    """Upper bound on the outer quartile fence under one replacement.

    Admission is a difference against a sampled completion. One displaced
    boundary can make a short reference history look artificially tight.
    For non-negative gaps, replacing the largest sample by zero minimizes
    Q1. Replacing the smallest by an arbitrarily large sample maximizes Q3.
    With at most four samples the inclusive Q3 can still touch that sample.
    Compute the bound only for a prospective attribution.
    """
    if len(values) < _MIN_SUPPORT:
        return float('inf')
    ordered = sorted(values)
    low = quantiles([0]+ordered[:-1], n=4, method='inclusive')[0]
    # At least five samples: Q3 is determined before the final position.
    high = quantiles(ordered[1:]+ordered[-1:], n=4, method='inclusive')[2]
    return high + 3*(high-low)


class Observations:
    def __init__(self):
        self.terminal = {}
        self.ends = {}
        self.previous = {}
        self.pending = {}
        self.announced = set()
        # Positive receive completions in a live snapshot survive even
        # if a cancelled exchange never emits plan_seen. One bit per edge.
        self.rx_complete = {}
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
                if stage == 2 and idx & 1 and done:
                    self.rx_complete[r] = self.rx_complete.get(r, 0) | (1 << (idx//2))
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
                self.observe_running(key, done, stamp, wait)
        if latest == 0:
            self.queued[r] = max(self.queued.get(r, 0), stamp)
        return False

    def observe_running(self, key, done, stamp, wait):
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


_RECEIVER = struct.Struct('<IIQQ')


def _receiver_controls(obs):
    """One conservative sample per completed operation, receiver and part count."""
    if hasattr(obs, 'receiver_controls'):
        return obs.receiver_controls
    # Older binary extensions don't expose folded rows. Do not unpack the
    # entire matrix on the steady path just to manufacture new references.
    if getattr(obs, 'sealed_tails', None) is not None:
        return b''
    grouped = {}
    for (r, idx), (size, wait, _, parts) in obs.terminal.items():
        if idx % 2 and size:
            length, worst = grouped.get((r, parts), (0, 0))
            grouped[r, parts] = max(size, length), max(wait, worst)
    return b''.join(_RECEIVER.pack(r, parts, length, worst)
                    for (r, parts), (length, worst) in grouped.items())


class _ReceiverHistory:
    """Never retain raw blocks. Bound memory by both time and summary cells."""
    def __init__(self, width, budget=65536):
        self.width, self.budget = width, budget * _RECEIVER.size
        self.rows, self.used = deque(), 0

    def remember(self, seq, obs):
        data = _receiver_controls(obs)
        self.rows.append((seq, data))
        self.used += len(data)
        while len(self.rows) > self.width or self.used > self.budget:
            self.used -= len(self.rows.popleft()[1])

    def controls(self, seq, requests):
        # One pass per exceptional source, not per receiver. An observation
        # from the future cannot vote if sources reach the analyzer out of order.
        out = defaultdict(list)
        for previous, data in self.rows:
            if previous >= seq:
                continue
            for r, parts, length, worst in _RECEIVER.iter_unpack(data):
                if (r, parts) in requests and length >= requests[r, parts]:
                    out[r].append(worst)
        return out


def _receiver_references(obs, src, seq, history, factor, requests):
    """Same receiver and part count, using only earlier completed exchanges."""
    if not history or not requests:
        return {}
    samples = history.controls(seq, requests)
    references = {}
    for r, parts in requests:
        controls = samples[r]
        if len(controls) < 4:
            continue
        upper = _history(controls)
        wait = obs.terminal[r, 2*src+1][1]
        if upper > 0 and wait > max(max(controls), factor*upper):
            references[str(r)] = dict(samples=len(controls), upper_ticks=upper,
                                      worst_ticks=max(controls), wait_ticks=wait)
    return references


def _historical_receivers(obs, src, spans, entry, factor, seq, history):
    """A second, independent contrast for sparse fan-out.

    Keep the full nonempty denominator, require a prior same-stream fence at
    both ends and rule out row-wide pressure using actual positive lanes.
    Prefer current controls. A missing reference may be replaced by history,
    a conflicting current observation may not. Each receiver votes once.
    """
    if not history or obs.previous.get(src) != seq-1:
        return None
    requests, votes = {}, []
    receivers = 0
    for r, span in spans.items():
        if r == src:
            continue
        size, wait, _, parts = obs.terminal[r, 2*src+1]
        if not size:
            continue
        receivers += 1
        if (span <= entry or not wait or obs.previous.get(r) != seq-1
                or obs.terminal[src, 2*r][0] != size):
            continue
        others = [obs.terminal[r, 2*p+1] for p in spans if p != r and p != src]
        background = sorted(v[1] for v in others if v[0])
        if len(background) < 4 or wait <= factor*background[len(background)//2]:
            continue
        matched = [ticks for length, ticks, _, n in others
                   if length >= size and n == parts]
        worst = max(matched, default=0)
        if wait <= factor*worst:
            continue
        if worst and len(matched) >= 4:
            votes.append(r)
        else:
            requests[r, parts] = size
    direct = sorted(votes)
    possible = len(requests) + len(votes)
    if possible < 2 or 2*possible <= receivers:
        return None
    references = _receiver_references(obs, src, seq, history, factor, requests)
    votes.extend(int(r) for r in references)
    if len(votes) >= 2 and 2*len(votes) > receivers:
        return dict(positive_receivers=receivers, agreeing_receivers=sorted(votes),
                    basis='receiver_history_and_current_fan_in',
                    contemporary_receivers=direct,
                    historical_receivers=sorted(int(k) for k in references),
                    controls=references)


def _matched_receivers(obs, src, spans, entry, factor):
    """Only called after an independently exceptional admission.

    Compare data-wait on each receiver to that receiver's positive,
    no-smaller transfers with the same number of receive partitions.
    A majority of ALL actual receivers must corroborate the same source.
    Missing controls count against a majority. Never pool remote clocks.
    """
    support, receivers = [], 0
    for r, span in spans.items():
        if r == src:
            continue
        size, wait, _, parts = obs.terminal[r, 2*src+1]
        if not size:
            continue
        receivers += 1
        if span <= entry or not wait or obs.terminal[src, 2*r][0] != size:
            continue
        controls = []
        for peer in spans:
            if peer != r and peer != src:
                length, ticks, _, n = obs.terminal[r, 2*peer+1]
                if length >= size and n == parts:
                    controls.append(ticks)
        if len(controls) >= 4 and max(controls) > 0 and wait > factor*max(controls):
            support.append(r)
    if len(support) >= 2 and 2*len(support) > receivers:
        return dict(positive_receivers=receivers, agreeing_receivers=sorted(support))


def _paired_outlier(obs, late, factor):
    """Local cross-check when late supply contaminates the domain maximum.

    No comparison of clocks on different devices. On the sending device
    require an isolated, credit-free service outlier even against the
    slowest other transfer. On the receiver require the reciprocal data
    wait to exceed both its robust upper tail and its slowdown criterion.
    Only nonempty, at least equally large parts can serve as controls.
    """
    sent, received = defaultdict(list), defaultdict(list)
    for (r, idx), (size, wait, service, parts) in obs.terminal.items():
        peer = idx//2
        if not size or r in late or peer in late:
            continue
        if idx % 2:
            received[r, parts].append((size, peer, wait))
        else:
            sent[r, parts].append((service, size, peer, wait))
    matches = {}
    for (src, parts), values in sent.items():
        if len(values) < 5:
            continue
        service, size, dst, credit = max(values)
        if credit or not service:
            continue
        others = [s for s, _, p, _ in values if p != dst]
        if (not max(others) or service <= factor*max(others) or
                sum(b >= size and p != dst for _, b, p, _ in values) < 4):
            continue
        try:
            nbytes, data, _, rx_parts = obs.terminal[dst, 2*src+1]
        except KeyError:
            continue
        if nbytes != size:
            continue
        controls = [w for b,p,w in received[dst, rx_parts] if b >= size and p != src]
        if len(controls) < 4:
            continue
        envelope = max(_history(controls), factor*median(controls))
        if envelope <= 0 or data <= envelope:
            continue
        matches[src, dst] = dict(send_ticks=service, other_send_max=max(others),
                                 receive_wait_ticks=data, receive_upper=envelope,
                                 receiver_controls=len(controls), bytes=size)
    # No arbitrary tie-breaking between several service candidates.
    return matches if len(matches) == 1 else {}


def _row(kind, comp, edges, evidence, *, provisional=False):
    service = {p for p,_ in edges}
    return dict(kind=kind, roots=sorted(service | set(comp)), compute_roots=sorted(comp),
                communication_roots=sorted(service),
                stalled_edges=[dict(src=p,dst=r) for p,r in sorted(edges)],
                confirmation_basis=evidence, provisional=provisional)


_Admission = namedtuple('_Admission', 'seq src stamp duration growth votes active before load')


class ExchangeTracker:
    """State is scoped to one communicator generation."""
    def __init__(self,cfg):
        self.hang = getattr(cfg,'hang_s',300)*1e9
        self.factor = 1 + getattr(cfg,'slow_threshold',3)
        self.floor = getattr(cfg,'baseline_ms',1)*1e6
        self.width = max(1,getattr(cfg,'baseline_rounds',100))
        self.hosts = {}
        self.repeats = max(2,getattr(cfg,"repeats",2))
        self.baselines = {}
        # Service adaptation and the proof that tolerates one bad boundary
        # have different minimum histories. Never turn a small user window
        # into an impossible evidence requirement.
        self.admission_history = {}
        self.receivers = {}
        # Different agents can seal q+1 before the final delivery for q.
        # Keep only unconsumed O(ranks) boundaries, never whole peer matrices.
        self.predecessors = OrderedDict()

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
                and x.seq-1 in self.predecessors):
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


    def _fresh_entry(self, x, prev, current, late, uncertain, local_proof, certificates):
        """Compare *new* skew, not a queue's outstanding balance.

        Only a single monotonic clock can directly bound the intersection of
        the source's idle interval with demand from the other participants.
        A repeat is a new demand episode, never a new poll of the same debt.
        """
        if not prev or x.n < 3 or len(self.hosts) != x.n:
            return
        recent = {r: stamps for r, stamps in prev.get('fresh', {}).items()
                  if stamps[-1] > x.seq-self.width}
        if recent:
            current['fresh'] = recent
        # An episode belongs to one generation, operation and clock cohort.
        # Carry it only over contiguous, complete predecessor boundaries.
        if prev.get('op') == x.op and prev.get('onsets'):
            current['onsets'] = {h: pair for h,pair in prev['onsets'].items()
                                 if x.seq - pair[1] < self.width}
        if prev.get('op') == x.op and prev.get('episodes'):
            current['episodes'] = {h: batch for h,batch in prev['episodes'].items()
                                   if x.seq - batch[-1].seq < self.width}
        # Partition by registered clock domain, never by rank arithmetic.
        # Nonlocal participants still contribute to the global service and
        # predecessor checks. Only same-clock witnesses can certify overlap.
        if not self.hosts.keys() == x.starts.keys() or not all(self.hosts.values()):
            return
        cohorts = {}
        for r, host in self.hosts.items():
            cohorts.setdefault(host, []).append(r)
        for members in cohorts.values():
            if len(members) >= 3:
                self._cohort_entry(x, prev, current, late, uncertain, local_proof,
                                   certificates, recent, members)

    def _cohort_entry(self, x, prev, current, late, uncertain, local_proof,
                      certificates, recent, members):
        starts, end, old = x.starts, prev['ends'], prev['starts']
        src = max(members, key=starts.get)
        others = [r for r in members if r != src]
        gate = self.factor*self.floor
        t = starts[src]
        # Relative launch intervals cancel an inherited offset. A full
        # drain provides an independent reference even for periodic delays.
        if t - max(end[src], max(starts[r] for r in others)) <= self.floor and not late:
            return
        def independent_wave(first, last, release, stamp):
            # Evidence that the *preceding* queue was idle must not depend
            # on the eventual length of the stall. Before the last entrant
            # arrives, we already know the minimum distinguishable gap G:
            # it has to clear both the floor and the entire peer spread.
            # Require the previous queue to be quiet for the whole reference
            # wave (spread + G). Extending the same stall cannot undo this.
            spread = last - first
            minimum = max(gate, self.factor * spread)
            return (first - release > self.factor * (spread + minimum)
                    and stamp - last > minimum)

        def fresh(r, peers):
            cadence = [starts[j]-old[j] for j in peers]
            advance = starts[r]-old[r]-_cut(cadence)
            # Once every local predecessor has completed before the
            # first new launch, the overlap [last peer launch, r launch)
            # excludes both the entire old queue and the common idle time.
            # In particular, never subtract two poll-to-launch gaps with
            # independently jittering poll timestamps.
            first = min(starts[j] for j in peers)
            last = max(starts[j] for j in peers)
            release = max(end[j] for j in members)
            # Keep the same robust cohort fence, but take it over the
            # current submissions, which share a single clock and boundary.
            drained = 0
            if first-release > self.factor*(last-first):
                # Empty queue and all peer submissions on one clock.
                # The interval after the last peer is observed, so a
                # statistical forecast beyond that peer must not consume
                # the very same spread twice. The alternative certificate
                # requires separation from the *whole* peer span, not MAD.
                isolated = starts[r]-last
                if independent_wave(first, last, release, starts[r]):
                    drained = isolated
                else:
                    drained = starts[r]-max(last, _cut([starts[j] for j in peers]))
            return max(advance,drained)
        gain = fresh(src,others)
        for r in list(late):
            if r not in members or late[r] >= self.hang:
                continue
            delta = gain if r == src else fresh(r,[j for j in members if j != r])
            if delta <= gate:
                uncertain[r] = late.pop(r)
                local_proof.pop(str(r),None)
                certificates.pop(str(r),None)
        residual = min(gain, t-max(end[src], max(starts[r] for r in others)))
        if residual <= self.floor:
            return
        if src in late:
            # A fresh admission can also be confirmed by the independent
            # historical detector. Preserve earlier receiver votes for this
            # exact source instead of losing them when the detector changes.
            if (residual > gate and src in recent and len(recent[src]) < self.repeats and
                    late[src] < self.hang and len(late) == 1):
                current.setdefault('prior_ballots', {})[src] = recent[src][-1]
            return
        obs = x.probe
        votes, active, overlap = [], set(), {}
        for r in others:
            size, wait, _, parts = obs.terminal[r,2*src+1]
            if not size:
                continue
            active.add(r)
            if obs.ends[r] < t or t-end[r] <= self.floor:
                continue
            controls = [w for j in others if j != r
                        for b,w,_,k in (obs.terminal[r,2*j+1],) if b and k == parts]
            if len(controls) >= 2 and wait > self.factor*max(controls):
                overlap[r] = min(residual, t-end[r])
                if t-end[r] > gate:
                    votes.append(r)
        # Weak fragments are evidence, not propagation edges. Each interval
        # begins after the sender's preceding completion and all peer launches.
        # Clip it to the overlap supported by at least two independent receivers.
        # Clearing a queue need not clear a participant's phase offset.
        # Keep separation growth as an independent check. A peer wave
        # wider than the measured delay is not an isolated admission.
        last = max(starts[r] for r in others)
        prior = max(0, old[src] - max(old[r] for r in others))
        growth = min(residual, t - last - prior)
        if (len(overlap) >= 2 and prev.get('load') and current.get('load')
                and residual > last-min(starts[r] for r in others)):
            host = self.hosts[src]
            batch = current.setdefault('episodes', {}).get(host, ())
            if batch and (batch[-1].src != src or batch[-1].stamp > end[src]):
                batch = ()
            batch = [p for p in batch if x.seq-p.seq < self.width]
            duration = sorted(overlap.values())[-2]
            batch.append(_Admission(x.seq, src, t, duration, min(duration, growth),
                                    set(overlap), active, prev['load'], current['load']))
            current['episodes'][host] = batch[-max(1, 65536//x.n):]
        eligible = len(active)
        if residual <= gate or len(votes) < 2:
            return
        first_peer = min(starts[r] for r in others)
        last_peer = max(starts[r] for r in others)
        released = max(end[r] for r in members)
        isolated = (growth > self.floor and
                    independent_wave(first_peer, last_peer, released, t))
        if 2*len(votes) <= eligible:
            # Uneven transfers can leave a receiver without two comparable
            # controls in this wave. Only fill an absent reference, never
            # overrule contradictory data or lower the quorum. Require a
            # completely drained cohort and two direct witnesses first.
            if not isolated:
                return
            requests = {}
            for r in active.difference(votes):
                size, wait, _, parts = obs.terminal[r,2*src+1]
                # Packed and deferred views implement indexing, not dict.get.
                try:
                    sent = obs.terminal[src, 2*r]
                except KeyError:
                    continue
                if (not wait or obs.ends[r] < t or t-end[r] <= gate
                        or sent[0] != size):
                    continue
                row = [obs.terminal[r,2*j+1] for j in others if j != r]
                background = sorted(w for length,w,_,_ in row if length)
                matched = [w for length,w,_,k in row if length and k == parts]
                if (len(matched) >= 2 or wait <= self.factor*max(matched, default=0)
                        or len(background) < 4 or wait <= self.factor*background[len(background)//2]):
                    continue
                requests[r,parts] = size
            if 2*(len(votes)+len(requests)) <= eligible:
                return
            refs = _receiver_references(obs, src, x.seq, self.receivers.get(x.op),
                                        self.factor, requests)
            combined = sorted(set(votes).union(map(int, refs)))
            if 2*len(combined) > eligible:
                # The history calibrates today's receivers, not additional
                # repetitions, onset votes or propagation edges.
                current.setdefault('receiver_ballots', {})[str(src)] = dict(
                    receivers=combined, positive_peers=eligible, fresh_excess_ns=int(residual),
                    contemporary_receivers=sorted(votes), historical_receivers=refs,
                    isolated_after_drain=True, peer_span_ns=last_peer-first_peer,
                    common_idle_ns=first_peer-released, isolated_ns=t-last_peer)
                uncertain[src] = residual
            return
        stamps = [q for q in recent.get(src,()) if x.seq-q < self.width] + [x.seq]
        recent[src] = stamps[-self.repeats:]
        current['fresh'] = recent
        # A repeated lag after a queue drain can be the same phase offset.
        # Require a widening at least once. Carry its original ordinal over
        # confirmations without letting unchanged offsets renew its lifetime.
        host = self.hosts[src]
        onsets = current.setdefault('onsets', {})
        if growth > self.floor:
            onsets[host] = (src, x.seq)
        elif host in onsets and onsets[host][0] != src:
            del onsets[host]
        if len(stamps) < self.repeats or host not in onsets:
            # A receiver quorum establishes who arrived late, independently
            # of how often the slowdown must repeat before it is actionable.
            current.setdefault('receiver_ballots', {})[str(src)] = dict(
                receivers=sorted(votes), positive_peers=eligible, fresh_excess_ns=int(residual))
            # If everyone drained the preceding operation well before this
            # wave, peer admission and per-receiver waiting are separate
            # observations. Keep this out of propagation and baseline state.
            if isolated:
                current['receiver_ballots'][str(src)].update(
                    isolated_after_drain=True, peer_span_ns=last_peer-first_peer,
                    common_idle_ns=first_peer-released, isolated_ns=t-last_peer)
            uncertain[src] = residual
            return
        late[src] = residual
        uncertain.pop(src,None)
        local_proof[str(src)] = dict(basis='fresh_admission_and_receiver_contrast',
                                     receivers=sorted(votes), operations=recent[src],
                                     onset_op_count=onsets[host][1],
                                     positive_peers=eligible, fresh_excess_ns=int(residual))

    def _series(self, current, uncertain, ambiguous):
        """Resolve one existing candidate. A persistent offset alone contributes zero."""
        if len(uncertain) != 1 or ambiguous:
            return
        src = next(iter(uncertain))
        batch = current.get('episodes', {}).get(self.hosts.get(src), ())
        if len(batch) < self.repeats or batch[-1][:2] != (current['seq'], src):
            return
        anchor = batch[-1]
        def comparable(a, b):
            return 0 < min(a, b) and max(a, b) <= self.factor * min(a, b)
        batch = [p for p in batch if comparable(p.before, anchor.before)
                 and comparable(p.load, anchor.load)]
        if len(batch) < self.repeats:
            return
        # Do not count the same receiver twice. Zero-byte pairs do not vote.
        votes = set().union(*(p.votes for p in batch))
        active = set().union(*(p.active for p in batch))
        # A last-ballot event already used the current interval to trigger
        # the vote. Its independent time certificate must come from earlier
        # operations. A disputed historical gap has no such ballot.
        ballot = str(src) in current.get('receiver_ballots', {})
        support = batch[:-1] if ballot else batch
        credit = sum(p.duration for p in support)
        if (2*len(votes) <= len(active) or credit <= self.factor*self.floor
                or not any(p.growth > self.floor for p in support)):
            return
        return dict(rank=src, operations=[p.seq for p in batch],
                    residual_ns=[int(p.duration) for p in batch],
                    witnesses=[sorted(p.votes) for p in batch],
                    receivers=sorted(votes), positive_peers=len(active),
                    independent_ns=int(credit), threshold_ns=int(self.factor*self.floor))

    def finish(self, x):
        n, obs = x.n, x.probe
        baseline = self.baselines.setdefault(x.op, deque(maxlen=self.width))
        spans = {r: obs.ends[r]-x.starts[r] for r in x.starts}
        prev = self.predecessors.pop(x.seq-1, None)
        # Reuse the exact receiver summary already built for baselines.
        # A small control transfer preceding a bulk exchange changes its
        # scheduling context, even with an identical communicator and op.
        obs.receiver_controls = _receiver_controls(obs)
        load = max((v[2] for v in _RECEIVER.iter_unpack(obs.receiver_controls)), default=0)
        current = dict(seq=x.seq, op=x.op, load=load, starts=x.starts, ends=obs.ends, path=[], roots=[], active=obs.active,
                         queued=obs.queued, lanes=set(range(n)), truncated=False)

        self.predecessors[x.seq] = current
        # Cap unresolved boundaries by both history length and rank footprint.
        # An evicted predecessor is unknown, never replaced by a nearby one.
        while len(self.predecessors) > max(2, min(self.width, 65536 // n)):
            self.predecessors.popitem(last=False)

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
        support_history = self.admission_history.setdefault(x.op, deque(maxlen=max(self.width, _MIN_SUPPORT)))
        if not baseline:
            support_history.append(admission)
            baseline.append(profile)
            self.receivers[x.op] = _ReceiverHistory(self.width)
            self.receivers[x.op].remember(x.seq, obs)
            return
        # Admission, service and queueing must not share a duration fence.
        # Otherwise one deeply queued consumer hides independent sender stalls.
        typical = [_history([z[1][i] for z in baseline]) for i in range(3)]
        admissions = [v[2] for v in baseline if v[2] is not None]
        support_values = [v for v in support_history if v is not None]
        entry = self.factor*_history(admissions,self.floor) if admissions else float('inf')
        def exceptional(value,i):
            return value > self.factor*typical[i] and value > 0
        late, local_proof = {}, {}
        for src,gap in excess.items():
            if gap <= entry or gaps[src] <= self.factor*fence:
                continue
            peers = [r for r in gaps if r != src and
                     obs.terminal[r,2*src+1][0] and exceptional(obs.terminal[r,2*src+1][1],1)
                     and spans[r] > entry]
            if len(peers) >= 2:
                late[src] = gap
            else:
                proof = _matched_receivers(obs, src, spans, entry, self.factor)
                if not proof:
                    proof = _historical_receivers(obs, src, spans, entry, self.factor,
                                                  x.seq, self.receivers.get(x.op))
                if proof:
                    local_proof[str(src)] = proof
                    late[src] = gap
        # A common, long stretch of work before admission shifts the
        # center but need not increase dispersion. Measure the exceptional
        # *residual* against both history and a worst-case cohort bound.
        # Require distinct, stalled, positive-byte receive edges, and
        # for brief excursions also a majority of directly comparable receivers.
        # Missing FIFO relations never become propagation edges here.
        bounds = None
        certificates = {}
        if (prev and exceptional(tails[1],1) and
                any(value > entry and r not in late for r,value in gaps.items())):
            bounds = _idle_bounds(x.starts,prev)
        if bounds:
            lower, center, spread = bounds
            # The lower endpoints alone can look nearly synchronous even
            # when the unknown completion instants have wide intervals.
            # Screen cheaply here and certify residuals against the entire
            # dispersion envelope below. Never scale the common work.
            for src, elapsed in lower.items():
                gap = elapsed-center-spread
                if src in late or gap <= entry:
                    continue
                peers = {r for r in x.starts if r != src and spans[r] > entry and
                         obs.terminal[r,2*src+1][0] and exceptional(obs.terminal[r,2*src+1][1],1)}
                direct = peers.intersection(gaps)
                limit = max(self.hang,entry) if gap >= self.hang else entry
                waiting, _ = obs.held(limit, {src})
                held = peers.intersection(waiting.get(src, ()))
                if len(held) < 2 or (gap < self.hang and 2*len(direct) <= n):
                    continue
                late[src] = gap
                certificates[str(src)] = dict(upper_center_ns=center, dispersion_ns=spread,
                                               lower_idle_ns=elapsed, direct_peers=len(direct),
                                               held_peers=len(held))
        edges = set()
        # Require two independent observations on the SAME directed edge.
        # Waiting for credits is inherited cost, never sender service.
        # Bound by the exact current maxima. An edge requires both strict
        # inequalities, so skipping the scan here cannot change a verdict.
        eligible = exceptional(tails[0],0) and exceptional(tails[1],1)
        for (r,idx),(size,credit,service,parts) in (obs.terminal.items() if eligible else ()):
            if idx%2 or not size or not exceptional(service,0):
                continue
            dst = idx//2
            receive = obs.terminal[dst,2*r+1]
            if (exceptional(receive[1],1) and min(spans[r],spans[dst]) > self.factor*self.floor
                    and service > credit):
                edges.add((r,dst))
        # Do not turn an unstable admission reference into an independent
        # cause, or into the premise of a second, inferred service fault.
        # Absolute hangs and independent service evidence retain their tests.
        uncertain = {}
        ambiguous = {}
        if late:
            support = self.factor*_admission_support(support_values)
            for r in list(late):
                cert = certificates.get(str(r))
                # For an interval-derived candidate, compare like with like:
                # the minimum possible *extra* delay must be exceptional
                # against both historical excess and current uncertainty.
                resolution = self.factor*cert['dispersion_ns'] if cert else 0
                if late[r] < self.hang and late[r] <= max(support, resolution):
                    uncertain[r] = late.pop(r)
                    local_proof.pop(str(r), None)
                    if cert and uncertain[r] <= resolution:
                        ambiguous[str(r)] = certificates.pop(str(r))
                    else:
                        certificates.pop(str(r), None)
        self._fresh_entry(x,prev,current,late,uncertain,local_proof,certificates)
        # Only a separately established late entrant opens this check.
        # Never use terminal delay alone to establish a second cause.
        paired = _paired_outlier(obs, late, self.factor) if late and not edges else {}
        edges.update(paired)
        _,stuck = obs.held(self.hang,set())
        stuck.intersection_update(edges)
        if late or edges:
            current.pop('episodes', None)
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
            if paired:
                result['paired_service'] = next(iter(paired.values()))
                result['confirmation_basis'] = 'independent admission and matched per-endpoint controls'
            if late:
                result['entry_scope'] = 'late_admission'
            if kind == 'S1' and len(late) == 1 and not uncertain:
                r = next(iter(late))
                prior = current.get('prior_ballots', {}).get(r)
                if prior is not None:
                    result['prior_receiver_vote'] = dict(rank=r, op_count=prior)
                    current['fresh'].pop(r, None)
            if local_proof:
                result['matched_receivers'] = local_proof
            if certificates:
                result['admission_bounds'] = certificates
                result['entry_excess_is_lower_bound'] = True
            if late and len(gaps) < n:
                result['admission_unknown_ranks'] = sorted(set(range(n)) - set(gaps))
                result['entry_excess_is_lower_bound'] = True
            result['entry_excess_ms'] = {str(k):v/1e6 for k,v in late.items()}
            if uncertain:
                result.update(candidate_ranks=sorted(uncertain), candidate_kind='S1',
                              admission_reference_count=len(support_values))
            current.update(path=[x.seq],roots=result['roots'])
            return result
        if prev and prev['path']:
            # Follow only a contiguous stream path on the SAME participant.
            # An active predecessor observed after enqueue is stronger evidence
            # than an overlapping host fence, which may include polling delay.
            queue_limit = self.factor*_history([v[3] for v in baseline],self.floor)
            overlap = sorted(r for r,q in queue.items() if r in prev['lanes'] and
                             q > queue_limit and spans[r] > queue_limit)
            if overlap:
                current.pop('episodes', None)
                observed = [r for r in overlap if
                            prev['active'].get(r,0) > x.starts[r] or
                            prev['queued'].get(r,0) > x.starts[r] and
                            obs.queued.get(r,0) > x.starts[r]]
                path = prev['path']+[x.seq]
                cut = prev['truncated'] or len(path)>32
                current.update(path=path[:1]+path[-31:] if cut else path,
                                 roots=prev['roots'],lanes=set(overlap),truncated=cut)
                return dict(kind='propagation', roots=[], upstream_roots=prev['roots'],
                            upstream_op_count=path[0],chain=current['path'],
                            chain_truncated=cut,
                            reason='same-stream predecessor outstanding at submission',
                            overlap_ranks=overlap,observed_overlap_ranks=observed,
                            provisional=True)
        if uncertain:
            # Keep the observation, but do not teach a disputed excursion as
            # normal, advance its propagation chain or assign a rank as root.
            proof = self._series(current, uncertain, ambiguous)
            if proof:
                return dict(kind='undetermined', roots=[], candidate_kind='S1',
                            candidate_ranks=sorted(uncertain), entry_scope='fresh_admission',
                            admission_series=proof, receiver_ballots=current.get('receiver_ballots', {}),
                            admission_reference_count=len(support_values),
                            entry_excess_ms={str(r):v/1e6 for r,v in uncertain.items()},
                            reason='independent late entries with reciprocal waits')
            if current.get('receiver_ballots'):
                return dict(kind='undetermined', roots=[], candidate_kind='S1',
                            candidate_ranks=sorted(uncertain), entry_scope='fresh_admission',
                            receiver_ballots=current['receiver_ballots'],
                            admission_reference_count=len(support_values),
                            entry_excess_ms={str(r):v/1e6 for r,v in uncertain.items()},
                            admission_bounds=ambiguous, reason='waiting for independent admission repetitions')
            return dict(kind='undetermined', roots=[], candidate_kind='S1',
                        candidate_ranks=sorted(uncertain),
                        admission_reference_count=len(support_values),
                        entry_excess_ms={str(r):v/1e6 for r,v in uncertain.items()},
                        admission_bounds=ambiguous,
                        reason=('residual admission is not separated from release uncertainty'
                                if ambiguous else 'admission history does not support a stable quartile fence'))
        support_history.append(admission)
        baseline.append(profile)
        if x.op in self.receivers:
            self.receivers[x.op].remember(x.seq, obs)

    @staticmethod
    def _tails(obs):
        if getattr(obs, 'sealed_tails', None) is not None:
            return obs.sealed_tails
        tx = rx = credit = 0
        for (_,idx),(_,w,t,_) in obs.terminal.items():
            if idx%2:
                rx = max(rx,w)
            else:
                tx = max(tx,t)
                credit = max(credit,w)
        return tx,rx,credit
