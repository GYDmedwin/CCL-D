"""Provisional DP2 attribution from an unfinished operation, never from its end.

Times in native frames and framework samples are host-local. The coordinator
clock is used for retention and for stamping the actual publication only.
"""
from collections import OrderedDict, deque
import os
import time
from statistics import median

from .ccld_analyze import multiplier_threshold
from .dp_proof import bind, direction_proof, positive, ready_after, shadow
from .ring_wait import PairScale, _pair_row, _receiver

MS = 1_000_000
SIGNATURE = ('op', 'count', 'datatype', 'reduction_op', 'algorithm', 'protocol', 'n_channels')


def _progress(first, last):
    return (first.keys() == last.keys() and all(
        all(a <= b for a, b in zip(first[i], last[i])) for i in first))


def _direction(samples, service, error=0):
    # Two disjoint intervals. A long admission gap is excluded from both.
    a, b = samples
    if len(a) < 3 or len(b) < 3:
        return
    cutoff = max(side[-1][0] for side in samples)
    selected = []
    for side in samples:
        post = [s for s in side if s[1] > cutoff + error]
        if len(post) < 3:
            return
        selected.append(post[-3:])
    windows = list(zip(*selected))
    if min(s[1] for s in windows[-1]) - cutoff < max(200 * MS, service) + error:
        return
    winners = []
    for old, new in zip(windows, windows[1:]):
        if (max(s[1] for s in old) + error >= min(s[1] for s in new)
                or any(y[1] - x[1] < 50 * MS for x, y in zip(old, new))):
            return
        left, right = [[s[2] for s in group] for group in (old, new)]
        if set(left[0]) != set(left[1]):
            return
        receiver = _receiver(left, right)
        if receiver is None:
            return
        sender = 1 - receiver
        if any(right[sender][i][0] <= left[sender][i][0] for i in left[sender]):
            return
        # Require actual sustained waiting, not a ratio of two tiny counts.
        if sum(right[receiver][i][2] - x[2] for i, x in left[receiver].items()) < 1024 * len(left[receiver]):
            return
        winners.append(sender)
    if len(set(winners)) == 1:
        return winners[0]


class DpPrefix:
    """Keep advisory and confirmed evidence separate until the end of each cut."""

    def __init__(self, policy, hosts, emit, clock=time.monotonic_ns, *, publish=None):
        self.publish = publish or emit
        self.confirmed = {}  # key -> (source id, had an advisory)
        self.policy, self.hosts, self.emit, self.clock = policy, hosts, emit, clock
        # Local in-flight service uses its own reference, independent of completed windows.
        self.local_threshold = multiplier_threshold(
            os.getenv('CCLD_DP_LOCAL_LIVE_MULTIPLIER', 4), 'CCLD_DP_LOCAL_LIVE_MULTIPLIER')
        self.live, self.scale, self.issued = OrderedDict(), OrderedDict(), OrderedDict()
        self.latest = {}
        self.origins = {}
        self.untrusted = set()

    def register(self, row, node, bounds):
        """Bind clock evidence to the actual registration stream, never a hostname guess."""
        c, r = row['comm_hash'], row['rank']
        if not self.policy._active(c, 'dp') or len(self.policy.groups[c][1]) != 2:
            return
        if (r not in (0, 1) or type(node) is not int or node < 0
                or node != self.policy.groups[c][1][r] // 8
                or not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                or not all(type(x) is int for x in bounds)
                or not 0 <= bounds[1] - bounds[0] <= MS):
            self.untrusted.add(c)
            return
        lo, hi = bounds
        value = (node, (hi + lo) // 2, (hi - lo + 1) // 2 + (10 * MS if node else 0))
        if self.origins.setdefault((c, r), value) != value:
            self.untrusted.add(c)

    def _offset(self, c, r):
        if self.hosts[c][0] == self.hosts[c][1]:
            return 0
        return self.origins[c, r][1]

    def _error(self, c):
        if self.hosts[c][0] == self.hosts[c][1]:
            return 0
        return sum(self.origins[c, r][2] for r in (0, 1))

    def _learn(self, c, done, scale):
        if self.hosts[c][0] == self.hosts[c][1]:
            return scale.add(done, self.hosts[c])
        starts = [done[r]['start_mono_ns'] + self._offset(c, r) for r in (0, 1)]
        ends = [done[r]['mono_ns'] + self._offset(c, r) for r in (0, 1)]
        if min(ends) > max(starts) + self._error(c):
            scale.samples.append((abs(starts[0] - starts[1]), min(ends) - max(starts)))

    def _eligible(self, c):
        h = self.hosts.get(c, {})
        if (c in self.untrusted or not self.policy._active(c, 'dp')
                or len(self.policy.groups[c][1]) != 2 or not h.get(0) or not h.get(1)):
            return False
        a, b = self.origins.get((c, 0)), self.origins.get((c, 1))
        if h[0] == h[1]:
            return not (a and b) or a[0] == b[0]
        return bool(a and b and a[0] != b[0])

    def _op(self, c, n, now):
        if not self._eligible(c) or type(n) is not int or n <= self.latest.get(c, -1):
            return
        key = c, n
        if key not in self.live:
            if len(self.live) >= self.policy.limit:
                return
            self.live[key] = dict(created=now, done={}, entered=set(), calls={},
                                  rows={}, samples=[deque(maxlen=6), deque(maxlen=6)])
        return self.live[key]

    def call(self, row, now):
        key = tuple(row['key'])
        if len(key) != 8:
            return
        rank, serial, axis, c, op, peer, n, count = key
        if ((axis, op, peer) != ('dp', 'allreduce', -1) or not self._eligible(c)
                or rank not in self.policy.groups[c][1] or type(count) is not int or count <= 0):
            return
        if not row['active']:
            if (c, n) in self.live:
                self.live[c, n]['calls'].pop(key, None)
            return
        d = self._op(c, n, now)
        if not d or d['done'] or d.get('bad'):
            return
        calls = d['calls']
        begin, t = row.get('started_ns'), row.get('sampled_ns')
        if (not all(type(x) is int and x > 0 for x in (begin, t, serial))
                or t - begin < 120 * MS or (calls and key not in calls)):
            d['bad'] = True
            return
        r = self.policy.groups[c][1].index(rank)
        if self._error(c) and row.get('_origin', 0) != self.origins[c, r][0]:
            d['bad'] = True
            return
        offset = self._offset(c, r)
        begin, t = begin + offset, t + offset
        first, last, start, seen = calls.get(key, (t, t, begin, now))
        if t < last or start != begin:
            d['bad'] = True
        elif key not in calls or t > last:
            calls[key] = first, t, begin, now

    def observe(self, row, now):
        c, n, r = row['comm_hash'], row.get('op_count'), row.get('rank')
        if row['event']=='input_fence':
            group = self.policy.groups.get(c)
            who = row.get('global_rank')
            if not group or type(who) is not int or who not in group[1] or not positive(n):
                return
            d = self._op(c,n,now)
            if d and not d['done']:
                bind(d,row,group[1].index(who))
                if row.get('_origin',0) != who//8:
                    d['conflict'] = True
            return
        if type(r) is not int or r not in (0, 1):
            return
        d = self._op(c, n, now)
        if d is None:
            return
        if row.get('_origin',0) != self.policy.groups[c][1][r]//8:
            d['conflict'] = True
        if row['event'] == 'entered':
            e = (row.get('mono_ns'),row.get('count'))
            if d.setdefault('entries',{}).setdefault(r,e)!=e:
                d['conflict'] = True
            d['entered'].add(r)
            return
        if row['event'] not in ('snapshot', 'complete'):
            return
        sig = tuple(row.get(k) for k in SIGNATURE)
        ref = d['rows'].setdefault(r, row)
        start, t = row.get('start_mono_ns'), row.get('mono_ns')
        if (r in d['done'] or sig != d.setdefault('sig', sig) or sig[0] != 'AllReduce'
                or sig[4] != 'Ring' or type(start) is not int or type(t) is not int
                or not 0 < start < t):
            d['bad'] = True
        if row['event'] == 'complete':
            if (c,n) in self.confirmed:
                counters = _pair_row(row,r,ref)
                series = d['samples'][r]
                if (not counters or d.get('bad') or d.get('conflict') or not series
                        or t+self._offset(c,r)<series[-1][1]
                        or not _progress(series[-1][2],counters)):
                    self._retract((c,n),'conflicting_terminal')
            d['done'][r] = row
            if len(d['done']) == 2:
                if not d.get('bad') and all(x.get('wait_probe') for x in d['done'].values()):
                    k = c, sig
                    scale = self.scale.setdefault(k, PairScale())
                    self.scale.move_to_end(k)
                    if len(self.scale) > self.policy.limit:
                        self.scale.popitem(last=False)
                    # Never let an alerted operation train its own successor.
                    if (c, n) not in self.issued:
                        self._learn(c, d['done'], scale)
                self.latest[c] = max(n, self.latest.get(c, -1))
                del self.live[c, n]
            return
        if d.get('bad'):
            return
        offset = self._offset(c, r)
        start, t = start + offset, t + offset
        series = d['samples'][r]
        values = _pair_row(row, r, ref)
        if not values or d.get('bad'):
            d['bad'] = True
            return
        values = dict(sorted(values.items()))
        if series and (t <= series[-1][1] or not _progress(series[-1][2], values)):
            d['bad'] = True
            return
        series.append((start, t, values, now))

    def _publish(self, key, d, phase, late, sender):
        c, n = key
        self._reserve(key, d)
        d[phase] = True
        roots = sorted({r for r in (late, sender) if r is not None})
        self.emit(dict(event='dp_live_decision', axis='dp', comm_hash=c, op_count=n,
                       phase=phase, advisory=True, root_space='global', roots=roots,
                       kind=('S1_component' if sender is None else 'S2' if late is None else 'S3'),
                       compute_roots=[] if late is None else [late],
                       communication_roots=[] if sender is None else [sender],
                       clock_error_ns=self._error(c),
                       evidence_ns=[s[-1][1] - self._offset(c, r) if s else None
                                    for r, s in enumerate(d['samples'])],
                       observed_ns=self.clock()))

    def phase(self, row):
        if row.get('state') not in ('pending', 'ready'):
            return
        key = row.get('key')
        if not isinstance(key, (list, tuple)) or len(key) != 3:
            return
        c, n, r = key
        if not isinstance(c, str) or not positive(n) or type(r) is not int or r not in (0, 1):
            return
        d = self.live.get((c, n))
        if d is None or d['done']:
            return
        if row.get('_origin', 0) != self.policy.groups[c][1][r] // 8:
            d['conflict'] = True
            return
        shadow(d, row, r)


    def admission_source(self, row):
        """Accept only the coordinator's prior keyed framework decision."""
        c, n = row.get('comm_hash'), row.get('op_count')
        d = self.live.get((c, n))
        if d is None:
            return
        r = row.get('rank')
        proof = (r, row.get('call_id'), row.get('call_started_ns'), row.get('source_id'))
        if (
            row.get('basis') != 'open_framework_call_and_missing_native_endpoint'
            or row.get('roots') != [r]
            or not self.policy._active(c, 'dp', r)
            or not positive(proof[1])
            or not positive(proof[2])
            or not proof[3]
            or d.setdefault('admission_source', proof) != proof
        ):
            d['conflict'] = True


    def _retract(self, key, reason):
        c, n = key
        advisory = True
        if key in self.confirmed:
            uid, advisory = self.confirmed.pop(key)
            self.publish(
                dict(
                    event='source_withdrawn',
                    supersedes=uid,
                    axis='dp',
                    comm_hash=c,
                    op_count=n,
                    reason=reason,
                    roots=[],
                    root_space='global',
                    observed_ns=self.clock(),
                )
            )
        if key in self.issued:
            del self.issued[key]
            if advisory:
                self.emit(
                    dict(
                        event='dp_live_withdrawn',
                        axis='dp',
                        comm_hash=c,
                        op_count=n,
                        roots=[],
                        reason=reason,
                        observed_ns=self.clock(),
                    )
                )
        if key in self.live:
            self.live[key]['bad'] = True


    def pause(self, c):
        for key in list(self.issued):
            if key[0] == c:
                self._retract(key, 'coverage_paused')


    def _check(self, key, d, service, error, sender, now):
        if key in self.confirmed or d.get('conflict') or d.get('calls') or d.get('partial'):
            return
        c, n = key
        members = self.policy.groups[c][1]
        offsets = [self._offset(c, i) for i in (0, 1)]
        ready = ready_after(d, offsets)
        if ready is None:
            return
        both = d['samples']
        if min(s[-1][1] for s in both) - ready < max(200 * MS, service) + error:
            return
        for i, side in enumerate(both):
            # A same-host pair can reside on a non-coordinator host.
            # Do the freshness check locally before converting to coordinator time.
            stamp = side[-1][1] - offsets[i]
            if abs(stamp - d['shadows'][i][1]) > 150 * MS:
                return
            registered = self.origins.get((c, i))
            if registered:
                _, mid, uncertainty = registered
                if not -uncertainty <= now - (stamp + mid) <= 150 * MS + uncertainty:
                    return
        late = d.get('late')
        prior = d.get('admission_source')
        if late is not None:
            i = members.index(late)
            fence = d['fences'][i]
            if (
                not prior
                or prior[:3] != (late, fence[2], fence[4])
                or not positive(fence[5])
                or not fence[4] < fence[5] <= fence[0]
            ):
                return
        elif prior:
            return
        zero = sender is None
        if zero:
            if late is not None or d.get('direction'):
                return
            idle = [r for r in (0, 1) if all(not any(x) for x in both[r][-1][2].values())]
            if len(idle) != 1:
                return
            sender = idle[0]
        elif d.get('advised_sender') != sender:
            return
        proof = direction_proof(both, sender, zero, ready, error)
        if not proof:
            return
        kind = 'H3' if zero else ('S3' if late is not None else 'S2')
        stage = (kind, sender)
        earlier = d.get('vote')
        if (
            not earlier
            or earlier[0] != stage
            or proof[0] - earlier[1][1] > 2 * (proof[1] - proof[0]) + error
        ):
            d['vote'] = stage, proof
            return
        if proof[0] <= earlier[1][1] + error:
            return
        if key not in self.issued:
            self._reserve(key, d)
        rank = members[sender]
        uid = f'{self.policy.epoch}:dp:{c}:{n}:execution'
        self.confirmed[key] = uid, not zero
        comp = [] if late is None else [late]
        roots = sorted(set(comp + [rank]))
        result = dict(
            event='source_decision',
            source_id=uid,
            axis='dp',
            comm_hash=c,
            op_count=n,
            comm=c,
            op=n,
            rank=rank,
            ranks=roots,
            roots=roots,
            root_space='global',
            kind=kind,
            category='diagnosis',
            phase='in_flight',
            compute_roots=comp,
            communication_roots=[rank],
            peer=members[1 - sender],
            basis='ready_zero_send_peer_wait' if zero else 'ready_direction_confirmed',
            ready_after_ns=ready,
            service_floor_ns=int(service),
            post_ready_min_ns=int(max(200*MS,service)+error),
            confirmation_intervals_ns=[earlier[1], proof],
            clock_error_ns=error,
            observed_ns=self.clock(),
            confirmed_channels=d['sig'][-1],
        )
        if prior:
            result.update(supersedes=prior[3], call_id=prior[1])
        if zero:
            result.update(scope='zero_send_after_input_ready', kernel_started=None)
        self.publish(result)


    def _reserve(self, key, d):
        if key not in self.issued and len(self.issued) >= self.policy.limit:
            self._retract(next(iter(self.issued)), 'evidence_capacity')
        self.issued[key] = d['created']

    def seal(self, c, gaps):
        """Normal end is a watermark, not a loss notification."""
        if c in gaps or c in self.policy.invalid:
            self.pause(c)
            return
        for key in list(self.issued):
            if key[0] == c:
                if self.policy._links(key) or c in self.untrusted:
                    self._retract(key,'upstream_or_clock')
                else:
                    del self.issued[key]
                    self.confirmed.pop(key,None)
        for table in (self.scale, self.live):
            for key in list(table):
                if key[0] == c:
                    del table[key]
        self.latest.pop(c, None)
        for r in (0, 1):
            self.origins.pop((c, r), None)

    def poll(self, now, complete, gaps):
        # Called once after the whole cut, including all closes and wait edges.
        for key, created in list(self.issued.items()):
            c, n = key
            d = self.live.get(key,{})
            if c in gaps or c in self.untrusted or c in self.policy.invalid:
                self._retract(key,'coverage_or_clock')
            elif self.policy._links(key):
                self._retract(key,'upstream_link')
            elif d.get('bad') or (key in self.confirmed and d.get('conflict')):
                self._retract(key,'evidence_conflict')
            elif now - created > self.policy.ttl:
                del self.issued[key]
                self.confirmed.pop(key,None)
        for key, d in list(self.live.items()):
            c, n = key
            if (now - d['created'] > self.policy.ttl or not self._eligible(c)
                    or n <= self.latest.get(c, -1)):
                del self.live[key]
                continue
            if c in gaps or self.policy._links(key) or c in self.policy.invalid:
                d['bad'] = True
            if not complete:
                d.pop('vote', None)
                d['partial'] = True
            if (not complete or d.get('bad') or d['done'] or key in self.confirmed
                    or n != self.latest.get(c, -2) + 1):
                continue
            scale = self.scale.get((c, d.get('sig')))
            if not scale or len(scale.samples) < 3:
                continue
            # An open call measures the missing rank itself. Inter-rank
            # skew can instead be inherited from a previous TP/PP stall.
            # Apply the shared service floor to the two live witnesses.
            # Never train their threshold on that propagated skew.
            _, service = scale.thresholds(0, self.local_threshold)
            members = self.policy.groups[c][1]
            error = self._error(c)
            call_floor = wait_floor = service
            if error:
                # A remote transfer may normally occupy several snapshot
                # periods. Its duration does not measure a missing enqueue.
                # Require independent active samples plus a blocked peer.
                call_floor = 120 * MS
                wait_floor = call_floor // 2
                # Use a robust upper fence for joint service, in addition to
                # the two post-entry directional intervals and progress.
                active = [elapsed for _, elapsed in scale.samples]
                typical = median(active)
                mad = median(abs(elapsed - typical) for elapsed in active)
                service = typical + max(typical / 4, 3 * 1.4826 * mad)
            both = d['samples']
            if len(d['calls']) == 1 and not d.get('admission'):
                k, (first, t, begin, seen) = next(iter(d['calls'].items()))
                r = members.index(k[0])
                if (t - first >= 20 * MS and now - seen <= 75 * MS and t - begin >= call_floor
                        and k[-1] == d['sig'][1] and r not in d['entered'] and not both[r] and both[1-r]):
                    start, sample, counts, received = both[1-r][-1]
                    if (now - received <= 150 * MS and abs(t - sample) + error <= 125 * MS
                            and start + error < t and sample >= begin + error and sample - start >= wait_floor
                            and all(tx and not rx and data and not credit
                                    for tx, rx, data, credit in counts.values())):
                        d['late'] = k[0]
                        self._publish(key, d, 'admission', k[0], None)
            if not all(both) or any(now - s[-1][3] > 150 * MS for s in both):
                continue
            stamp = (both[0][-1][1],both[1][-1][1])
            if d.get('examined')==stamp:
                continue
            d['examined']=stamp
            sender = _direction(both, service, error)
            skew = both[1][-1][0] - both[0][-1][0]
            late = d.get('late')
            if late is not None:
                if abs(skew) < call_floor + error or members[int(skew > 0)] != late:
                    continue
            elif abs(skew) + error > max(10 * MS, service / 4) or d['calls']:
                continue
            if sender is not None and not d.get('direction'):
                self._publish(key, d, 'direction', late, members[sender])
                d['advised_sender'] = sender
            self._check(key,d,service,error,sender,now)
