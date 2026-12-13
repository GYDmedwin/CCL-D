"""Provisional DP2 attribution from an unfinished operation, never from its end.

Times in native frames and framework samples are host-local. The coordinator
clock is used for retention and for stamping the actual publication only.
"""
from collections import OrderedDict, deque
import time
from statistics import median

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
    """An advisory stream independent of the primary and completed streams."""

    def __init__(self, policy, hosts, emit, clock=time.monotonic_ns):
        self.policy, self.hosts, self.emit, self.clock = policy, hosts, emit, clock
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
        if type(r) is not int or r not in (0, 1):
            return
        d = self._op(c, n, now)
        if d is None:
            return
        if row['event'] == 'entered':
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
        self.issued[key] = d['created']
        if len(self.issued) > self.policy.limit:
            self.issued.popitem(last=False)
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

    def seal(self, c, gaps):
        """Normal end is a watermark, not a loss notification."""
        if c in gaps or c in self.policy.invalid:
            return
        for key in list(self.issued):
            if key[0] == c and not self.policy._links(key):
                del self.issued[key]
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
            if c in gaps or c in self.untrusted or c in self.policy.invalid or self.policy._links(key):
                self.emit(dict(event='dp_live_withdrawn', axis='dp', comm_hash=c,
                               op_count=n, roots=[], observed_ns=self.clock()))
                del self.issued[key]
                if key in self.live:
                    self.live[key]['bad'] = True
            elif now - created > self.policy.ttl:
                del self.issued[key]
        for key, d in list(self.live.items()):
            c, n = key
            if (now - d['created'] > self.policy.ttl or not self._eligible(c)
                    or n <= self.latest.get(c, -1)):
                del self.live[key]
                continue
            if c in gaps or self.policy._links(key) or c in self.policy.invalid:
                d['bad'] = True
            if (not complete or d.get('bad') or d['done'] or d.get('direction')
                    or n != self.latest.get(c, -2) + 1):
                continue
            scale = self.scale.get((c, d.get('sig')))
            if not scale or len(scale.samples) < 3:
                continue
            # An open call measures the missing rank itself. Inter-rank
            # skew can instead be inherited from a previous TP/PP stall.
            # Apply the shared service floor to the two live witnesses.
            # Never train their threshold on that propagated skew.
            _, service = scale.thresholds(0, 3)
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
            sender = _direction(both, service, error)
            if sender is None:
                continue
            skew = both[1][-1][0] - both[0][-1][0]
            late = d.get('late')
            if late is not None:
                if abs(skew) < call_floor + error or members[int(skew > 0)] != late:
                    continue
            elif abs(skew) + error > max(10 * MS, service / 4) or d['calls']:
                continue
            self._publish(key, d, 'direction', late, members[sender])
