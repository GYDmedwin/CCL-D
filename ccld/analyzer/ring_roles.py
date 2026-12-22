"""Separate collective admission from Ring service, before window selection.

Only a complete call can vote. The same operation cannot contribute twice,
and the bounded run holds identifiers rather than samples or per-rank series.
"""
from collections import Counter, defaultdict, deque
from statistics import median

if __package__:
    from .admission import vote_horizon_ns
    from .clock_bounds import ClockBounds, rank_clock_shifts
    from .service_evidence import _offsets, _series
else:
    from admission import vote_horizon_ns
    from clock_bounds import ClockBounds, rank_clock_shifts
    from service_evidence import _offsets, _series


def _local_residuals(states, hosts, previous):
    """Deduct only the portion potentially inherited from a predecessor.

    A polling thread can publish the previous terminal event after the next
    call was submitted. Clip that overlap in each rank's own clock domain.
    No cross-machine timestamp comparison is needed for a service witness.
    """
    if not hosts or not previous or previous.keys() != states.keys():
        return None
    residuals = {}
    for r, e in states.items():
        host = hosts.get(r)
        start, end = e.get('start_mono_ns'), e.get('mono_ns')
        a, b = previous[r]
        if (not isinstance(host, str) or not host or
                any(type(ns) is not int or ns < 0 for ns in (a, b, start, end))
                or a > b or start < a or end - start != e.get('duration_ns')):
            return None
        residuals[r] = end - max(start, b)
    return residuals


class _Projection:
    """Retain the *same* observer intervals used to compute relative shifts."""
    def __init__(self, clocks):
        self.clocks = clocks
        self.observed = {}

    def offset(self, host, start, end):
        value = self.clocks.offset(host, start, end)
        self.observed[host] = value
        return value

    def consistent(self, states, hosts, anchors):
        """Each completed AllReduce must contain a common instant.

        Testing every host against rank zero is insufficient: a broad
        reference interval can overlap two mutually disjoint peers. Use
        the common observer coordinate *before* subtracting the reference
        interval, whose uncertainty is shared across the projections.
        Extrapolate each current bound back to each historical call with
        an outward drift margin. This test can only veto a projection.
        """
        local = {}
        for r, event in states.items():
            h = hosts[r]
            start, end = event['start_mono_ns'], event['mono_ns']
            a, b, _ = local.get(h, (start, end, 0))
            local[h] = max(a, start), min(b, end), 0
        if not self._overlap(local):
            return False
        d = ClockBounds.DRIFT_DIVISOR
        seen = set()
        for seq, group in anchors:
            if seq in seen or group.keys() != states.keys():
                return False
            seen.add(seq)
            local = {}
            for r, (start, end, host) in group.items():
                now = states[r]
                if (host != hosts[r] or seq >= now['op_count']
                        or not 0 <= start < end <= now['start_mono_ns']):
                    return False
                pad = (now['mono_ns'] - start + d - 1) // d
                a, b, margin = local.get(host, (start, end, 0))
                local[host] = max(a, start), min(b, end), max(margin, pad)
            if not self._overlap(local):
                return False
        return True

    def _overlap(self, local):
        left = right = None
        for host, (a, b, pad) in local.items():
            lo, hi = self.observed[host]
            if a > b or lo > hi:
                return False
            a, b = a + lo - pad, b + hi + pad
            left = a if left is None else max(left, a)
            right = b if right is None else min(right, b)
        return left <= right


def entry_bounds(states, hosts, previous, anchors, late, clocks=None, *, origin=None, ordered=None,
                 include_release=False):
    """Return a lower bound on the cohort's fresh gap and an upper bound
    on the common ready time in each rank's clock. No timestamp from a
    different host participates in an ordering without an offset interval.
    Direct admission also needs the latest release in the origin clock.
    Use the very same validated shifts for both ends of the service tail.
    """
    residuals = _local_residuals(states, hosts, previous)
    if (not residuals or min(residuals.values()) <= 0 or len(late) >= len(states)
            or any(type(e.get('op_count')) is not int for e in states.values())
            or any(previous[r][1] > states[r]['start_mono_ns'] for r in late)):
        return None
    if origin is None:
        origin = late[0] if late else 0
    if len({hosts[r] for r in states}) == 1:
        shifts = {r: (0, 0) for r in states}
    else:
        projection = _Projection(clocks) if clocks else None
        shifts = rank_clock_shifts(states, hosts, origin, projection) if projection else None
        if shifts and not projection.consistent(states, hosts, anchors):
            return None
        historic = _offsets(states, hosts, anchors, origin)
        # Preserve the direct-admission requirement for independent release
        # anchors. A fresh observation can tighten them, never replace them.
        if include_release and not historic:
            return None
        if shifts and historic:
            shifts = {r: (max(shifts[r][0], historic[r][0]), min(shifts[r][1], historic[r][1]))
                      for r in states}
        elif not shifts:
            shifts = historic
    if not shifts or any(lo > hi for lo, hi in shifts.values()):
        return None
    early = states.keys() - set(late)
    # Earlier peers cannot witness a fresh wait before their predecessor
    # completes. A late member must have an actual, independently idle gap.
    upper = {r: e['mono_ns'] - residuals[r] + shifts[r][1] for r, e in states.items()}
    lower = {r: e['start_mono_ns'] + shifts[r][0] for r, e in states.items()}
    if max(lower.values()) > min(e['mono_ns'] + shifts[r][1] for r, e in states.items()):
        return None
    frontier = max(upper[r] for r in early)
    gap = min((min(lower[r] - frontier, states[r]['start_mono_ns'] - previous[r][1])
               for r in late), default=0)
    if ordered is not None and gap <= 0 and len(late) > 1:
        # Find the largest provably trailing subset. A local nominee
        # overlapping a non-nominee cannot witness a separated group.
        # Moving it across the boundary may expose another overlap.
        # This is for explaining uncertainty, never for promoting a root.
        for r in sorted(late, key=lower.get):
            if lower[r] <= frontier:
                frontier = max(frontier, upper[r])
            else:
                ordered.append(r)
    cutoff = max(upper.values())
    result = gap / 1e6, {r: cutoff - shifts[r][0] for r in states}
    if include_release:
        release = max(e['mono_ns'] + shifts[r][1] for r, e in states.items())
        return (*result, release)
    return result


def admission_envelope(anchors, hosts, base, cfg):
    """Estimate admission scatter on preceding comparable, complete calls.

    Polling lag inflates completion durations even when submissions were
    tightly synchronized. Compare like with like: retain the worst launch
    spread within a clock domain, and never treat a sub-service-time gap
    as a separate phase. This bound cannot establish cross-host ordering.
    """
    if len(anchors) < 2:
        return None
    spread = 0
    for _, intervals in anchors:
        local = defaultdict(list)
        for rank, (start, _, host) in intervals.items():
            if not host or host != hosts.get(rank) or type(start) is not int:
                return None
            local[host].append(start)
        if not local or any(len(group) < 2 for group in local.values()):
            return None
        spread = max(spread, max(max(group) - min(group) for group in local.values()))
    return max(base, spread * (1 + cfg.slow_threshold) / 1e6)


def _recent_service(anchors, states, op):
    """Typical duration of a complete call in the recent clock anchors.

    An isolated warm-up stall can dominate the startup mean. Require a
    strict majority of mutually comparable recent references. Do not infer
    a new scale across holes in the underlying sequence. These timestamps
    are paired per rank, even on different hosts.
    """
    if len(anchors) < 3 or type(op) is not int:
        return None
    values = []
    for i, (seq, group) in enumerate(anchors):
        if (type(seq) is not int or seq >= op or (i and seq != anchors[i-1][0] + 1)
                or group.keys() != states.keys()):
            return None
        longest = 0
        for r, (start, end, _) in group.items():
            if (type(start) is not int or type(end) is not int or
                    not 0 <= start < end <= states[r]['start_mono_ns']):
                return None
            longest = max(longest, end - start)
        values.append(longest)
    return median(values) / 1e6


def _edge_limit(anchors, producer, consumer, base, cfg):
    """One-sided launch bound for one already validated co-located pair.

    A healthy wait on p -> q cannot start before q submits. Thus the
    positive part of submit[p] - submit[q] bounds this edge's exposure,
    even if p or q was still completing a predecessor. An unrelated
    rank's launch jitter and waiting in the reverse direction do not.
    """
    if len(anchors) < 2:
        return None
    span = 0
    for _, group in anchors:
        if producer not in group or consumer not in group:
            return None
        p, q = group[producer], group[consumer]
        if not p[2] or p[2] != q[2] or type(p[0]) is not int or type(q[0]) is not int:
            return None
        span = max(span, p[0] - q[0])
    return max(base, span * (1 + cfg.slow_threshold) / 1e6)


def independent_idle(states, previous, limit_ms):
    """A shifted completion frontier can mask a new producer-side delay.

    Compare only within-rank elapsed intervals. A separated gap can veto
    pure-service attribution, never prove absolute cross-host entry order.
    """
    if not previous or limit_ms is None or len(states) < 2:
        return ()
    intervals = [(max(0, e['start_mono_ns'] - previous[r][1]), r) for r, e in states.items()]
    if max(intervals)[0] <= limit_ms * 1e6:
        return ()
    intervals.sort()
    width, boundary = max((curr[0] - prev[0], i) for i, (prev, curr) in
                          enumerate(zip(intervals, intervals[1:]), 1))
    if width <= limit_ms * 1e6:
        return ()
    return tuple(sorted(r for _, r in intervals[boundary:]))



def release_cohort(states, previous, hosts, anchors, base, transitions=()):
    """Compare local release-to-next-submit gaps, never raw host timestamps.

    A skew in prior releases is inherited when each member does the same
    work after its own completion. Compare spread *within* each transition:
    a common change between iterations is not an outlier at any rank.
    Require a positive, observed idle interval. Queued calls cannot vote.
    An outlier only nominates a producer: a waiting receiver must prove it.
    """
    if len(anchors) < 3 or not previous or previous.keys() != states.keys() or not base > 0:
        return
    limit = base * 1e6
    # Healthy service anchors need not be consecutive. Never subtract
    # times across a missing ordinal: each stored gap was measured against
    # the immediately preceding completion, before service filtering.
    n = len(anchors)
    recent = tuple(transitions)[-(2*n + 1):]
    calibrated = False
    if recent and tuple(x[0] for x in recent[-n:]) == tuple(x[0] for x in anchors):
        # A transition is indexed by its destination. Its oldest entry
        # starts outside the window; N anchors bound N-1 internal gaps.
        ranges = [(low, high) for _, low, high in recent[1-n:]]
        if any(high - low > limit for low, high in ranges):
            # Service calibration and admission calibration are distinct.
            # A completed, fast service can follow a noisy release. Require
            # a strict majority of concordant, *measured* idle intervals
            # within a contiguous history. Neither queued calls nor holes
            # can be turned into a comparable sample. Never widen the
            # cadence envelope using a discordant observation.
            if any(b[0] != a[0] + 1 for a, b in zip(recent, recent[1:])):
                return
            window = [(low, high) for _, low, high in recent[1:]]
            if any(low <= limit or high < low for low, high in window):
                return
            stable = [(a, b) for a, b in window if b - a <= limit]
            if (len(stable) < n or 2 * len(stable) <= len(window)
                    or not any(b - a <= limit for a, b in ranges)):
                return
            # Agreement within a transition and changes of common pace
            # between transitions are independent. Require each retained
            # reference to be corroborated by a different observation.
            # Keep the union of their supports, not the convex hull.
            if any(not any(i != j and max(a, c) - min(b, d) <= limit
                           for j, (c, d) in enumerate(stable))
                   for i, (a, b) in enumerate(stable)):
                return
            ranges = stable
            calibrated = True
    else:
        ranges = []
        for (seq, a), (following, b) in zip(anchors, anchors[1:]):
            if following != seq + 1 or a.keys() != states.keys() or b.keys() != states.keys():
                return
            intervals = []
            for r in states:
                if not hosts.get(r) or a[r][2] != hosts[r] or b[r][2] != hosts[r]:
                    return
                intervals.append(b[r][0] - a[r][1])
            ranges.append((min(intervals), max(intervals)))
    if any(low <= limit or high < low or high - low > limit for low, high in ranges):
        return
    lo, hi = min(x[0] for x in ranges), max(x[1] for x in ranges)
    gaps = {r: e['start_mono_ns'] - previous[r][1] for r, e in states.items()}
    if min(gaps.values()) <= limit or min(gaps.values()) < lo - limit:
        return
    common = median(gaps.values())
    if calibrated:
        matched = [(a, b) for a, b in ranges if a - limit <= common <= b + limit]
        if not matched:
            return
        lo, hi = min(a for a, _ in matched), max(b for _, b in matched)
        if min(gaps.values()) < lo - limit:
            return
    late = tuple(sorted(r for r, gap in gaps.items() if gap - common > limit))
    if len(late) * 2 >= len(gaps):
        return
    early = [v for r, v in gaps.items() if r not in late]
    spread = max(early) - min(early)
    if spread > limit:
        return
    gap = min(gaps[r] for r in late) - max(early) if late else 0
    if late and (gap <= limit or late != independent_idle(states, previous, base)):
        return
    return late, dict(release_common_ms=common / 1e6, release_reference_ms=[lo / 1e6, hi / 1e6],
                      release_spread_ms=spread / 1e6, release_excess_ms=gap / 1e6)



def _cohort(states, hosts, previous, base):
    """Propose a minority separated from its earlier, still waiting peers.
    Multiple co-arrivals need not differ from one another at all.
    """
    local = {}
    for r, e in states.items():
        local.setdefault(hosts[r], []).append((e['start_mono_ns'], r))
    late = []
    # Nomination and confirmation are separate. A fresh gap longer than
    # normal service is worth preserving even if its collective lower
    # bound is not yet sufficient to establish an admission anomaly.
    gate = base * 1e6
    for peers in local.values():
        if len(peers) < 2:
            return None
        peers.sort()
        if peers[-1][0] - peers[0][0] <= gate:
            continue
        gap, pos = max((peers[i][0] - peers[i-1][0], i) for i in range(1, len(peers)))
        if gap <= gate:
            continue
        # Only the fresh part can indicate a late producer. A block
        # of peers finishing the preceding operation together can
        # otherwise look like an entire cohort of new late arrivals.
        fresh = [r for start, r in peers[pos:] if start - previous[r][1] > gate]
        if len(fresh) * 2 > len(peers):
            return None
        late.extend(fresh)
    return tuple(sorted(late))


def _local_frontier(states, hosts, previous, limit_ms):
    """A rendezvous can hide a delay in the distribution of idle times.

    Members that finished early incur extra common waiting. On one host
    the last observed submission outside the proposed cohort gives a
    common local reference. Nominate only the
    excess beyond both this boundary and the member's own prior completion.
    A nomination still needs a live downstream edge in check_edges.
    """
    late = _cohort(states, hosts, previous, limit_ms)
    if not late:
        return ()
    excluded = set(late)
    latest = {}
    for rank, e in states.items():
        if rank not in excluded:
            host = hosts[rank]
            latest[host] = max(latest.get(host, 0), e['start_mono_ns'])
    for r in late:
        peer = latest.get(hosts[r])
        if peer is None or states[r]['start_mono_ns'] - max(previous[r][1], peer) <= limit_ms * 1e6:
            return ()
    return late


# Common channel keys without cut evidence. An extension, including any
# unexpected or incomplete wait_cut_* field, always gets a full prefix scan.
_NO_CUT_FIELDS = frozenset((
    'id', 'tree_parent', 'send_count', 'recv_count', 'send_rate', 'recv_rate',
    'send_delta_per_ms', 'recv_delta_per_ms', 'ring_prev', 'ring_next',
    'first_data_wait_observed_mono_ns', 'wait_data_spins', 'wait_credit_spins',
))


def _valid_ring_marks(event, samples):
    """Contradictory observations disqualify a direct-edge vote.

    Missing optional fields remain valid legacy input. A checkpoint
    precedes its read batch, while a first positive mark follows it.
    """
    age = None
    for ch in event['channels']:
        first = ch.get('first_data_wait_observed_mono_ns')
        if first is not None and (type(first) is not int or
                not event['start_mono_ns'] <= first < event['mono_ns'] or
                ch.get('wait_data_spins', 0) <= 0):
            return False
        if 'wait_cut_age_ns' not in ch:
            if not _NO_CUT_FIELDS.issuperset(ch) and any(k.startswith('wait_cut_') for k in ch):
                return False
            continue
        tick = ch['wait_cut_age_ns']
        if (samples or type(tick) is not int or not 0 < tick < event['duration_ns']
                or (age is not None and tick != age)):
            return False
        age = tick
        for side, direction in (('data', 'recv'), ('credit', 'send')):
            value = ch.get('wait_cut_' + side)
            if (type(value) is not int or not 0 <= value <= ch['wait_' + side + '_spins']
                    or type(ch.get('wait_cut_' + direction + '_pending')) is not bool):
                return False
        # First observed during the batch may follow the lower time bound.
        # A positive read completed before the batch cannot go back to zero.
        if first is not None and first < event['start_mono_ns'] + tick and not ch['wait_cut_data']:
            return False
    return True


def _terminal_prefix(event, ready):
    """A lower time bound must clear the upper bound on group admission.

    This is a counter prefix, not a timestamped synthetic event. It is
    usable only as a whole: no missing channel can stand for zero wait.
    """
    prefix = {}
    age = None
    for ch in event['channels']:
        tick = ch.get('wait_cut_age_ns')
        if (type(tick) is not int or not 0 < tick < event['duration_ns']
                or event['start_mono_ns'] + tick < ready
                or (age is not None and tick != age)):
            return None
        age = tick
        prefix[ch['id']] = ch
    return prefix


def paired_pressure(states, threshold, samples=None, ready=None, *, validate_tail=False,
                    paired_bounds=None, all_member_excess=None, complement=None):
    """Find simultaneous sinks using two *different* observers per channel.

    The predecessor waiting for credit and the successor waiting for data
    must both implicate the same member. Separate the two directions before
    subtraction so adjacent sources cannot cancel one another. Every
    channel uses its own directional background. Score units match the
    existing per-rank-volume normalisation.
    """
    raw = {}
    inactive = set()
    for r, e in states.items():
        anchor = prefix = None
        if ready is not None:
            series = samples.get(r, ())
            try:
                if _series(e, series) is None:
                    return None
            except (KeyError, TypeError, ValueError):
                return None
            if e['start_mono_ns'] < ready[r]:
                # Missing an anchor cannot stand in for a zero counter.
                anchor = next((s for s in series if s['mono_ns'] >= ready[r]), None)
                if anchor is None:
                    prefix = _terminal_prefix(e, ready[r]) if validate_tail and not series else None
                    if not prefix:
                        raw[r] = None
                        continue
        # Without an anchor or prefix the exact lower counters are zero.
        # Keep the nonnegative check even when no subtraction is needed.
        if anchor is None and prefix is None:
            row = raw[r] = {}
            for c in e['channels']:
                credit, data = c['wait_credit_spins'], c['wait_data_spins']
                if credit < 0 or data < 0:
                    return None
                row[c['id']] = credit - 0, data - 0
            continue
        prior = {x['id']: x for x in anchor['channels']} if anchor else {}
        raw[r] = {}
        for c in e['channels']:
            cid = c['id']
            p = prior.get(cid)
            if anchor and (not p or any(c[k] != p.get(k) for k in ('ring_prev','ring_next'))):
                return None
            counters = []
            for key, direction, side in (('wait_credit_spins', 'send', 'credit'),
                                         ('wait_data_spins', 'recv', 'data')):
                a, b = (p.get(key) if p else 0), c[key]
                if prefix is not None:
                    a = prefix[cid].get('wait_cut_' + side)
                    if prefix[cid].get('wait_cut_' + direction + '_pending') is not True:
                        inactive.add((r, cid, direction))
                elif validate_tail and p and p[direction + '_count'] >= c[direction + '_count']:
                    # A delayed write-back of a completed primitive can
                    # change the counter without new work in this phase.
                    inactive.add((r, cid, direction))
                if type(a) is not int or a < 0 or a > b:
                    return None
                counters.append(b - a)
            raw[r][cid] = counters
    valid = [row for row in raw.values() if row is not None]
    if len(valid) * 2 <= len(states):
        return ()
    volume = sum(c + d for row in valid for c, d in row.values())
    if not volume:
        return ()
    bg = {cid: (median(row[cid][0] for row in valid), median(row[cid][1] for row in valid))
          for cid in valid[0]}
    if paired_bounds is not None:
        full = {r: {c['id']: c for c in e['channels']} for r, e in states.items()}
    hits, excess = Counter(), Counter()
    for r, e in states.items():
        for c in e['channels']:
            p, n, i = raw[c['ring_prev']], raw[c['ring_next']], c['id']
            usable = (p is not None and n is not None and
                      (c['ring_prev'], i, 'send') not in inactive and
                      (c['ring_next'], i, 'recv') not in inactive)
            if paired_bounds is not None:
                # A missing prefix does not constitute an idle competitor.
                # Its whole-call count bounds any unobserved part above.
                lo, hi = paired_bounds.get(r, (0, 0))
                if usable:
                    value = min(p[i][0], n[i][1])
                    lo += value
                else:
                    value = min(full[c['ring_prev']][i]['wait_credit_spins'],
                                full[c['ring_next']][i]['wait_data_spins'])
                paired_bounds[r] = lo, hi + value
            if not usable:
                continue
            paired = min(p[i][0] - bg[i][0], n[i][1] - bg[i][1])
            if paired > 0:
                hits[r] += 1
                excess[r] += paired
    if (all_member_excess is not None and ready is not None and validate_tail
            and not inactive and len(valid) == len(states)):
        all_member_excess.update({r: excess[r] for r in hits if 2 * hits[r] > len(bg)})
    sufficient = {r for r in hits if excess[r] * len(valid) / volume >= threshold}
    direct = {r for r in sufficient if 2 * hits[r] > len(bg)}
    if not direct or complement is None:
        return tuple(sorted(direct))
    # An adjacent stall can mask one of the two observations. Only
    # already established bilateral sources can explain that missing
    # direction. Do not bootstrap one weak member from another.
    for r in sufficient - direct:
        if r not in complement['eligible']:
            continue
        proof = _independent_flanks(r, states[r]['channels'], raw, bg, inactive, direct)
        if proof:
            complement['verified'][r] = proof
    return tuple(sorted(direct | set(complement['verified'])))


def _independent_flanks(rank, channels, raw, bg, inactive, direct):
    """Separate directional majorities on different channel permutations.

    A paired witness from two unaffected neighbors is mandatory. Both
    directions must have a strict majority over ALL channels. A one-sided
    witness counts only on its measured side and only when an independently
    proved neighbor masks the opposite edge. Missing telemetry is not a
    topology change. The caller has already checked the paired excess.
    """
    if (not channels or not direct or rank in direct or len(channels) != len(bg)
            or {c['id'] for c in channels} != set(bg)):
        return
    paired = credit = data = 0
    for c in channels:
        left, right, i = c['ring_prev'], c['ring_next'], c['id']
        if (len({rank, left, right}) != 3 or not raw.get(left) or not raw.get(right)
                or i not in raw[left] or i not in raw[right]
                or (left, i, 'send') in inactive or (right, i, 'recv') in inactive):
            continue
        a = left not in direct and raw[left][i][0] > bg[i][0]
        b = right not in direct and raw[right][i][1] > bg[i][1]
        if a and b:
            paired += 1
        elif a and right in direct:
            credit += 1
        elif b and left in direct:
            data += 1
    if paired and 2 * (paired + min(credit, data)) > len(channels):
        return dict(paired=paired, credit_only=credit, data_only=data, channels=len(channels))



def _deficit_cohort(totals, ranks, threshold):
    """Test a separated lower tail against a disjoint strict majority.

    Upper-tail relays and a low-wait cohort can jointly inflate the global
    absolute deviation. Exclude the proposed entire lower tail before
    estimating normal scatter. Tied counts never split a cohort.
    """
    ordered = sorted((totals[r], r) for r in ranks)
    gap, cut = max((ordered[i][0] - ordered[i - 1][0], i)
                   for i in range(1, (len(ordered) + 1) // 2))
    reference = [n for n, _ in ordered[cut:]]
    center = median(reference)
    if gap <= threshold * center:
        return (), center, False
    mad = median(abs(n - center) for n in reference)
    return tuple(r for _, r in ordered[:cut]), center, gap > 3 * mad


def bounded_wait_deficits(states, hosts, late, threshold, *, unresolved=None):
    """Compare own wait counts within matched early participants.

    Two adjacent slow workers need not wait for each other. For a contiguous
    segment, require inward credit pressure on the left and inward data
    pressure on the right. Every named member must also have an independent
    deficit in its *own* waits at equal work. The deficit alone never votes.
    """
    peers = defaultdict(list)
    for rank in states.keys() - set(late):
        peers[hosts[rank]].append(rank)
    rows = {r: {c['id']: c for c in e['channels']} for r, e in states.items()}
    votes, possible = Counter(), Counter()
    for cid in rows[0]:
        channels = {r: row[cid] for r, row in rows.items()}
        totals = {r: c['wait_credit_spins'] + c['wait_data_spins']
                  for r, c in channels.items()}
        quiet, reference, uncertain = set(), {}, set()
        for ranks in peers.values():
            if len(ranks) < 3:
                continue
            work = {(channels[r].get('send_count'), channels[r].get('recv_count')) for r in ranks}
            if len(work) != 1 or any(type(n) is not int or n <= 0 for n in next(iter(work))):
                continue
            low, center, separated = _deficit_cohort(totals, ranks, threshold)
            quiet.update(low)
            reference.update((r, center) for r in low)
            if not separated:
                uncertain.update(low)
        # The caller has verified a single cycle for each channel. An
        # internal rank has no direct external witness, so do not extend
        # the endpoint evidence to any unwitnessed interior members.
        for r in quiet:
            left = channels[r]['ring_prev']
            if left in quiet:
                continue
            right = channels[r]['ring_next']
            endpoints = [r]
            if right in quiet:
                endpoints.append(right)
                right = channels[right]['ring_next']
            if right in quiet or left == right or not totals[left] or not totals[right]:
                continue
            if (channels[left]['wait_credit_spins'] >= threshold * reference[r] > 0
                    and channels[right]['wait_data_spins'] >= threshold * reference[endpoints[-1]] > 0):
                possible.update(endpoints)
                if uncertain.isdisjoint(endpoints):
                    votes.update(endpoints)
    verified = {r: votes[r] for r in sorted(votes) if 2 * votes[r] > len(rows[0])}
    if unresolved is not None:
        unresolved.update(r for r in possible if r not in verified and 2 * possible[r] > len(rows[0]))
    return verified


class ServiceProof:
    """Independent, bounded proof for sustained sub-threshold service stalls.

    Candidate votes never count here. Compare the lower bound on
    post-ready service with a healthy upper bound on that same interval.
    Neither host order nor a slow terminal poll establishes progress:
    require fresh reciprocal pressure as well.
    """

    def __init__(self):
        self.samples = deque(maxlen=31)
        self.anchors = deque(maxlen=3)
        self.run = None

    def observe(self, states, hosts, previous, base, op, cfg, shortest, owners,
                reference, transition, snapshots, clocks, pressure=None):
        if not reference or not transition or reference[0] != op or transition[0] != op:
            return
        if __package__:
            from .async_input import interval
        else:
            from async_input import interval

        # Reject queued, overlapped and incomplete boundaries. In particular
        # a late first poll is never evidence of an earlier ready input.
        stamp = states[0]['mono_ns']
        starts, finishes, observed = {}, {}, {}
        latest, earliest = {}, {}
        for r, e in states.items():
            mark = interval(e)
            if not mark or mark[0] or mark[2]:
                return
            h = hosts[r]
            a, b = e['start_mono_ns'], previous[r][1]
            starts[h] = min(a, starts.get(h, a))
            finishes[h] = max(b, finishes.get(h, b))
            if owners:
                observed[r] = previous[r][0], max(b, mark[3])
            else:
                latest[h] = max(a, latest.get(h, a))
                end = e['mono_ns']
                earliest[h] = min(end, earliest.get(h, end))
        if any(finishes[h] >= start for h, start in starts.items()):
            return
        if not owners:
            # No common service before the last submission or after the
            # first completion. Each host alone gives an upper bound.
            # Intersect durations, never timestamps from different hosts.
            upper = min(earliest[h] - latest[h] for h in latest)
            if upper <= 0:
                return
            self.samples.append((stamp, upper / 1e6))
            self.anchors.append((reference, transition))
            return
        if len(owners) != 1:
            return
        window = cfg.baseline_s * 1e9
        if pressure:
            peak, anchors, totals = pressure
            edges = ()
            ref = base
        else:
            if len(self.anchors) < self.anchors.maxlen:
                return
            anchors, edges = zip(*self.anchors)
            samples = [x for t, x in self.samples if 0 < stamp - t <= window]
            if len(samples) < max(3, min(self.samples.maxlen, cfg.baseline_rounds)):
                return
            ref = median(samples)
            if ref <= 0 or shortest <= ref * (1 + cfg.slow_threshold):
                return
        if any(seq >= op or not 0 < stamp - group[0][1] <= window
               or group.keys() != states.keys()
               or any(group[r][2] != hosts[r] for r in states)
               for seq, group in anchors):
            return
        admission = release_cohort(states, previous, hosts, anchors, base, edges)
        if not admission or admission[0]:
            return
        detail = admission[1]
        # A new episode must agree with the prior release cadence. A
        # competing explanation must not be promoted by a majority vote.
        if (detail['release_common_ms'] > detail['release_reference_ms'][1] + base
                or independent_idle(states, previous, base)):
            return
        bounds = {} if pressure else None
        suffix = _service_suffix(states, hosts, observed, anchors, snapshots,
                                 clocks, ref, owners, cfg, pressure_bounds=bounds)
        if not suffix:
            return
        factor = 1 + cfg.slow_threshold
        if pressure:
            # Compare the owner's post-ready lower bound against whole-call
            # upper bounds, including competitors whose prefix was not read.
            owner, = owners
            other = max(x for i, x in enumerate(totals) if i != owner)
            gate = factor * max(peak, other)
            if not other or len(bounds) != len(states) or bounds[owner][0] <= gate:
                return
            detail.update(service_reference='paired_wait', paired_tail_spins=bounds[owner][0],
                          competing_spins_bound=other, historical_paired_peak=peak,
                          service_threshold_spins=gate, anchor_ops=[i for i, _ in anchors])
        else:
            detail.update(service_reference='median_common_upper', fresh_reference_ms=ref,
                          service_threshold_ms=ref * factor)
        layout = (states[0]['comm_hash'], _layout_key(states, hosts), owners, detail['service_reference'])
        prev = self.run
        linked = (prev and op == prev[1] + 1 and layout == prev[0]
                  and 0 < stamp - prev[2] <= vote_horizon_ns(cfg)
                  and all(prev[3][r] == previous[r] for r in states))
        needed = max(3, cfg.repeats)
        proofs = prev[4] if linked else deque(maxlen=needed)
        first = len(proofs) < needed
        proofs.append((op, suffix[3] / 1e6))
        self.run = (layout, op, stamp, {r: (e['start_mono_ns'], e['mono_ns'])
                                       for r, e in states.items()}, proofs)
        if len(proofs) < needed:
            return
        return dict(kind='S2', group='ring-service', roots=list(owners),
                    communication_roots=list(owners), compute_roots=[],
                    method='sustained_ring_service', evidence_scope='post_ready_service',
                    admission_reference='previous_completion', service_confirmed=True,
                    min_post_ready_service_ms=proofs[-1][1], t_base_ms=base,
                    t_min_ms=min(e['duration_ns'] for e in states.values()) / 1e6,
                    t_max_ms=max(e['duration_ns'] for e in states.values()) / 1e6,
                    detections=len(proofs), supporting_ops=[p[0] for p in proofs],
                    confirmed_prior_ops=[p[0] for p in proofs if first and p[0] != op], **detail)


class ServiceSignal:
    """Retain independent service evidence across whole-call window changes.

    Faster members are less affected by entry skew. Learn the shortest
    fresh service time on healthy calls separately. A candidate never
    votes for a root. A separate proof requires live post-ready pressure
    on every credited operation.
    """
    def __init__(self):
        self.history = deque(maxlen=31)
        self.ops = deque(maxlen=16)
        self.count = 0
        self.last = None

    def observe(self, states, hosts, previous, base, op, cfg, *, reference=None,
                transition=None, snapshots=None, clocks=None, allow_proof=False, pressure=None):
        residuals = _local_residuals(states, hosts, previous)
        if not residuals or min(residuals.values()) <= 0:
            return
        if any(e.get('_terminal_conflict') or e.get('_phase_capacity_lost')
               or e.get('coverage') in ('completion_only', 'plan_completion_only')
               or e.get('event') != 'complete' or not e.get('wait_probe')
               or e.get('n_channels') != len(e.get('channels', ()))
               or e.get('op_count') != op or e.get('rank') != r
               or e.get('world_size') != len(states) for r, e in states.items()):
            return
        shortest = min(residuals.values()) / 1e6
        longest = max(e['duration_ns'] for e in states.values()) / 1e6
        proof = None
        if allow_proof and cfg.ring_wait_phases and cfg.rolling_baseline:
            proof = getattr(self, 'proof', None)
            if proof is None:
                self.proof = proof = ServiceProof()
        if longest <= base:
            self.history.append(shortest)
            if proof is not None:
                proof.observe(states, hosts, previous, base, op, cfg, shortest, (),
                              reference, transition, snapshots, clocks)
            return
        # The ordinary service voter takes over only when the shortest
        # duration exceeds the gate. While ranks straddle it, a slow last
        # completion must not break a run of independent post-ready counts.
        # Keep duration-only candidates confined to the original range.
        gate = base * (1 + cfg.slow_threshold)
        if shortest <= base or shortest > gate or longest >= cfg.hang_s * 1e3:
            return
        ref = median(self.history) if self.history else None
        candidate = (longest <= gate
                     and len(self.history) >= min(self.history.maxlen, max(2, cfg.baseline_rounds))
                     and shortest > ref * (1 + cfg.slow_threshold))
        if not candidate and not (pressure and proof):
            return
        try:
            # A candidate still needs a single valid, reciprocal ring on
            # every channel. Avoid the graph walk for ordinary operations.
            if __package__:
                from .ring_wait import graph_wait_scores
            else:
                from ring_wait import graph_wait_scores
            if graph_wait_scores(states)['scores'] is None:
                return
            owners = paired_pressure(states, cfg.ring_wait_gap)
        except (KeyError, TypeError, ValueError):
            return
        if not owners:
            return
        if proof is not None:
            decision = proof.observe(states, hosts, previous, base, op, cfg, shortest,
                                     owners, reference, transition, snapshots, clocks,
                                     pressure=pressure)
            if decision:
                return decision
        if not candidate:
            return
        stamp = states[0]['mono_ns']
        if (not self.last or op != self.last[0] + 1 or owners != self.last[1]
                or not 0 < stamp - self.last[2] <= vote_horizon_ns(cfg)):
            self.count = 0
            self.ops.clear()
        self.count += 1
        self.ops.append(op)
        self.last = op, owners, stamp
        if self.count == max(2, cfg.repeats):
            return dict(kind='detected', roots=[], group='ring-service',
                        evidence_scope='repeated_directional_wait', communication_candidates=list(owners),
                        supporting_ops=list(self.ops), detections=self.count, t_base_ms=base,
                        min_fresh_service_ms=shortest, fresh_reference_ms=ref, t_max_ms=longest,
                        reason='repeated bilateral wait below the whole-call alarm threshold')


def _joint_ready(states, hosts, previous, anchors, clocks, *, admission_only=False):
    """Upper bound on last admission in each local clock, in O(anchors*ranks).

    A historical AllReduce supplies one release interval [a_h,b_h] per host.
    To translate a current event t_j to host h, use b_h + (t_j - a_j)
    plus both drift margins. The largest two t_j - a_j + margin_j per
    anchor suffice to cover every other host without a quadratic matrix.
    Intersect those bounds with the ordinary rank-zero projection. A loose
    bound can withhold an admission verdict, never invent a tighter one.
    """
    proof = entry_bounds(states, hosts, previous, anchors, (), clocks)
    if not proof:
        return
    launch = {}
    for r, e in states.items():
        h = hosts[r]
        launch[h] = max(launch.get(h, 0), e['start_mono_ns'], previous[r][1])
    if len(launch) == 1:
        # entry_bounds already used the latest local entry and predecessor.
        return proof[1]
    frontier = dict(proof[1])
    for seq, group in anchors:
        local = {}
        if group.keys() != states.keys():
            return
        for r, (start, end, h) in group.items():
            if (h != hosts[r] or seq >= states[r]['op_count']
                    or not 0 <= start < end <= states[r]['start_mono_ns']):
                return
            d = ClockBounds.DRIFT_DIVISOR
            # Submission spread compares two launch instants. For a service
            # suffix the bound must also cover drift through completion.
            until = states[r]['start_mono_ns' if admission_only else 'mono_ns']
            pad = (until - start + d - 1) // d
            a, b, m = local.get(h, (start, end, 0))
            local[h] = max(a, start), min(b, end), max(m, pad)
        first = second = None
        for h, (a, b, margin) in local.items():
            if b < a:
                return
            offer = launch[h] - a + margin
            if first is None or offer > first[0]:
                second, first = first, (offer, h)
            elif second is None or offer > second[0]:
                second = offer, h
        for r, h in hosts.items():
            if r not in frontier:
                continue
            _, b, margin = local[h]
            remote = (second if first[1] == h else first)[0]
            frontier[r] = min(frontier[r], max(launch[h], b + margin + remote))
    return frontier


def _separated_launch(states, hosts, previous, anchors, limit_ms):
    """Prove fresh separation even when a whole host arrives together.

    For one completed rendezvous per anchor its instant is between each
    participant's submission and completion. Project current starts into
    that coordinate, accounting for local drift and any inherited wait.
    A lower bound may veto exclusivity but cannot identify a late rank.
    """
    if not limit_ms or not previous or previous.keys() != states.keys():
        return False
    limit = limit_ms * 1e6
    for seq, group in anchors:
        if group.keys() != states.keys():
            continue
        bounds = {}
        for r, (start, end, h) in group.items():
            now = states[r]['start_mono_ns']
            if h != hosts.get(r) or not 0 <= start < end <= now or seq >= states[r]['op_count']:
                return False
            d = ClockBounds.DRIFT_DIVISOR
            pad = (now - start + d - 1) // d
            a, b, m = bounds.get(h, (start, end, 0))
            bounds[h] = max(a, start), min(b, end), max(m, pad)
        if any(b < a for a, b, _ in bounds.values()):
            continue
        earliest, latest = float('inf'), -float('inf')
        for r, event in states.items():
            now, done = event['start_mono_ns'], previous[r][1]
            if type(done) is not int:
                return False
            a, b, m = bounds[hosts[r]]
            if done <= now:
                earliest = min(earliest, now - a + m)
            if now - done > limit:
                latest = max(latest, now - b - m)
        if latest - earliest > limit:
            return True
    return False


def _service_suffix(states, hosts, previous, anchors, snapshots, clocks, base, senders, cfg,
                    complementary=None, pressure_bounds=None):
    """Check the same complete directed work and post-admission increments on both paths."""
    if not previous or previous.keys() != states.keys() or not senders or len(anchors) < 2:
        return
    snapshots = snapshots or {}
    alarm = base * (1 + cfg.slow_threshold) * 1e6
    # graph_wait_scores has already checked each channel is a cycle.
    edges = {r: {c['id']: c for c in e['channels']} for r, e in states.items()}
    members = defaultdict(list)
    for r, e in states.items():
        members[hosts[r]].append(r)
        series = snapshots.get(r, ())
        if (e.get('_phase_capacity_lost') or not _valid_ring_marks(e, series)
                or any(s.get('_phase_capacity_lost') or s.get('_terminal_conflict')
                       or s.get('reduction_op') != e.get('reduction_op') for s in series)):
            return
        for cid, c in edges[r].items():
            peer = edges[c['ring_next']][cid]
            n = c.get('send_count')
            if (type(n) is not int or n <= 0 or peer.get('ring_prev') != r
                    or type(peer.get('recv_count')) is not int or n != peer['recv_count']):
                return
    whole = None
    if complementary is not None:
        whole = dict(eligible=complementary['eligible'], verified={})
    if (not admission_envelope(anchors, hosts, base, cfg)
            or paired_pressure(states, cfg.ring_wait_gap, complement=whole) != senders):
        return
    ready = _joint_ready(states, hosts, previous, anchors, clocks)
    if not ready:
        return
    local_span = 0
    drained = True
    for group in members.values():
        starts = [states[r]['start_mono_ns'] for r in group]
        local_span = max(local_span, max(starts) - min(starts))
        # A coincident boundary is not an interval in which *all* the
        # local participants were idle. A back-to-back call can hide
        # a prior producer gap behind its early completion.
        drained &= max(previous[r][1] for r in group) < min(starts)
    tail = min(e['mono_ns'] - ready[r] for r, e in states.items())
    # A count proof requires a positive common interval and independently
    # tests the configured multiplier in spins. A time proof tests it here.
    if (tail <= (alarm if pressure_bounds is None else 0)
            or paired_pressure(states, cfg.ring_wait_gap, snapshots, ready, validate_tail=True,
                               paired_bounds=pressure_bounds, complement=complementary) != senders):
        return
    return ready, local_span, drained, tail


def _shared_owner(states, hosts, previous, anchors, snapshots, clocks, base, senders, cfg, detail):
    """Two non-overlapping intervals, one owner. Missing evidence vetoes the proof."""
    if __package__:
        from .async_input import interval
    else:
        from async_input import interval
    if detail['release_excess_ms'] <= base * (1 + cfg.slow_threshold):
        return
    observed = {}
    for r, e in states.items():
        mark = interval(e)
        if not mark:
            return
        observed[r] = previous[r][0], max(previous[r][1], mark[3])
    # Move each local lower boundary for counting waits to the last
    # possible ready time before deriving a common service frontier.
    suffix = _service_suffix(states, hosts, observed, anchors, snapshots, clocks,
                             base, senders, cfg)
    if suffix:
        return dict(detail, min_post_admission_service_ms=suffix[3] / 1e6)


def _bounded_queued_readiness(states, hosts, previous, anchors, snapshots, clocks, base, senders, cfg):
    """Can admission and queued work together explain the service asymmetry?

    For each member the ready instant lies between submission and the
    conservative common frontier, including the preceding completion.
    Require even the longest such interval to fit within healthy service,
    and independent bilateral pressure strictly beyond that frontier.
    """
    if not clocks or not snapshots or not anchors or not previous:
        return
    # Drained calls already have an independent admission history.
    # This proof is limited to a real, measured queued prefix.
    if not any(previous[r][1] > e['start_mono_ns'] for r, e in states.items()):
        return
    if any(b - a > base * (1 + cfg.slow_threshold) * 1e6 for a, b in previous.values()):
        return
    suffix = _service_suffix(states, hosts, previous, anchors, snapshots, clocks, base, senders, cfg)
    if not suffix:
        return
    ready, _, _, tail = suffix
    exposure = max(ready[r] - e['start_mono_ns'] for r, e in states.items())
    recent = _recent_service(anchors, states, states[0]['op_count'])
    limit = min(base, recent or base, base * cfg.slow_threshold)
    if 0 <= exposure <= limit * 1e6:
        return dict(readiness_upper_ms=exposure / 1e6, readiness_limit_ms=limit,
                    min_post_admission_service_ms=tail / 1e6)


def _drained_cut(states, hosts, previous, clocks):
    """Find a cut after all previous completions and before every new start.

    An idle interval on one worker may simply reflect its early completion.
    Project both ends, including the predecessor, with the same clock bounds.
    Empty, contradictory or stale time evidence cannot close an episode.
    """
    if not clocks or not states or previous.keys() != states.keys():
        return False
    ranges = {}
    for r, event in states.items():
        done = previous[r][1]
        start = event['start_mono_ns']
        if not 0 <= done < start or not hosts.get(r):
            return False
        h = hosts[r]
        earliest, last, first, latest = ranges.get(h, (done, done, start, start))
        ranges[h] = min(earliest, done), max(last, done), min(first, start), max(latest, start)
    lower, upper = [], []
    for host, (left, last, first, right) in ranges.items():
        bounds = clocks.offset(host, left, right)
        if not bounds or bounds[0] > bounds[1]:
            return False
        lower.append(first + bounds[0])
        upper.append(last + bounds[1])
    return max(upper) < min(lower)


def _layout_key(states, hosts):
    """Identity of *completed* work only, excluding progress and wait samples.

    The validated next hop determines its reciprocal incoming edge. Count
    only terminal work: snapshots can advance arbitrarily within a call.
    """
    return tuple((r, hosts.get(r), tuple(sorted(
        (c['id'], c['ring_next'], c.get('send_count'), c.get('recv_count'))
        for c in states[r]['channels']))) for r in sorted(states))


class RoleRun:
    """Strong, bilateral evidence uses independent operations, not poll count."""
    def __init__(self):
        self.last = None
        self.count = 0
        self.ops = deque(maxlen=16)
        self.witness = None
        self.edge = None
        self.component = self.input_overlap = None
        self.pending_roles = None

    def check_edges(self, row, states, hosts, previous, anchors, snapshots, clocks, cfg, history=()):
        if row.get('admission_reference') == 'previous_completion':
            if row.get('compute_candidates'):
                self._check_edges(row, states, hosts, previous, anchors, snapshots, clocks, cfg,
                                  history=history)
            return
        self._check_edges(row, states, hosts, previous, anchors, snapshots, clocks, cfg, history=history)
        if (row.get('kind') in ('S2', 'undetermined') and hosts and len(set(hosts.values())) > 1
                and _separated_launch(states, hosts, previous, anchors,
                                      admission_envelope(anchors, hosts, row['t_base_ms'], cfg))):
            row['entry_separation_observed'] = True
            if row['kind'] == 'S2':
                candidates = row.pop('communication_roots', [])
                row.pop('compute_roots', None)
                row.update(kind='undetermined', roots=[], communication_candidates=candidates,
                           reason='independent launch separation remains unresolved')
        self._service_component(row, states, hosts, previous, anchors, snapshots, clocks, cfg)

    def _service_component(self, row, states, hosts, previous, anchors, snapshots, clocks, cfg):
        """Separate a proved service owner from unresolved admission.

        Own idle time and completion spread include inherited phase offsets.
        Neither establishes an independent input stall.  Require live bilateral
        pressure after *all* ranks could start. Only a separate bound on
        submission spread can establish a service-only verdict for this call.
        """
        # A previously observed input delay can be hidden by precisely
        # compensating early completion. Keep that ambiguity while the same
        # producer continues to have a separated fresh gap in adjacent calls.
        previous_input, self.input_overlap = self.input_overlap, None
        op = row['op_count']
        stamp = states[0]['mono_ns']
        active = set(row.get('compute_roots') or row.get('compute_candidates') or ())
        if (previous_input and previous_input[0] == op - 1
                and 0 < stamp - previous_input[1] <= vote_horizon_ns(cfg)):
            active.update(previous_input[2].intersection(row.get('local_entry_outliers', ())))
        if active:
            self.input_overlap = op, stamp, active
        prior, self.component = self.component, None
        # A tentative mixed observation is eligible to confirm a service
        # *component*, but must never supply a vote for pure service.
        mixed = (row.get('kind') in ('detected', 'undetermined') and row.get('compute_candidates')
                 and row.get('evidence_scope') == 'after_admission')
        if ((row.get('kind') != 'undetermined' and not mixed) or row.get('roots')
                or row.get('evidence_scope') == 'ordered_subset'
                or not hosts or len(set(hosts.values())) < 2 or len(anchors) < 2
                or not previous or previous.keys() != states.keys()):
            return
        senders = tuple(row.get('communication_candidates', ()))
        if not senders or set(senders).intersection(row.get('compute_candidates', ())):
            return
        base = row['t_base_ms']
        if row['min_fresh_service_ms'] <= base * (1 + cfg.slow_threshold):
            return
        proof = _service_suffix(states, hosts, previous, anchors, snapshots, clocks,
                                base, senders, cfg)
        if not proof:
            return
        ready, local_span, drained, tail = proof
        key = senders, _layout_key(states, hosts)
        if prior and len(prior) in (6, 7) and (prior[0] == key and prior[1] == op - 1
                      and 0 < stamp - prior[2] <= vote_horizon_ns(cfg)):
            n, ops, eligible = prior[3] + 1, prior[4], prior[5]
            established = len(prior) == 7 and prior[6]
        else:
            n, ops, eligible, established = 1, deque(maxlen=16), 0, False
        ops.append(op)
        # The original service-only stream is the contiguous suffix since
        # the last tentative mixed call. Reuse the same validated samples
        # and bounded identifiers, never merge votes across that boundary.
        eligible = 0 if mixed else eligible + 1
        self.component = key, op, stamp, n, ops, eligible, established
        target = max(3, cfg.repeats)
        launch = _joint_ready(states, hosts, previous, anchors, clocks, admission_only=True) if drained else ready
        if not launch:
            self.component = None
            return
        exposure = max(launch[r] - e['start_mono_ns'] for r, e in states.items())
        recent = _recent_service(anchors, states, op)
        local_limit = min(base, recent or base)
        # Pending operations may be corroborated later only if they
        # independently passed both the admission and service tests.
        aligned = (not mixed and drained and not active and not row.get('edge_observations')
                   and not row.get('entry_separation_observed')
                   and local_span <= local_limit * 1e6
                   and exposure <= base * cfg.slow_threshold * 1e6)
        if n < target:
            if aligned:
                row.update(service_scope='after_admission', service_detections=n,
                           service_supporting_ops=list(ops), admission_status='bounded',
                           submission_spread_upper_ms=exposure / 1e6,
                           local_submission_span_ms=local_span / 1e6,
                           admission_bound_ms=local_limit, min_post_admission_service_ms=tail / 1e6)
            return
        row.update(service_confirmed=True, service_scope='after_admission',
                   service_detections=n, service_supporting_ops=list(ops),
                   min_post_admission_service_ms=tail / 1e6,
                   submission_spread_upper_ms=exposure / 1e6,
                   local_submission_span_ms=local_span / 1e6,
                   communication_roots=list(senders), admission_status='unresolved')
        # An empty list of late nominees is NOT evidence of aligned entry.
        # Prove an upper bound for the current call. A producer waiting
        # alone after the previous call cannot be hidden behind this test.
        # The service and admission questions have different lifetimes.
        # Retain a first new entry observation inside an already certified
        # service run. It must not create a second cause or a pure verdict.
        if mixed:
            if (established and not row.get('provisional') and
                    row.get('edge_observations', 0) <= 1):
                if row.get('detections') == 1:
                    row['admission_status'] = 'observed_once'
                elif (not row.get('edge_observations') and row.get('detections') == 0
                      and row.get('entry_gap_lower_ms') is not None
                      and row['entry_gap_lower_ms'] <= row['admission_limit_ms']):
                    # Even a separated cohort needs a lower bound outside
                    # the normal envelope before it can nominate a cause.
                    row['admission_status'] = 'unproved_excess'
            return
        if (not drained or row.get('edge_observations') or row.get('entry_separation_observed')
                or local_span > local_limit * 1e6 or exposure > base * cfg.slow_threshold * 1e6):
            return
        if eligible < target or active:
            # No votes across a change of service owner, topology or gap.
            # An earlier input's ambiguity can be retired only by a new
            # globally drained and tightly aligned call. This certifies
            # just THIS admission, never the preceding mixed operations.
            if (not established or row.get('compute_candidates') or
                    exposure > local_limit * 1e6 or
                    not _drained_cut(states, hosts, previous, clocks)):
                return
            self.input_overlap = None
            row.update(admission_proof='fresh_drained_cut', admission_bound_ms=local_limit,
                       prior_service_established=True, admission_supporting_ops=[op],
                       detection_scope='post_admission_service')
            # 'detections' is the number of independent communication
            # observations. This admission proof applies to this call only.
        self.component = key, op, stamp, n, ops, eligible, True
        for name in ('reason', 'compute_candidates', 'communication_candidates',
                     'local_entry_outliers'):
            row.pop(name, None)
        row.update(kind='S2', evidence_scope='bounded_joint_admission',
                   admission_status='bounded', roots=list(senders), compute_roots=[],
                   detections=n if row.get('admission_proof') else eligible,
                   supporting_ops=list(ops) if row.get('admission_proof') else list(ops)[-eligible:])

    def confirmed_history(self, row, hosts, cfg, earlier=None):
        """Describe only pending calls with their own two phase proofs.

        A supporting operation can agree on one role without showing the
        other. Remember a bounded suffix *after* arbitration, never promote
        an inferred gap or re-emit an alert. A different signature, clock
        epoch, owner or evidence path terminates the suffix.
        """
        prior, self.pending_roles = getattr(self, 'pending_roles', None), {}
        if not isinstance(prior, dict):
            prior = {}  # An older checkpoint cannot supply per-path history.
        method = row.get('method')
        split = method in ('ring_split_phases', 'ring_phase_candidate')
        if (not split and method != 'paired_ring_roles') or row.get('provisional') or not hosts:
            return row
        op, kind = row['op_count'], row['kind']
        scope = row.get('evidence_scope')
        # Only calls independently clear of an admission anomaly may
        # confirm pure service. A service component alone is insufficient.
        if (not split and not row.get('compute_roots') and not row.get('compute_candidates')
                and not row.get('entry_separation_observed') and not row.get('edge_observations')
                and not row.get('phase_witness') and not row.get('admission_proof')
                and not row.get('late_entry_ranks') and row.get('operation_profile')):
            bounded = (row.get('admission_status') == 'bounded'
                       and row.get('service_scope') == 'after_admission')
            if ((bounded and ((kind == 'undetermined' and not row.get('roots'))
                              or (kind == 'S2' and scope in ('bounded_joint_admission', 'release_relative'))))
                    or (not bounded and scope == 'whole_call'
                        and ((kind == 'detected' and not row.get('roots')) or kind == 'S2'))):
                path = ('release_relative' if scope == 'release_relative' else
                        'bounded_joint_admission' if bounded else scope)
                send = tuple(row.get('communication_roots') or row.get('communication_candidates') or ())
                count = row.get('service_detections' if bounded else 'detections')
                support = row.get('service_supporting_ops' if bounded else 'supporting_ops')
                target = max(3, cfg.repeats)
                if (send and count and count <= target and support
                        and support[-1] == op and len(support) == min(count, self.ops.maxlen)):
                    key = (row['comm_hash'], row['operation_profile'], send, tuple(sorted(hosts.items())))
                    # The first operation may satisfy both admission
                    # proofs. Remember its own release-relative witness
                    # after arbitration, never a vote copied from the
                    # ordinary path. The next operation still has to
                    # validate adjacency, topology and the same owners.
                    seed = getattr(self, 'release_seed', None)
                    if (bounded and path == 'bounded_joint_admission'
                            and kind == 'undetermined' and count == 1
                            and not earlier and seed and seed[:3] == (key[0], op, send)):
                        self.pending_roles['release_relative'] = (
                            key, op, 1, deque([op], maxlen=self.ops.maxlen - 1))
                        row['release_witness'] = seed[3]
                    prev = prior.get(path)
                    if prev and prev[:3] == (key, op - 1, count - 1):
                        ops = prev[3]
                    else:
                        ops = deque(maxlen=self.ops.maxlen - 1)
                    if kind == 'S2':
                        if (ops and count == target and set(row['roots']) == set(send)
                                and list(ops) == support[-len(ops)-1:-1]
                                and (not earlier or earlier['op_count'] not in ops)):
                            row['confirmed_prior_ops'] = list(ops)
                    elif count < target:
                        ops.append(op)
                        self.pending_roles[path] = key, op, count, ops
                return row
        # A single call can independently satisfy both tests. Keep two
        # separate suffixes. Never add their vote counts or join paths.
        scopes = {}
        if kind == 'S3':
            producers, senders = row['compute_roots'], row['communication_roots']
            scopes[scope] = row.get('detections')
        elif kind in ('detected', 'undetermined') and not row.get('roots'):
            producers, senders = row.get('compute_candidates'), row.get('communication_candidates')
            if row.get('entry_scope') == 'direct_ring_dependency':
                scopes['direct_ring_dependency'] = row.get('edge_observations')
            if (kind == 'detected' and scope == 'after_admission' and self.component
                    and self.component[1] == op):
                scopes[scope] = row.get('detections')
        else:
            return row
        if not producers or not senders:
            return row
        target = max(3, cfg.repeats)
        for path, count in scopes.items():
            if path not in ('direct_ring_dependency', 'after_admission') or not count or count > target:
                continue
            if split or (kind == 'detected' and path == 'direct_ring_dependency'):
                if (not self.edge or self.edge[1] != op or self.edge[3] != count
                        or self.edge[0][:2] != (tuple(producers), tuple(senders))):
                    continue
                if split and (kind == 'S3') != (method == 'ring_split_phases'):
                    continue
            key = (split, row['comm_hash'], row.get('operation_profile'),
                   tuple(producers), tuple(senders), tuple(sorted(hosts.items())))
            prev = prior.get(path)
            if prev and prev[:3] == (key, op - 1, count - 1):
                ops = prev[3]
            else:
                ops = deque(maxlen=self.ops.maxlen - 1)
            if kind == 'S3':
                support = row.get('supporting_ops', [])
                if (ops and count == target and support and support[-1] == op
                        and list(ops) == support[-len(ops)-1:-1]):
                    confirmed = [i for i in ops if not earlier or i != earlier['op_count']]
                    if confirmed:
                        row['confirmed_prior_ops'] = confirmed
            else:
                ops.append(op)
                self.pending_roles[path] = key, op, count, ops
        return row

    def _check_edges(self, row, states, hosts, previous, anchors, snapshots, clocks, cfg, *, split=None, history=()):
        """Test real incoming Ring edges independently of global launch order.

        A rank can finish the previous operation early and still withhold
        input from a live successor. A per-channel positive Data Wait read
        made before that producer entered is a witness. A final spin count
        or another channel's first progress is not. The service owner must
        still have bilateral pressure after the whole group could enter.
        """
        prior, self.edge = self.edge, None
        snapshots = snapshots or {}
        # Only the global path needs a bound on every pair's launch skew.
        # For a local claim use service time to nominate, then validate on
        # that directed edge. A service verdict alone cannot rule out a
        # concurrent input dependency. Never overwrite a global S3 proof.
        if split is not None:
            producers, limit = split
            nomination = ('direct_data_wait' if row.get('admission_reference') == 'direct_data_wait'
                          else 'calibrated_entry_spread')
        else:
            limit = row['t_base_ms']
            if (row.get('kind') not in ('undetermined', 'detected', 'S2', 'S3')
                    or row.get('evidence_scope') == 'ordered_subset'
                    or not admission_envelope(anchors, hosts, limit, cfg)
                    or row['min_fresh_service_ms'] <= row.get('matched_min_base_ms', row['t_base_ms']) * (1 + cfg.slow_threshold)
                    or any(e.get('_phase_capacity_lost') for e in states.values())):
                return
            producers = independent_idle(states, previous, limit)
            nomination = 'independent_idle'
            if not producers:
                producers = _local_frontier(states, hosts, previous, limit)
                nomination = 'local_submission_gap'
            # Preserve a nomination supported at the longer timescale. A lower
            # threshold can make incidental gaps compete with a real group
            # barrier. With no separated group, check for independent idle
            # against the recent, complete service anchors. This does not
            # change the anomaly gate, global order or the service proof.
            if not producers:
                recent = _recent_service(anchors, states, row['op_count'])
                if recent and recent < limit:
                    producers = independent_idle(states, previous, recent)
                    limit = recent
                    nomination = 'independent_idle_recent'
        senders = tuple(row.get('communication_candidates') or row.get('communication_roots', ()))
        # Shared identity requires two disjoint observations on this
        # very call. Never resolve it from recurrence of the same suspect.
        shared = bool(set(producers).intersection(senders))
        if shared and (len(producers) != 1 or producers != senders or split is not None
                       or row.get('roots') or nomination != 'independent_idle'
                       or row.get('evidence_scope') != 'post_ready_service'):
            return
        if (not producers or not senders or 2 * len(producers) >= len(states)
                or set(row.get('compute_candidates', ())) - set(producers)):
            return
        # Diagnose the global order and the local edge independently.
        # A global confirmation may coexist with a valid local observation,
        # but cannot manufacture that observation or change its owners.
        confirmed = row['kind'] == 'S3'
        if confirmed and (set(row.get('compute_roots', ())) != set(producers)
                          or set(row.get('communication_roots', ())) != set(senders)):
            return
        # Work-equal reciprocal edges only. Full topology has already been
        # checked by graph_wait_scores. Count a channel once, never as an
        # additional operation. No cross-host clock is assumed for an edge.
        channels = {r: {ch['id']: ch for ch in e['channels']} for r, e in states.items()}
        # Exclude partial or mismatched work, including the service edges.
        # Topology consistency alone cannot establish equal transfer counts.
        for r, edges in channels.items():
            if not _valid_ring_marks(states[r], snapshots.get(r, ())):
                return
            for cid, ch in edges.items():
                dst = channels[ch['ring_next']][cid]
                send, recv = ch.get('send_count'), dst.get('recv_count')
                if (type(send) is not int or type(recv) is not int or send <= 0
                        or recv != send or dst['ring_prev'] != r):
                    return
            if any(s.get('reduction_op') != states[r].get('reduction_op')
                   or s.get('_terminal_conflict') or s.get('_phase_capacity_lost')
                   for s in snapshots.get(r, ())):
                return
        evidence = []
        limits = {}
        calibrated = None
        for r in producers:
            start = states[r]['start_mono_ns']
            seen, direct = [], []
            for cid, source in channels[r].items():
                q = source['ring_next']
                if hosts[q] != hosts[r] or q in producers or q in senders:
                    continue
                target = channels[q][cid]
                first = target.get('first_data_wait_observed_mono_ns')
                if (type(first) is not int or not states[q]['start_mono_ns'] <= first < states[q]['mono_ns']
                        or target['wait_data_spins'] <= 0):
                    continue
                # The mark is immutable once observed. A snapshot recording
                # a completed receive before the supplier entered invalidates
                # this entire call. Absent snapshots are not zero counters.
                for sample in snapshots.get(q, ()):
                    edge = next((v for v in sample['channels'] if v['id'] == cid), None)
                    if edge is None:
                        return
                    mark = edge.get('first_data_wait_observed_mono_ns')
                    tick = sample['mono_ns']
                    if ((mark is not None and (type(mark) is not int or mark != first or tick <= first))
                            or (tick > first and (mark is None or not edge.get('wait_data_spins')))
                            or (tick < start and edge.get('recv_count'))):
                        return
                # Both prior operations must be out of the way. The sender
                # cannot have supplied data from a yet unsubmitted operation.
                lead = start - max(previous[r][1], previous[q][1], first)
                if (r, q) not in limits:
                    limits[r, q] = _edge_limit(anchors, r, q, limit, cfg)
                bound = limits[r, q]
                if bound is not None and lead > bound * 1e6:
                    seen.append((cid, q, lead, bound))
                elif bound is not None and lead > 0:
                    direct.append((cid, q, lead))
            if not seen:
                # An unrelated delayed poll can dominate the whole-call
                # average. Require the same isolated proposer, a direct
                # wait beyond both historical launch and service bounds,
                # and independent evidence of service dominance.
                if (not direct or not history or split is not None
                        or row.get('roots') or nomination != 'independent_idle'):
                    return
                if calibrated is None:
                    if __package__:
                        from .phase_reference import reference_envelopes
                    else:
                        from phase_reference import reference_envelopes
                    ref = reference_envelopes(anchors, states, hosts, row['op_count'])
                    recent = _recent_service(anchors, states, row['op_count'])
                    if not ref or not recent:
                        return
                    calibrated = max(ref[0] * (1 + cfg.slow_threshold) / 1e6, ref[1] / 1e6, recent)
                    if independent_idle(states, previous, calibrated) != producers:
                        return
                seen = [(cid, q, lead, calibrated) for cid, q, lead in direct if lead > calibrated * 1e6]
                if not seen:
                    return
            evidence.extend((r, *w) for w in seen)
        if shared:
            # The reciprocal wait above must have started before the
            # producer submitted. Only count new waits after *all*
            # participating streams were independently observed ready.
            if calibrated is not None:
                return
            row.update(kind='S3', roots=list(senders), compute_roots=list(producers),
                       communication_roots=list(senders), service_confirmed=True,
                       data_wait_observers=sorted({w[2] for w in evidence}),
                       min_observed_lead_ms=min(w[3] for w in evidence) / 1e6,
                       entry_scope='direct_ring_dependency', service_scope='post_ready_ring_direction',
                       evidence_scope='disjoint_same_rank_phases', detections=1,
                       supporting_ops=[row['op_count']])
            for field in ('reason', 'communication_candidates', 'compute_candidates',
                          'local_entry_outliers'):
                row.pop(field, None)
            return
        dominance = None
        if split is None:
            bounds = entry_bounds(states, hosts, previous, anchors, (), clocks)
            if not bounds or paired_pressure(states, cfg.ring_wait_gap) != senders:
                return
            owners = paired_pressure(states, cfg.ring_wait_gap, snapshots, bounds[1],
                                     validate_tail=True)
            if owners != senders or calibrated is not None:
                # A competing owner or contradictory counters veto the vote.
                # With complete coverage, a high common wait can dilute the
                # normalized score even for a dominant bilateral excess.
                expected = () if calibrated is None else senders
                if owners != expected or not history:
                    return
                if __package__:
                    from .phase_reference import dominant_service
                else:
                    from phase_reference import dominant_service
                dominance = dominant_service(states, hosts, anchors, history, senders,
                                             snapshots, bounds[1], row, cfg, expected)
                if not dominance:
                    return
                if calibrated is not None:
                    dominance['entry_proof'] = 'comparable_direct_wait'
            if 'matched_min_base_ms' in row:
                # Test the two nominated roles, not the fastest rank in an
                # unrelated phase. Both must have an abnormally long suffix
                # after all participants could enter, including clock error.
                ready = _joint_ready(states, hosts, previous, anchors, clocks)
                if not ready:
                    return
                tail = min(states[r]['mono_ns'] - ready[r] for r in (*producers, *senders)) / 1e6
                if tail <= row['matched_min_base_ms'] * (1 + cfg.slow_threshold):
                    return
                if not confirmed:
                    row['min_role_residual_ms'] = tail
        # Repetition is over distinct adjacent calls with identical
        # independent owners, not different channels of one call.
        op, now = row['op_count'], states[0]['mono_ns']
        key = producers, senders, _layout_key(states, hosts)
        if prior and (prior[0] == key and prior[1] == op - 1
                      and 0 < now - prior[2] <= vote_horizon_ns(cfg)):
            count, ops = prior[3] + 1, prior[4]
        else:
            count, ops = 1, deque(maxlen=16)
        ops.append(op)
        self.edge = key, op, now, count, ops
        if confirmed:
            return  # Keep the original verdict and its evidence unchanged.
        witness = dict(edge_observations=count,
                   data_wait_observers=sorted({w[2] for w in evidence}),
                   data_wait_channels=len(evidence), entry_scope='direct_ring_dependency',
                   local_entry_limit_ms=max(w[4] for w in evidence), entry_nomination=nomination,
                   min_observed_lead_ms=min(w[3] for w in evidence) / 1e6,
                   min_edge_excess_ms=min(w[3] / 1e6 - w[4] for w in evidence))
        if row['kind'] == 'detected' and row.get('compute_candidates'):
            if (row.get('evidence_scope') != 'after_admission'
                    or set(row['compute_candidates']) != set(producers)
                    or set(row.get('communication_candidates', ())) != set(senders)):
                return
            if count < max(3, cfg.repeats):
                row.update(witness)
                return
            # A weaker global nomination cannot erase a completed local
            # proof of those same roles. Never emit this anchor twice.
            self.witness = None
        # A repeated service-only vote is not a repeated edge vote.
        # Mark the competing edge as unresolved until both are established.
        if row['kind'] != 'undetermined':
            row.pop('compute_roots', None)
            row.pop('communication_roots', None)
            row.update(kind='undetermined', roots=[], communication_candidates=list(senders),
                       detections=0, supporting_ops=[],
                       reason='waiting for repeated direct dependency evidence')
        if dominance:
            row.update(dominance)
        row.update(witness, compute_candidates=list(producers))
        if count < max(3, cfg.repeats):
            return
        for k in ('reason', 'compute_candidates', 'communication_candidates', 'local_entry_outliers'):
            row.pop(k, None)
        row.update(kind='S3', evidence_scope='direct_ring_dependency',
                   roots=sorted(producers + senders), compute_roots=list(producers),
                   communication_roots=list(senders), detections=count,
                   supporting_ops=list(ops), service_scope='after_admission')

    def corroborate(self, row, states, hosts, previous, anchors, snapshots, clocks, cfg):
        """Confirm only a previously observed, ordered mixed operation.

        Later calls may have a shifted start frontier because participants
        finished the previous collective at very different times. Recurrent
        producer idle time and new post-admission sink evidence can validate
        the original observation, never make a globally early rank late.
        Keep one small record, no references to samples or live rank state.
        """
        saved, self.witness = self.witness, None
        if not row or row.get('kind') not in ('detected', 'undetermined') or not snapshots:
            return
        if saved or row['kind'] == 'detected':
            layout = _layout_key(states, hosts)
            if saved and layout != getattr(self, 'witness_layout', None):
                saved = None
            self.witness_layout = layout
        op = row['op_count']
        now = states[0]['mono_ns']
        limit = row['admission_limit_ms']
        if row['min_fresh_service_ms'] <= row['t_base_ms'] * (1 + cfg.slow_threshold):
            return
        if (row['kind'] == 'detected' and row['evidence_scope'] == 'after_admission'
                and (row.get('entry_gap_lower_ms') or 0) > limit and row.get('compute_candidates')):
            if (saved and saved[2][-1] == op - 1 and 0 < now - saved[1] <= vote_horizon_ns(cfg)
                    and saved[0]['compute_candidates'] == row['compute_candidates']
                    and saved[0]['communication_candidates'] == row['communication_candidates']):
                # A second directly ordered observation is at least as
                # strong as a later observation with inherited skew.
                saved[2].append(op)
                self.witness = saved
            else:
                self.witness = dict(row), now, deque([op], maxlen=16)
            return
        if not saved or row['kind'] != 'undetermined' or row['evidence_scope'] == 'ordered_subset':
            return
        anchor, tick, ops = saved
        compute = tuple(anchor['compute_candidates'])
        senders = tuple(anchor['communication_candidates'])
        if (op != ops[-1] + 1 or not 0 < now - tick <= vote_horizon_ns(cfg)
                or tuple(row['communication_candidates']) != senders
                or set(row['compute_candidates']) - set(compute)):
            return
        # Translate every rank to time since its own previous completion.
        # Require a unique separated excess cohort over *all* peers. The
        # short service durations must account for that same gap.
        gaps = {r: max(0, e['start_mono_ns'] - previous[r][1]) for r, e in states.items()}
        others = gaps.keys() - set(compute)
        limit = max(anchor['admission_limit_ms'], row.get('launch_envelope_ms') or limit)
        if not others or min(gaps[r] for r in compute) - max(gaps[r] for r in others) <= limit * 1e6:
            return
        # An idle gap can be longer solely because its owner finished
        # *earlier*. If another member also has unexplained idle time,
        # require the original cohort to submit after that member could
        # start. A missing common clock cannot corroborate the old claim.
        rivals = set(row.get('local_entry_outliers', ())) - set(compute)
        if rivals:
            host = hosts.get(compute[0])
            if not host or any(hosts.get(r) != host for r in rivals.union(compute)):
                return
            frontier = max(max(previous[r][1], states[r]['start_mono_ns']) for r in rivals)
            if any(states[r]['start_mono_ns'] - max(previous[r][1], frontier) <= limit * 1e6
                   for r in compute):
                return
        # Compare completion-to-completion intervals, excluding the
        # nominated ranks from their own reference. Every rank must be
        # within one normal service interval of the same reference.
        periods = {r: e['mono_ns'] - previous[r][1] for r, e in states.items()}
        ref = median(periods[r] for r in others)
        tolerance = row['t_base_ms'] * 1e6
        if (any(abs(period - ref) > tolerance for period in periods.values())
                or max(periods[r] for r in compute) - min(periods.values()) > tolerance):
            return
        bounds = entry_bounds(states, hosts, previous, anchors, (), clocks)
        if not bounds or paired_pressure(states, cfg.ring_wait_gap, snapshots, bounds[1]) != senders:
            return
        ops.append(op)
        row.update(compute_candidates=list(compute), corroborates_op=anchor['op_count'])
        if op - anchor["op_count"] + 1 < max(3, cfg.repeats):
            self.witness = anchor, tick, ops
            return
        anchor.pop('compute_candidates')
        anchor.pop('communication_candidates')
        anchor.pop('reason', None)
        anchor.update(kind='S3', roots=sorted(compute + senders),
                      compute_roots=list(compute), communication_roots=list(senders),
                      detections=op - anchor["op_count"] + 1, supporting_ops=list(ops), confirmed_at_op=op,
                      evidence_scope='ordered_entry_with_repeated_local_gaps')
        return anchor

    def _release_vote(self, states, hosts, previous, anchors, snapshots, clocks, base,
                      op, cfg, senders, contenders, residuals):
        """Separate inherited arrival order from fresh work at both boundaries.

        Do not bridge a missing call, a topology change, a conflict or a
        change of owner. No rank gets a communication vote from cadence.
        """
        prior, self.release = getattr(self, 'release', None), None
        self.release_seed = None
        # A completion may carry a bounded counter prefix. The suffix
        # verifier must still certify a post-entry cut and pending work.
        if (not senders or not cfg.rolling_baseline
                or (not snapshots and not any(e['channels'] and
                    'wait_cut_age_ns' in e['channels'][0] for e in states.values()))):
            return
        fresh = release_cohort(states, previous, hosts, anchors, base,
                               getattr(self, 'transitions', ()))
        if not fresh:
            return
        producers, detail = fresh
        if set(producers).intersection(senders):
            # Local entry order may have no minority when an entire host
            # inherits a skew. Nominate using the release-relative gap,
            # then require an independent, live reciprocal edge below.
            if (not cfg.single_operation_proof or len(senders) != 1 or producers != senders
                    or getattr(self, 'release_boundary', None) != op
                    or set(contenders) - set(senders)):
                return
            proof = _shared_owner(states, hosts, previous, anchors, snapshots, clocks,
                                  base, senders, cfg, detail)
            if not proof:
                return
            return dict(proof, group='ring-service', method='paired_ring_roles',
                        admission_reference='previous_completion', kind='undetermined', roots=[],
                        compute_candidates=list(producers), communication_candidates=list(senders),
                        min_fresh_service_ms=min(residuals.values()) / 1e6,
                        evidence_scope='post_ready_service', admission_limit_ms=base,
                        detections=0, supporting_ops=[],
                        reason='same owner requires a direct pre-entry wait')
        completion = None
        if not producers:
            # A wait deficit only nominates an endpoint. Require equal
            # work, two external directions and matching post-entry work.
            quiet = set(bounded_wait_deficits(states, hosts, (), cfg.ring_wait_gap))
            if quiet - set(senders):
                whole = dict(eligible=quiet - set(senders), verified={})
                expanded = paired_pressure(states, cfg.ring_wait_gap, complement=whole)
                if expanded and whole['verified']:
                    senders = expanded
                    completion = dict(eligible=set(whole['verified']), verified={})
        if set(contenders) - set(senders):
            return
        # A known asynchronous queue is independent of host admission.
        # Never remove an input stall by crediting the preceding call.
        if any(e.get('_stream_span') and (not isinstance(e['_stream_span'], tuple)
               or len(e['_stream_span']) != 4 or e['_stream_span'][0] or e['_stream_span'][2])
               for e in states.values()):
            return
        cut = _service_suffix(states, hosts, previous, anchors, snapshots, clocks, base, senders, cfg,
                              complementary=completion)
        if not cut:
            return
        ready, _, _, tail = cut
        if completion:
            detail['channel_witnesses'] = [
                dict(rank=r, whole=proof, after_admission=completion['verified'].get(r, 'direct'))
                for r, proof in sorted(whole['verified'].items())]
        key = (states[0]['comm_hash'], _layout_key(states, hosts), senders, producers)
        now = states[0]['mono_ns']
        linked = (prior and prior[0] == key and prior[1] == op - 1
                  and 0 < now - prior[2] <= vote_horizon_ns(cfg)
                  and all(prior[3][r] == previous[r] for r in states))
        # A broken observation ends this quorum, not the whole episode.
        # A seed needs a complete immediately preceding call of the same
        # profile. Its service need not have been healthy. Only later,
        # consecutive proofs can confirm the new run. Nothing before a
        # gap, topology change or ownership change contributes to it.
        # The first vote must match a known cadence. After a continuous
        # seed the whole cohort can change pace together. An independent
        # excess or a missing counter prefix still breaks the pure run.
        if not linked and (getattr(self, 'release_boundary', None) != op
                           or detail['release_common_ms'] > detail['release_reference_ms'][1] + base):
            return
        count, ops = (prior[4] + 1, prior[5]) if linked else (1, deque(maxlen=self.ops.maxlen))
        ops.append(op)
        self.release = key, op, now, {r: (e['start_mono_ns'], e['mono_ns'])
                                      for r, e in states.items()}, count, ops
        # One transition cannot demonstrate inherited release skew. Use
        # ordinary arbitration until a matching service predecessor exists.
        if not linked:
            if not producers:
                self.release_seed = (key[0], op, senders, dict(
                    detail, min_post_admission_service_ms=tail / 1e6))
            return
        # Raw launch ordering and release-relative votes have different
        # admission semantics. Do not combine either quorum with the other.
        self.last, self.count, self.component = None, 0, None
        self.ops.clear()
        row = dict(detail, group='ring-service', method='paired_ring_roles',
                   admission_reference='previous_completion', service_scope='after_admission',
                   min_post_admission_service_ms=tail / 1e6,
                   min_fresh_service_ms=min(residuals.values()) / 1e6,
                   max_overlap_ms=0., admission_limit_ms=base, entry_gap_lower_ms=None,
                   supporting_ops=list(ops), detections=count)
        if producers:
            # The ordinary edge verifier must still see Data Wait before
            # submission and bilateral pressure after all members arrived.
            return dict(row, kind='undetermined', roots=[], compute_candidates=list(producers),
                        communication_candidates=list(senders), evidence_scope='after_admission',
                        reason='independent release excess requires a direct waiting peer')
        row.update(admission_status='bounded', evidence_scope='release_relative',
                   service_detections=count, service_supporting_ops=list(ops))
        if count < max(3, cfg.repeats):
            return dict(row, kind='undetermined', roots=[], compute_candidates=[],
                        communication_candidates=list(senders),
                        reason='waiting for independent release and service observations')
        return dict(row, kind='S2', roots=list(senders), communication_roots=list(senders),
                    compute_roots=[], service_confirmed=True)


    def observe(self, states, hosts, previous, anchors, snapshots, clocks, base,
                op, cfg, score, common=None):
        if (not hosts or any(not hosts.get(r) or type(v.get('start_mono_ns')) is not int
                             or v.get('event') != 'complete' or v.get('world_size') != len(states)
                             or v.get('comm_hash') != states[0].get('comm_hash')
                             or v.get('op_count') != op or v.get('rank') != r
                             or v.get('n_channels') != len(v.get('channels', ()))
                             for r, v in states.items())
                or states[0].get('_phase_capacity_lost')
                or any(v.get('_terminal_conflict') or v.get('coverage') in
                       ('completion_only', 'plan_completion_only') for v in states.values())):
            return
        residuals = _local_residuals(states, hosts, previous)
        if not residuals:
            return
        senders = paired_pressure(states, cfg.ring_wait_gap)
        late = _cohort(states, hosts, previous, base)
        cross = len({hosts[r] for r in states}) > 1
        contenders = tuple(r for r in score['forced_top_ranks']
                           if score['scores'][str(r)] >= cfg.ring_wait_gap)
        if cross or getattr(self, 'release_boundary', None) == op:
            vote = self._release_vote(states, hosts, previous, anchors, snapshots, clocks,
                                      base, op, cfg, senders, contenders, residuals)
            if vote is not None:
                return vote
        if late is None:
            return
        unresolved = set()
        deficits = bounded_wait_deficits(states, hosts, late, cfg.ring_wait_gap, unresolved=unresolved)
        unresolved.difference_update(senders)
        # A deficit can corroborate a subset of the directly witnessed
        # owners. Disagreement requires incompatible positive evidence.
        direct = set(senders) - set(late)
        competing = bool(direct - deficits.keys() and deficits.keys() - direct)
        if deficits:
            senders = tuple(sorted(deficits.keys() | direct))
        if unresolved:
            senders = tuple(sorted(unresolved.union(senders)))
        if not senders and len(contenders) < 2 and not (late and snapshots):
            return
        # An admission difference cannot be established by a large gap on
        # just one machine. Corroborate against every other participant.
        ordered = []
        proof = entry_bounds(states, hosts, previous, anchors, late, clocks,
                             ordered=ordered) if late else None
        gap, ready = proof or (None, None)
        skew = base * cfg.slow_threshold
        envelope = admission_envelope(anchors, hosts, base, cfg) if snapshots else None
        pending = None
        scope = 'whole_call'
        if min(residuals.values()) <= (1 + cfg.slow_threshold) * base * 1e6:
            pending = 'service no longer abnormal after deducting the preceding operation'
        elif late and not proof:
            pending = 'insufficient collective entry bounds'
        elif late:
            if gap <= 0:
                pending = 'entry order is not separated within the clock bounds'
            if snapshots and not pending:
                residual = paired_pressure(states, cfg.ring_wait_gap, snapshots, ready)
                if residual:
                    senders = residual
                    scope = 'after_admission'
                    if envelope is not None:
                        skew = envelope
                elif residual is None:
                    pending = 'inconsistent phase evidence'
                elif senders and all(any(q['mono_ns'] >= ready[r] for q in snapshots.get(r, ()))
                                     for r in states if r not in late):
                    pending = 'insufficient independent post-entry direction'
            if not pending and gap <= skew:
                pending = 'ordered entry gap is inside the admission envelope'
            if not pending and scope == 'whole_call':
                # Whole-call counters alone say nothing about the exact phase.
                # Require a provably excessive service tail after entry and
                # independent corroboration of an owner outside the late cohort.
                cutoffs = {}
                for sender in senders:
                    host = hosts[sender]
                    if host not in cutoffs:
                        # Bound directly against the sender clock. Translating
                        # through a third host needlessly adds two drift terms.
                        bound = entry_bounds(states, hosts, previous, anchors, late, clocks,
                                             origin=sender)
                        if not bound:
                            pending = 'inconsistent sender clock bounds'
                            break
                        cutoffs[host] = bound[1][sender]
                    tail = states[sender]['mono_ns'] - cutoffs[host]
                    if tail <= (1 + cfg.slow_threshold) * base * 1e6:
                        pending = 'insufficient sender service after admission'
                        break
        if not senders:
            if len(contenders) < 2:
                return
            senders = tuple(sorted(contenders))
            pending = 'multiple directional candidates lack same-channel bilateral evidence'
        if unresolved and scope == 'whole_call':
            pending = 'inward waits but insufficient separation from matched peers'
        if competing and scope == 'whole_call':
            pending = 'directional and matched-work witnesses disagree'
        if set(late).intersection(senders):
            if (common,) == senders == late:
                return  # leave same-rank cases to the stricter two-interval proof
            pending = 'overlapping admission and service ownership needs an independent phase proof'
        idle = ()
        readiness = None
        if not late:
            # Local simultaneity can hide an entire lagging host. Reject
            # large unexplained duration skew rather than naming a pure S2.
            durations = [e['duration_ns'] for e in states.values()]
            if cross and max(max(durations) - min(durations),
                             max(residuals.values()) - min(residuals.values())) > skew * 1e6:
                # Completion skew alone is ambiguous. A measured tight
                # readiness interval can remove only that ambiguity.
                if not pending and not self.input_overlap and not set(contenders) - set(senders):
                    readiness = _bounded_queued_readiness(states, hosts, previous, anchors, snapshots,
                                                   clocks, base, senders, cfg)
                if not readiness and not pending:
                    pending = 'host-level admission or completion skew is unresolved'
            if set(contenders) - set(senders):
                pending = 'unpaired directional competitor'
                senders = tuple(sorted(set(contenders).union(senders)))
            idle = independent_idle(states, previous, envelope)
            if idle:
                pending = 'new idle interval not explained by previous completion order'
        when = states[0]['mono_ns']
        key = (late, senders, scope, _layout_key(states, hosts)) if not pending else None
        if (pending or self.last is None or self.last[0] != key or op != self.last[1] + 1
                or not 0 < when - self.last[2] <= vote_horizon_ns(cfg)):
            self.count = 0
            self.ops.clear()
        self.last = None if pending else (key, op, when)
        if not pending:
            self.ops.append(op)
            self.count += 1
        row = dict(group='ring-service', method='paired_ring_roles', evidence_scope=scope,
                   detections=self.count, supporting_ops=list(self.ops), admission_limit_ms=skew,
                   entry_gap_lower_ms=gap if late else None,
                   min_fresh_service_ms=min(residuals.values()) / 1e6,
                   max_overlap_ms=max(e['duration_ns'] - residuals[r] for r, e in states.items()) / 1e6)
        if readiness and not pending:
            row.update(readiness)
        if idle:
            row['local_entry_outliers'] = list(idle)
        if envelope is not None:
            row['launch_envelope_ms'] = envelope
        if deficits and scope == 'whole_call':
            row['wait_deficit_support'] = {str(r): n for r, n in deficits.items()}
        if pending and ordered and snapshots and envelope is not None:
            # Recover *candidate* roles from a fresh clock envelope and
            # counter increments after the latest possible entry. Keep
            # excluded local gaps visible, even if they belong to a sender.
            separated = tuple(sorted(ordered))
            scoped = entry_bounds(states, hosts, previous, anchors, separated, clocks)
            if scoped and scoped[0] > envelope:
                service = paired_pressure(states, cfg.ring_wait_gap, snapshots, scoped[1])
                if service and set(service).isdisjoint(separated):
                    row.update(local_entry_outliers=sorted(set(late) - set(separated)),
                               candidate_gap_lower_ms=scoped[0], evidence_scope='ordered_subset')
                    pending = 'only a subset of local admission outliers is globally separated'
                    late, senders = separated, service
        if pending or self.count < max(3, cfg.repeats):
            return dict(row, kind='undetermined' if pending else 'detected', roots=[],
                        compute_candidates=list(late), communication_candidates=list(senders),
                        reason=pending or 'waiting for independent bilateral service observations')
        return dict(row, kind='S3' if late else 'S2', roots=sorted(late + senders),
                    compute_roots=list(late), communication_roots=list(senders))
