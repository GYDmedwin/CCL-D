"""Within-operation evidence for a directed Ring service candidate.

Only existing telemetry is used. A plateau means no *observed* progress
or wait updates. It says nothing about the physical cause of the stall.
"""

from operator import itemgetter

if __package__ and '.' in __package__:
    from ..tools.decode_ccld_binary import (ChannelMetrics as _ChannelMetrics,
                                           _COUNTERS as _BINARY_COUNTERS, WAIT_CHANNEL_FIELDS)
else:
    _ChannelMetrics = None

if __package__:
    from .clock_bounds import ClockBounds
else:
    from clock_bounds import ClockBounds


_COUNTERS = ('send_count', 'recv_count', 'wait_data_spins', 'wait_credit_spins')
_counter_row = itemgetter(*_COUNTERS)
_IDENTITY = ('comm_hash', 'world_size', 'rank', 'op_count', 'start_mono_ns',
             'op', 'algorithm', 'protocol', 'datatype', 'count', 'n_channels')


_identity_fields = itemgetter(*_IDENTITY)


def _same_operation(sample, final, expected):
    if expected is not None and type(sample) is dict:
        try:
            return _identity_fields(sample) == expected
        except KeyError:
            pass
    return not any(sample.get(k) != final[k] for k in _IDENTITY)


def _offsets(states, hosts, anchors, origin):
    """Bound host clocks relative to origin, using earlier AllReduce overlaps.

    Any instant between the last submission and the first completion
    belongs to every rank's interval. Intersect bounds across prior calls.
    No raw times from different machines are ordered against each other.
    """
    if not hosts or len(anchors) < 2:
        return None
    ref = hosts[origin]
    limits = {ref: (0, 0)}
    seen = set()
    for op, intervals in anchors:
        if op in seen or intervals.keys() != states.keys():
            return None
        seen.add(op)
        by_host = {}
        for r, state in states.items():
            start, end, host = intervals[r]
            if (not host or host != hosts[r] or op >= state['op_count']
                    or not 0 <= start < end <= state['start_mono_ns']):
                return None
            # Allow clock drift until the end of the current operation.
            age = state['mono_ns'] - start
            d = ClockBounds.DRIFT_DIVISOR
            pad = (age + d - 1) // d
            left, right, margin = by_host.get(host, (start, end, 0))
            by_host[host] = max(left, start), min(right, end), max(margin, pad)
        a, b, d = by_host[ref]
        for host, (start, end, pad) in by_host.items():
            if start > end:
                return None
            lo, hi = a - end - d - pad, b - start + d + pad
            old_lo, old_hi = limits.get(host, (lo, hi))
            limits[host] = max(lo, old_lo), min(hi, old_hi)
            if limits[host][0] > limits[host][1]:
                return None
    return {r: limits[hosts[r]] for r in states}


def _raw_series_row(channels, size, topology, last):
    # Only immutable, unexposed, naturally ordered binary Ring channels.
    # Fall back for any other representation, including valid reorderings.
    if (type(channels) is not _ChannelMetrics or channels._decoded is not None
            or type(channels.payload) is not bytes or type(channels.wait_payload) is not bytes
            or channels.tree_wait_payload is not None or type(channels.window_ns) is not int
            or not 0 < channels.window_ns < 1 << 64 or type(size) is not int
            or len(channels.payload) != size * _BINARY_COUNTERS.size
            or len(channels.wait_payload) != size * WAIT_CHANNEL_FIELDS.size):
        return None
    values = {}
    for i, (progress, wait) in enumerate(zip(_BINARY_COUNTERS.iter_unpack(channels.payload),
                                              WAIT_CHANNEL_FIELDS.iter_unpack(channels.wait_payload))):
        cid, _, send, recv = progress
        wid, prev, data, credit, nxt = wait
        if cid != i or wid != i or topology[i] != (prev, nxt):
            return None
        if last:
            a, b, c, d = last[i]
            if send < a or recv < b or data < c or credit < d:
                return None
        values[i] = (send, recv, data, credit)
    return values


def _series(final, samples):
    """Accept strictly ordered, comparable, non-regressing snapshots only."""
    size = final['n_channels']
    topo = {ch['id']: (ch['ring_prev'], ch['ring_next']) for ch in final['channels']}
    if (size != len(topo) or set(topo) != set(range(size)) or
            final.get('_terminal_conflict') or final.get('coverage') in
            ('completion_only', 'plan_completion_only')):
        return None
    result = []
    prev = final['start_mono_ns']
    try:
        expected = _identity_fields(final) if type(final) is dict else None
    except KeyError:
        expected = None
    for sample in (*samples, final):
        when = sample['mono_ns']
        if (sample.get('event') != ('complete' if sample is final else 'snapshot')
                or sample.get('wait_probe') is not True or type(when) is not int
                or when <= prev or when - final['start_mono_ns'] != sample['duration_ns']
                or not _same_operation(sample, final, expected)):
            return None
        binary = (_raw_series_row(sample['channels'], size, topo, result[-1][1] if result else None)
                  if sample is not final else None)
        if binary is not None:
            result.append((when, binary))
            prev = when
            continue
        values = {}
        for ch in sample['channels']:
            cid = ch['id']
            row = _counter_row(ch)
            # Keep all four monotonicity tests independent. Tuple comparison
            # would mask a regression whenever an earlier column advances.
            a, b, c, d = row
            if (cid in values or topo.get(cid) != (ch['ring_prev'], ch['ring_next'])
                    or type(a) is not int or type(b) is not int
                    or type(c) is not int or type(d) is not int
                    or a < 0 or b < 0 or c < 0 or d < 0):
                return None
            if result:
                last = result[-1][1][cid]
                if a < last[0] or b < last[1] or c < last[2] or d < last[3]:
                    return None
            values[cid] = row
        if len(values) != size:
            return None
        result.append((when, values))
        prev = when
    return result[:-1]


def _plateaus(series, ready, limit):
    first = None
    for t, counts in series:
        if t < ready:
            continue
        if first is None or first[1] != counts:
            first = t, counts
        last = t
        if last - first[0] > limit:
            yield first[0], last, counts


def _witness(states, samples, hosts, anchors, previous, sender, others, limit, skew):
    if states[0].get('_phase_capacity_lost'):
        return {'status': 'phase_budget_exhausted'}
    if not samples or any(len(samples.get(r, ())) < 2 for r in states):
        return {'status': 'insufficient_samples'}
    offsets = _offsets(states, hosts, anchors, sender)
    if not offsets or not previous or previous.keys() != states.keys():
        return {'status': 'unbounded_admission'}
    submitted = {r: v['start_mono_ns'] + offsets[r][1] for r, v in states.items()}
    ready = max(max(submitted[r], previous[r][1] + offsets[r][1]) for r in states)
    if others:
        late, = others
        # A local skew alone need not be on the critical path. Require
        # a fresh delay even under the latest possible entry of all peers.
        gap = states[late]['start_mono_ns'] + offsets[late][0] - max(
            previous[late][1] + offsets[late][1], max(t for r, t in submitted.items() if r != late))
        if gap <= skew * 1e6:
            return {'status': 'ambiguous_admission'}
    series = {}
    for r, final in states.items():
        if (r != final['rank'] or len(states) != final['world_size']
                or final['comm_hash'] != states[sender]['comm_hash']
                or final['op_count'] != states[sender]['op_count']):
            return {'status': 'inconsistent_samples'}
        series[r] = _series(final, samples[r])
        if not series[r]:
            return {'status': 'inconsistent_samples'}
    edges = [(c['id'], c['ring_prev'], c['ring_next']) for c in states[sender]['channels']]
    status = 'no_post_entry_plateau'
    for start, end, counts in _plateaus(series[sender], ready, limit * 1e6):
        # Require evidence strictly inside the sender's stall for every
        # admissible clock offset. A second quiet rank makes it ambiguous.
        pairs = {}
        for r, seq in series.items():
            if r == sender:
                continue
            lo, hi = offsets[r]
            inside = [v for t, v in seq if t + lo >= start and t + hi <= end]
            if len(inside) < 2 or inside[-1] == inside[0]:
                break
            pairs[r] = inside[0], inside[-1]
        if len(pairs) != len(states) - 1:
            status = 'incomplete_peer_witness'
            continue
        # Check both *actual* incident edges on the same channel.
        channels = sum(pairs[p][1][i][3] > pairs[p][0][i][3] and
                       pairs[n][1][i][2] > pairs[n][0][i][2] for i, p, n in edges)
        if not channels:
            status = 'missing_opposite_wait'
            continue
        observed = any(s or r for s, r, _, _ in counts.values())
        return dict(status='corroborated', kind='S3' if others else 'S2',
                    phase='after_progress' if observed else 'before_observed_progress',
                    plateau_ms=(end - start) / 1e6, service_limit_ms=limit, paired_channels=channels,
                    entry_gap_lower_ms=gap / 1e6 if others else None)
    return {'status': status}


def service_witness(states, samples, hosts, anchors, previous, sender, others, limit, skew):
    """The caller has checked full topology, matching signature and a unique direction."""
    try:
        return _witness(states, samples, hosts, anchors, previous, sender, others, limit, skew)
    except (KeyError, IndexError, TypeError, ValueError):
        return {'status': 'inconsistent_samples'}
