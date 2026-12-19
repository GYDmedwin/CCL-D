"""Independent admission and service evidence for complete cross-host Rings.

The ordinary screen uses whole-call time. Refinement here operates on the
short, pre-existing history of accepted releases; no new per-channel history
or extra telemetry is needed. Candidate evidence must survive both tests.
"""
if __package__:
    from .clock_bounds import rank_clock_shifts
    from .ring_roles import _cohort, _joint_ready, entry_bounds, paired_pressure
    from .ring_wait import graph_wait_scores
else:
    from clock_bounds import rank_clock_shifts
    from ring_roles import _cohort, _joint_ready, entry_bounds, paired_pressure
    from ring_wait import graph_wait_scores

MS = 1_000_000


def reference_envelopes(anchors, states, hosts, op):
    """Return upper bounds on within-host launch spread and joint service.

    After the last input, time to the earliest completion cannot exceed
    min_h(min_finish_h - max_start_h). This bound is independent of host
    offsets. Take the largest historical bound, including polling delays.
    """
    if len(anchors) < 3:
        return
    spread = service = 0
    last = None
    for seq, group in anchors:
        if (seq >= op or group.keys() != states.keys()
                or (last is not None and seq != last + 1)):
            return
        last = seq
        local = {}
        for r, (start, end, h) in group.items():
            if not h or hosts.get(r) != h or not 0 <= start < end <= states[r]['start_mono_ns']:
                return
            a, b, c, n = local.get(h, (start, start, end, 0))
            local[h] = min(a, start), max(b, start), min(c, end), n+1
        if len(local) < 2 or any(n < 2 or b >= c for a, b, c, n in local.values()):
            return
        spread = max(spread, max(b-a for a, b, c, n in local.values()))
        service = max(service, min(c-b for a, b, c, n in local.values()))
    return spread, service


def paired_peak(states):
    """Largest bilateral pressure over a complete comparable call.

    Keep a peak and an exact layout key, without retaining events. An
    asymmetric but persistent Ring edge must not become a new fault just
    because its rank is also the largest outlier among today's peers.
    """
    try:
        edges = {r: {c['id']: c for c in e['channels']} for r, e in states.items()}
        ids = edges[0].keys()
        if not ids or set(states) != set(range(len(states))):
            return
        # A set of reciprocal links can still be several disjoint cycles.
        # Canonicalise the oriented ring from rank zero. The next vertex
        # and work per hop determine both adjacent edges, independent of
        # dictionary, channel, and record arrival order.
        layout = []
        for cid in sorted(ids):
            if type(cid) is not int:
                return
            r = 0
            visits = []
            for i in range(len(states)):
                c = edges[r][cid]
                r = c['ring_next']
                if (type(r) is not int or type(c['ring_prev']) is not int
                        or type(c['send_count']) is not int or type(c['recv_count']) is not int
                        or (r == 0) != (i == len(states) - 1)):
                    return
                visits.extend((r, c['send_count']))
            layout.append((cid, tuple(visits)))
        peak = 0
        for r, row in edges.items():
            event = states[r]
            if (row.keys() != ids or len(row) != len(event['channels'])
                    or len(row) != event['n_channels'] or not event.get('wait_probe')):
                return
            total = 0
            for cid, c in row.items():
                prev = edges[c['ring_prev']][cid]
                nxt = edges[c['ring_next']][cid]
                if (nxt['ring_prev'] != r or prev['ring_next'] != r
                        or c['send_count'] <= 0 or c['send_count'] != nxt['recv_count']):
                    return
                x, y = prev['wait_credit_spins'], nxt['wait_data_spins']
                if type(x) is not int or type(y) is not int or x < 0 or y < 0:
                    return
                total += min(x, y)
            peak = max(peak, total)
        return peak, tuple(layout)
    except (KeyError, ValueError, TypeError):
        return


def dominant_service(states, hosts, anchors, history, senders, snapshots, ready, row, cfg, expected=()):
    """Independent corroboration for a direct input edge during common wait.

    Total spin volume includes propagated one-sided stalls. Instead, bound
    any competing bilateral pressure by its raw paired spins and compare
    against the new owner's excess above both directional backgrounds.
    Every member and direction must still be live at the service cut.
    The same-layout healthy peak rejects a persistent pressure imbalance.
    """
    op = row['op_count']
    refs = reference_envelopes(anchors, states, hosts, op)
    if (not refs or len(history) != len(anchors) or
            any(i != seq or value is None for (i, value), (seq, _) in zip(history, anchors))):
        return
    tail = min(e['mono_ns'] - ready[r] for r, e in states.items())
    factor = 1 + cfg.slow_threshold
    if tail <= factor * max(refs[1], row['t_base_ms'] * MS):
        return
    current = paired_peak(states)
    if not current or any(v[1] != current[1] for _, v in history):
        return
    paired, excess = {}, {}
    owners = paired_pressure(states, cfg.ring_wait_gap, snapshots, ready, validate_tail=True,
                             paired_bounds=paired, all_member_excess=excess)
    if (owners != expected or len(paired) != len(states) or not senders or len(senders) >= len(states)
            or any(r not in excess for r in senders)):
        return
    lower = min(excess[r] for r in senders)
    upper = max(paired[r][1] for r in states if r not in senders)
    historical = max(v[0] for _, v in history)
    if not upper or not historical or lower <= factor * max(upper, historical):
        return
    return dict(service_proof='bilateral_excess_dominance', paired_tail_excess=lower,
                competing_spins_bound=upper, historical_paired_peak=historical,
                service_lower_ms=tail / MS, anchor_ops=[a[0] for a in anchors])


def split_review(votes, op, states, hosts, previous, anchors, snapshots, clocks, cfg, history):
    """Require a separated admission AND independent post-entry pressure.

    A loss, contradictory order or missing opposing observation cannot
    promote a result. The ordinary single-component paths remain available.
    """
    if not states or 0 not in states or not clocks:
        return
    if any(e.get('event') != 'complete' or e.get('op_count') != op
           or e.get('coverage') in ('completion_only','plan_completion_only')
           or e.get('world_size') != len(states) or e.get('rank') != r
           or e.get('comm_hash') != states[0].get('comm_hash')
           or e.get('n_channels') != len(e.get('channels', ()))
           or e.get('_phase_capacity_lost') or e.get('_terminal_conflict')
           for r, e in states.items()):
        return
    refs = reference_envelopes(anchors, states, hosts, op)
    if (not refs or len(history) != len(anchors) or
            any(i != seq or value is None
                for (i, value), (seq, _) in zip(history, anchors))):
        return
    spread, service = refs
    factor = 1 + cfg.slow_threshold
    limit = spread * factor / MS
    # A zero spread is meaningful only with a strictly positive new gap.
    late = _cohort(states, hosts, previous, limit)
    if not late or not rank_clock_shifts(states, hosts, late[0], clocks):
        return
    gap = entry_bounds(states, hosts, previous, anchors, late, clocks)
    if not gap or gap[0] <= limit:
        return
    ready = _joint_ready(states, hosts, previous, anchors, clocks)
    if not ready:
        return
    tail = min(e['mono_ns'] - ready[r] for r,e in states.items())
    if tail <= service:
        return
    # A time excess is necessary but never sufficient. Check the same
    # bilateral owner over the whole operation and its fresh suffix.
    try:
        current = paired_peak(states)
        if not current or any(v[1] != current[1] for _, v in history):
            return
        graph_wait_scores(states)
        whole = paired_pressure(states, cfg.ring_wait_gap)
        if not whole or set(whole).intersection(late):
            return
        paired = {}
        owners = paired_pressure(states, cfg.ring_wait_gap, snapshots or {}, ready,
                                 validate_tail=True, paired_bounds=paired)
        if owners != whole or len(paired) != len(states):
            return
        observed = min(paired[r][0] for r in owners)
        other = max(paired[r][1] for r in states if r not in owners)
        historical = max(v[0] for _, v in history)
        if not other or observed <= factor * max(other, historical):
            return
        row = dict(op_count=op, group='ring-service', method='ring_split_phases',
                   kind='undetermined', roots=[], compute_candidates=list(late),
                   communication_candidates=list(owners), t_base_ms=service / MS,
                   service_reference_upper_ms=service/MS, service_lower_ms=tail/MS,
                   admission_spread_ms=spread/MS, admission_limit_ms=limit,
                   entry_gap_lower_ms=gap[0], anchor_ops=[a[0] for a in anchors],
                   paired_tail_spins=observed, competing_spins_bound=other,
                   historical_paired_peak=historical,
                   evidence_scope='after_admission')
        # Reuse the same reciprocal work, immutable first-observation and
        # contiguous-operation checks, with a separate accumulator.
        votes._check_edges(row, states, hosts, previous, anchors, snapshots, clocks, cfg,
                           split=(late,limit))
        if row['kind'] == 'S3':
            return row
    except (TypeError, ValueError, KeyError, StopIteration):
        return


def reconcile(original, split):
    """Advance both voters before arbitrating the same operation once."""
    if not split or original.get('kind') not in ('undetermined', 'detected'):
        return original
    if any(original.get(k) != split.get(k) for k in ('comm_hash', 'op_count')):
        return original
    for side in ('compute', 'communication'):
        owners = set(split[side + '_roots'])
        certified = original.get(side + '_roots')
        candidates = original.get(side + '_candidates')
        if ((certified and set(certified) != owners)
                or (candidates and not owners.issubset(candidates))):
            return original
    return split
