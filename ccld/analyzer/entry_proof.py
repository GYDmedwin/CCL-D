"""Admit a late supplier only with a direct wait and a normal service suffix."""

if __package__:
    from .admission import fresh_arrivals
    from .ring_roles import _edge_limit, _valid_ring_marks, entry_bounds
    from .ring_wait import graph_wait_scores
    from .service_evidence import _series
else:
    from admission import fresh_arrivals
    from ring_roles import _edge_limit, _valid_ring_marks, entry_bounds
    from ring_wait import graph_wait_scores
    from service_evidence import _series

MS = 1_000_000


def direct_admission(states, previous, hosts, refs, snapshots, clocks, cfg, normal, *, input_limit_ns=None, queue_credit=None):
    """Check a fresh, globally isolated late supplier, never a service cause.

    Exposure is calibrated against positive launch skew on the *same*
    directed edge. The duration of the whole collective is not a sample
    of that skew. A healthy collective duration remains a safety floor.
    """
    if len(refs) < 3 or not previous:
        return
    gaps = fresh_arrivals(states, hosts, previous)
    if not gaps:
        return
    p = max(gaps, key=gaps.get)
    durations = [max(end - start for start, end, _ in group.values()) for _, group in refs]
    start = states[p]['start_mono_ns']
    elapsed = states[p]['duration_ns']
    # For a measured input interval, evaluate the delay against its own
    # prior launch budget. Transport variation after arrival can mask an
    # input gap in duration differences. Never use this path for old traces.
    floor = normal if input_limit_ns is None else input_limit_ns
    if (normal <= 0 or floor <= 0 or gaps[p] * MS <= floor
            or any(g * MS > normal for r, g in gaps.items() if r != p)
            or (input_limit_ns is None and any(e['duration_ns'] - elapsed <= normal
                                                for r, e in states.items() if r != p))
            or max(e['duration_ns'] for e in states.values()) >= cfg.hang_s * 1e9):
        return
    # A second, independently delayed sender would leave a long service
    # suffix. Require certified order and cap the latest possible release
    # on every host, allowing for clock drift since the earlier calls.
    ended = tuple(a for a in refs if all(r in a[1] and a[1][r][1] <= e['start_mono_ns']
                                         for r, e in states.items()))
    bounds = entry_bounds(states, hosts, previous, ended, (p,), clocks, include_release=True)
    # Deduct clock uncertainty and previous queue time before comparison.
    if not bounds or bounds[0] * MS <= floor:
        return
    local = max(e['mono_ns'] - start for r, e in states.items() if hosts[r] == hosts[p])
    upper = bounds[2] - start
    # Completion polling observes each rank separately. The last local
    # completion includes both the supplier's service and the release
    # skew behind that supplier. Compare each quantity with like history.
    # A large service interval cannot borrow another rank's tail budget.
    local_skew = max(max(end for _, end, h in group.values() if h == hosts[p])
                     - group[p][1] for _, group in refs)
    # A certified common exposure can only reduce the service clock.
    # Do not move admission, credit it to a different supplier, or
    # change the observed spread between releases on the same host.
    credit = 0
    if queue_credit is not None:
        owner, credit = queue_credit
        if owner != p or not 0 < credit < min(elapsed, local, upper):
            return
    within_service = (elapsed - credit <= max(durations)
                      and (local - credit <= max(durations) or local - elapsed <= local_skew)
                      and upper - credit <= normal * (1 + cfg.slow_threshold))
    # Even an unresolved service phase must not erase a separately
    # witnessed late supplier or teach it as normal on the next call.
    snapshots = snapshots or {}
    try:
        graph_wait_scores(states)
        edges = {r: {c['id']: c for c in e['channels']} for r, e in states.items()}
        for r, e in states.items():
            samples = snapshots.get(r, ())
            if (e.get('_phase_capacity_lost') or _series(e, samples) is None
                    or not _valid_ring_marks(e, samples)
                    or any(s.get('_terminal_conflict') or s.get('_phase_capacity_lost')
                           or s.get('reduction_op') != e.get('reduction_op') for s in samples)):
                return
            for cid, ch in edges[r].items():
                send = ch['send_count']
                if send <= 0 or send != edges[ch['ring_next']][cid]['recv_count']:
                    return
        hits = []
        for cid, ch in edges[p].items():
            q = ch['ring_next']
            if hosts[q] != hosts[p]:
                continue
            first = edges[q][cid].get('first_data_wait_observed_mono_ns')
            for sample in snapshots.get(q, ()):
                peer = next(v for v in sample['channels'] if v['id'] == cid)
                tick = sample['mono_ns']
                mark = peer.get('first_data_wait_observed_mono_ns')
                if first is None:
                    if mark is not None or (tick < start and peer.get('recv_count')):
                        return
                    continue
                if ((mark is not None and (type(mark) is not int or mark != first or tick <= first))
                        or (tick > first and (mark is None or not peer.get('wait_data_spins')))
                        or (tick < start and peer.get('recv_count'))):
                    return
            if first is None:
                continue
            limit = _edge_limit(refs, p, q, floor / MS, cfg)
            lead = start - max(first, previous[p][1], previous[q][1])
            if limit and lead > limit * MS:
                hits.append((q, lead, limit))
    except (KeyError, ValueError, TypeError, StopIteration):
        return
    if hits:
        return (normal / MS, ((p,), gaps[p]),
                dict(method='ring_direct_admission', entry_check='direct_data_wait',
                     service_in_envelope=within_service, supplier_duration_ms=elapsed / MS,
                     local_release_skew_ms=(local - elapsed) / MS,
                     local_skew_reference_ms=local_skew / MS,
                     evidence_scope='collective_admission', entry_gap_lower_ms=bounds[0],
                     data_wait_observers=sorted({q for q, _, _ in hits}),
                     min_observed_lead_ms=min(v for _, v, _ in hits) / MS,
                     min_entry_margin_ms=min(v / MS - limit for _, v, limit in hits),
                     service_upper_ms=upper / MS, local_release_ms=local / MS,
                     service_limit_ms=normal * (1 + cfg.slow_threshold) / MS))
