"""Opt-in, single-call evidence for complete cross-host Ring AllReduce.

A slow call is a screen. The independent tests below use the two endpoints
of a directed wait and a bound on when *all* inputs could have been ready.
They cannot borrow observations from a future call or vote once per channel.
"""
if __package__:
    from .clock_bounds import rank_clock_shifts
    from .phase_reference import paired_peak, reference_envelopes, _release_view
    from .ring_roles import (_cohort, _joint_ready, _valid_ring_marks, entry_bounds,
                             paired_pressure, RoleRun)
    from .ring_wait import graph_wait_scores
else:
    from clock_bounds import rank_clock_shifts
    from phase_reference import paired_peak, reference_envelopes, _release_view
    from ring_roles import (_cohort, _joint_ready, _valid_ring_marks, entry_bounds,
                            paired_pressure, RoleRun)
    from ring_wait import graph_wait_scores

MS = 1_000_000


def prove_once(op, states, hosts, previous, anchors, history, snapshots, clocks,
               cfg, normal, admission):
    """Fail closed on a partial join, non-comparable work, or ambiguous evidence."""
    if (not clocks or len(states) < 3 or normal <= 0 or len(anchors) != 3
            or len(history) != len(anchors) or anchors[-1][0] != op - 1):
        return
    try:
        return _prove(op, states, hosts, previous, anchors, history, snapshots or {},
                      clocks, cfg, normal, admission)
    except (KeyError, TypeError, ValueError, StopIteration, IndexError):
        return


def _prove(op, states, hosts, previous, anchors, history, samples, clocks,
           cfg, normal, admission):
    if any(e['op_count'] != op or e['rank'] != r or e['world_size'] != len(states)
           or e['comm_hash'] != states[0]['comm_hash'] or e['event'] != 'complete'
           or e.get('_phase_capacity_lost') or e.get('_terminal_conflict')
           or not _valid_ring_marks(e, samples.get(r, ()))
           or any(s.get('_terminal_conflict') or s.get('_phase_capacity_lost')
                  or s.get('reduction_op') != e.get('reduction_op')
                  for s in samples.get(r, ())) for r, e in states.items()):
        return
    current = paired_peak(states)
    if (not current or any(i != j or not v or v[1] != current[1]
                           for (i, v), (j, _) in zip(history, anchors))
            or not rank_clock_shifts(states, hosts, 0, clocks)):
        return
    graph_wait_scores(states)
    released = _release_view(op, states, hosts, previous, anchors)
    ref = released and reference_envelopes(anchors, released, hosts, op)
    if not ref or not ref[1]:
        return
    ready = _joint_ready(released, hosts, previous, anchors, clocks)
    if not ready:
        return
    base = normal / MS
    factor = 1 + cfg.slow_threshold
    tail = min(e['mono_ns'] - ready[r] for r, e in states.items())
    whole = paired_pressure(states, cfg.ring_wait_gap)
    bounds, complete = {}, {}
    post = paired_pressure(states, cfg.ring_wait_gap, samples, ready,
                           validate_tail=True, paired_bounds=bounds, all_member_excess=complete)
    if whole is None or post is None:
        return
    late = _cohort(states, hosts, previous, base)
    if late is None or len(late) > 1 or _cohort(released, hosts, previous, base) != late:
        return
    if late:
        # A visible idle interval for the whole local cohort can contain
        # a barrier or computation outside this communicator. A fresh
        # Data Wait proves late supply but cannot exclude that other
        # dependency. Only apply this veto to a one-call input claim.
        peers = [r for r in states if hosts[r] == hosts[late[0]]]
        if min(states[r]['start_mono_ns'] for r in peers) > max(previous[r][1] for r in peers):
            return
    row = dict(method='ring_single_operation', confirmation_basis='independent_observations',
               t_base_ms=base, supporting_ops=[op], detections=1,
               anchor_ops=[i for i, _ in anchors], group='ring-service',
               service_reference_upper_ms=ref[1] / MS, service_lower_ms=max(0, tail) / MS)
    if admission:
        _, (owners, _), detail = admission
        if late != owners or detail.get('entry_check') != 'direct_data_wait':
            return
        if detail['service_in_envelope']:
            # A propagated wait can point at the entrant over the whole call.
            # Require its direct lead to clear the slow excess independently.
            if (post or set(whole) - set(late) or tail > ref[1]
                    or min(detail['entry_gap_lower_ms'], detail['min_observed_lead_ms'])
                    <= cfg.slow_threshold * base):
                return
            row.update(group='ring-entry', kind='S1')
            return {**detail, **row}

    # A whole-call peak cannot by itself distinguish shared admission delay
    # from transport. Subtract the first counter read *after* latest release.
    # The competitor, even if sampled much later, gets its entire call as an
    # upper bound. Do not compare two lower bounds as if they were exact.
    if (tail <= ref[1] or not post or len(post) != 1 or whole != post
            or set(post).intersection(late) or len(bounds) != len(states)):
        return
    sender, = post
    lower = bounds[sender][0]
    other = max(v for r, v in enumerate(current[2]) if r != sender)
    history_max = max(v[0] for _, v in history)
    same = max(v[2][sender] for _, v in history)
    # Distinguish the worst-case ordering proof from the magnitude
    # test. For the latter compare increments on matched, live work.
    # A common prefix in a competitor's total cannot supply post-cut
    # pressure. If any edge lacks a live cut, use whole-call bounds
    # for the magnitude test too.
    peer = max(v[1] for r, v in bounds.items() if r != sender) if sender in complete else other
    if (not other or not history_max or not peer or lower <= max(history_max, other)
            or lower <= factor * max(same, peer)):
        return
    row.update(service_scope='after_admission', paired_tail_spins=lower,
               competing_spins_bound=other, competing_cut_spins=peer,
               historical_group_peak=history_max,
               historical_paired_peak=same)
    if late:
        gap = entry_bounds(released, hosts, previous, anchors, late, clocks)
        if not gap or gap[0] <= base:
            return
        # Use the existing same-host direct-edge verifier without recording
        # a vote in either persistent run. A late host timestamp alone is
        # insufficient. The observer must be distinct from the service owner.
        witness = dict(op_count=op, kind='undetermined', compute_candidates=list(late),
                       communication_candidates=list(post), t_base_ms=base)
        RoleRun()._check_edges(witness, states, hosts, previous, anchors, samples,
                               clocks, cfg, split=(late, base))
        if witness.get('entry_scope') != 'direct_ring_dependency':
            return
        for key in ('data_wait_observers', 'data_wait_channels', 'entry_scope',
                    'min_observed_lead_ms', 'min_edge_excess_ms'):
            row[key] = witness[key]
        row.update(entry_gap_lower_ms=gap[0])
    else:
        # Absence of a late nominee does not certify common readiness. Include
        # queueing behind predecessors and clock uncertainty in the upper bound.
        exposure = max(ready[r] - e['start_mono_ns'] for r, e in states.items())
        if exposure > normal:
            return
        row.update(admission_status='bounded', readiness_upper_ms=exposure / MS)
    return dict(row, kind='S3' if late else 'S2', roots=sorted(late + post),
                communication_roots=list(post), compute_roots=list(late),
                evidence_scope='after_admission')
