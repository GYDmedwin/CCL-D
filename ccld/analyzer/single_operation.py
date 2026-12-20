"""Opt-in, single-call evidence for complete cross-host Ring AllReduce.

A slow call is a screen. The independent tests below use the two endpoints
of a directed wait and a bound on when *all* inputs could have been ready.
They cannot borrow observations from a future call or vote once per channel.
"""
if __package__:
    from .async_input import interval
    from .clock_bounds import rank_clock_shifts
    from .entry_proof import direct_admission
    from .admission import fresh_arrivals
    from .phase_reference import paired_peak, reference_envelopes, _release_view
    from .ring_roles import (_cohort, _joint_ready, _valid_ring_marks, entry_bounds,
                             paired_pressure, RoleRun)
    from .ring_wait import graph_wait_scores
else:
    from async_input import interval
    from clock_bounds import rank_clock_shifts
    from entry_proof import direct_admission
    from admission import fresh_arrivals
    from phase_reference import paired_peak, reference_envelopes, _release_view
    from ring_roles import (_cohort, _joint_ready, _valid_ring_marks, entry_bounds,
                            paired_pressure, RoleRun)
    from ring_wait import graph_wait_scores

MS = 1_000_000


def prove_once(op, states, hosts, previous, anchors, history, snapshots, clocks,
               cfg, normal, admission, *, input_history=None, stream=None):
    """Fail closed on a partial join, non-comparable work, or ambiguous evidence."""
    if (not clocks or len(states) < 3 or normal <= 0 or len(anchors) != 3
            or len(history) != len(anchors) or anchors[-1][0] != op - 1):
        return
    try:
        return _prove(op, states, hosts, previous, anchors, history, snapshots or {},
                      clocks, cfg, normal, admission, input_history, stream)
    except (KeyError, TypeError, ValueError, StopIteration, IndexError):
        return


def _prove(op, states, hosts, previous, anchors, history, samples, clocks,
           cfg, normal, admission, input_history, stream):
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
    measured = bool(input_history or any('_input_scope' in e for e in states.values()))
    if measured and released:
        decision = scoped_proof(op, states, hosts, previous, anchors, samples,
                                clocks, cfg, normal, input_history, released, admission, stream)
        if decision:
            return decision
    ref = released and reference_envelopes(anchors, released, hosts, op)
    if not ref or not ref[1]:
        return
    ready = _joint_ready(released, hosts, previous, anchors, clocks)
    if not ready:
        return
    base = normal / MS
    factor = 1 + cfg.slow_threshold
    if any('_stream_span' in e for e in states.values()):
        ready = _after_inputs(ready, states, hosts, clocks)
        if not ready:
            return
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
    if measured and admission and admission[2].get('service_in_envelope'):
        return
    # A request to inspect an input interval must never relax the
    # configured gate for any existing decision path.
    if measured and max(e['duration_ns'] for e in states.values()) <= normal * factor:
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


def _parts(mark, start):
    if not isinstance(mark, tuple) or len(mark) != 5 or any(type(t) != int for t in mark):
        return
    began, released, cpu, api, linked = mark
    if (api not in (1, 2, 3) or not 0 < began <= released <= start
            or start != linked or not 0 <= cpu <= start - released):
        return
    return start - released, cpu


def _after_inputs(ready, states, hosts, clocks):
    """Upper bound all input-release times on each observer's clock."""
    spans = {r: interval(e) for r, e in states.items()}
    shifts = rank_clock_shifts(states, hosts, 0, clocks)
    if not shifts or not all(spans.values()) or any(a > b for a,b in shifts.values()):
        return
    latest = max(v[3] + shifts[r][1] for r, v in spans.items())
    return {r: max(ready[r], latest - shifts[r][0]) for r in states}


def scoped_proof(op, states, hosts, previous, anchors, samples, clocks,
                 cfg, normal, history, released, original, stream):
    """An input component has its own clock and complete local endpoints.

    A reference for a measured interval is self-contained, unlike a
    reconstructed service interval across calls. Never splice two intervals
    across a missing operation. The adjacent predecessor is still required.
    """
    if not history or len(history) != len(anchors) or anchors[-1][0] != op - 1:
        return
    if any(i >= j for (i, _), (j, _) in zip(anchors, anchors[1:])):
        return
    factor = 1 + cfg.slow_threshold
    references = []
    for (idx, group), (seq, measured) in zip(anchors, history):
        if idx != seq or measured.keys() != states.keys():
            return
        for r, mark in measured.items():
            pair = _parts(mark, group[r][0])
            if not pair:
                return
            references.append(pair)
    # Nominate before computing the leave-one-out upper bound. Demand
    # independent confirmation by the clock and a waiting successor.
    from_gaps = fresh_arrivals(states, hosts, previous)
    if not from_gaps or max(from_gaps.values()) <= 0:
        return
    rank = max(from_gaps, key=from_gaps.get)
    for r, e in states.items():
        pair = _parts(e.get('_input_scope'), e['start_mono_ns'])
        if not pair:
            return
        if r != rank:
            references.append(pair)
    # Upper bound from every comparable peer and three earlier accepted
    # operations, including normal submit overhead. No fixed latency cutoff.
    upper = max(p[0] for p in references)
    if upper <= 0:
        return
    limit = factor * upper
    if from_gaps[rank] * MS <= limit:
        return
    credit = None
    if stream:
        # Require an independently observed, exposed interval after
        # submission by this very same supplier on this operation.
        if (stream['supporting_ops'] != [op] or stream['confirmed_input_ranks'] != [rank]
                or stream['service_status'] != 'within_reference'):
            return
        amount = int(stream['exposed_wait_lower_ms'] * MS)
        credit = (rank, amount)
    direct = direct_admission(states, previous, hosts, anchors, samples,
                              clocks, cfg, normal, input_limit_ns=limit, queue_credit=credit)
    if not direct or direct[1][0] != (rank,):
        return
    base, evidence, admission = direct
    ready = _joint_ready(released, hosts, previous, anchors, clocks)
    if not ready:
        return
    if stream:
        ready = _after_inputs(ready, states, hosts, clocks)
        if not ready:
            return
    whole = paired_pressure(states, cfg.ring_wait_gap)
    post = paired_pressure(states, cfg.ring_wait_gap, samples, ready, validate_tail=True)
    if whole is None or post is None or post or set(whole) - {rank}:
        return
    # Keep the complete-call policy for a transport verdict. When those
    # bounds are not conclusive, report the verified input component only.
    service_ok = admission['service_in_envelope']
    # The phase-specific screen is for evidence retention. A whole-call
    # alert still requires the original independent admission and its
    # complete service envelope, with all configured floors unchanged.
    verified = bool(original and original[1][0] == (rank,)
                    and original[2].get('service_in_envelope') and service_ok)
    began, released, cpu, api, start = states[rank]['_input_scope']
    lead = int(MS * min(admission['entry_gap_lower_ms'], admission['min_observed_lead_ms']))
    left = start - lead
    if lead <= 0:
        return
    # The last synchronous HIP call may start inside the supply deficit.
    # Time before its entry cannot be charged to that synchronization.
    prefix = max(0, began - left)
    inherited = max(0, released - max(left, began))
    residual = lead - inherited
    # Assign all CPU time that could be outside the supply deficit to
    # that earlier part first. This lower bound excludes blocked wall time.
    active = max(0, cpu - max(0, left - released))
    if active > residual:
        return
    row = dict(admission, group='ring-entry', method='ring_input_phases',
               confirmation_basis='native_host_input', t_base_ms=base,
               input_boundary=('hipDeviceSynchronize','hipStreamSynchronize','hipEventSynchronize')[api-1],
               unobserved_prefix_ms=prefix/MS,
               input_wait_lower_ms=lead/MS, input_sync_overlap_ms=inherited/MS,
               input_residual_ms=residual/MS, active_thread_lower_ms=active/MS,
               unexplained_upper_ms=(residual-active)/MS,
               post_release_limit_ms=limit/MS, post_release_reference_ms=upper/MS,
               anchor_ops=[i for i, _ in anchors], supporting_ops=[op], detections=1)
    if credit:
        row['service_credit_lower_ms'] = amount / MS
    row.update(entry_gap_ms=evidence[1], service_status='within_reference' if service_ok else 'unresolved',
               evidence_scope='input_phase', late_entry_ranks=[rank])
    # Executing for part of a long interval does not explain an unbounded
    # off-CPU gap. Test that remainder against the same reference as the
    # input delay before assigning a unique late supplier.
    if (active > limit and inherited <= upper and prefix <= upper
            and residual - active <= limit):
        if not verified:
            return dict(row, input_origin='active_thread', kind='undetermined', roots=[],
                        confirmed_input_ranks=[rank],
                        reason='active input delay confirmed, whole-call proof incomplete')
        return dict(row, input_origin='active_thread', kind='S1', roots=[rank],
                    compute_roots=[rank], communication_roots=[])
    if inherited > limit and start - released <= limit:
        if residual > limit:
            return dict(row, kind='undetermined', roots=[], input_origin='sync_overlap',
                        reason='blocking HIP sync observed, part of supply deficit remains unexplained')
        return dict(row, kind='undetermined', roots=[], late_entry_ranks=[rank],
                    input_origin='predecessor_wait',
                    reason='observed late arrival explained by the blocking input phase')
    return dict(row, kind='undetermined', roots=[], compute_candidates=[rank],
                input_origin='unresolved', reason='insufficient independent active work inside the delay')
