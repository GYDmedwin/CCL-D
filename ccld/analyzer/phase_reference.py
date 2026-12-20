"""Independent admission and service evidence for complete cross-host Rings.

The ordinary screen uses whole-call time. Refinement here operates on the
short, pre-existing history of accepted releases; no new per-channel history
or extra telemetry is needed. Candidate evidence must survive both tests.
"""
if __package__:
    from .clock_bounds import rank_clock_shifts
    from .ring_roles import _cohort, _joint_ready, _local_residuals, entry_bounds, paired_pressure
    from .ring_wait import graph_wait_scores
else:
    from clock_bounds import rank_clock_shifts
    from ring_roles import _cohort, _joint_ready, _local_residuals, entry_bounds, paired_pressure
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

    Keep per-owner totals, the global peak and an exact layout key. An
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
        totals = [0] * len(states)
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
            totals[r] = total
        return max(totals), tuple(layout), tuple(totals)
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


def _release_view(op, states, hosts, previous, anchors):
    """Conservative common service interval for queued operations.

    A host can observe the predecessor completing after the next submission.
    Only the immediately preceding, matching complete reference can explain
    this overlap. Do not move any observed edge, counter, sample or clock.
    The derived interval can only shorten the available service suffix.
    """
    if not anchors or anchors[-1][0] != op - 1:
        return states
    last = anchors[-1][1]
    if (last.keys() != states.keys() or not previous or previous.keys() != states.keys()
            or any(last[r][:2] != previous[r] or last[r][2] != hosts.get(r) for r in states)):
        return None
    remaining = _local_residuals(states, hosts, previous)
    if not remaining or min(remaining.values()) <= 0:
        return None
    if all(remaining[r] == e['duration_ns'] for r, e in states.items()):
        return states
    return {r: dict(e, start_mono_ns=e['mono_ns'] - remaining[r], duration_ns=remaining[r])
            for r, e in states.items()}


def _last_host_service(released, hosts, late, anchors):
    """Compare completion on the last admitting host with its own history.

    A strictly positive cohort gap proves that the last participant is in
    late. On its host the last local release is therefore the global release,
    without any projection error. We do not know which member of a cohort
    was last: require separation for *every* possible host. Historical
    local spans upper-bound the corresponding service even if another
    host was actually last on that earlier call. This is a different
    endpoint from the earliest global completion; never mix the two.
    """
    origins = {hosts[r] for r in late}
    if not origins or not anchors:
        return
    def spans(group):
        ends = {}
        for start, end, host in group:
            if host in origins:
                a, b = ends.get(host, (start, end))
                ends[host] = max(a, start), min(b, end)
        if ends.keys() != origins or any(a >= b for a, b in ends.values()):
            return
        return [b-a for a, b in ends.values()]
    now = spans((e['start_mono_ns'], e['mono_ns'], hosts[r]) for r,e in released.items())
    if not now:
        return
    upper = 0
    for _, group in anchors:
        prior = spans(group.values())
        if not prior:
            return
        upper = max(upper, max(prior))
    if min(now) > upper:
        return min(now), upper


def split_review(votes, op, states, hosts, previous, anchors, snapshots, clocks, cfg, history, *, pending=None, admission=None, review=None):
    """Require a separated admission AND independent post-entry pressure.

    A loss, contradictory order or missing opposing observation cannot
    promote a result. The ordinary single-component paths remain available.
    """
    # Optional, bounded diagnostics for an unresolved admission. These
    # scalars never enter either voter, never advertise an unverified owner
    # and never trigger an extra output record.
    if review is not None:
        review['incomplete_at'] = 'inputs_and_reference'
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
    released = _release_view(op, states, hosts, previous, anchors)
    if not released:
        return
    refs = reference_envelopes(anchors, released, hosts, op)
    if (not refs or len(history) != len(anchors) or
            any(i != seq or value is None
                for (i, value), (seq, _) in zip(history, anchors))):
        return
    spread, service = refs
    factor = 1 + cfg.slow_threshold
    limit = spread * factor / MS
    # A zero spread is meaningful only with a strictly positive new gap.
    if review is not None:
        review.update(incomplete_at='entry_order', group_entry_limit_ms=limit)
    late = _cohort(states, hosts, previous, limit)
    # A local nomination is not proof. Use a fully verified directed
    # edge when it independently identifies the entrant, even if the
    # collective also nominated that rank. Switching to an unrelated
    # group's launch spread just because the evidence got stronger can
    # erase the very same direct wait. Never mix the two references.
    if late is None:
        return
    directed = False
    if admission and not admission[2]['service_in_envelope']:
        boundary, (owners, _), detail = admission
        if late and late != owners:
            return
        if (detail.get('entry_check') == 'direct_data_wait' and len(owners) == 1
                and detail['entry_gap_lower_ms'] > boundary and detail['min_entry_margin_ms'] > 0
                and _cohort(states, hosts, previous, boundary) == owners):
            late, limit, directed = owners, boundary, True
    if not late or not rank_clock_shifts(states, hosts, late[0], clocks):
        return
    if released is not states and _cohort(released, hosts, previous, limit) != late:
        return
    gap = entry_bounds(released, hosts, previous, anchors, late, clocks)
    if review is not None:
        review.update(entry_basis='direct_data_wait' if directed else 'group_spread',
                      entry_limit_ms=limit, entry_lower_ms=gap[0] if gap else None)
    if not gap or gap[0] <= limit:
        return
    if review is not None:
        review['incomplete_at'] = 'common_release'
    ready = _joint_ready(released, hosts, previous, anchors, clocks)
    if not ready:
        return
    tail = min(e['mono_ns'] - ready[r] for r,e in states.items())
    if review is not None:
        review.update(incomplete_at='service_interval',
                      global_lower_ms=tail/MS, global_reference_ms=service/MS)
    local = None
    if tail <= service:
        if tail <= 0:
            return
        local = _last_host_service(released, hosts, late, anchors)
        if not local:
            return
    if review is not None:
        review['incomplete_at'] = 'directional_coverage'
        if local:
            review.update(local_lower_ms=local[0]/MS, local_reference_ms=local[1]/MS)
    # The full interval mixes admission pressure with service pressure.
    # A conflicting owner vetoes the split. Silence on the normalized
    # whole-call score is weaker: a large common prefix can erase a real
    # excess. In that case require complete reciprocal tail observations
    # AND a strictly separated whole-call raw peak for the same members.
    try:
        current = paired_peak(states)
        if not current or any(v[1] != current[1] for _, v in history):
            return
        graph_wait_scores(states)
        whole = paired_pressure(states, cfg.ring_wait_gap)
        if whole is None or set(whole).intersection(late):
            return
        paired, complete = {}, {}
        owners = paired_pressure(states, cfg.ring_wait_gap, snapshots or {}, ready,
                                 validate_tail=True, paired_bounds=paired,
                                 all_member_excess=complete if local or not whole else None)
        if (not owners or len(paired) != len(states) or set(owners).intersection(late)
                or len(owners) * 2 >= len(states)):
            return
        if local and not set(owners).issubset(complete):
            return
        if whole:
            if owners != whole:
                return
        elif (not set(owners).issubset(complete)
              or min(current[2][r] for r in owners)
                 <= max(v for r, v in enumerate(current[2]) if r not in owners)):
            return
        observed = min(paired[r][0] for r in owners)
        other = max(paired[r][1] for r in states if r not in owners)
        # Compare identical reciprocal work at each owner across time,
        # and all competitors within this call. Also require the smallest
        # positive lower bound to exceed every historical whole-call peak.
        # A slow edge in an unrelated host cannot set another edge's scale.
        global_peak = max(v[0] for _, v in history)
        if any(len(v) != 3 or len(v[2]) != len(states) for _, v in history):
            return
        historical = max(v[2][r] for _, v in history for r in owners)
        if review is not None:
            review.update(incomplete_at='directional_separation', paired_lower=observed,
                          historical_peak=global_peak, competitor_upper=other,
                          same_owner_peak=historical)
        if (not other or observed <= global_peak
                or observed <= factor * max(other, historical)):
            return
        row = dict(op_count=op, group='ring-service', method='ring_split_phases',
                   kind='undetermined', roots=[], compute_candidates=list(late),
                   communication_candidates=list(owners), t_base_ms=service / MS,
                   service_reference_upper_ms=service/MS, service_lower_ms=tail/MS,
                   admission_spread_ms=spread/MS, admission_limit_ms=limit,
                   entry_gap_lower_ms=gap[0], anchor_ops=[a[0] for a in anchors],
                   paired_tail_spins=observed, competing_spins_bound=other,
                   historical_paired_peak=historical, historical_group_peak=global_peak,
                   pressure_reference='same_owner', evidence_scope='after_admission')
        if local:
            row.update(service_endpoint='last_admitting_host',
                       global_first_lower_ms=tail / MS,
                       global_first_reference_ms=service / MS,
                       service_lower_ms=local[0] / MS, service_reference_upper_ms=local[1] / MS,
                       t_base_ms=local[1] / MS)
        if not whole:
            row.update(pressure_support='complete_tail_and_raw_peak',
                       raw_owner_floor=min(current[2][r] for r in owners),
                       raw_competitor_peak=max(v for r, v in enumerate(current[2]) if r not in owners))
        if directed:
            row.update(admission_reference='direct_data_wait',
                       min_entry_margin_ms=detail['min_entry_margin_ms'])
        if released is not states:
            row['predecessor_overlap_ns'] = max(
                released[r]['start_mono_ns'] - states[r]['start_mono_ns'] for r in states)
        # Reuse the same reciprocal work, immutable first-observation and
        # contiguous-operation checks, with a separate accumulator.
        if review is not None:
            review['incomplete_at'] = 'direct_dependency'
        votes._check_edges(row, states, hosts, previous, anchors, snapshots, clocks, cfg,
                           split=(late,limit))
        if row['kind'] == 'S3':
            return row
        # Keep an independently observed but unconfirmed service candidate
        # separate from the verdict. A vote for just one role cannot qualify.
        if (pending is not None and row.get('entry_scope') == 'direct_ring_dependency'
                and row['kind'] == 'undetermined' and row.get('edge_observations')
                and votes.edge and votes.edge[1] == op and votes.edge[3] == row['edge_observations']):
            pending.update(row, method='ring_phase_candidate')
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
