"""Separate collective admission from Ring service, before window selection.

Only a complete call can vote. The same operation cannot contribute twice,
and the bounded run holds identifiers rather than samples or per-rank series.
"""
from collections import Counter, defaultdict, deque
from statistics import median

if __package__:
    from .admission import vote_horizon_ns
    from .clock_bounds import rank_clock_shifts
    from .service_evidence import _offsets, _series
else:
    from admission import vote_horizon_ns
    from clock_bounds import rank_clock_shifts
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


def entry_bounds(states, hosts, previous, anchors, late, clocks=None, *, origin=None, ordered=None):
    """Return a lower bound on the cohort's fresh gap and an upper bound
    on the common ready time in each rank's clock. No timestamp from a
    different host participates in an ordering without an offset interval.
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
        shifts = rank_clock_shifts(states, hosts, origin, clocks) if clocks else None
        historic = _offsets(states, hosts, anchors, origin)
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
    return gap / 1e6, {r: cutoff - shifts[r][0] for r in states}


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


def paired_pressure(states, threshold, samples=None, ready=None):
    """Find simultaneous sinks using two *different* observers per channel.

    The predecessor waiting for credit and the successor waiting for data
    must both implicate the same member. Separate the two directions before
    subtraction so adjacent sources cannot cancel one another. Every
    channel uses its own directional background. Score units match the
    existing per-rank-volume normalisation.
    """
    raw = {}
    for r, e in states.items():
        anchor = None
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
                    raw[r] = None
                    continue
        prior = {x['id']: x for x in anchor['channels']} if anchor else {}
        raw[r] = {}
        for c in e['channels']:
            cid = c['id']
            p = prior.get(cid)
            if anchor and (not p or any(c[k] != p.get(k) for k in ('ring_prev','ring_next'))):
                return None
            counters = []
            for key in ('wait_credit_spins','wait_data_spins'):
                a, b = (p.get(key) if p else 0), c[key]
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
    hits, excess = Counter(), Counter()
    for r, e in states.items():
        for c in e['channels']:
            p, n, i = raw[c['ring_prev']], raw[c['ring_next']], c['id']
            if p is None or n is None:
                continue
            paired = min(p[i][0] - bg[i][0], n[i][1] - bg[i][1])
            if paired > 0:
                hits[r] += 1
                excess[r] += paired
    return tuple(sorted(r for r in hits if 2 * hits[r] > len(bg)
                        and excess[r] * len(valid) / volume >= threshold))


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


class ServiceSignal:
    """Retain repeatable service evidence below the whole-call alarm gate.

    Faster members are less affected by entry skew. Learn the shortest
    fresh service time on healthy calls separately. This signal cannot
    vote in the main classifier or change its healthy reference.
    """
    def __init__(self):
        self.history = deque(maxlen=31)
        self.ops = deque(maxlen=16)
        self.count = 0
        self.last = None

    def observe(self, states, hosts, previous, base, op, cfg):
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
        if longest <= base:
            self.history.append(shortest)
            return
        if (shortest <= base or longest > base * (1 + cfg.slow_threshold)
                or longest >= cfg.hang_s * 1e3 or len(self.history) < min(self.history.maxlen, max(2, cfg.baseline_rounds))):
            return
        ref = median(self.history)
        if shortest <= ref * (1 + cfg.slow_threshold):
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


class RoleRun:
    """Strong, bilateral evidence uses independent operations, not poll count."""
    def __init__(self):
        self.last = None
        self.count = 0
        self.ops = deque(maxlen=16)
        self.witness = None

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
        if not late:
            # Local simultaneity can hide an entire lagging host. Reject
            # large unexplained duration skew rather than naming a pure S2.
            durations = [e['duration_ns'] for e in states.values()]
            if cross and max(max(durations) - min(durations),
                             max(residuals.values()) - min(residuals.values())) > skew * 1e6:
                pending = 'host-level admission or completion skew is unresolved'
            if set(contenders) - set(senders):
                pending = 'unpaired directional competitor'
                senders = tuple(sorted(set(contenders).union(senders)))
            idle = independent_idle(states, previous, envelope)
            if idle:
                pending = 'new idle interval not explained by previous completion order'
        when = states[0]['mono_ns']
        key = late, senders, scope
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
