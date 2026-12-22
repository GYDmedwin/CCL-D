"""Cross-host Ring input evidence from two private markers on the consumer stream.

A release observation is an upper bound. A not-ready observation is a
lower bound. Never infer event timing from the time of the host API call.
"""
if __package__:
    from .clock_bounds import rank_clock_shifts
    from .ring_roles import _valid_ring_marks
    from .ring_wait import graph_wait_scores
    from .service_evidence import _series
else:
    from clock_bounds import rank_clock_shifts
    from ring_roles import _valid_ring_marks
    from ring_wait import graph_wait_scores
    from service_evidence import _series

MS = 1000000


def interval(e):
    """Return the prior queue, front, last blocked and first ready bounds."""
    span = e.get('_stream_span')
    if not isinstance(span, tuple) or len(span) != 4 or any(type(x) is not int for x in span):
        return None
    q, h, p, r = span
    start, end = e['start_mono_ns'], e['mono_ns']
    if not (0 < start < end and start <= h <= r <= end):
        return None
    if q and not start <= q <= h:
        return None
    if p and not h <= p <= r:
        return None
    return span


def upper(states):
    """Worst possible exposure after accounting for certified queue time."""
    worst = total = 0
    for e in states.values():
        v = interval(e)
        if not v:
            return None
        worst = max(worst, v[3] - max(v[0], e['start_mono_ns']))
        total = max(total, v[3] - e['start_mono_ns'])
    return worst, total


def pending_ceiling(states, gate):
    """Upper bound on *common* service, even without a cross-host clock.

    A not-ready observation precedes the start of this rank's contribution.
    Its own completion is an upper bound on the first completion. Thus the
    interval remaining on this rank bounds the common tail from above. This
    vetoes whole-call votes only. It cannot identify an upstream producer.
    """
    for rank, e in states.items():
        if e['duration_ns'] <= gate:
            continue
        span = interval(e)
        if not span:
            continue
        stop = max(span[0], span[2])
        if stop > e['start_mono_ns'] and e['mono_ns'] - stop <= gate:
            return dict(input_boundary_rank=rank,
                        pre_service_lower_ms=(stop-e['start_mono_ns'])/MS,
                        common_service_upper_ms=(e['mono_ns']-stop)/MS)


def explain(op, states, hosts, previous, samples, clocks, refs, history, normal, cfg):
    if not history or not normal or len(refs) != 3 or len(history) != 3:
        return
    if not any(e['_stream_span'][0] or e['_stream_span'][2] for e in states.values()
               if isinstance(e.get('_stream_span'),tuple) and len(e['_stream_span']) == 4):
        return
    try:
        return _explain(op, states, hosts, previous, samples or {}, clocks, refs, history, normal, cfg)
    except (TypeError, KeyError, ValueError, IndexError, StopIteration):
        return


def _explain(op, states, hosts, previous, samples, clocks, refs, history, normal, cfg):
    if (not previous or set(previous) != set(states) or len(states)<3 or
            [r[1][0] for r in refs] != [v[0] for v in history] or
            any(not x[1] for x in history)):
        return
    spans = {r:interval(e) for r,e in states.items()}
    if not all(spans.values()):
        return
    # The measured interval must clear a matched healthy upper bound. A
    # median of three protects against one delayed probe without a fixed timer.
    limit, total_limit = [sorted(x[1][i] for x in history)[1] * (1 + cfg.slow_threshold)
                          for i in (0, 1)]
    # Separate the queue before a wait from time bracketed by that wait.
    # The latter's tight reference cannot be used to promote a normal queue.
    witnesses = {}
    for k, (q, h, p, _) in spans.items():
        start = states[k]['start_mono_ns']
        if states[k].get('_stream_prefix'):
            if q or h != start:
                return
            if p-start > total_limit:
                witnesses[k] = ('stream_backlog', start, p, total_limit)
        elif p-h > limit:
            witnesses[k] = ('async_wait_interval', h, p, limit)
        elif q-start > total_limit:
            witnesses[k] = ('queue_before_wait', start, q, total_limit)
    if len(witnesses) != 1:
        return
    src, = witnesses
    origin, head, blocked, limit = witnesses[src]
    q, h, p, released = spans[src]
    if any(e['event'] != 'complete' or e['op_count']!=op or e['rank']!=k
           or e['world_size']!=len(states) or e['comm_hash']!=states[src]['comm_hash']
           or e.get('_phase_capacity_lost') or e.get('_terminal_conflict')
           or not _valid_ring_marks(e,samples.get(k,()))
           or _series(e,samples.get(k,())) is None or
           any(z.get('_terminal_conflict') or z.get('_phase_capacity_lost') or
               z.get('reduction_op')!=e.get('reduction_op') for z in samples.get(k,()))
           for k,e in states.items()):
        return
    # A single host already supplies one monotonic clock. Never require
    # a clock server there or assume a zero offset between different hosts.
    if hosts and hosts.get(src) and all(hosts.get(k) == hosts[src] for k in states):
        shifts = dict.fromkeys(states, (0, 0))
    elif clocks:
        shifts = rank_clock_shifts(states, hosts, src, clocks)
    else:
        return
    if not shifts or any(lo>hi for lo,hi in shifts.values()):
        return
    # The claimed common wave cannot finish on any member before this
    # dependency is released, even under the most favorable clock bound.
    if any(e['mono_ns'] + shifts[r][1] < blocked for r,e in states.items()):
        return
    # The other participants must already be past their wait. The prior
    # operation must have completed too. Upper bounds make this conservative.
    cut=max(head,max(previous[r][1]+shifts[r][1] for r in states),
            max(v[3]+shifts[r][1] for r,v in spans.items() if r!=src))
    if blocked-cut<=limit:
        return
    graph_wait_scores(states)
    edges={r:{ch['id']:ch for ch in e['channels']} for r,e in states.items()}
    hits={}
    for rank, group in edges.items():
        for cid,c in group.items():
            peer=c['ring_next']
            neighbor=edges[peer][cid]
            if (neighbor['ring_prev'] != rank or not c['send_count']
                    or neighbor['recv_count'] != c['send_count']):
                return
            if rank!=src or not neighbor['wait_data_spins']:
                continue
            first=neighbor.get('first_data_wait_observed_mono_ns')
            if type(first) is not int:
                continue
            observed=first+shifts[peer][1]
            if not states[peer]['start_mono_ns'] <= first < states[peer]['mono_ns']:
                return
            if blocked-max(cut, observed)>limit:
                hits[peer]=min(hits.get(peer,blocked),max(cut,observed))
    if not hits:
        return
    # Only isolate an input interval. It cannot identify the producer
    # kernel, or explain a separate transport fault after input readiness.
    residual=max(e['mono_ns']+shifts[r][1] for r,e in states.items())-blocked
    if residual<0:
        return
    # A nonblocking observation just before the exact source record is
    # independent of the consumer's wait. Never promote it to kernel blame.
    source = states[src].get('_source_at_record', 'unknown')
    if source not in ('unknown','ready','pending') or (states[src].get('_stream_prefix') and source!='unknown'):
        return
    support = ('source_ready' if source == 'ready' else
               'source_unobserved' if source == 'unknown' else
               'source_pending_at_wait_boundary' if origin == 'async_wait_interval' else
               'source_pending_with_prior_queue')
    prefix = origin != 'async_wait_interval'
    return dict(kind='undetermined', roots=[], group='ring-entry',
                method='consumer_stream_interval', evidence_scope='input_phase',
                input_origin=origin, producer_verified=False,
                source_stream_at_record=source, input_dependency_support=support,
                input_boundary='submission_stream' if prefix else 'hipStreamWaitEvent',
                confirmed_input_ranks=[src], data_wait_observers=sorted(hits),
                supporting_ops=[op], anchor_ops=[v[0] for v in history],
                queue_lower_ms=max(0,q-states[src]['start_mono_ns'])/MS,
                stream_blocked_lower_ms=(blocked-head)/MS,
                wait_interval_lower_ms=(0 if prefix else blocked-head)/MS,
                exposed_wait_lower_ms=(blocked-min(hits.values()))/MS,
                reference_limit_ms=limit/MS, service_upper_ms=residual/MS,
                service_status=('within_reference' if residual<=normal*(1+cfg.slow_threshold)
                                else 'unresolved'),
                reason=('submission stream not ready while peer waited; producer cause unverified'
                        if prefix else 'peer waited during a stream wait interval; producer cause unverified'))
