"""Compare Tree progress with a completed round of the same workload."""
from fractions import Fraction


def _profile(event):
    return (tuple(str(event.get(k, '')).lower() for k in
                  ('algorithm', 'protocol', 'op', 'datatype', 'reduction_op')),
            event.get('count'))


def _progress(event):
    channels = {}
    for channel in event.get('channels', ()):
        cid, parent = channel.get('id'), channel.get('tree_parent')
        sent, received = channel.get('send_count'), channel.get('recv_count')
        if (type(cid) is not int or type(parent) is not int or cid in channels or
                type(sent) is not int or type(received) is not int or min(sent, received) < 0):
            return {}
        channels[cid] = parent, sent + received
    return channels


def tree_hang(states, references, threshold_ns):
    """Use rank-local normalized progress and retain ambiguity on ties."""
    result = dict(kind='undetermined', roots=[], method='tree_normalized_progress')
    if any(event.get('duration_ns', 0) < threshold_ns for event in states.values()):
        return dict(result, reason='waiting for a post-threshold snapshot on each Tree rank')

    current = {rank: _progress(event) for rank, event in states.items()}
    for reference in reversed(references):
        if reference.keys() != states.keys() or any(
                _profile(reference[r]) != _profile(event) for r, event in states.items()):
            continue
        scores = {}
        for rank, channels in current.items():
            prior = _progress(reference[rank])
            if (not prior or prior.keys() != channels.keys() or
                    any(prior[cid][0] != parent or amount > prior[cid][1]
                        for cid, (parent, amount) in channels.items())):
                break
            total = sum(amount for _, amount in prior.values())
            if total <= 0:
                break
            scores[rank] = Fraction(sum(amount for _, amount in channels.values()), total)
        if scores.keys() != states.keys():
            continue
        least = min(scores.values())
        candidates = sorted(r for r, score in scores.items() if score == least)
        result.update(reference_op_count=reference[0]['op_count'], progress_fraction={
            rank: float(fraction) for rank, fraction in scores.items()
        })
        if len(candidates) == 1:
            return dict(result, kind='H3', roots=candidates,
                        reason='unique minimum progress relative to a matching completed Tree round')
        return dict(result, candidate_ranks=candidates,
                    reason='multiple Tree ranks have the same minimum normalized progress')
    return dict(result, reason='no comparable completed Tree reference')


def tie_direction(item, states, hosts, history, previous, phases, threshold_ns, gap):
    """Resolve a strict subset tie only from two disjoint windows on one plateau.

    Use retained same-host snapshots only. Counts prove the plateau. Changes in
    waits, after removing inherited pressure, must select the same member in
    both windows. Neither a single cumulative score nor the tie alone votes.
    """
    from .hang_evidence import stalled_interval
    from .tree_wait import directional_scores, preferred_rank, wait_delta
    tied = item.get('candidate_ranks', ())
    if (item.get('method') != 'tree_normalized_progress' or item.get('kind') != 'undetermined'
            or not 1 < len(tied) < len(states) or not phases or set(phases) != set(states)
            or not history or len({hosts.get(r) for r in states}) != 1
            or any(e.get('_terminal_conflict') or e.get('_phase_capacity_lost') for e in states.values())):
        return
    active = not item.get('observed_after_completion')
    plateau = stalled_interval(states, hosts, threshold_ns, previous, history, active=active)
    if not plateau:
        return
    frozen, width = plateau
    lo = max(max(history[r].plateau[0], e['start_mono_ns'],
                 previous[r]['mono_ns'] if e['op_count'] > 1 else 0)
             for r, e in frozen.items())
    hi = min(e['mono_ns'] for e in frozen.values())
    cuts = [{}, {}, {}]
    try:
        for r, series in phases.items():
            end = frozen[r]
            samples = [x for x in series if lo <= x['mono_ns'] <= hi]
            if len(samples) < 3:
                return
            counts = _progress(end)
            if not counts:
                return
            last = None
            for x in samples:
                if (x.get('tree_wait_probe') is not True or x.get('event') != 'snapshot'
                        or x.get('_terminal_conflict') or x.get('_phase_capacity_lost')
                        or any(x[k] != end[k] for k in ('rank','comm_hash','op_count','world_size','start_mono_ns'))
                        or _profile(x) != _profile(end) or _progress(x) != counts
                        or x['duration_ns'] != x['mono_ns'] - x['start_mono_ns']):
                    return
                if last is not None:
                    if last['mono_ns'] >= x['mono_ns']:
                        return
                    wait_delta(x, last)
                last = x
            for cut, x in zip(cuts, (samples[0], samples[len(samples)//2], samples[-1])):
                cut[r] = x
        # Validate absolute endpoint counters too. Subtraction alone could
        # hide saturation, an invalid topology, or a duplicated endpoint.
        for cut in cuts:
            directional_scores(cut)
        agreed = None
        separations = []
        for before, after in zip(cuts, cuts[1:]):
            if max(e['mono_ns'] for e in before.values()) >= min(e['mono_ns'] for e in after.values()):
                return
            winner, sep = preferred_rank({r: wait_delta(after[r], before[r]) for r in states}, gap)
            if winner not in tied or sep <= 0 or (agreed is not None and winner != agreed):
                return
            agreed = winner
            separations.append(sep)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        return
    item.update(kind='H3', roots=[agreed], method='tree_plateau_direction',
                progress_tie=list(tied), tree_wait_gap=min(separations),
                min_local_stall_ms=width/1e6, evidence_scope='tree_wait_deltas',
                reason='two disjoint wait increments agree within a verified Tree plateau')
    item.pop('candidate_ranks', None)


def common_prefix(states, hosts, history, previous, phases, threshold_ns):
    """Recover a shared frozen interval *before the earliest completion*.

    A different long plateau after a peer has already finished cannot
    describe the whole collective. Never concatenate such intervals. Only
    use retained observations and only when full-resolution counters are
    valid and monotone through the terminal event. Exact equality at both
    ends then certifies that no omitted sample between them made progress.
    """
    from .hang_evidence import ProgressHistory, stalled_interval
    if (not phases or not history or phases.keys() != states.keys()
            or history.keys() != states.keys() or threshold_ns <= 0
            or len({hosts.get(r) for r in states}) != 1
            or not any(h.multiple for h in history.values())):
        return
    try:
        if any(e.get('event') != 'complete' or e.get('_phase_capacity_lost')
               or not history[r].valid_completion(e) for r, e in states.items()):
            return
        cutoff = min(e['mono_ns'] for e in states.values())
        prefix = {}
        for r, series in phases.items():
            part = ProgressHistory()
            for e in series:
                if e['mono_ns'] >= cutoff:
                    break
                if e.get('tree_wait_probe') is not True or e.get('_terminal_conflict') or e.get('_phase_capacity_lost'):
                    return
                part.add(e, threshold_ns)
                if part.invalid or part.start != series[0]['mono_ns']:
                    return
            # No second timeout can fit in the unseen suffix. A prefix
            # with a changing counter or incompatible endpoints cannot vote.
            if (part.plateau is None or cutoff - part.last >= threshold_ns
                    or not part.matches(states[r])):
                return
            prefix[r] = part
        if stalled_interval(states, hosts, threshold_ns, previous, prefix):
            return prefix
    except (KeyError, IndexError, AttributeError, ValueError, TypeError):
        return
