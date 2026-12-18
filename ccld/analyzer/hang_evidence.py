"""Use admission and liveness evidence in the clock domain that produced it."""
from collections import defaultdict


def entry_time(event):
    start = event.get('mono_ns') if event.get('event') == 'entered' else event.get('start_mono_ns')
    return start if type(start) is int and 0 <= start <= event.get('mono_ns', -1) else None


def admission_phase(states, hosts, threshold_ns):
    """Find witnessed late entrants and require a post-admission observation."""
    local = defaultdict(list)
    immature = set()
    for rank, event in states.items():
        start = entry_time(event)
        if event.get('event') != 'snapshot' or event.get('duration_ns', 0) < threshold_ns:
            immature.add(rank)
        host = hosts.get(rank) or event.get('host')
        if host and start is not None:
            local[host].append((start, rank, event))
    delayed = {}
    for peers in local.values():
        admitted = max(start for start, _, _ in peers)
        witnesses = [(start, event) for start, _, event in peers
                     if event.get('event') in ('snapshot', 'complete')
                     and event.get('duration_ns', 0) >= threshold_ns]
        for start, rank, event in peers:
            if event['mono_ns'] - admitted < threshold_ns:
                immature.add(rank)
            prefix = max((start - earlier for earlier, witness in witnesses
                          if earlier < start and (witness['event'] != 'complete'
                                                  or witness['mono_ns'] >= start)), default=0)
            if prefix >= threshold_ns:
                delayed[rank] = prefix
    return delayed, sorted(immature)


def exit_witnesses(op, states, losses, hosts):
    """A stamped exit and a later same-host snapshot can be replayed in any order."""
    ranks = {}
    for rank, lost in losses.items():
        host = lost.get('host')
        if (not lost.get('process_exited') or lost.get('partial_record')
                or not host or hosts.get(rank) != host):
            continue
        state = states.get(rank)
        if state is not None and (state.get('event') not in ('entered', 'snapshot')
                                  or state['mono_ns'] > lost['mono_ns']):
            continue
        if state is None and op < lost['op_count']:
            continue
        witnesses = [peer for peer, event in states.items()
                     if peer != rank and hosts.get(peer) == host
                     and event.get('event') == 'snapshot'
                     and event['mono_ns'] > lost['mono_ns']]
        if witnesses:
            ranks[rank] = sorted(witnesses)
    return ranks


def with_exit_witnesses(item, witnesses):
    # A process that witnessed an already verified exit was still alive
    # afterwards. Its own later teardown cannot be the earlier exit.
    surviving = {peer for peers in witnesses.values() for peer in peers}
    earliest = sorted(witnesses.keys() - surviving)
    result = dict(item, category='rank_liveness', roots=[], exit_witnesses=witnesses,
                  evidence_scope='process_exit_and_surviving_collective')
    if len(earliest) == 1:
        return dict(result, kind='rank_exit', roots=earliest,
                    reason='verified process exit followed by a same-host peer waiting on this operation')
    return dict(result, kind='undetermined', candidate_kind='rank_exit',
                candidate_ranks=earliest or sorted(witnesses),
                reason='multiple verified exits cannot be ordered by the surviving peer evidence')
