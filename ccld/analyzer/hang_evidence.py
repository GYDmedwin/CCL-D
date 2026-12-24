"""Use admission and liveness evidence in the clock domain that produced it."""
from collections import defaultdict
from struct import Struct
from operator import itemgetter

if __package__ and '.' in __package__:
    from ..tools.decode_ccld_binary import ChannelMetrics as _ChannelMetrics
else:
    # Offline JSONL analysis also runs as an independent script.
    _ChannelMetrics = None


_RING_WAITS = Struct('<8xQQ32x')


def _ring_activity(channels):
    # Opening a mutable view would invalidate the progress fast path.
    if type(channels) is _ChannelMetrics and channels._decoded is None:
        return any(data or credit for data, credit in
                   _RING_WAITS.iter_unpack(channels.wait_payload or b''))
    return any(ch.get('wait_data_spins') or ch.get('wait_credit_spins')
               for ch in channels)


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


def interrupted_after_prefix(first, get_states, losses, hosts, world, excluded):
    """An abrupt exit may discard a suffix of its producer's pending writes.

    Walk a contiguous prefix only if all peers except the same exited member
    independently completed every ordinal. Never synthesize a completion for
    the missing member. Only a post-exit survivor can witness interrupted work.
    """
    absent = None
    op = first
    peers = set(range(world))
    while True:
        states = get_states(op)
        if not states or any(e.get('event') not in ('entered', 'snapshot', 'complete')
                             or e.get('_terminal_conflict') or excluded(e) for e in states.values()):
            return None
        if any(str(e.get('op', '')).lower().replace('_', '') not in
               ('allreduce', 'reducescatter', 'allgather', 'broadcast', 'reduce')
               for e in states.values()):
            return None
        for field in ('op', 'datatype', 'count', 'reduction_op'):
            if len({e[field] for e in states.values() if e.get(field) is not None}) > 1:
                return None
        done = {r for r, e in states.items() if e['event'] == 'complete'}
        missing = peers - done
        if absent is None:
            if len(missing) != 1:
                return None
            absent = next(iter(missing))
            loss = losses.get(absent)
            if (not loss or not loss.get('process_exited') or loss.get('partial_record')
                    or not loss.get('host') or loss['host'] != hosts.get(absent)
                    or loss['op_count'] > op):
                return None
        if absent in done or (absent in states and
                               (op > first or states[absent]['mono_ns'] > loss['mono_ns'])):
            return None
        if missing != {absent}:
            # A gap in an independent stream invalidates the alignment.
            if set(states) != peers - {absent} or any(
                    e['event'] != 'snapshot' for e in states.values()):
                return None
            witnesses = exit_witnesses(op, states, losses, hosts)
            if set(witnesses) == {absent}:
                return op, witnesses
            return None
        op += 1


def terminal_admission(op, previous, states, losses, hosts, world, excluded):
    """Locate the first broken collective when shutdown outruns polling.

    A process exit stamp can trail the final sample of *every* peer. The
    collective requires every member, so agreement at a contiguous boundary
    is evidence independent of sampling. Do not infer an actual device wait
    from an enqueue or compare timestamps from different hosts.
    """
    members = set(range(world))
    if (op < 2 or world < 3 or not states or not previous or
            set(previous) != members or set(losses) != members or
            len(states) != world-1 or not states.keys() < members):
        return
    absent, = members - states.keys()
    loss = losses[absent]
    host = hosts.get(absent)
    if (not host or loss.get('host') != host or not loss.get('process_exited')
            or loss.get('partial_record') or loss.get('op_count') != op-1
            or previous[absent]['mono_ns'] > loss['mono_ns']):
        return
    if any(e['event'] != 'complete' or e['op_count'] != op-1 or
           e.get('_terminal_conflict') or e.get('native_p2p') for e in previous.values()):
        return
    signatures = set()
    witnesses = []
    for peer, e in states.items():
        name = str(e.get('op', '')).lower().replace('_', '')
        if (name not in ('allreduce','allgather','reducescatter','broadcast','reduce')
                or e['event'] not in ('entered','snapshot') or e['op_count'] != op
                or e.get('native_p2p') or e.get('_terminal_conflict') or excluded(e)
                or not e.get('count') or not e.get('datatype')):
            return
        signatures.add((name,e['count'],e['datatype'],e.get('reduction_op'),e.get('root')))
        other = losses[peer]
        if other.get('partial_record') or other['op_count'] < op:
            return
        if hosts.get(peer) != host:
            continue
        if (other.get('host') != host or not other.get('process_exited') or
                other['mono_ns'] <= loss['mono_ns']):
            return
        # An active sample or further submission distinguishes a peer
        # engaged in this operation from a lone, truncated final record.
        if e['event'] == 'snapshot' or other['op_count'] > op:
            witnesses.append(peer)
    if len(signatures) != 1 or len(witnesses) < 2:
        return
    return dict(kind='rank_exit', root_kind='H1', category='rank_liveness',
                roots=[absent], attribution_status='inferred', provisional=False,
                evidence_scope='terminal_collective_admission',
                confirmation_basis='verified_exit_and_unique_admission_gap',
                completed_prefix_op=op-1, admitted_ranks=sorted(states),
                exit_witness_ranks=sorted(witnesses),
                reason='verified exit at the last complete boundary; all other members entered the next collective')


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


def _progress(event):
    """Cumulative counters on exactly one channel layout, never rates or waiter spins."""
    channels = event.get('channels')
    if not channels:
        return None
    size = len(channels)
    if size != event.get('n_channels', size):
        return None
    summary = getattr(channels, 'counter_summary', None)
    if summary is not None and (counters := summary()) is not None:
        # Keep the returned mapping private to this history. Mutating a
        # decoded event must never alter another operation's evidence.
        return counters[0].copy() if counters[0] is not None else None
    vector = {}
    for channel in channels:
        if not isinstance(channel, dict):
            return None
        cid = channel.get('id')
        send, recv = channel.get('send_count'), channel.get('recv_count')
        if (type(cid) is not int or cid in vector or type(send) is not int
                or type(recv) is not int or min(send, recv) < 0):
            return None
        vector[cid] = (channel.get('tree_parent'), send, recv)
    return vector


def _continues(before, after):
    if not before or not after or before.keys() != after.keys():
        return False
    for cid, (parent, send, recv) in before.items():
        p, s, r = after[cid]
        if p != parent or s < send or r < recv:
            return False
    return True


_OP_FIELDS = ('comm_hash', 'op_count', 'rank', 'world_size', 'start_mono_ns',
              'op', 'count', 'datatype', 'algorithm', 'protocol', 'reduction_op')
_operation_fields = itemgetter(*_OP_FIELDS)


def _operation(event):
    if type(event) is dict:
        try:
            return _operation_fields(event)
        except KeyError:
            pass
    return tuple(event.get(k) for k in _OP_FIELDS)


class ProgressHistory:
    """Fixed space per pending member, independent of the number of polls.

    Keep the current monotone counter run and one timeout-length plateau.
    Neither a completion nor a missing sample can manufacture a plateau.
    Different long plateaus cannot safely be combined after recovery. A
    live cut can still prove a new plateau from its own latest observations.
    """
    __slots__ = ('key', 'start', 'last', 'vector', 'plateau', 'plateau_wait', 'first_timeout', 'invalid', 'multiple', '_payload', '_active')

    def __init__(self):
        self.key = self.last = self.vector = self.plateau = self.first_timeout = None
        self.plateau_wait = False
        self.invalid = self.multiple = False
        self._payload = self._active = None

    def add(self, sample, threshold_ns):
        if self.invalid:
            return
        stamp = sample.get('mono_ns', -1)
        start = sample.get('start_mono_ns')
        if (sample.get('event') != 'snapshot' or type(start) is not int or not 0 <= start <= stamp
                or sample.get('duration_ns') != stamp - start):
            self.invalid = True
            return
        # Only an unexposed binary view guarantees that the bytes are
        # authoritative. Never retain the view or consult a mutable dictionary
        # from another observation. The previous vector is our own copy.
        channels = sample.get('channels')
        payload = (channels.payload if type(channels) is _ChannelMetrics
                   and channels._decoded is None and type(channels.payload) is bytes else None)
        repeated = payload is not None and payload == self._payload
        if repeated:
            # Preserve the per-sample declared dimension check.
            size = len(channels)
            repeated = sample.get('n_channels', size) == size
        vector = self.vector if repeated else _progress(sample)
        if self.last is None:
            self.key = _operation(sample)
            self.start = stamp
        elif (stamp < self.last or _operation(sample) != self.key
              or (not repeated and not _continues(self.vector, vector))):
            self.invalid = True
            return
        elif not repeated and vector != self.vector:
            if stamp == self.last:
                self.invalid = True
                return
            self.start = stamp
        elif stamp - self.start >= threshold_ns:
            if self.plateau is not None and self.plateau[0] != self.start:
                self.multiple = True
            self.plateau = (self.start, stamp, vector)
            # Preserve evidence at the plateau, not at a later completion.
            self.plateau_wait = bool(sample.get("wait_probe") and _ring_activity(channels))
        if self.first_timeout is None and stamp - start >= threshold_ns:
            self.first_timeout = stamp
        self.last = stamp
        self.vector = vector
        # Invalid or duplicate IDs never qualify for the identity shortcut.
        self._payload = payload if vector else None
        if self._payload is not None and not repeated:
            self._active = channels.counter_summary()[1]

    def extend_snapshot(self, sample, prior, threshold_ns, *, owned=False):
        """Return the carried snapshot only on an exact counter plateau.

        The current event still has its own timestamp, wait observations and
        progress marker. Both views must be immutable and unexposed. Never
        infer a zero from a missing or already decoded channel.
        """
        stamp = sample['mono_ns']
        old, new = prior.get('channels'), sample.get('channels')
        if (self.invalid or not self._payload or type(new) is not _ChannelMetrics
                or type(old) is not _ChannelMetrics or old._decoded is not None or new._decoded is not None
                or type(new.payload) is not bytes or type(old.payload) is not bytes
                or new.payload != self._payload or old.payload != self._payload
                or prior['mono_ns'] != self.last or stamp < self.last
                or type(sample.get('start_mono_ns')) is not int
                or _operation(sample) != self.key or prior.get('start_mono_ns') != self.key[4]
                or sample['duration_ns'] != stamp - self.key[4]
                or sample.get('n_channels') != len(new) or prior.get('n_channels') != len(old)):
            return None
        # A plateau can cross either timeout boundary even when no count
        # changes. Let the ordinary transition handle those observations.
        if sample['duration_ns'] >= threshold_ns:
            return None
        # The rolling decoder transfers ownership of the new dictionary.
        # Public/live inputs may be shared and must not be modified.
        out = sample if owned else sample.copy()
        if self._active or prior.get('_progress_seen') or prior.get('first_progress_observed_mono_ns') is not None:
            out['_progress_seen'] = True
        else:
            out['_last_zero_ns'] = max(sample.get('_last_zero_ns', 0), self.last)
        self.last = stamp
        return out

    def matches(self, end):
        return not self.multiple and self.valid_completion(end)

    def valid_completion(self, end):
        """Check the full sequence independently of which interval is examined."""
        return (not self.invalid and not end.get('_terminal_conflict')
                and end.get('event') == 'complete' and _operation(end) == self.key
                and self.last <= end['mono_ns'] and entry_time(end) is not None
                and end['duration_ns'] == end['mono_ns'] - end['start_mono_ns']
                and _continues(self.vector, _progress(end)))

    def current_plateau(self, event):
        """A past plateau cannot describe a snapshot that has since advanced."""
        if (self.invalid or not self.vector or self.plateau is None
                or self.plateau[:2] != (self.start, self.last)
                or event.get('event') != 'snapshot' or event.get('mono_ns') != self.last
                or _operation(event) != self.key or _progress(event) != self.vector):
            return None
        return self.plateau

    def before_completion(self, end):
        if self.plateau is None or not self.matches(end):
            return None
        return self.plateau


def witnessed_admission(delayed, states, hosts, threshold_ns, previous, samples):
    """Bound a recovered absence by an actual local timeout before entry.

    A long terminal callback or a delayed reader cannot create this witness.
    Clip the interval to previous local completions so that work still queued
    behind the preceding collective cannot count toward an admission timeout.
    """
    op = states[0]['op_count']
    if op > 1 and (not previous or previous.keys() != states.keys()):
        return None
    drained = defaultdict(int)
    for rank, end in states.items():
        host = hosts.get(rank)
        start = entry_time(end)
        if (not host or start is None or end.get('_terminal_conflict')
                or end['duration_ns'] != end['mono_ns'] - start):
            return None
        if op > 1:
            pred = previous[rank]
            if (pred['op_count'] != op - 1 or pred['event'] != 'complete'
                    or pred.get('_terminal_conflict')):
                return None
            drained[host] = max(drained[host], pred['mono_ns'])
    witnesses = {}
    for rank in delayed:
        host = hosts[rank]
        entry = states[rank]['start_mono_ns']
        for peer, sample in samples.items():
            if peer in delayed or hosts.get(peer) != host or sample.first_timeout is None:
                continue
            begin = max(drained[host], states[peer]['start_mono_ns'])
            if (any(begin + threshold_ns <= stamp < entry
                    for stamp in (sample.first_timeout, sample.last)) and sample.matches(states[peer])):
                witnesses[rank] = peer
                break
    # Never turn partial support for a cohort into an isolated culprit.
    return witnesses if witnesses.keys() == delayed.keys() else None


def stalled_interval(states, hosts, threshold_ns, previous, samples, *, active=False):
    """Require a common plateau on each host after admission and predecessor drain.

    Hosts can have arbitrary clock offsets. Join their local evidence only by
    collective identity. The returned duration is the minimum local span, not
    a cross-host wall-clock estimate or a claim of simultaneous observation.
    """
    if not samples or states.keys() != samples.keys():
        return None
    groups, frozen = {}, {}
    op = states[0]['op_count']
    if op > 1 and (not previous or previous.keys() != states.keys()):
        return None
    for rank, end in states.items():
        host = hosts.get(rank)
        plateau = (samples[rank].current_plateau(end) if active
                   else samples[rank].before_completion(end))
        if not host or plateau is None:
            return None
        begin, stamp, counts = plateau
        if op > 1:
            pred = previous[rank]
            if (pred['op_count'] != op - 1 or pred['event'] != 'complete'
                    or pred.get('_terminal_conflict')):
                return None
            begin = max(begin, pred['mono_ns'])
        low, high = groups.get(host, (begin, stamp))
        groups[host] = max(low, begin, end['start_mono_ns']), min(high, stamp)
        channels = [dict(id=cid, tree_parent=p, send_count=s, recv_count=r)
                    for cid, (p, s, r) in counts.items()]
        frozen[rank] = dict(end, event='snapshot', mono_ns=stamp,
                            _plateau_wait=samples[rank].plateau_wait,
                            duration_ns=stamp - end['start_mono_ns'], channels=channels)
    width = min(hi - lo for lo, hi in groups.values())
    if width < threshold_ns:
        return None
    delayed, immature = admission_phase(frozen, hosts, threshold_ns)
    if delayed or immature:
        return None
    return frozen, width
