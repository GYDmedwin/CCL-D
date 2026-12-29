#!/usr/bin/env python3
"""Experimental three-round Ring wait scoring; an explicit slow gate is required."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path
import statistics
import time


if __package__:
    from .admission import WindowSupport
    from .clock_bounds import rank_clock_shifts
    from .service_evidence import service_witness
    from .ring_roles import entry_bounds
else:
    from admission import WindowSupport
    from clock_bounds import rank_clock_shifts
    from service_evidence import service_witness
    from ring_roles import entry_bounds


PHASE_WINDOW_NS = 2_500_000
PHASE_ENTRY_GAP_NS = 1_000_000
WAIT_FIELDS = ('wait_data_spins', 'wait_credit_spins')


def graph_wait_scores(states: dict[int, dict]) -> dict:
    """Compute the historical per-rank-volume score over actual Ring edges."""
    ranks = set(states)
    if ranks != set(range(len(ranks))) or len(ranks) < 3:
        raise ValueError('a complete communicator with at least three ranks is required')
    if any(states[r].get('wait_probe') is not True for r in ranks):
        raise ValueError('Ring wait probe is unavailable on at least one rank')
    maps = {r: {c.get('id'): c for c in states[r].get('channels', [])} for r in ranks}
    ids = set(maps[0])
    if (not ids or any(type(i) is not int for i in ids) or
            any(set(maps[r]) != ids or len(maps[r]) != len(states[r].get('channels', [])) for r in ranks)):
        raise ValueError('missing, duplicate, or inconsistent channel sets')
    delta: dict[int, int] = defaultdict(int)
    volume = 0
    ordered = sorted(ranks)
    for cid in sorted(ids):
        for r in ordered:
            c = maps[r][cid]
            nxt, prev = c.get('ring_next'), c.get('ring_prev')
            if (type(nxt) is not int or type(prev) is not int or nxt not in ranks or prev not in ranks or
                    nxt == r or prev == r or maps[nxt][cid].get('ring_prev') != r or
                    maps[prev][cid].get('ring_next') != r):
                raise ValueError(f'channel {cid}: invalid Ring links')
            credit, data = c.get('wait_credit_spins'), maps[nxt][cid].get('wait_data_spins')
            if type(credit) is not int or credit < 0 or type(data) is not int or data < 0:
                raise ValueError(f'channel {cid}: invalid wait values')
            delta[r] += data - credit
            delta[nxt] += credit - data
            volume += credit + data
        seen, node = set(), 0
        while node not in seen:
            seen.add(node)
            node = maps[node][cid]['ring_next']
        if node != 0 or seen != ranks:
            raise ValueError(f'channel {cid}: topology is not one Ring')
    if not volume:
        return {'status': 'unavailable', 'scores': None, 'forced_top_ranks': [], 'top_gap': None}
    scores = {r: delta[r] * len(ranks) / (2 * volume) for r in sorted(ranks)}
    values = sorted(scores.values(), reverse=True)
    top = values[0]
    return {'status': 'exploratory', 'scores': {str(r): v for r, v in scores.items()},
            'forced_top_ranks': [r for r, value in scores.items()
                                 if math.isclose(value, top, rel_tol=1e-12, abs_tol=1e-12)],
            'top_gap': values[0] - values[1]}


def completed_rounds(directory: Path, protocol: str, operations: tuple[int, ...] = (4, 5, 6)) -> tuple[dict, str]:
    """Read one complete 8-rank, one-host communicator, rejecting ambiguous traces."""
    states = {op: {} for op in operations}
    inits, signatures = {}, set()
    files = sorted(Path(directory).glob('*.jsonl'))
    if not files:
        raise ValueError('no decoded trace files')
    for path in files:
        with path.open('rb') as stream:
            for line in stream:
                if not line.endswith(b'\n'):
                    continue  # live decoder has not finished this line
                event = json.loads(line)
                kind = event.get('event')
                if kind in ('dropped', 'coverage_gap'):
                    raise ValueError('trace contains a dropped record or coverage gap')
                rank = event.get('rank')
                if kind == 'comm_init':
                    if rank in inits:
                        raise ValueError('duplicate rank initialization or multiple communicators')
                    inits[rank] = event
                elif kind == 'complete' and event.get('op_count') in states:
                    op = event['op_count']
                    if rank in states[op]:
                        raise ValueError('duplicate rank completion')
                    if (event.get('algorithm'), event.get('protocol')) != ('RING', protocol.upper()):
                        raise ValueError('actual algorithm or protocol differs')
                    states[op][rank] = event
                    signatures.add((event.get('count'), event.get('datatype'), event.get('n_channels')))
    if (set(inits) != set(range(8)) or len({e.get('comm_hash') for e in inits.values()}) != 1 or
            any(e.get('world_size') != 8 or e.get('poll_us') != 200 for e in inits.values())):
        raise ValueError('requires one complete 8-rank communicator with a 200 us polling interval')
    hosts = {e.get('host') for e in inits.values()}
    if len(hosts) != 1 or not isinstance(next(iter(hosts)), str) or not next(iter(hosts)):
        raise ValueError('single-host communicator identity is unavailable')
    if any(set(group) != set(range(8)) for group in states.values()) or len(signatures) != 1:
        raise ValueError('incomplete ranks or inconsistent workload signature')
    comm = next(iter(inits.values())).get('comm_hash')
    if any(e.get('comm_hash') != comm or e.get('world_size') != 8 or e.get('op') != 'AllReduce'
           for group in states.values() for e in group.values()):
        raise ValueError('completed operation does not match the communicator or AllReduce')
    return states, comm


def decide(states: dict, threshold: float, slow_confirmed: bool) -> dict:
    """Apply the three-round median/majority rule only after a confirmed slow event."""
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError('threshold must be finite and positive')
    if not slow_confirmed:
        return {'status': 'indeterminate', 'detected': None, 'candidate_ranks': [],
                'reason': 'matching slow diagnosis has not been confirmed'}
    if len(states) != 3:
        raise ValueError('exactly three completed operations are required')
    metrics = [graph_wait_scores(group) for _, group in sorted(states.items())]
    gaps = [m['top_gap'] for m in metrics]
    if any(gap is None for gap in gaps):
        return {'status': 'indeterminate', 'detected': None, 'candidate_ranks': [],
                'reason': 'normalization is unavailable'}
    detected = statistics.median(gaps) >= threshold
    votes = Counter(m['forced_top_ranks'][0] for m in metrics
                    if m['top_gap'] >= threshold and len(m['forced_top_ranks']) == 1)
    return {'status': 'evaluated', 'detected': detected,
            'candidate_ranks': [r for r, n in sorted(votes.items()) if n >= 2] if detected else [],
            'trial_median_gap': statistics.median(gaps), 'operation_gaps': gaps,
            'qualifying_votes': dict(sorted(votes.items()))}


def phase_boundaries(states, snapshots, hosts):
    """Bracket the last entry with observed samples on the same host clock."""
    if not snapshots or len(states) < 3:
        return None
    clock_hosts = {hosts.get(rank) for rank in states}
    if len(clock_hosts) != 1 or not all(isinstance(h, str) and h for h in clock_hosts):
        return None
    if any(type(event.get('start_mono_ns')) is not int for event in states.values()):
        return None
    ordered = sorted((e['start_mono_ns'], rank) for rank, e in states.items())
    cutoff, last = ordered[-1]
    if cutoff - ordered[-2][0] <= PHASE_ENTRY_GAP_NS or any(e['mono_ns'] < cutoff for e in states.values()):
        return None
    bounds = {}
    for rank, final in states.items():
        if rank == last:
            continue
        before, after = None, final if final['mono_ns'] <= cutoff + PHASE_WINDOW_NS else None
        for event in snapshots.get(rank, ()):
            if event.get('start_mono_ns') != final['start_mono_ns']:
                continue
            when = event['mono_ns']
            if cutoff - PHASE_WINDOW_NS <= when <= cutoff and (before is None or when > before['mono_ns']):
                before = event
            if cutoff <= when <= cutoff + PHASE_WINDOW_NS and (after is None or when < after['mono_ns']):
                after = event
        if before is None or after is None:
            return None
        bounds[rank] = before, after
    return last, bounds


def phase_vote(states, boundaries, gap):
    """Vote only when subtraction on both sides produces the same strong root."""
    last, bounds = boundaries
    roots = []
    for index in range(2):
        views = {}
        for rank, final in states.items():
            baseline = bounds[rank][index] if rank != last else None
            rows = {c.get('id'): c for c in baseline['channels']} if baseline is not None else {}
            if baseline is not None and (baseline.get('wait_probe') is not True or
                    set(rows) != {c.get('id') for c in final['channels']} or len(rows) != len(baseline['channels'])):
                return None
            channels = []
            for channel in final['channels']:
                old = rows.get(channel.get('id'))
                if old is not None and any(old.get(k) != channel.get(k) for k in ('ring_prev', 'ring_next')):
                    return None
                deltas = {}
                for field in WAIT_FIELDS:
                    end = channel.get(field)
                    start = old.get(field) if old is not None else 0
                    if type(end) is not int or type(start) is not int or not 0 <= start <= end:
                        return None
                    deltas[field] = end - start
                channels.append(dict(channel, **deltas))
            views[rank] = dict(final, channels=channels)
        score = graph_wait_scores(views)
        candidates = score['forced_top_ranks']
        if len(candidates) != 1 or score['top_gap'] < gap or candidates[0] == last:
            return None
        roots.append(candidates[0])
    return roots[0] if roots[0] == roots[1] else None


class FirstSendHistory:
    """Local service, measured before a Ring chunk can inherit a receive.

    The wait record reports only non-empty, credit-free initial sends. Ticks
    are comparable within a device, never used to order different clocks.
    """
    def __init__(self, cfg):
        self.reference = deque(maxlen=max(3, cfg.baseline_rounds))
        self.prior = None

    def observe(self, op, states, admission, cfg, learning, base_ms):
        prior, self.prior = self.prior, None
        if len(states) < 3 or any(not e.get('_first_send') or e.get('_terminal_conflict')
                or e.get('protocol','').lower() != 'simple' or e.get('_coverage_lost')
                or e.get('_phase_capacity_lost') for e in states.values()):
            return
        measures = {r:tuple(e['_first_send']) for r,e in states.items()}
        if any(len(m)!=3 or any(type(v) is not int for v in m) or not 0<m[1]<=m[2]<1<<63
               or not 0<m[0]<1<<len(states[r]['channels']) for r,m in measures.items()):
            return
        late = admission.delayed_rank if admission else None
        if late is None:
            if learning:
                self.reference.append(measures)
            return
        if (len(self.reference)<3 or late not in states or not base_ms or base_ms<=0 or
                admission.max_excess_ns <= base_ms*(1+cfg.slow_threshold)*1e6):
            return
        # Use the smallest candidate interval versus the historical upper
        # tail of maxima, normalized per rank. Reject cohort-wide shifts.
        ratios = {}
        for r,(mask,least,most) in measures.items():
            samples = [row[r][2] for row in self.reference
                       if r in row and row[r][0] & mask == mask]
            if len(samples)<3:
                return
            m = statistics.median(samples)
            upper = m+6*statistics.median(abs(s-m) for s in samples)
            ratios[r] = least/upper
        factor = 1+cfg.slow_threshold
        suspects = [r for r in states if ratios[r]>factor]
        if len(suspects)!=1 or suspects[0]==late:
            return
        sender = suspects[0]
        if ratios[sender]<=factor*max(1,statistics.median(ratios.values())):
            return
        # The receiving side must have been present, its Ring link must
        # point back and it must have waited for data. A late successor
        # cannot corroborate a service stall that overlaps its own absence.
        channels = list(states[sender]['channels'])
        lookup = {r:{q.get('id'):q for q in st['channels']} for r,st in states.items()}
        if any(len(v)!=len(channels) for v in lookup.values()):
            return
        support = []
        for i,ch in enumerate(channels):
            if not measures[sender][0] & (1<<i):
                continue
            dst=ch.get('ring_next')
            if dst==late:
                continue
            other=lookup.get(dst,{}).get(ch.get('id'),{})
            if (dst==sender or other.get('ring_prev')!=sender or
                    not ch.get('send_count') or not other.get('recv_count') or
                    not other.get('wait_data_spins') or
                    states[dst].get('start_mono_ns',0) >= states[late].get('start_mono_ns',0)):
                continue
            support.append(ch['id'])
        if len(support)<2 or service_ceiling(states[sender],base_ms,cfg.slow_threshold) is not None:
            return
        key=late,sender
        count=prior[2]+1 if prior and prior[:2]==(op-1,key) else 1
        self.prior=(op,key,count)
        if count<max(2,cfg.repeats):
            return
        return dict(late=late, sender=sender, credit_free_channels=support,
                    admission_confirmed=admission.confirmed_rank==late,
                    first_send_min_ticks=measures[sender][1],
                    first_send_ratio=round(ratios[sender],3), service_repetitions=count)


def confirm_first_send(item, proof):
    """Join a positive send certificate with a separately supported admission.

    The rate classifier offers provisional candidates for the opposite
    component. Only a confirmed component or a measured veto can overrule a
    new certificate. A missing suffix vote alone proves neither component.
    """
    if not proof or not item or item.get('service_status') == 'bounded_by_input_wait':
        return item
    late, sender = proof['late'], proof['sender']
    if sender == late or item.get('communication_roots'):
        return item
    known = (item.get('kind') == 'S1' and item.get('roots') == [late]
             and item.get('compute_roots') == [late])
    unresolved = (item.get('kind') == 'undetermined' and not item.get('roots')
                  and item.get('service_status') == 'direction_unresolved'
                  and item.get('compute_candidates') == [late] and proof['admission_confirmed'])
    if not (known or unresolved):
        return item
    out = dict(item, kind='S3', roots=sorted([late, sender]), compute_roots=[late],
               communication_roots=[sender], method='independent_entry_and_initial_send',
               service_scope='credit_free_send_before_receive', first_send_proof=proof,
               reason='repeated admission delay and independent credit-free send delay')
    for key in ('compute_candidates', 'communication_candidates', 'service_status'):
        out.pop(key, None)
    if item.get('method'):
        out['entry_method']=item['method']
    return out




def local_service_split(states, snapshots, hosts, previous, admission, base_ms, cfg):
    """Independent launch and service evidence for a co-located Ring.

    Different members can leave their preceding operation at different
    instants. A late *gap* may not give the latest absolute submission.
    Compare each gap with the same member's history. Only the later device
    frontier is allowed to delimit a common service interval.
    """
    if (not admission or admission.confirmed_rank is None or not previous or not snapshots
            or states.keys() != previous.keys() or not base_ms or base_ms <= 0
            or len({hosts.get(r) for r in states}) != 1 or not hosts.get(0)):
        return None
    late = admission.confirmed_rank
    limit = base_ms * (1 + cfg.slow_threshold) * 1e6
    if late not in states or admission.max_excess_ns <= limit:
        return None
    ready, ends, gaps = [], [], {}
    for rank, final in states.items():
        start, end = final.get('start_mono_ns'), final.get('mono_ns')
        prev = previous[rank][1]
        if (any(type(t) is not int for t in (start, end, prev)) or not 0 < prev <= start < end
                or final.get('duration_ns') != end - start or final.get('_phase_capacity_lost')
                or final.get('_terminal_conflict') or final.get('wait_probe') is not True):
            return None
        mark = _stream_interval(final)
        if not mark or not final.get('_stream_prefix'):
            return None
        gaps[rank] = start - prev
        ready.append(mark[3])
        ends.append(end)
    if gaps[late] - max(gaps[r] for r in states if r != late) <= limit:
        return None
    cutoff, stop = max(ready), min(ends)
    if stop - cutoff <= limit:
        return None
    bounds = {}
    for rank, final in states.items():
        # The full call and the suffix must agree. A missing, stale or
        # ambiguous post-ready sample provides no extra attribution.
        eligible = [s for s in snapshots.get(rank, ())
                    if s.get('start_mono_ns') == final['start_mono_ns']
                    and s.get('op_count') == final.get('op_count')
                    and s.get('rank') == rank and s.get('comm_hash') == final.get('comm_hash')
                    and type(s.get('mono_ns')) is int and cutoff < s['mono_ns'] < stop - limit]
        if not eligible:
            return None
        first = min(eligible, key=lambda s: s['mono_ns'])
        if sum(v['mono_ns'] == first['mono_ns'] for v in eligible) != 1:
            return None
        bounds[rank] = None, first
    try:
        service = phase_vote(states, (None, bounds), cfg.ring_wait_gap)
    except (KeyError, ValueError, TypeError):
        return None
    if service is None or service == late:
        return None
    return late, service, (stop - cutoff) / 1e6


def confirm_local_split(item, witness):
    """A second cause requires an already confirmed directional service rank."""
    if (not witness or not item or item.get('kind') != 'S2'
            or item.get('service_status') == 'bounded_by_input_wait'
            or item.get('communication_roots') != [witness[1]] or item.get('roots') != [witness[1]]):
        return item
    late, sender, shared_ms = witness
    out = dict(item, kind='S3', roots=sorted([late, sender]), compute_roots=[late],
               communication_roots=[sender], method='rank_local_admission_and_ring_suffix',
               entry_scope='repeated_rank_local_gap_after_predecessor',
               service_scope='post_ready_ring_direction', shared_service_ms=shared_ms,
               reason='repeated excess after local predecessor and independent post-ready Ring wait')
    if item.get('method'):
        out['service_method'] = item['method']
    out.pop('compute_candidates', None)
    return out



def common_rank_vote(states, snapshots, hosts, clocks, base_ms, gap):
    """Test waits strictly after the latest possible admission of every rank."""
    if len(states) < 3 or not snapshots or not all(hosts.get(r) for r in states):
        return None
    if len({hosts[r] for r in states}) == 1:
        offsets = {r: (0, 0) for r in states}
    elif clocks is not None:
        offsets = rank_clock_shifts(states, hosts, 0, clocks)
    else:
        return None
    if not offsets or any(type(e.get('start_mono_ns')) is not int for e in states.values()):
        return None
    starts = {r: s['start_mono_ns'] + offsets[r][0] for r, s in states.items()}
    late = max(starts, key=starts.get)
    prior = max(s['start_mono_ns'] + offsets[r][1] for r, s in states.items() if r != late)
    if starts[late] - prior <= PHASE_ENTRY_GAP_NS:
        return None
    cutoff = states[late]['start_mono_ns'] + offsets[late][1]
    # The host may enqueue work well before the device can run it. A
    # valid in-flight marker moves the service cut *later*, never earlier.
    # A missing/malformed marker cannot supply an earlier readiness time.
    for rank, event in states.items():
        if not event.get('_stream_span'):
            continue
        mark = _stream_interval(event)
        if not mark:
            return None
        if mark[0] or mark[2]:
            cutoff = max(cutoff, mark[3] + offsets[rank][1])
    bounds = {}
    for rank, final in states.items():
        # Distinct samples after all peers arrived remove waits caused by the
        # host delay itself. Keep a substantial tail for both subtractions.
        eligible = {}
        for sample in snapshots.get(rank, ()):
            when = sample['mono_ns']
            if (sample.get('start_mono_ns') == final['start_mono_ns']
                    and when + offsets[rank][0] > cutoff
                    and final['mono_ns'] - when > 4 * base_ms * 1e6):
                eligible[when] = sample
        if len(eligible) < 2:
            return None
        bounds[rank] = tuple(eligible[t] for t in sorted(eligible)[:2])
    try:
        winner = phase_vote(states, (None, bounds), gap)
    except (KeyError, ValueError):
        return None
    return late if winner == late else None


class CommonRankWait:
    """Corroborate co-located delays without replacing a distinct directional root."""

    def __init__(self):
        self.history = deque(maxlen=3)

    def refine(self, item, vote, operation, window, repeats):
        if self.history:
            last, prior, _ = self.history[-1]
            if operation <= last or not 0 < window - prior <= 2:
                self.history.clear()
        if (vote is not None and item and item.get('service_status') == 'bounded_by_input_wait'
                and vote in item.get('communication_candidates', ())):
            # A measured upper bound on this rank's independent service
            # cannot be overturned by a vote on the same operation. It
            # also cannot prime a later majority.
            self.history.clear()
            return item
        self.history.append((operation, window, vote))
        if (vote is None or not item or item.get('detections', 0) < repeats
                or len(self.history) < 3 or sum(v == vote for _, _, v in self.history) < 2):
            return item
        if item.get('kind') == 'S3' and set(item.get('roots', ())) != {vote}:
            return item
        return dict(item, kind='S3', roots=[vote], compute_roots=[vote],
                    communication_roots=[vote], method='same_rank_post_entry_ring_wait',
                    evidence_scope='repeated_post_entry_directional_wait',
                    reason='bounded late entry and both post-entry Ring votes identify the same rank')



# With two members the previous and next neighbor coincide. A missing peer
# and an idle channel are not two independent directional observations.
def _pair_row(row, rank, final):
    if (row.get('rank') != rank or row.get('world_size') != 2 or
            row.get('n_channels') != final.get('n_channels') or
            row.get('wait_probe') is not True or
            any(row.get(k) != final.get(k) for k in
                ('start_mono_ns', 'op_count', 'comm_hash', 'count', 'protocol',
                 'op', 'algorithm', 'datatype', 'reduction_op'))):
        return
    channels = {}
    for ch in row.get('channels', ()):
        cid = ch.get('id')
        counts = tuple(ch.get(k) for k in ('send_count','recv_count', *WAIT_FIELDS))
        if (type(cid) is not int or cid < 0 or cid in channels or
                any(ch.get(k) != 1-rank for k in ('ring_prev','ring_next')) or
                not all(type(n) is int and n >= 0 for n in counts)):
            return
        channels[cid] = counts
    if len(channels) >= 2 and len(channels) == final.get('n_channels'):
        return channels


def _pair_deltas(a, b):
    return [tuple(y-x for x,y in zip(a[cid], b[cid])) for cid in a]


def _receiver(first, last):
    # Count the receiver's waits for data. Credit waits can instead indicate
    # receive backpressure, so require both volume and broad channel support.
    d = [_pair_deltas(first[r],last[r]) for r in (0,1)]
    for r in (0,1):
        total = sum(x[2] for x in d[r])
        other = sum(x[2] for x in d[1-r]) + sum(x[3] for group in d for x in group)
        winning = sum(x[2] > 4 * (y[2]+y[3]+x[3]) for x,y in zip(d[r],d[1-r]))
        if total > 4 * other and winning * 4 >= 3 * len(d[r]):
            return r


class PairScale:
    """Keep startup skew out of the shared service-time estimate.

    The existing total-duration gate still decides whether to investigate.
    A single cold bucket cannot determine either component threshold.
    """

    def __init__(self):
        self.samples = deque(maxlen=31)

    def add(self, states, hosts):
        if not isinstance(hosts.get(0), str) or not hosts[0] or hosts[0] != hosts.get(1):
            return
        starts = [states[r].get('start_mono_ns') for r in (0, 1)]
        ends = [states[r].get('mono_ns') for r in (0, 1)]
        if (not all(type(t) is int and t > 0 for t in starts + ends)
                or min(ends) <= max(starts)):
            return
        self.samples.append((abs(starts[0] - starts[1]), min(ends) - max(starts)))

    def thresholds(self, fallback, threshold):
        if len(self.samples) < 3:
            return fallback, fallback
        delays, shared = zip(*self.samples)
        med = statistics.median(delays)
        mad = statistics.median(abs(x - med) for x in delays)
        service = max(PHASE_ENTRY_GAP_NS, (1 + threshold) * statistics.median(shared))
        # Do not turn an ordinary, consistently skewed pipeline into S3.
        admission = max(service, med + threshold * max(med, 1.4826 * mad))
        return admission, service


def pair_vote(states, snapshots, hosts, base_ms, threshold, scale=None):
    """Separate delayed admission from a persistent two-member send-side wait."""
    if (set(states) != {0,1} or not isinstance(hosts.get(0), str)
            or not hosts.get(0) or hosts.get(0) != hosts.get(1)
            or not snapshots or not base_ms or not math.isfinite(base_ms) or base_ms <= 0):
        return
    a,b = states[0],states[1]
    if (a.get('op') != 'AllReduce' or a.get('algorithm') != 'Ring' or a.get('protocol') != 'Simple'
            or any(a.get(k) != b.get(k) for k in
                   ('comm_hash','op_count','count','datatype','op','algorithm','protocol','reduction_op'))):
        return
    start = [states[r].get('start_mono_ns') for r in (0,1)]
    end = [states[r].get('mono_ns') for r in (0,1)]
    if not all(type(x) is int and x > 0 for x in start+end) or min(end) <= max(start):
        return
    floor = max(PHASE_ENTRY_GAP_NS, (1+threshold)*base_ms*1e6)
    admission_floor, floor = scale.thresholds(floor, threshold) if scale else (floor, floor)
    skew = abs(start[0]-start[1])
    late = int(start[1]>start[0]) if skew > admission_floor else None
    cutoff = max(start)
    common = min(end)-cutoff
    if late is None and (common <= floor or skew > max(PHASE_ENTRY_GAP_NS, base_ms*1e6)):
        return
    series = [[],[]]
    ids = None
    for r in (0,1):
        prev = start[r]
        old = None
        for e in (*snapshots.get(r,()),states[r]):
            now = e.get('mono_ns')
            ch = _pair_row(e,r,states[r])
            if (type(now) is not int or now <= prev or not ch or
                    (ids is not None and ch.keys()!=ids) or
                    (old and any(y<x for cid in old for x,y in zip(old[cid],ch[cid])))):
                return
            ids = ch.keys()
            series[r].append((now,dict(sorted(ch.items()))))
            prev,old = now,ch
    if late is not None and common <= floor:
        # Earlier rank progressed into the send primitive, then stopped before
        # beginning its wait for the peer. Exclude the time before first progress.
        early = 1-late
        quiet = None
        for when,ch in series[early][:-1]:
            if when >= cutoff:
                break
            if all(send>0 and recv==data==credit==0 for send,recv,data,credit in ch.values()):
                if quiet is None or quiet[1] != ch or when-last_quiet > 2*PHASE_WINDOW_NS:
                    quiet = when,ch
                elif when-quiet[0] >= floor:
                    quiet = quiet[0],ch,when
                last_quiet = when
            elif quiet and len(quiet)==3 and all(x[2]>0 and x[3]==0 for x in ch.values()):
                return late,early,'pair_send_before_peer'
            else:
                quiet = None
        return
    # Two subintervals after both admissions must name the same waiting
    # receiver. The suspected sender must already have made device progress.
    live = [[v for v in seq[:-1] if cutoff < v[0] < min(end)] for seq in series]
    if min(map(len,live)) < 2:
        return
    first = [v[0][1] for v in live]
    last = [v[-1][1] for v in series]
    receiver = _receiver(first,last)
    if receiver is None:
        return
    sender = 1-receiver
    proof = next((t for t,ch in live[sender] if all(x[0]>0 for x in ch.values())),None)
    if proof is None or min(end)-proof < floor:
        return
    pivot = max(proof,cutoff+common//2)
    mid = [min(v[1:],key=lambda pair:abs(pair[0]-pivot)) for v in live]
    if min(end)-max(t for t,_ in mid) < floor/2:
        return
    cut = [ch for _,ch in mid]
    if _receiver(first,cut)==receiver and _receiver(cut,last)==receiver:
        return late,sender,'pair_post_entry_wait'


class PairCadence:
    """One startup decision. Never change an active classification window."""
    PERIOD_NS = 125_000_000
    SAMPLES = 32

    def __init__(self):
        self.pending = []
        self.last = None
        self.enabled = False

    def observe(self, op, states, hosts, profile, key, elapsed, cfg):
        if self.pending is None:
            return
        first = states[0]
        if (not 0 <= elapsed < self.PERIOD_NS or not key
                or set(states) != {0, 1} or not isinstance(hosts.get(0), str)
                or not hosts[0] or hosts[0] != hosts.get(1)
                or first.get('op') != 'AllReduce' or first.get('algorithm') != 'Ring'
                or first.get('protocol') != 'Simple'
                or any(x.get('wait_probe') is not True or x.get('world_size') != 2
                       for x in states.values())
                or any(first.get(k) != states[1].get(k) for k in
                       ('op','count','datatype','algorithm','protocol','reduction_op'))
                or (self.last is not None and self.last != (key, op-1))):
            self.pending = None
            return
        self.pending.append(max(x['duration_ns'] for x in states.values()) / 1e6)
        self.last = key, op
        if len(self.pending) < self.SAMPLES:
            return
        # Discard only the cold first operation, before a window has closed.
        # A fluctuating or already anomalous prefix cannot train a new baseline.
        values = self.pending[1:]
        self.pending = None
        if (profile.ready is None or not profile.count or min(values) <= 0 or
                max(values) > (1 + cfg.slow_threshold) * min(
                    statistics.median(values), profile.total_ms / profile.count)):
            return
        profile.total_ms = sum(values)
        profile.count = len(values)
        self.enabled = True
        return self.PERIOD_NS


class PairVotes:
    def __init__(self):
        self.last = None
        self.hits = 0

    def refine(self, item, vote, op, window, repeats):
        if (not vote or not self.last or self.last[0] != vote or op <= self.last[1]
                or not 0 < window-self.last[2] <= 2):
            self.hits = 0
        self.last = vote,op,window
        self.hits += int(vote is not None)
        if not item:
            return
        # The bilateral phase has its own repetition counter. Neither
        # a service-window count nor an admission vote can confirm it.
        if vote and self.hits >= max(2,repeats):
            late,sender,method = vote
            comp = [] if late is None else [late]
            out = dict(item, kind='S2' if late is None else 'S3',
                       roots=sorted(set(comp+[sender])),compute_roots=comp,
                       communication_roots=[sender],method=method,
                       evidence_scope='two_rank_send_phase', pair_confirmations=self.hits,
                       detections=self.hits)
            for key in ('reason', 'entry_check', 'candidate_kind', 'compute_candidates',
                        'entry_gap_ms', 'entry_gap_is_lower_bound', 'anchor_ops'):
                out.pop(key, None)
            return out
        if item.get('kind') in ('S2','S3') or (item.get('kind')=='undetermined' and not item.get('roots')):
            return dict(item,kind='detected',roots=[],compute_roots=[],communication_roots=[],reason='two-rank send evidence incomplete')
        return item


def _stream_interval(event):
    if __package__:
        from .async_input import interval
    else:
        from async_input import interval
    return interval(event)


def service_ceiling(event, base_ms, threshold):
    """Bound service by completion minus the last proven not-ready instant.

    The first ready poll is an upper bound on readiness, never proof of
    earlier blocking. No valid marker means no veto. A veto cannot name a
    compute root or prove that the preceding operation itself was faulty.
    """
    if not event or not event.get('_stream_span') or not base_ms:
        return None
    mark = _stream_interval(event)
    if not mark:
        return None
    # A not-ready probe on the queue preceding the wait is an equally
    # valid (potentially weaker) lower bound on input readiness.
    pending = max(mark[0], mark[2])
    if not pending:
        return None
    upper = (event['mono_ns'] - pending) / 1e6
    if 0 <= upper <= base_ms * (1 + threshold):
        return upper
    return None


def unresolved_service_span(event, base_ms, threshold):
    """A coarse ready interval can straddle the service decision boundary.

    Whole-call directional pressure includes waits for a queued input. A
    late ready poll cannot certify when input actually became ready. If
    both normal and slow service fit, do not turn a missing upper-bound
    veto into positive evidence. This guard never assigns a compute root.
    """
    if not event or not base_ms or not event.get('_stream_span'):
        return None
    mark = _stream_interval(event)
    if not mark:
        return None
    pending = max(mark[0], mark[2])
    if not pending:
        return None
    end = event['mono_ns']
    after_ready = (end - mark[3]) / 1e6
    upper = (end - pending) / 1e6
    if after_ready <= base_ms * (1 + threshold) < upper:
        return dict(service_upper_ms=upper, observed_after_ready_ms=after_ready,
                    service_status='readiness_interval_ambiguous')


class UniformRingRun:
    """Keep a bounded summary of consecutive, independently scored slow operations."""

    def __init__(self):
        self.rank = None
        self.first = self.last = self.window = None
        self.windows = 0

    def add(self, states, op, window, base, cfg):
        durations = [e['duration_ns'] / 1e6 for e in states.values()]
        hi, lo = max(durations), min(durations)
        rank = None
        if lo > base * (1 + cfg.slow_threshold) and hi - lo < cfg.alpha * (hi - base):
            try:
                score = graph_wait_scores(states)
            except ValueError:
                score = None
            if (score and score['top_gap'] is not None and score['top_gap'] >= cfg.ring_wait_gap
                    and len(score['forced_top_ranks']) == 1):
                rank = score['forced_top_ranks'][0]
                if (service_ceiling(states.get(rank), base, cfg.slow_threshold) is not None or
                        unresolved_service_span(states.get(rank), base, cfg.slow_threshold)):
                    rank = None
        if (rank is None or rank != self.rank or op != self.last + 1
                or window - self.window not in (0, 1)):
            self.first, self.windows = op, 1
        elif window != self.window:
            self.windows += 1
        self.rank, self.last, self.window = rank, op, window

    def refine(self, item, op, window, repeats):
        # Never reuse a pre-recovery vote or let one busy window confirm itself.
        if (self.rank is None or window != self.window or not self.first <= op <= self.last
                or self.last - self.first < 2 or self.windows < max(2, repeats)
                or not item or item.get('kind') != 'detected' or item.get('detections', 0) < repeats):
            return item
        return dict(item, kind='S2', roots=[self.rank], compute_roots=[],
                    communication_roots=[self.rank], method='directional_ring_wait',
                    evidence_ops=[self.first, self.last], evidence_windows=self.windows,
                    reason='consecutive Ring operations agree across confirmed slow windows')


def _service_ballots(states, gap):
    """Each valid channel contributes at most one directional observation."""
    maps = {r: {c['id']: c for c in event.get('channels', ())} for r,event in states.items()}
    ids = set(maps[0])
    if not ids or any(set(m) != ids or len(states[r]['channels']) != len(m) for r,m in maps.items()):
        return {}
    result = {}
    for cid in sorted(ids):
        channel = {r: dict(wait_probe=states[r].get('wait_probe'), channels=[m[cid]])
                   for r,m in maps.items()}
        try:
            score = graph_wait_scores(channel)
        except ValueError:
            continue
        candidates = score['forced_top_ranks']
        if len(candidates)==1 and score['top_gap'] >= gap:
            result[str(cid)] = candidates[0]
    return result


class ServiceWindows:
    """Independent, bounded history for all-member Ring service stalls.

    Ordinary rounds between slow calls can update the healthy distribution.
    They never vote on behalf of a slow call, nor can they erase a different
    group winner from the same window. Keep one strongest round per window.
    """
    def __init__(self, cfg):
        self.history = deque(maxlen=max(3, min(256, cfg.baseline_rounds)))
        self.reference = None
        self.pending = None
        self.support = WindowSupport()
        self.updates = 0

    def invalidate(self):
        self.pending = None
        self.support.reset()

    def consider(self, op, states, entry, dynamic, cfg, *, fast_base=0, snapshots=None,
                 hosts=None, anchors=(), previous=None, clocks=None, learn=True, _operation_score=None):
        self.observation = None
        ds = [v['duration_ns'] / 1e6 for v in states.values()]
        lo, hi = min(ds), max(ds)
        if hi >= cfg.hang_s * 1000:
            self.invalidate()
            return False
        if not dynamic or len(self.history) < 3:
            if not entry or not learn:
                return False
            self.history.append((hi, max(entry.values())))
            self.reference = None
            return False
        factor = 1 + cfg.slow_threshold
        if self.reference is None or (self.updates and hi > self.reference[0] * factor):
            service, skew = zip(*self.history)
            q1, _, q3 = statistics.quantiles(skew, n=4, method='inclusive')
            self.reference = (statistics.median(service),
                              max(statistics.median(skew) * factor, q3 + 3 * (q3 - q1)))
            self.updates = 0
        base, skew_limit = self.reference
        if base <= 0:
            return False
        limit = base * factor
        # A single call is evaluated before choosing a window representative.
        # Compare the fastest member with past fastest members. This view
        # never increments, clears or replaces sustained-window support.
        score = _operation_score
        if (entry and snapshots and fast_base > 0 and lo > fast_base * factor
                and all(len(snapshots.get(r, ())) >= 2 for r in states)):
            try:
                score = score or graph_wait_scores(states)
            except ValueError:
                pass  # The independent window path still handles invalid rings.
            if score and len(score['forced_top_ranks']) == 1 and score['top_gap'] >= cfg.ring_wait_gap:
                owner = score['forced_top_ranks'][0]
                late = tuple(r for r, gap in entry.items() if r != owner and gap > skew_limit)
                if len(late) <= 1:
                    signal = service_witness(states, snapshots, hosts, anchors, previous, owner,
                                             late, fast_base * factor, skew_limit)
                    if signal['status'] == 'corroborated':
                        self.observation = dict(
                            kind='detected', group='ring-operation', roots=[], evidence_scope='operation',
                            candidate_kind=signal['kind'], communication_candidates=[owner],
                            compute_candidates=list(late), service_evidence=signal,
                            t_base_ms=fast_base, baseline='dynamic', baseline_statistic='minimum',
                            t_min_ms=lo, t_max_ms=hi, admission_limit_ms=skew_limit,
                            method='post_admission_ring_stall')
        # Select the most pronounced *whole-group* stall first, then
        # validate its direction. An ambiguous tail from a smaller stall
        # in this window must not erase or endorse the winning operation.
        # The key of the selected winner is compared across windows in flush.
        if lo > limit and self.pending is not None and lo <= self.pending[0]:
            return True
        if not entry:
            if hi > limit:
                self.invalidate()
            return False
        if hi <= limit:
            if learn and cfg.rolling_baseline:
                self.history.append((hi, max(entry.values())))
                self.updates += 1
                # Amortize quantiles over healthy traffic. Recompute before
                # evaluating any potential outlier against a stale reference.
                if self.updates >= max(1, len(self.history) // 8):
                    self.reference = None
            return False
        if lo <= limit:
            return False
        try:
            score = score or graph_wait_scores(states)
        except ValueError:
            self.invalidate()
            return False
        tops = score['forced_top_ranks']
        if len(tops) != 1 or score['top_gap'] < cfg.ring_wait_gap:
            self.invalidate()
            return False
        sender = tops[0]
        others = tuple(sorted(r for r, gap in entry.items() if gap > skew_limit))
        proof = entry_bounds(states, hosts, previous, anchors, others, clocks) if others else None
        ambiguous = (sender in others or bool(others and (not proof or proof[0] <= skew_limit))
                     or (not others and hi - lo > max(skew_limit, base * cfg.slow_threshold)))
        self.drained_candidate = bool(previous and states.keys()==previous.keys() and all(
            isinstance(previous[r], (tuple,list)) and len(previous[r])>=2 and
            type(previous[r][1]) is int and type(e.get('start_mono_ns')) is int and
            0 < previous[r][1] <= e['start_mono_ns'] and
            not (e.get('_phase_capacity_lost') or e.get('_terminal_conflict')) and
            (not e.get('_stream_span') or
             (isinstance(e['_stream_span'], tuple) and len(e['_stream_span'])==4
              and not e['_stream_span'][0] and not e['_stream_span'][2]))
            for r,e in states.items())) if ambiguous or len(others)>1 else False
        self.pending = (lo, hi, op, states, base, sender, others, skew_limit, entry, ambiguous)
        return True

    def flush(self, window, cfg):
        if self.pending is None:
            return None
        lo, hi, op, states, base, sender, others, limit, entry, ambiguous = self.pending
        self.pending = None
        if ambiguous or len(others) > 1:
            self.support.reset()
        else:
            self.support.add((sender, others), op, window, states[0]['mono_ns'], cfg)
        data = dict(group='ring-service', window=int(window), t_base_ms=base, baseline='dynamic',
                    t_max_ms=hi, t_min_ms=lo, slowdown_ratio=(hi-base)/base,
                    detections=self.support.count, supporting_ops=list(self.support.operations),
                    method='ring_service_and_local_admission',
                    admission_limit_ms=limit, entry_gap_ms=max((entry[r] for r in others), default=0.))
        if states[0].get('_phase_capacity_lost'):
            data['phase_coverage'] = 'phase_budget_exhausted'
        if ambiguous or len(others) > 1:
            # Separately report the direction of a persistent service delay.
            # No claim about compute order, and no vote for a queueing delay.
            if (sender not in others and lo - max(entry.values()) > base * (1 + cfg.slow_threshold)
                    and getattr(self, 'drained_candidate', False)):
                ballots = _service_ballots(states, cfg.ring_wait_gap)
                if ballots:
                    data.update(service_ballots=ballots, service_basis='whole_group_direction',
                                admission_status='unresolved')
            data.update(kind='undetermined', roots=[], compute_candidates=list(others),
                        communication_candidates=[sender], reason='unresolved collective entry order')
        elif self.support.count < max(3, cfg.repeats):
            data.update(kind='detected', roots=[], compute_candidates=list(others),
                        communication_candidates=[sender], reason='waiting for consistent service windows')
        else:
            data.update(kind='S3' if others else 'S2', roots=sorted((sender, *others)),
                        compute_roots=list(others), communication_roots=[sender])
        return op, states, data


class RingWaitAttribution:
    """Require directionally consistent waits before attributing communication slowdown."""

    def __init__(self, gap, slow_threshold, use_phases=False, alpha=0.4):
        self.gap = gap
        self.slow_threshold = slow_threshold
        self.use_phases = use_phases
        self.alpha = alpha
        self.rounds = deque(maxlen=3)
        self.last_window = None
        self.last_phase = False

    def refine(self, item, states, operation, window, boundaries=None):
        if item is None or not all(state.get('wait_probe') is True for state in states.values()):
            self.rounds.clear()
            return item
        if item.get('candidate_kind') == 'S1' and item.get('entry_check'):
            self.rounds.clear()
            return item
        kind = item['kind']
        mixed = kind == 'S3' or (kind == 'S1' and
                item['t_min_ms'] > item['t_base_ms'] * (1 + self.slow_threshold))
        if self.use_phases and kind == 'undetermined' and item['p'] >= self.alpha:
            mixed = True
        verify_s1 = self.use_phases and kind == 'S1' and not mixed
        if not (mixed or verify_s1 or kind in ('S2', 'undetermined')):
            self.rounds.clear()
            return item
        phased = self.use_phases and (mixed or verify_s1)
        if phased != self.last_phase or (self.last_window is not None and window - self.last_window > 2) or (
                self.rounds and self.rounds[-1][0] >= operation):
            self.rounds.clear()
        self.last_window = window
        self.last_phase = phased
        started = time.perf_counter_ns()
        comp = item['compute_roots'] if mixed or verify_s1 else []
        if phased:
            vote = None
            if boundaries is not None and comp == [boundaries[0]]:
                cutoff = states[comp[0]]['start_mono_ns']
                tail_ns = statistics.median(e['mono_ns'] - cutoff for e in states.values())
                # The early finish of the late rank can hide a slow tail on its peers.
                if tail_ns > max(PHASE_ENTRY_GAP_NS, item['t_base_ms'] * 1e6):
                    try:
                        vote = phase_vote(states, boundaries, self.gap)
                    except ValueError:
                        pass
            usable = True
        else:
            # Evaluate a direction exactly once, against its own operation.
            # A missing topology or a zero normalization invalidates the
            # three-round comparison, exactly as in decide().
            vote = None
            try:
                metric = graph_wait_scores(states)
                usable = metric['top_gap'] is not None
                if (usable and metric['top_gap'] >= self.gap
                        and len(metric['forced_top_ranks']) == 1):
                    vote = metric['forced_top_ranks'][0]
            except ValueError:
                usable = False

        # A direction carried across a pending input cannot become service
        # evidence just because the next operation has already drained. Keep
        # the slot (an abstention) so stale votes cannot span a long queue.
        # Store only scalar votes, not prior channel arrays.
        excluded = None
        if vote is not None:
            event, base = states.get(vote), item.get('t_base_ms')
            if (service_ceiling(event, base, self.slow_threshold) is not None
                    or unresolved_service_span(event, base, self.slow_threshold)):
                excluded, vote = vote, None
        self.rounds.append((operation, tuple(comp), vote, usable, excluded))
        if len(self.rounds) < 3:
            if verify_s1:
                return item
            return dict(item, kind='detected', roots=[], reason='waiting for three directional samples')

        # Two qualifying votes also imply that the median directional gap
        # clears the gate. Preserve the separate current-operation veto below.
        support = defaultdict(list)
        if all(t[3] for t in self.rounds):
            for seq, compute, rank, _, _ in self.rounds:
                if rank is not None and compute == tuple(comp):
                    support[rank].append(seq)
        suspects = [rank for rank, ops in support.items()
                    if len(ops) >= 2 and (not verify_s1 or rank == vote)]
        excluded_ops = [seq for seq, _, _, _, rejected in self.rounds if rejected is not None]
        if excluded_ops and not verify_s1:
            item = dict(item, input_excluded_ops=excluded_ops)
        if len(suspects) != 1 or suspects[0] in comp:
            if verify_s1:
                return item
            return dict(item, kind='undetermined', roots=[], compute_roots=comp,
                        communication_roots=[], service_status='direction_unresolved',
                        reason=('no consistent post-entry wait attribution' if phased
                                                        else 'no consistent directional wait attribution'))
        # A queued operation can carry the same direction for many
        # windows. Repetition cannot overcome a measured service upper bound.
        upper = service_ceiling(states.get(suspects[0]), item.get('t_base_ms'), self.slow_threshold)
        if upper is not None:
            self.rounds.clear()
            if verify_s1:
                return item
            return dict(item, kind='undetermined', roots=[], communication_roots=[],
                        compute_roots=comp, communication_candidates=suspects,
                        service_upper_ms=upper, service_status='bounded_by_input_wait',
                        reason='input pending until within the matched service envelope')
        ambiguous = unresolved_service_span(states.get(suspects[0]), item.get('t_base_ms'),
                                            self.slow_threshold)
        if ambiguous:
            self.rounds.clear()
            if verify_s1:
                return item
            return dict(item, kind='undetermined', roots=[], communication_roots=[],
                        compute_roots=comp, communication_candidates=suspects, **ambiguous,
                        reason='queued input and service cannot be separated at this resolution')
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        return dict(item, kind='S3' if mixed or phased else 'S2',
                    roots=sorted(set(comp + suspects)), communication_roots=suspects,
                    compute_roots=comp, directional_support_ops=support[suspects[0]],
                    method='post_entry_ring_wait' if phased else 'directional_ring_wait',
                    location_latency_ms=(item.get('location_latency_ms') or 0) + elapsed_ms)


class RankMixedWait:
    """Require separate and repeated host-admission and Ring wait evidence."""

    def __init__(self, gap):
        self.gap = gap
        self.rounds = deque(maxlen=3)
        self.last_window = None

    def refine(self, item, states, operation, window, delayed_rank):
        if self.last_window is not None and (window - self.last_window > 2 or
                self.rounds and self.rounds[-1][0] >= operation):
            self.rounds.clear()
        self.last_window = window
        started = time.perf_counter_ns()
        sender = None
        try:
            score = graph_wait_scores(states)
            suspects = score['forced_top_ranks']
            if len(suspects) == 1 and score['top_gap'] >= self.gap and suspects[0] != delayed_rank:
                sender = suspects[0]
        except ValueError:
            pass
        vote = delayed_rank, sender
        self.rounds.append((operation, vote))
        if (item['kind'] != 'detected' and len(self.rounds) == 3 and sender is not None
                and sum(previous == vote for _, previous in self.rounds) >= 2):
            item.update(kind='S3', roots=sorted(vote), compute_roots=[delayed_rank],
                        communication_roots=[sender], method='ring_wait_and_rank_admission',
                        location_latency_ms=(time.perf_counter_ns() - started) / 1e6)
        elif sender is None or len(self.rounds) == 3 and item['kind'] != 'detected':
            item.update(kind='undetermined', compute_roots=[delayed_rank],
                        reason='no repeated independent Ring communication root')
        else:
            item.update(kind='detected', reason='waiting for repeated independent Ring signals')
        return item


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace_dir', type=Path, help='decoded rank JSONL files for one communicator')
    p.add_argument('--protocol', required=True, choices=('SIMPLE', 'LL', 'LL128'))
    p.add_argument('--threshold', type=float, required=True, help='threshold calibrated for this specific build/workload')
    p.add_argument('--slow-confirmed', action='store_true', help='matching slow result already confirmed separately')
    args = p.parse_args()
    try:
        states, comm = completed_rounds(args.trace_dir, args.protocol)
        result = decide(states, args.threshold, args.slow_confirmed)
        result.update(comm_hash=comm, method='volume_per_rank')
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        result = {'status': 'indeterminate', 'detected': None, 'candidate_ranks': [], 'reason': str(exc)}
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
