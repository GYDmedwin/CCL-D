#!/usr/bin/env python3
"""CCL-D decision rules over per-rank JSONL. See docs/telemetry.md.

Duration and sequence numbers are local to a rank; no cross-host wall-clock
comparisons are made. An absent or incomplete observation is not a zero count.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import time
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any

if __package__:
    from .results import RankMaps, add_output_arguments, format_rows
    from .adaptive_wait import RollingTimes
    from .admission import (RankAdmission, late_entry_set, release_anchor, bracket_late_entries, IdleEntry,
                           fresh_arrivals, fresh_cohort, vote_horizon_ns, AdmissionSupport, EntrySkew)
    from .entry_proof import direct_admission
    from .single_operation import prove_once
    from .async_input import explain as stream_explain, upper as stream_upper, pending_ceiling
    from .phase_reference import split_review, reconcile, paired_peak
    from .ring_roles import RoleRun, ServiceSignal, _local_residuals
    from .ring_wait import graph_wait_scores, _service_ballots, PairCadence, PairScale, PairVotes, pair_vote, CommonRankWait, RankMixedWait, RingWaitAttribution, ServiceWindows, UniformRingRun, common_rank_vote, phase_boundaries, local_service_split, confirm_local_split, FirstSendHistory, confirm_first_send
    from .tree_hang import tree_hang
    from .hang_evidence import admission_phase, interrupted_after_prefix, terminal_admission, exit_witnesses, with_exit_witnesses, ProgressHistory, stalled_interval, witnessed_admission
    from .tree_wait import TreeWaitAttribution, tree_phase, uniform_slowdown, service_episode, branch_owner
else:
    from results import RankMaps, add_output_arguments, format_rows
    from adaptive_wait import RollingTimes
    from admission import (RankAdmission, late_entry_set, release_anchor, bracket_late_entries, IdleEntry,
                           fresh_arrivals, fresh_cohort, vote_horizon_ns, AdmissionSupport, EntrySkew)
    from entry_proof import direct_admission
    from single_operation import prove_once
    from async_input import explain as stream_explain, upper as stream_upper, pending_ceiling
    from phase_reference import split_review, reconcile, paired_peak
    from ring_roles import RoleRun, ServiceSignal, _local_residuals
    from ring_wait import graph_wait_scores, _service_ballots, PairCadence, PairScale, PairVotes, pair_vote, CommonRankWait, RankMixedWait, RingWaitAttribution, ServiceWindows, UniformRingRun, common_rank_vote, phase_boundaries, local_service_split, confirm_local_split, FirstSendHistory, confirm_first_send
    from tree_hang import tree_hang
    from hang_evidence import admission_phase, interrupted_after_prefix, terminal_admission, exit_witnesses, with_exit_witnesses, ProgressHistory, stalled_interval, witnessed_admission
    from tree_wait import TreeWaitAttribution, tree_phase, uniform_slowdown, service_episode, branch_owner


@dataclass(frozen=True)
class Config:
    hang_s: float = 300.0
    window_s: float = 60.0
    baseline_ms: float = 1.0
    slow_threshold: float = 3.0
    repeats: int = 2
    alpha: float = 0.4
    beta: float = 0.6
    baseline_rounds: int = 100
    baseline_s: float = 120.0
    rate_metric: str = 'paper'
    flush_last_window: bool = False
    baseline_skip: int = 0
    ring_wait_gap: float = 0.2
    slow_warmup_ops: int = 0
    baseline_scope: str = 'communicator'
    ring_wait_phases: bool = False
    tree_wait_gap: float = 0.2
    tree_cross_host_phases: bool = False
    auto_pair_window: bool = False
    rolling_baseline: bool = True
    single_operation_proof: bool = False


def load_records(paths: list[Path], allow_partial: bool = False) -> tuple[list[dict], list[str]]:
    events: list[dict] = []
    problems: list[str] = []
    for path in paths:
        if path.suffix in ('.ccldt', '.ccldbin') or path.is_dir():
            if __package__:
                from ..tools.trace_storage import events as read_events, sources
            else:
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
                from trace_storage import events as read_events, sources
            start = len(events)
            try:
                for line_no, record in enumerate(read_events(sources(path)), 1):
                    events.append(dict(record, _source=str(path), _line=line_no))
            except (OSError, ValueError) as exc:
                del events[start:]
                problems.append(f'{path}: {exc}')
            continue
        try:
            data = path.read_bytes()
        except OSError as exc:
            problems.append(f'{path}: {exc}')
            continue
        lines = data.splitlines(keepends=True)
        for line_no, line in enumerate(lines, 1):
            if not line.endswith(b'\n'):
                if not allow_partial:
                    problems.append(f'{path}:{line_no}: incomplete line')
                continue
            try:
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError('event must be a JSON object')
                for field in ('event', 'comm_hash', 'rank', 'world_size', 'mono_ns'):
                    if field not in event:
                        raise ValueError(f'missing {field}')
                if type(event['rank']) is not int or type(event['world_size']) is not int:
                    raise ValueError('rank and world_size must be integers')
                if not (0 <= event['rank'] < event['world_size']):
                    raise ValueError('rank outside communicator')
                if type(event['mono_ns']) is not int or event['mono_ns'] < 0:
                    raise ValueError('mono_ns must be a nonnegative integer')
                if event['event'] in ('entered', 'snapshot', 'complete', 'heartbeat', 'dropped'):
                    if type(event.get('op_count')) is not int or event['op_count'] < 0:
                        raise ValueError('op_count must be a nonnegative integer')
                if event['event'] in ('snapshot', 'complete'):
                    if type(event.get('duration_ns')) is not int or event['duration_ns'] < 0:
                        raise ValueError('duration_ns must be a nonnegative integer')
                event['_source'] = str(path)
                event['_line'] = line_no
                events.append(event)
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                problems.append(f'{path}:{line_no}: {exc}')
    return events, problems


def barrier(rec: dict) -> bool:
    return str(rec.get('op', '')).lower().replace('_', '') == 'allreduce' and rec.get('bytes', math.inf) <= 4


def latest_by_rank(records: list[dict]) -> dict[int, dict]:
    result: dict[int, dict] = {}
    for event in records:
        r = event['rank']
        # Only compare timestamps from the same rank/process, never across hosts.
        if r not in result or (event['mono_ns'], event.get('seq', 0)) >= (result[r]['mono_ns'], result[r].get('seq', 0)):
            result[r] = event
    return result


def channel_map(event: dict) -> dict[int, dict]:
    result = {}
    for channel in event.get('channels', []):
        if isinstance(channel, dict) and type(channel.get('id')) is int:
            result[channel['id']] = channel
    return result


def channel_parents(event: dict) -> dict[int, int]:
    parents = getattr(event.get('channels'), 'parents', None)
    if parents is not None:
        return parents()
    return {cid: channel.get('tree_parent') for cid, channel in channel_map(event).items()}


SIGNATURE_FIELDS = ('op', 'count', 'datatype', 'algorithm', 'protocol')
ENTRY_FIELDS = SIGNATURE_FIELDS[:3]
GROUPED_PLAN_SKIP = 'multiple_collectives'
UNOBSERVED_COLLECTIVE = 'unsupported_collective'
RECOVERABLE_DROP_REASONS = {GROUPED_PLAN_SKIP, 'frame_slot_busy'}


def signature_fields(states, fields=SIGNATURE_FIELDS):
    if states and states.get(0, {}).get('reduction_op') and all(
            isinstance(e.get('reduction_op'), str) and e['reduction_op'].strip()
            for e in states.values()):
        return fields + ('reduction_op',)
    return fields


def acknowledged_exclusion(entry, dropped):
    """Recognize a producer's explicit omission of one recorded operation."""
    reason = dropped.get('reason')
    if (entry is None or
            entry['event'] != 'entered' or dropped['mono_ns'] < entry['mono_ns']):
        return None
    op, count, dtype = (entry.get(field) for field in ENTRY_FIELDS)
    if (type(count) is not int or count < 0 or
            any(not isinstance(value, str) or not value for value in (op, dtype))):
        return None
    if reason not in RECOVERABLE_DROP_REASONS and not (
            reason == UNOBSERVED_COLLECTIVE and op.lower() in ('broadcast', 'alltoallpivot')
            and not fence_record(entry)):
        return None
    return dict(entry, event='skipped', reason=reason)


def aligned_exclusion(states, world):
    """Retire an incomplete operation only with consistent evidence from all ranks."""
    if set(states) != set(range(world)) or any(e['event'] not in ('complete', 'skipped') for e in states.values()):
        return None
    reasons = {e['reason'] for e in states.values() if e['event'] == 'skipped'}
    if len(reasons) != 1:
        return None
    reason = next(iter(reasons))
    if reason in (GROUPED_PLAN_SKIP, UNOBSERVED_COLLECTIVE) and any(
            e['event'] != 'skipped' for e in states.values()):
        return None
    first = states[0]
    fields = signature_fields(states, ENTRY_FIELDS)
    if all(all(e.get(k) == first.get(k) for k in fields) for e in states.values()):
        return reason
    return None


def exclusion_report(comm, op, reason):
    item = result_common(comm, op, 'unsupported' if reason == GROUPED_PLAN_SKIP else 'coverage')
    item.update(kind='skipped', roots=[], reason=reason)
    if reason == UNOBSERVED_COLLECTIVE:
        item['completion_observed'] = False
    return item


def recorded_exclusion(records, dropped, world):
    drops = {e['rank']: e for e in dropped}
    if len(drops) != len(dropped) or not drops.keys() <= set(range(world)):
        return None
    by_rank = defaultdict(list)
    for event in records:
        by_rank[event['rank']].append(event)
    states = {}
    for rank in range(world):
        evidence = by_rank.get(rank, [])
        if rank in drops:
            skipped = acknowledged_exclusion(evidence[0], drops[rank]) if len(evidence) == 1 else None
            if skipped is None:
                return None
            states[rank] = skipped
        else:
            finished = [event for event in evidence if event['event'] == 'complete']
            if len(finished) != 1:
                return None
            states[rank] = finished[0]
    return aligned_exclusion(states, world)


def operation_signature_partition(states: dict[int, dict], world_size: int,
                                  event_type: str | None = 'snapshot', fields=SIGNATURE_FIELDS) -> dict:
    """Attribute an inconsistent signature only when a strict majority agrees."""
    if set(states) != set(range(world_size)):
        return {'status': 'incomplete', 'groups': []}
    groups: dict[tuple, list[int]] = defaultdict(list)
    fields = signature_fields(states, fields)
    for rank in range(world_size):
        event = states[rank]
        count = event.get('count')
        names = [event.get(k) for k in fields if k not in ('count', 'root')]
        if ((event_type is not None and event.get('event') != event_type) or
                type(count) is not int or count < 0 or
                any(not isinstance(x, str) or not x.strip() for x in names)):
            return {'status': 'incomplete', 'groups': []}
        if 'root' in fields and (type(event.get('root')) is not int or not 0 <= event['root'] < world_size):
            return {'status': 'incomplete', 'groups': []}
        key = tuple(event[k] if k in ('count', 'root') else event[k].strip().lower() for k in fields)
        groups[key].append(rank)
    reported = [{'signature': list(key), 'ranks': ranks} for key, ranks in sorted(groups.items())]
    if len(groups) == 1:
        return {'status': 'consistent', 'groups': reported}
    majority = next((ranks for ranks in groups.values() if len(ranks) > world_size / 2), None)
    if majority is None:
        return {'status': 'ambiguous', 'groups': reported}
    roots = sorted(set(range(world_size)) - set(majority))
    return {'status': 'minority', 'groups': reported, 'majority_ranks': sorted(majority), 'minority_ranks': roots}


def fence_record(event):
    return event.get('coverage') in ('completion_only', 'plan_completion_only')


def fence_completion(states, world):
    mixed = any(e.get('coverage') == 'plan_completion_only' for e in states.values())
    fields = ENTRY_FIELDS + ('root',) if any('root' in e for e in states.values()) else ENTRY_FIELDS
    return ((mixed or all(fence_record(e) for e in states.values())) and
            operation_signature_partition(states, world, 'complete', fields)['status'] == 'consistent')


def matches_fence_entry(entry, completion):
    return (entry is not None and entry['event'] == 'entered'
            and fence_record(completion)
            and (fence_record(entry) or completion.get('coverage') == 'plan_completion_only')
            and entry['mono_ns'] == completion.get('start_mono_ns')
            and all(entry.get(field) == completion.get(field)
                    for field in ENTRY_FIELDS + ('root', 'reduction_op')))


def completion_checkpoint(states, world, cfg):
    """Check later same-communicator progress without claiming the excluded op completed."""
    for row in states.values():
        start = row.get('start_mono_ns')
        duration = row.get('duration_ns', -1)
        if (row.get('_terminal_conflict') or barrier(row) or
                str(row.get('op')).lower() not in ('allreduce', 'allgather', 'reducescatter') or
                type(start) is not int or start < 0 or
                duration != row['mono_ns'] - start or not 0 <= duration < cfg.hang_s * 1e9):
            return False
    return operation_signature_partition(states, world, 'complete')['status'] == 'consistent'


def blocked_signature_mismatch(comm, op, states, world, blocked_by):
    # All-rank metadata can exhibit a mismatch while the causal order is unknown.
    partition = operation_signature_partition(states, world, None, ENTRY_FIELDS)
    if partition['status'] != 'minority':
        return None
    item = result_common(comm, op, 'collective_mismatch')
    item.update(kind='undetermined', roots=[], candidate_kind='H2',
                candidate_ranks=partition['minority_ranks'],
                operation_signature_groups=partition['groups'],
                blocked_by_op_count=blocked_by,
                reason='operation signatures differ; an earlier collective lacks completion evidence')
    return item


def add_late_entry_evidence(item, states, world, rank_hosts, threshold_s):
    """Preserve the historical admission phase when the operation completes."""
    if operation_signature_partition(states, world, 'complete')['status'] != 'consistent':
        return
    delayed, _ = admission_phase(states, rank_hosts, threshold_s * 1e9)
    if delayed:
        item.update(late_entry_ranks=sorted(delayed), entry_gap_ms=min(delayed.values()) / 1e6)


@lru_cache(maxsize=256)
def tree_peer_layers(parents: tuple[int, ...]) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Compute and reuse peer layers for a channel's exact parent vector."""
    world = len(parents)
    if any(p < -1 or p >= world or p == r for r, p in enumerate(parents)):
        raise ValueError('invalid or absent tree_parent')
    if parents.count(-1) != 1:
        raise ValueError('expected one root')

    root = parents.index(-1)
    depths: dict[int, int] = {root: 0}
    layers: dict[int, list[int]] = defaultdict(list)
    for rank in range(world):
        node, path = rank, []
        while node not in depths:
            depths[node] = -1
            path.append(node)
            node = parents[node]
        if depths[node] == -1:
            raise ValueError('cycle in tree topology')
        depth = depths[node]
        for member in reversed(path):
            depth += 1
            depths[member] = depth
        layers[depths[rank]].append(rank)
    return tuple((depth, tuple(members)) for depth, members in sorted(layers.items()) if len(members) > 1)


def comparable_groups(rank_events: dict[int, dict], world_size: int) -> tuple[list[tuple[str, list[int], int | None]], list[str]]:
    """Return (label, ranks, channel) groups. Tree groups need parent on all ranks."""
    algos = {str(event.get('algorithm', '')).lower() for event in rank_events.values()}
    algos.discard('')
    if len(algos) != 1:
        return [], ['algorithm missing or differs across observed ranks']
    algorithm = next(iter(algos))
    if algorithm == 'ring':
        return [('ring', sorted(rank_events), None)], []
    if algorithm != 'tree':
        return [], [f'unsupported comparison algorithm: {algorithm}']
    if not world_size or set(rank_events) != set(range(world_size)):
        return [], ['tree topology requires observations from every rank']
    channels = [channel_parents(rank_events[r]) for r in range(world_size)]
    ids = set(channels[0])
    if not ids or any(set(c) != ids for c in channels):
        return [], ['tree channel sets are missing or unequal']
    groups: list[tuple[str, list[int], int | None]] = []
    errors: list[str] = []
    for cid in sorted(ids):
        parents = tuple(channel[cid] for channel in channels)
        if any(type(p) is not int for p in parents):
            errors.append(f'channel {cid}: invalid or absent tree_parent')
            continue
        try:
            layers = tree_peer_layers(parents)
        except ValueError as error:
            errors.append(f'channel {cid}: {error}')
            continue
        groups.extend((f'tree:channel={cid}:depth={depth}', list(members), cid)
                      for depth, members in layers)
    if not groups and not errors:
        errors.append('tree has no layer with at least two ranks')
    return groups, errors


def slow_groups(states, world, rank_hosts=None):
    groups, warnings = comparable_groups(states, world)
    if warnings != ['tree has no layer with at least two ranks'] or world < 3:
        return groups, warnings
    rank_hosts = rank_hosts or {}
    hosts = {rank_hosts.get(rank, event.get('host')) for rank, event in states.items()}
    if len(hosts) == 1 and all(hosts):
        return [('tree-chain', sorted(states), None)], []
    return groups, warnings


def count_score(event: dict, cid: int | None) -> float | None:
    channels = channel_map(event)
    chosen = [channels[cid]] if cid is not None and cid in channels else list(channels.values()) if cid is None else []
    if not chosen:
        return None
    vals = []
    for c in chosen:
        a, b = c.get('send_count'), c.get('recv_count')
        if type(a) is not int or type(b) is not int or min(a, b) < 0:
            return None
        vals.append(a + b)
    return sum(vals)


def rate_score(event: dict, cid: int | None, metric: str) -> float | None:
    channels = channel_map(event)
    chosen = [channels[cid]] if cid is not None and cid in channels else list(channels.values()) if cid is None else []
    if not chosen:
        return None
    names = ('send_rate', 'recv_rate') if metric == 'paper' else ('send_delta_per_ms', 'recv_delta_per_ms')
    values = []
    for c in chosen:
        for name in names:
            val = c.get(name)
            # A direction with no samples is unknown, not an artificial zero.
            if type(val) in (int, float) and math.isfinite(val) and val >= 0:
                values.append(float(val))
    return sum(values) / len(values) if values else None


def comparable_rate_scores(states: dict[int, dict], members: list[int], cid: int | None,
                           metric: str) -> dict[int, float | None]:
    """Do not rank different channel sets or mismatched missing observations."""
    channels = {r: channel_map(states[r]) for r in members}
    ids = [{cid} if cid is not None and cid in channels[r] else set(channels[r]) if cid is None else set()
           for r in members]
    if not ids or not ids[0] or any(group != ids[0] for group in ids[1:]):
        return {r: None for r in members}
    names = ('send_rate','recv_rate') if metric == 'paper' else ('send_delta_per_ms','recv_delta_per_ms')
    for channel in ids[0]:
        for name in names:
            available = []
            for rank in members:
                value = channels[rank][channel].get(name)
                available.append(type(value) in (int,float) and math.isfinite(value) and value >= 0)
            if any(available) and not all(available):
                return {r: None for r in members}
    return {r: rate_score(states[r],cid,metric) for r in members}


def min_candidates(scores: dict[int, float | None]) -> list[int]:
    if not scores or any(v is None for v in scores.values()):
        return []
    m = min(scores.values())
    return sorted(k for k, v in scores.items() if math.isclose(v, m, rel_tol=1e-12, abs_tol=1e-12))


def result_common(comm: str, op_count: int | None, category: str) -> dict:
    return {'comm_hash': comm, 'op_count': op_count, 'category': category,
            'detection_latency_ms': None, 'location_latency_ms': None,
            'timing_note': 'offline input has no analyzer-side fault/arrival timestamps'}


def admission_mismatch(comm, op, states, world, *, on_stream_loss=False):
    """An API count/type disagreement is observable before a watchdog or first GPU sample."""
    if len(states) != world or not states or any(
            e.get('event') not in ('entered', 'snapshot', 'complete') or
            e.get('_terminal_conflict') or fence_record(e)
            for e in states.values()):
        return None
    first = states.get(0, {})
    supported = ('AllReduce', 'AllGather', 'ReduceScatter')
    if on_stream_loss:
        # The cut may include later exits. Compare only the already witnessed
        # entries at the same communicator ordinal, never the missing ranks.
        if any(e.get('op') not in supported or e.get('rank') != r or
               e.get('op_count') != op or e.get('comm_hash') != comm
               for r, e in states.items()):
            return None
    elif first.get('op') not in supported or any(e.get('op') != first['op'] for e in states.values()):
        return None
    fields = signature_fields(states, ENTRY_FIELDS)
    if all(e is first or all(e.get(k) == first.get(k) for k in fields) for e in states.values()):
        return None
    partition = operation_signature_partition(states, world, None, ENTRY_FIELDS)
    if partition['status'] not in ('minority', 'ambiguous'):
        return None
    row = result_common(comm, op, 'collective_mismatch')
    row.update(kind='H2' if partition['status'] == 'minority' else 'undetermined',
               roots=partition.get('minority_ranks', []), evidence_scope='api_signature',
               operation_signatures={r: [e.get(k) for k in fields] for r, e in states.items()},
               operation_signature_groups=partition['groups'],
               reason='all ranks accounted for with inconsistent API signatures')
    if not row['roots']:
        row['reason'] = 'inconsistent API signatures with no strict majority'
    if row['roots']:
        row.update(signature_majority_ranks=partition['majority_ranks'],
                   signature_heuristic='strict_majority_assumed_correct')
    return row


def completed_mismatch(comm, op, states, world):
    """Check metadata disagreement even when every rank reports completion."""
    first = states[0]
    fields = signature_fields(states)
    if all(event is first or all(event.get(k) == first.get(k) for k in fields)
           for event in states.values()):
        return None
    started = time.perf_counter_ns()
    partition = operation_signature_partition(states, world, event_type='complete')
    if partition['status'] not in ('minority', 'ambiguous'):
        return None
    item = result_common(comm, op, 'collective_mismatch')
    item.update(kind='H2' if partition['status'] == 'minority' else 'undetermined',
                roots=partition.get('minority_ranks', []),
                operation_signature_groups=partition['groups'],
                reason='all ranks reported completion with inconsistent operation signatures',
                location_latency_ms=(time.perf_counter_ns() - started) / 1e6)
    if partition['status'] == 'minority':
        item['signature_majority_ranks'] = partition['majority_ranks']
        item['signature_heuristic'] = 'strict_majority_assumed_correct'
    return item


def local_pair_gap(states, hosts, previous, base, cfg):
    """Rank a new admission by the part no outstanding collective explains."""
    if (not previous or not hosts or not hosts.get(0) or hosts.get(0) != hosts.get(1)
            or set(previous) != {0, 1} or any(type(x[1]) is not int for x in previous.values())):
        return 0
    durations = {r: e['duration_ns'] / 1e6 for r, e in states.items()}
    high, low = max(durations.values()), min(durations.values())
    if high <= base * (1 + cfg.slow_threshold) or high - low <= cfg.beta * (high - base):
        return 0
    late, _, gap = late_entry_set(states, durations, hosts, base, cfg.slow_threshold, allow_single=True)
    if gap is None or len(late) != 1:
        return 0
    fresh = states[late[0]]['start_mono_ns'] - max(x[1] for x in previous.values())
    return min(fresh, gap * 1e6) if fresh > base * cfg.slow_threshold * 1e6 else 0


def slow_decision(comm, op, states, label, window, members, cid, base, baseline, detections, cfg, rank_hosts=None, anchors=(), idle=None, predecessor=None):
    durs = {r: states[r]['duration_ns'] / 1e6 for r in members}
    tmax, tmin = max(durs.values()), min(durs.values())
    ratio = (tmax-base)/base
    if ratio <= cfg.slow_threshold:
        return None
    p = (tmax-tmin)/(tmax-base)
    comp = min_candidates(durs)
    entry_gap_ms = None
    uniform_tree_slow = False
    if label == 'tree-chain':
        if p > cfg.beta and all(type(states[r].get('start_mono_ns')) is int for r in members):
            starts = sorted((states[r]['start_mono_ns'], r) for r in members)
            latest, late_rank = starts[-1]
            gap_ms = (latest - starts[-2][0]) / 1e6
            if gap_ms > base and comp == [late_rank] and all(states[r]['mono_ns'] >= latest for r in members):
                entry_gap_ms = gap_ms
        uniform_tree_slow = (entry_gap_ms is None and cfg.baseline_scope == 'signature' and
                             baseline == 'dynamic' and tmin > base * (1 + cfg.slow_threshold))
        if entry_gap_ms is None and not uniform_tree_slow:
            return None
    cohort, check, gap = (), None, None
    pair_skew = (label == 'ring' and baseline == 'dynamic' and p > cfg.beta
                 and len(members) == len(states) == 2)
    verify_pair = pair_skew and cfg.baseline_scope == 'signature'
    entry_context = None
    verify_local = False
    if (label == 'ring' and baseline == 'dynamic' and p > cfg.beta and (len(members) > 2 or verify_pair)
            and len(states) == len(members) and len(comp) < len(members)):
        profile = operation_profile(states[members[0]])
        if (profile and profile[0] in ('allreduce', 'allgather', 'reducescatter')
                and all(operation_profile(states[r]) == profile for r in members)):
            # In a local group the peers can directly witness admission.
            # Do not combine a long, shared computation interval and a
            # queued suffix as two confirmations of the same late input.
            verify_local = (len(members) > 2 and cfg.baseline_scope == 'signature'
                            and idle is None and len(comp) == 1 and rank_hosts
                            and rank_hosts.get(members[0])
                            and len({rank_hosts.get(r) for r in members}) == 1
                            and all(type(e.get('start_mono_ns')) is int for e in states.values()))
            cohort, check, gap = late_entry_set(states, durs, rank_hosts or {}, base, cfg.slow_threshold,
                                                allow_single=bool(verify_pair or verify_local))
            if check == 'no_local_observer' and profile[0] == 'allreduce':
                gap = bracket_late_entries(states, rank_hosts, cohort, anchors, base, cfg.slow_threshold)
                if gap is not None:
                    check = 'verified_collective_bounds'
            if gap is not None:
                comp = cohort
    if verify_local and len(comp) == 1:
        if gap is None:
            check = check or 'unverified_local_entry'
        elif predecessor and all(type(predecessor.get(r)) is int for r in members):
            idle_ns = [states[r]['start_mono_ns'] - predecessor[r] for r in members if r != comp[0]]
            entry_context = max(base * 1e6, median(idle_ns))
    if idle is not None:
        _, comp, gap, anchors = idle
        check = 'verified_collective_bounds'
    if (label == 'ring' and predecessor and baseline == 'dynamic' and len(members) > 2
            and p > cfg.beta and tmin <= base * (1 + cfg.slow_threshold)
            and (len(comp) == 1 or check == 'verified_local_entry')
            and any(type(predecessor.get(r)) is int and type(states[r].get('start_mono_ns')) is int
                    and states[r]['start_mono_ns'] - predecessor[r] <= base * cfg.slow_threshold * 1e6
                    for r in comp)):
        # Consecutive queued calls can inherit the same arrival skew. Do not
        # turn one blocked producer into several independent votes.
        item = result_common(comm, op, 'slow')
        item.update(group=label, window=int(window), kind='detected', roots=[], candidate_kind='S1',
                    compute_candidates=list(comp), entry_check='overlapping_predecessor',
                    reason='insufficient new idle time after preceding operation', entry_gap_ms=gap,
                    t_base_ms=base, t_min_ms=tmin, t_max_ms=tmax, baseline=baseline)
        return item
    # A duration split does not by itself identify a late entrant. One
    # outstanding collective can give many queued successors the same skew.
    # Count only fresh delay after predecessor completion, followed by
    # normal service. Independent bilateral wait evidence is assessed later.
    pair_issue = None
    service_after_drain_ms = None
    if verify_pair:
        if (not predecessor or predecessor.keys() != states.keys()
                or any(type(t) is not int for t in predecessor.values())):
            pair_issue = 'missing_predecessor'
        elif len(comp) != 1 or any(type(e.get('start_mono_ns')) is not int for e in states.values()):
            pair_issue = 'unverified_admission'
        else:
            r = comp[0]
            # Across hosts the two prior release anchors bound the start
            # gap. Only the entrant's own clock is directly comparable.
            prior = predecessor[r]
            if rank_hosts and rank_hosts.get(0) and rank_hosts[0] == rank_hosts.get(1):
                prior = max(predecessor.values())
                ready = max(prior, *(e['start_mono_ns'] for e in states.values()))
                service_after_drain_ms = max(0, min(e['mono_ns'] for e in states.values()) - ready) / 1e6
            fresh = (states[r]['start_mono_ns'] - prior) / 1e6
            if fresh <= base * cfg.slow_threshold:
                pair_issue = 'overlapping_predecessor'
            elif gap is not None:
                gap = min(gap, fresh)
                if check == 'verified_local_entry':
                    early = min(e['start_mono_ns'] for e in states.values())
                    entry_context = max(base * 1e6, early - prior)
    if pair_skew and not pair_issue:
        if tmin > base * (1 + cfg.slow_threshold):
            pair_issue = 'service_not_recovered'
        elif verify_pair and gap is None:
            pair_issue = check or 'unverified_admission'
    unverified = bool(pair_issue or check in ('unverified_local_entry', 'inconsistent_entry_or_completion', 'no_local_observer',
                                              'ambiguous_duration_split'))
    detection_key = f'{label}:uniform' if uniform_tree_slow else label
    if label == 'ring':
        # A communication slowdown can leave one skewed round as ranks
        # recover. It cannot corroborate a new, isolated late entrant.
        # An unverified cohort is not a repetition of the fastest rank.
        # Keep its observations out of both admission and service votes.
        if unverified:
            detection_key = 'ring:unverified'
        else:
            detections.pop('ring:unverified', None)
        entry = (not unverified and p > cfg.beta and tmin <= base * (1 + cfg.slow_threshold)
                 and (len(comp) == 1 or gap is not None))
        # One rank may reappear after an unrelated episode. Age the
        # repeated-entry vote on the same clock as the window itself.
        now = states[0]['mono_ns']
        elapsed = now - detections.get('ring:entry_ns', now)
        # An intervening operation in which even the fastest member
        # stalled starts a different episode. A normal call does not.
        separated = detections.get('ring:entry_op', op) < detections.get('ring:service_op', -1) < op
        before = detections.get('ring:entry_context')
        unlike = ((before is None) != (entry_context is None) or
                  (before is not None and entry_context is not None and
                   max(before, entry_context) > (1+cfg.slow_threshold)*min(before, entry_context)))
        # A queued successor is neither a new vote nor a refutation of the
        # first operation. A different entrant or a service stall still splits it.
        inherited = (pair_issue == 'overlapping_predecessor' and
                     rank_hosts and rank_hosts.get(0) and rank_hosts.get(0) == rank_hosts.get(1)
                     and min(e['start_mono_ns'] for e in states.values()) <= detections.get('ring:entry_ns', -1)
                     and tmin <= base * (1 + cfg.slow_threshold))
        if ((not inherited and (not entry or unlike)) or detections.get('ring:entry_rank') != tuple(comp)
                or separated or not 0 <= elapsed <= vote_horizon_ns(cfg)):
            detections.pop('ring:entry_ops', None)
            detections.pop('ring:entry', None)
            detections.pop('ring:entry_ns', None)
            detections.pop('ring:entry_op', None)
            detections.pop('ring:entry_rank', None)
            detections.pop('ring:entry_context', None)
        if entry:
            detection_key = 'ring:entry'
            detections['ring:entry_rank'] = tuple(comp)
            if entry_context is not None:
                detections['ring:entry_context'] = entry_context
            detections['ring:entry_ns'] = now
            detections['ring:entry_op'] = op
            if verify_pair and check == 'verified_local_entry':
                history = detections.get('ring:entry_ops', ())
                detections['ring:entry_ops'] = (history + (op,))[-cfg.repeats:]
            else:
                detections.pop('ring:entry_ops', None)
            detections.pop(label, None)
    detections[detection_key] += 1
    item = result_common(comm, op, 'slow')
    item.update(group=label, window=int(window), t_base_ms=base, t_max_ms=tmax, t_min_ms=tmin,
                slowdown_ratio=ratio, detections=detections[detection_key], baseline=baseline)
    if pair_issue:
        item.update(kind='detected', roots=[], p=p, entry_check=pair_issue,
                    reason='two-member skew lacks independent evidence of late admission and prompt release')
        if service_after_drain_ms is not None:
            item['post_drain_service_ms'] = service_after_drain_ms
        return item
    if idle is not None:
        item['baseline_scope'] = 'signature_without_pending_predecessor'
    if detections[detection_key] < cfg.repeats:
        item.update(kind='detected', roots=[], reason='waiting for repetition threshold')
        if gap is not None:
            item.update(candidate_kind='S1', compute_candidates=list(comp), entry_check=check)
        return item
    if label in ('tree-wait', 'tree-mixed', 'ring-mixed', 'ring-wait'):
        item.update(kind='S2' if label == 'ring-wait' else 'undetermined', roots=[],
                    compute_roots=[], communication_roots=[], baseline_metric='fastest_rank')
        return item
    locate_start = time.perf_counter_ns()
    if uniform_tree_slow:
        item.update(kind='undetermined', roots=[], p=p, compute_roots=[], communication_roots=[],
                    reason='all Tree ranks are slow and no peer layer is available for attribution',
                    location_latency_ms=(time.perf_counter_ns() - locate_start) / 1e6)
        return item
    rates = comparable_rate_scores(states, members, cid, cfg.rate_metric)
    comm_roots = min_candidates(rates)
    if p > cfg.beta:
        kind, roots = 'S1', comp
    elif p < cfg.alpha:
        kind, roots = ('S2', comm_roots) if comm_roots else ('undetermined', [])
    else:
        kind, roots = ('S3', sorted(set(comp+comm_roots))) if comm_roots else ('undetermined', [])
    item.update(kind=kind, roots=roots, p=p, compute_roots=comp,
                communication_roots=comm_roots, rate_metric=cfg.rate_metric, rate_scores=rates)
    if check and kind == 'S1':
        item['entry_check'] = check
        support = detections.get('ring:entry_ops', ())
        if verify_pair and len(support) >= 2 and support[-1] == op:
            item['supporting_ops'] = list(support)
        if gap is not None:
            item.update(method='ring_late_entry_set', entry_gap_ms=gap,
                        evidence_scope='collective_admission')
            if check == 'verified_collective_bounds':
                item['anchor_ops'] = [n for n, _ in anchors]
                item['entry_gap_is_lower_bound'] = True
        elif unverified or len(comp) > 1:
            item.update(kind='undetermined', roots=[], compute_roots=[], candidate_kind='S1',
                        compute_candidates=list(cohort), reason='unverified multi-rank admission')
        else:
            item['compute_candidates'] = sorted(set(cohort) - set(comp))
    if label == 'ring' and kind == 'S2' and not all(states[r].get('wait_probe') for r in members):
        # A low sampled rate can reflect queuing before any visible primitive.
        # Preserve the candidate when only the entry-to-first-sample interval
        # exceeds the slow threshold. Directional wait evidence is independent.
        limit_ns = base * (1 + cfg.slow_threshold) * 1e6
        unconfirmed = []
        for rank in comm_roots:
            state = states[rank]
            first = state.get('first_progress_observed_mono_ns')
            if (first is not None and first - state['start_mono_ns'] > limit_ns
                    and 0 < state['mono_ns'] - first <= limit_ns):
                unconfirmed.append(rank)
        if unconfirmed:
            item.update(kind='undetermined', roots=[], communication_roots=[], compute_roots=[],
                        candidate_kind='S2', candidate_ranks=comm_roots,
                        late_first_progress_ranks=unconfirmed,
                        reason='the observed post-progress interval does not establish a communication delay')
    if entry_gap_ms is not None:
        item.update(method='same_host_tree_entry_gap', entry_gap_ms=entry_gap_ms)
    if p < 0 or p > 1:
        item['baseline_warning'] = 'P is outside [0,1]; baseline is outside the observed duration range'
    item['location_latency_ms'] = (time.perf_counter_ns() - locate_start) / 1e6
    return item


PROFILE_FIELDS = ('op', 'count', 'datatype', 'algorithm', 'protocol', 'n_channels', 'reduction_op')


@lru_cache(maxsize=256)
def _profile_names(op, datatype, algorithm, protocol, reduction):
    return (op.strip().lower(), datatype.strip().lower(), algorithm.strip().lower(),
            protocol.strip().lower(), reduction.strip().lower())


def operation_profile(event):
    count = event.get('count')
    channels = event.get('n_channels')
    if channels is None:
        channels = len(event.get('channels') or ())
    if type(count) is not int or count < 0 or type(channels) is not int or channels < 1:
        return None
    op, datatype = event.get('op'), event.get('datatype')
    algorithm, protocol = event.get('algorithm'), event.get('protocol')
    reduction = event.get('reduction_op', '')
    if (type(op) is str and type(datatype) is str and type(algorithm) is str and
            type(protocol) is str and type(reduction) is str and
            len(op) + len(datatype) + len(algorithm) + len(protocol) + len(reduction) <= 128):
        op, datatype, algorithm, protocol, reduction = _profile_names(op, datatype, algorithm, protocol, reduction)
        if not (op and datatype and algorithm and protocol):
            return None
    else:
        names = op, datatype, algorithm, protocol
        if any(not isinstance(name, str) or not name.strip() for name in names):
            return None
        op, datatype, algorithm, protocol = (name.strip().lower() for name in names)
        reduction = str(reduction).strip().lower()
    return op, count, datatype, algorithm, protocol, channels, reduction


def carry_progress_sample(event, sample):
    """Fold the last observed zero and any contradictory evidence into one rank record."""
    if sample is None or sample.get('event') != 'snapshot':
        return event
    if event.get('event') not in ('snapshot', 'complete'):
        return event
    if event.get('start_mono_ns') != sample.get('start_mono_ns'):
        return event
    channels = sample.get('channels')
    if (sample.get('_progress_seen') or sample.get('first_progress_observed_mono_ns') is not None
            or not channels or len(channels) != sample.get('n_channels')):
        return dict(event, _progress_seen=True)
    summary = getattr(channels, 'counter_summary', None)
    counters = summary() if summary is not None else None
    active = (counters[1] if counters is not None else
              any(c.get('send_count') != 0 or c.get('recv_count') != 0 for c in channels))
    if active:
        return dict(event, _progress_seen=True)
    return dict(event, _last_zero_ns=max(event.get('_last_zero_ns', 0), sample['mono_ns']))


def quiet_prefix(states):
    """Require positive completion counters and a late all-zero sample on every rank."""
    for e in states.values():
        zero = e.get('_last_zero_ns')
        if (zero is None or e.get('_progress_seen') or e.get('wait_probe') or e.get('tree_wait_probe')
                or e.get('first_progress_observed_mono_ns') is not None
                or not e['start_mono_ns'] + e['duration_ns'] // 2 < zero < e['mono_ns']):
            return False
        channels = e.get('channels')
        if (not channels or len(channels) != e.get('n_channels')
                or not all(c.get('send_count', 0) > 0 and c.get('recv_count', 0) > 0 for c in channels)):
            return False
    return True


def shared_prefix(left, right):
    """Local intervals only. Overlap is not a causal edge or a start timestamp."""
    if left.keys() != right.keys():
        return None
    overlap, finish_gap = [], []
    for rank, prior in left.items():
        current = right[rank]
        start = max(prior['start_mono_ns'], current['start_mono_ns'])
        stop = min(prior['_last_zero_ns'], current['_last_zero_ns'])
        if stop - start <= max(prior['duration_ns'], current['duration_ns']) // 2:
            return None
        overlap.append(stop - start)
        finish_gap.append(abs(current['mono_ns'] - prior['mono_ns']))
    return min(overlap) / 1e6, max(finish_gap) / 1e6


def overlapping_wait(comm, op, states, adjacent, base, profile, window, cfg):
    if not adjacent:
        return None
    limit = base * (1 + cfg.slow_threshold)
    durations = [s['duration_ns'] / 1e6 for s in states.values()]
    if min(durations) <= limit or max(durations) - min(durations) >= cfg.alpha * (max(durations) - base):
        return None
    neighbor, overlap, gap = min(adjacent, key=lambda row: row[2])
    if overlap <= limit or gap > limit:
        return None
    # Keep ambiguous bursts out of rank-local slow counters. Repetition of
    # the same signature still raises a group-level performance incident.
    count = profile.detections['overlapping_wait'] + 1
    profile.detections['overlapping_wait'] = count
    repeated = count >= cfg.repeats
    item = result_common(comm, op, 'slow' if repeated else 'observation')
    item.update(kind='undetermined' if repeated else 'overlapping_wait', roots=[],
                evidence_scope='overlapping_zero_progress', adjacent_op=neighbor,
                group='ring', window=int(window), detections=count, baseline='dynamic',
                t_base_ms=base, t_max_ms=max(durations), t_min_ms=min(durations),
                common_prefix_ms=overlap, max_finish_gap_ms=gap,
                reason='adjacent operations overlap before visible progress on all ranks')
    return item


def finalize_ring_roots(item):
    """Only report confirmed components after directional and mixed-fault voting."""
    for field, kind in (('compute', 'S1'), ('communication', 'S2')):
        key = field + '_roots'
        if item['kind'] not in (kind, 'S3') and item.get(key):
            item[field + '_candidates'] = item[key]
            item[key] = []


class SlowProfile:
    def __init__(self, cfg):
        self.skip = cfg.baseline_skip
        self.first = self.ready = None
        self.count = 0
        self.total_ms = 0.
        self.fastest_total_ms = 0.
        self.winners = {}
        self.entry_refs = deque(maxlen=3)
        self.input_history = None
        self.stream_history = None
        self.split_votes = None
        self.paired_history = deque(maxlen=self.entry_refs.maxlen)
        self.anchors = deque(maxlen=3)
        self.service_anchors = deque(maxlen=3)
        # Keep two calibration windows of observed adjacent transitions
        # plus their left boundary. Store endpoints, never rank vectors.
        self.release_transitions = deque(maxlen=2 * self.service_anchors.maxlen + 1)
        self.release_op = None
        self.idle = None
        self.detections = defaultdict(int)
        self.ring_wait = RingWaitAttribution(cfg.ring_wait_gap, cfg.slow_threshold, cfg.ring_wait_phases, cfg.alpha)
        self.tree_wait = {}
        self.tree_episode = self.branch_vote = None
        self.branch_refs = None
        self.admission = None
        self.initial_send = None
        self.ring_mixed = None
        self.entry_votes = None
        self.single_votes = {}
        self.last_single_op = None
        self.service = None
        self.role_run = self.service_signal = self.paired_review = None
        self.uniform_wait = None
        self.common_rank = None
        self.pair = None
        self.pair_scale = None
        self.uniform_run = None
        self.rolling = RollingTimes()
        self.skew = None
        self.fast_reference = 0.

    def observe(self, when, states, cfg, collect_fastest=False, duration_bounds=None, *, learn=True):
        if self.skip:
            self.skip -= 1
        elif self.ready is None:
            if self.first is None:
                self.first = when
            cutoff = self.first + int(cfg.baseline_s * 1e9)
            if when <= cutoff:
                self.count += 1
                self.total_ms += max(e['duration_ns'] for e in states.values()) / 1e6
                if collect_fastest:
                    self.fastest_total_ms += min(e['duration_ns'] for e in states.values()) / 1e6
            if self.count == cfg.baseline_rounds or when >= cutoff:
                self.ready = min(when, cutoff)
        if self.total_ms and self.ready is not None and when > self.ready:
            base = self.total_ms / self.count
            self.fast_reference = self.fastest_total_ms / self.count
            if cfg.rolling_baseline:
                if not learn:
                    self.fast_reference = self.rolling.fast or self.fast_reference
                    return self.rolling.peak or base, 'dynamic'
                if duration_bounds is None:
                    durations = [e['duration_ns'] for e in states.values()]
                    duration_bounds = min(durations), max(durations)
                low, high = duration_bounds
                base, self.fast_reference = self.rolling.feed(
                    high / 1e6, low / 1e6, base,
                    self.fast_reference, 1 + cfg.slow_threshold)
            return base, 'dynamic'
        return cfg.baseline_ms, 'initial'


def queued_normal_service(states, hosts, previous, baseline_ms):
    residuals = _local_residuals(states, hosts, previous)
    return bool(residuals and all(
        0 < ns <= baseline_ms * 1e6 and ns < states[r]['duration_ns']
        for r, ns in residuals.items()))


def reciprocal_work(states):
    """A terminal edge disagreement cannot be repaired by window voting."""
    edges = {r: {ch.get('id'): ch for ch in e.get('channels', ())} for r, e in states.items()}
    for r, channels in edges.items():
        for cid, ch in channels.items():
            other = edges.get(ch.get('ring_next'), {}).get(cid)
            if other and other.get('ring_prev') == r:
                send, recv = ch.get('send_count'), other.get('recv_count')
                if type(send) is int and type(recv) is int and send != recv:
                    return False
    return True


class SlowWindows:
    """Use rank 0's clock to select a worst round for each comparable group."""

    MAX_PROFILES = 128

    def __init__(self, comm, cfg, emit):
        self.comm, self.cfg, self.emit = comm, cfg, emit
        self.first = None
        self.window = 0
        self.window_ns = max(1, int(cfg.window_s * 1e9))
        self.cadence = (PairCadence() if cfg.auto_pair_window and cfg.ring_wait_phases
                        and cfg.baseline_scope == 'signature' and cfg.baseline_skip == 0
                        and cfg.baseline_rounds < PairCadence.SAMPLES
                        and self.window_ns > PairCadence.PERIOD_NS else None)
        self.warmup_ops = cfg.slow_warmup_ops
        self.profiles = OrderedDict()
        self.previous_tree = None
        self.entry_predecessor = None
        self.previous_quiet = None

    def add(self, op, states, world, rank_hosts=None, snapshots=None, clocks=None):
        previous_ends = None
        prev_entry, self.entry_predecessor = self.entry_predecessor, None
        if self.cfg.baseline_scope == 'signature' and world >= 2 and len(states) == world:
            self.entry_predecessor = (op, {r: (e.get('start_mono_ns'), e.get('mono_ns'))
                                           for r, e in states.items()})
        if states[0].get('tree_wait_probe') is True:
            if self.previous_tree is not None and self.previous_tree[0] == op - 1:
                previous_ends = self.previous_tree[1]
            self.previous_tree = op, {rank: event['mono_ns'] for rank, event in states.items()}
        if self.warmup_ops:
            self.warmup_ops -= 1
            return
        when = states[0]['mono_ns']
        if self.first is None:
            self.first = when
        window = (when - self.first) // self.window_ns
        if window < self.window:
            raise ValueError('a rank-0 completion arrived after its slow window closed')
        if window > self.window:
            self.flush()
            self.window = window
        key = operation_profile(states[0]) if self.cfg.baseline_scope == 'signature' else ()
        if key is None:
            return
        profile = self.profiles.get(key)
        if profile is None:
            if len(self.profiles) == self.MAX_PROFILES:
                self.profiles.popitem(last=False)
            profile = self.profiles[key] = SlowProfile(self.cfg)
        else:
            self.profiles.move_to_end(key)
        if self.cadence and self.cadence.pending is not None:
            interval = self.cadence.observe(op, states, rank_hosts or {}, profile, key,
                                            when - self.first, self.cfg)
            if interval:
                self.window_ns = interval
        tree_probe = key and states[0].get('tree_wait_probe') is True
        ring_probe = key and self.cfg.ring_wait_phases and states[0].get('wait_probe') is True
        hosts = {rank_hosts.get(rank) for rank in states} if rank_hosts and (tree_probe or ring_probe) else set()
        cross_host = len(hosts) > 1 and all(isinstance(host, str) and host for host in hosts)
        track_admission = bool(tree_probe or (ring_probe and cross_host))
        # The release anchor and the service vote inspect this same complete
        # operation. Validate every member once, never cache across operations.
        ring_call = (key and key[0] == 'allreduce' and key[3] == 'ring'
                     and world >= 2 and len(states) == world and rank_hosts)
        multiple_hosts = ring_call and len(set(rank_hosts.values())) > 1
        ring_consistent = (ring_call and (multiple_hosts or
                                         (ring_probe and world > 2 and self.cfg.rolling_baseline))
                           and all(operation_profile(e) == key for e in states.values()))
        # A release interval is rank-local. Retain it on one host as well
        # as across hosts, without enabling the cross-clock S1 estimator.
        if ring_consistent and ring_probe and self.cfg.rolling_baseline:
            # A conflicting terminal or loss of a phase is an evidence
            # gap, even if a different member supplied the window winner.
            if any(v.get('_phase_capacity_lost') or v.get('_terminal_conflict')
                   for v in states.values()):
                self.entry_predecessor = None
                return
            if profile.ready is not None and profile.count:
                fast = profile.rolling.fast or profile.fastest_total_ms / profile.count
                if fast and any(v['duration_ns'] > fast * (1 + self.cfg.slow_threshold) * 1e6
                                for v in states.values()) and not reciprocal_work(states):
                    self.entry_predecessor = None
                    return
        reference = release_anchor(op, states, rank_hosts) if ring_consistent and key[1] > 0 else None
        transition = None
        if reference and ring_probe and self.cfg.rolling_baseline:
            if (getattr(profile, 'release_op', None) == op - 1 and prev_entry
                    and prev_entry[0] == op - 1 and prev_entry[1].keys() == states.keys()):
                # Store two scalars, not a second per-rank history. The
                # predecessor may be slow: its service ends at this boundary.
                gaps = [t[0] - prev_entry[1][r][1] for r, t in reference[1].items()]
                transition = op, min(gaps), max(gaps)
            profile.release_op = op
        # An independently proven late supply is not a healthy service
        # sample, even when the global duration gate would accept it.
        split = None
        split_pending = False
        independent = None
        input_note = None
        stream = None
        phase_candidate = {}
        duration_bounds = None
        direct = reference and ring_probe and cross_host and world > 2 and self.cfg.rolling_baseline
        # Keep device readiness separate from host admission. The latter
        # has a different estimator for same-host calls, the former does not.
        local_input = (reference and ring_probe and world > 2 and not multiple_hosts
                       and self.cfg.rolling_baseline and self.cfg.single_operation_proof
                       and ('_stream_span' in states[0] or profile.stream_history))
        calibrated = ((direct or local_input) and profile.ready is not None and when > profile.ready
                      and prev_entry and prev_entry[0] == op - 1 and len(profile.entry_refs) == 3)
        if calibrated:
            normal = sorted(a[0] for a in profile.entry_refs)[1]
            if self.cfg.single_operation_proof and profile.stream_history:
                stream = stream_explain(op, states, rank_hosts, prev_entry[1], snapshots,
                                        clocks, profile.entry_refs, profile.stream_history, normal, self.cfg)
                if stream:
                    item = result_common(self.comm, op, 'observation')
                    item.update(stream, window=int(window), baseline='dynamic',
                                operation_profile=dict(zip(PROFILE_FIELDS, key)))
                    self.emit(item)
                    if not direct and stream['service_status'] == 'within_reference':
                        if profile.service is not None:
                            profile.service.invalidate()
                        return
        if direct and calibrated:
            durations = [e['duration_ns'] for e in states.values()]
            duration_bounds = min(durations), max(durations)
            # A blocked consumer explains post-submit time only. Close
            # the service path independently of the earlier host interval.
            service_closed = stream and stream['service_status'] == 'within_reference'
            if service_closed and not profile.input_history:
                return
            admission = None
            fast = profile.rolling.fast
            if fast is None:
                fast = profile.fastest_total_ms / profile.count
            # The whole call includes an observed pre-service interval.
            # Discount its lower bound only in the service screen. Preserve
            # all original rank differences and the direct-wait threshold.
            credit = None
            low_service = duration_bounds[0]
            if service_closed:
                amount = int(stream['exposed_wait_lower_ms'] * 1e6)
                credit = (stream['confirmed_input_ranks'][0], amount)
                low_service -= amount
            if (duration_bounds[1] - duration_bounds[0] > normal
                    and 0 < low_service <= fast * (1 + self.cfg.slow_threshold) * 1e6):
                refs = tuple(a[1] for a in profile.entry_refs)
                admission = direct_admission(states, prev_entry[1], rank_hosts, refs,
                                         snapshots, clocks, self.cfg, normal, queue_credit=credit)
            # Separate the two extrema. A historically noisy maximum
            # cannot rule out a common slowdown. The minimum clearing
            # its own reference plus a fresh duration spread is a reason
            # to inspect the phases, never an extra vote or a verdict.
            # The latter screen is disjoint from direct admission above.
            low_ns, high_ns = duration_bounds
            high_limit = normal * (1 + self.cfg.slow_threshold)
            common_screen = (fast is not None and fast > 0 and low_ns > fast * (1 + self.cfg.slow_threshold) * 1e6
                             and high_ns - low_ns > normal)
            if (self.cfg.single_operation_proof and clocks is not None
                    and high_ns < self.cfg.hang_s * 1e9
                    and (high_limit < high_ns or profile.input_history)):
                independent = prove_once(op, states, rank_hosts, prev_entry[1],
                                         tuple(a[1] for a in profile.entry_refs),
                                         tuple(profile.paired_history), snapshots,
                                         clocks, self.cfg, normal, admission,
                                         input_history=profile.input_history,
                                         stream=stream if service_closed else None)
                if service_closed and not (independent and independent.get('input_origin')):
                    # A whole-call score cannot re-label explained queueing.
                    return
                if independent and independent.get('input_origin') and independent['kind'] == 'undetermined':
                    item = result_common(self.comm, op, 'observation')
                    item.update(independent, window=int(window), baseline='dynamic',
                                t_min_ms=low_ns / 1e6, t_max_ms=high_ns / 1e6,
                                operation_profile=dict(zip(PROFILE_FIELDS, key)))
                    if service_closed or independent.get('service_status') != 'unresolved':
                        self.emit(item)
                        return
                    # A scoped observation is not a whole-call vote.
                    input_note, independent = item, None
                elif independent:
                    if independent['kind'] == 'S1':
                        # This call is still exactly one genuine admission
                        # observation if an episode continues on the next op.
                        self.emit_admission(profile, key, op, states, admission[0], admission[1],
                                            detail=independent, independent=True)
                        return
                    item = result_common(self.comm, op, 'slow')
                    item.update(independent, window=int(window), baseline='dynamic',
                                slowdown_ratio=high_ns / normal - 1,
                                t_min_ms=low_ns / 1e6, t_max_ms=high_ns / 1e6,
                                operation_profile=dict(zip(PROFILE_FIELDS, key)))
                    independent = item
            if service_closed:
                # Missing pre-entry proof cannot supply a vote or train the baseline.
                return
            review_note = None
            if admission and not admission[2]['service_in_envelope']:
                review_note = dict(incomplete_at='service_screen', clock_available=clocks is not None,
                                   longest_ms=high_ns/1e6, screen_ms=high_limit/1e6)
            # The two duration extrema are only a screen. Once a directed
            # late edge is verified but its service remains unresolved,
            # a below-screen duration cannot veto phase inspection. This
            # requests the same full proof; it casts no vote on its own.
            inspect_edge = (review_note is not None
                            and admission[2].get('entry_check') == 'direct_data_wait')
            if (clocks is not None and high_ns < self.cfg.hang_s * 1e9
                    and (high_ns > high_limit or common_screen or inspect_edge)):
                if profile.split_votes is None:
                    profile.split_votes = RoleRun()
                proof = split_review(profile.split_votes, op, states, rank_hosts, prev_entry[1],
                                     tuple(a[1] for a in profile.entry_refs), snapshots,
                                     clocks, self.cfg, tuple(profile.paired_history), pending=phase_candidate,
                                     admission=admission, review=review_note)
                if high_ns <= high_limit and (proof is not None or phase_candidate):
                    evidence_row = proof if proof is not None else phase_candidate
                    evidence_row.update(phase_screen=('fastest_and_spread' if common_screen else 'direct_data_wait'),
                                        fastest_baseline_ms=fast,
                                        fastest_observed_ms=low_ns/1e6,
                                        longest_observed_ms=high_ns/1e6,
                                        longest_screen_ms=high_limit/1e6)
                # A valid joint witness must not teach the healthy profile
                # while awaiting confirmation in a subsequent operation.
                vote = profile.split_votes.edge
                split_pending = bool(vote and vote[1] == op)
                if proof is not None:
                    item = result_common(self.comm, op, 'slow')
                    item.update(proof, window=int(window), baseline='dynamic',
                                t_min_ms=duration_bounds[0]/1e6, t_max_ms=duration_bounds[1]/1e6,
                                operation_profile=dict(zip(PROFILE_FIELDS, key)))
                    split = item
            if input_note is not None:
                if not self._before_service_window(profile, input_note, split, states,
                                                   rank_hosts, phase_candidate):
                    self.emit(input_note)
                return
            if admission and not independent:
                reference_ms, evidence, detail = admission
                # A normal whole-call duration does not rule out a new
                # post-entry wait. Resolve positive phase evidence before
                # deciding on admission alone or selecting a window.
                if split_pending or not detail['service_in_envelope']:
                    item = result_common(self.comm, op, 'slow')
                    item.update(detail, kind='undetermined', roots=[], group='ring-entry',
                                compute_candidates=list(evidence[0]), window=int(window),
                                t_base_ms=reference_ms, baseline='dynamic',
                                t_min_ms=duration_bounds[0] / 1e6, t_max_ms=duration_bounds[1] / 1e6,
                                operation_profile=dict(zip(PROFILE_FIELDS, key)),
                                reason='late supplier observed but independent service not excluded')
                    if self._before_service_window(profile, item, split, states, rank_hosts, phase_candidate):
                        return
                    if split_pending:
                        item['reason'] = 'waiting for independent service confirmation'
                        self.emit(item)
                        return
                if not detail['service_in_envelope']:
                    # Do not preempt the independent whole-call proof.
                    # The profile and its last three edge references
                    # summarize different histories. Require agreement
                    # on the entrant AND normal local release under the
                    # original profile. Never bypass the remote bound.
                    prior_ms = profile.rolling.peak or profile.total_ms / profile.count
                    if (duration_bounds[1] > prior_ms * (1 + self.cfg.slow_threshold) * 1e6
                            and detail['local_release_ms'] <= prior_ms
                            and detail['service_upper_ms'] <= detail['service_limit_ms']):
                        cohort = fresh_cohort(states, rank_hosts, prev_entry[1], prior_ms, self.cfg)
                        if cohort and cohort[0] == evidence[0]:
                            self.emit_admission(profile, key, op, states, prior_ms, cohort)
                            return
                    # A separated arrival can coexist with a slow
                    # transport. Keep the independent service-window
                    # test, but never enroll this call as healthy.
                    if profile.service is not None and profile.service.consider(
                            op, states, fresh_arrivals(states, rank_hosts, prev_entry[1]),
                            True, self.cfg, hosts=rank_hosts, previous=prev_entry[1],
                            anchors=tuple(profile.anchors), clocks=clocks, learn=False):
                        return
                    if review_note and not split and not phase_candidate:
                        item['service_review'] = review_note
                    self.emit(item)
                    return
                self.emit_admission(profile, key, op, states, reference_ms, evidence, detail=detail)
                return
        # Screen before learning. A persistent directional outlier can
        # otherwise move the duration median before the service vote closes.
        # A whole-call peak only holds this sample out of training. The
        # decision still needs a fresh, bounded increment after readiness.
        pressure = None
        if (calibrated and self.cfg.single_operation_proof and not stream
                and len(profile.paired_history) == len(profile.entry_refs)
                and normal > 0 and all(e['duration_ns'] > normal for e in states.values())):
            now = paired_peak(states)
            history = profile.paired_history
            if (now and all(v and v[1] == now[1] and i == anchor[0]
                            for (i, v), (_, anchor) in zip(history, profile.entry_refs))):
                peak = max(v[0] for _, v in history)
                if peak > 0 and now[0] > peak * (1 + self.cfg.slow_threshold):
                    pressure = (peak, tuple(v[1] for v in profile.entry_refs), now[2])
        previous_count = profile.count
        accepted = profile.rolling.accepted
        base, source = profile.observe(when, states, self.cfg, track_admission,
                                       duration_bounds, learn=not (split_pending or independent or stream or pressure))
        if (direct or local_input) and (profile.count > previous_count or profile.rolling.accepted > accepted):
            longest = duration_bounds[1] if duration_bounds else max(e['duration_ns'] for e in states.values())
            profile.entry_refs.append((longest, reference))
            if self.cfg.single_operation_proof:
                if '_stream_span' in states[0] or profile.stream_history:
                    if profile.stream_history is None:
                        profile.stream_history = deque(maxlen=3)
                    profile.stream_history.append((op, stream_upper(states)))
                if direct and '_input_scope' in states[0]:
                    if profile.input_history is None:
                        profile.input_history = deque(maxlen=profile.entry_refs.maxlen)
                    profile.input_history.append((op, {r: e.get('_input_scope') for r, e in states.items()}))
                elif profile.input_history is not None:
                    # No entry may outlive its aligned service reference.
                    retained = {a[1][0] for a in profile.entry_refs}
                    while profile.input_history and profile.input_history[0][0] not in retained:
                        profile.input_history.popleft()
                    if not profile.input_history:
                        profile.input_history = None
            if local_input or (direct and clocks is not None):
                sample = paired_peak(states)
                last = profile.paired_history[-1][1] if profile.paired_history else None
                if sample and last and sample[1] == last[1]:
                    sample = sample[0], last[1], sample[2]  # share immutable layout across the short history
                profile.paired_history.append((op, sample))
        if (ring_probe and world == 2 and not cross_host
                and (profile.count > previous_count or profile.rolling.accepted > accepted)
                and states[0].get('algorithm') == 'Ring' and states[0].get('protocol') == 'Simple'):
            if profile.pair_scale is None:
                profile.pair_scale = PairScale()
            profile.pair_scale.add(states, rank_hosts or {})
        admission = None
        # Fixed-size all-gather / reduce-scatter can finish at markedly
        # different instants across ranks. Do not mistake that exit skew
        # for fresh late supply, or apply an AllReduce release anchor.
        local_shard = (ring_probe and world > 2 and key[0] in ('allgather', 'reducescatter')
                       and key[3] == 'ring' and key[1] > 0 and len(states) == world
                       and self.cfg.rolling_baseline and len(hosts) == 1 and all(hosts)
                       and all(operation_profile(e) == key for e in states.values()))
        if track_admission or local_shard:
            if profile.admission is None:
                profile.admission = RankAdmission()
            admission = profile.admission.observe(op, states, source == 'dynamic')
        first_proof = None
        if local_shard and (profile.initial_send or states[0].get('_first_send')):
            if profile.initial_send is None:
                profile.initial_send = FirstSendHistory(self.cfg)
            first_proof = profile.initial_send.observe(op,states,admission,self.cfg,
                profile.count>previous_count or profile.rolling.accepted>accepted,base)
        adjacent = []
        previous, self.previous_quiet = self.previous_quiet, None
        if (key and key[0] == 'allreduce' and key[3] == 'ring'
                and states[0].get('_last_zero_ns') is not None and quiet_prefix(states)):
            if previous is not None and previous[0] == op - 1:
                shared = shared_prefix(previous[1], states)
                if shared is not None:
                    adjacent.append((op - 1, *shared))
                    previous[2].append((op, *shared))
            self.previous_quiet = op, states, adjacent
        # Keep a short, same-signature history per communicator. Capture a
        # winner's own prefix so future completions cannot leak into a decision.
        idle, anchors = None, ()
        previous = prev_entry[1] if prev_entry and prev_entry[0] == op - 1 else None
        local_idle = (world > 2 and previous is not None and self.cfg.rolling_baseline and key
                      and key[0] == 'allreduce' and key[1] > 0 and key[3] in ('ring', 'tree')
                      and len(states) == world and rank_hosts
                      and len(set(rank_hosts.values())) == 1
                      and type(states[0].get('start_mono_ns')) is int
                      and type(previous[0][1]) is int
                      and previous[0][1] <= states[0]['start_mono_ns'])
        local_tree = (tree_probe and key[3] == 'tree' and key[0] == 'allreduce' and key[1] > 0
                      and self.cfg.single_operation_proof and self.cfg.rolling_baseline and previous
                      and world > 2 and len(states) == world and len(hosts) == 1 and all(hosts)
                      and all(operation_profile(e) == key and e.get('tree_wait_probe') is True
                              and not e.get('_terminal_conflict') and not e.get('_phase_capacity_lost')
                              for e in states.values()))
        if (local_tree and (source == 'initial' and profile.count > previous_count
                or source == 'dynamic' and profile.rolling.accepted > accepted
                and max(e['duration_ns'] for e in states.values()) <= base * (1+self.cfg.slow_threshold)*1e6)):
            if profile.branch_refs is None:
                profile.branch_refs = deque(maxlen=3)
            profile.branch_refs.append((op, states))
        if local_idle and (ring_consistent or all(operation_profile(e) == key for e in states.values())):
            if not ring_consistent:
                reference = release_anchor(op, states, rank_hosts)
            if reference is not None:
                if profile.idle is None:
                    profile.idle = IdleEntry()
                entry = profile.idle.observe_local(reference, states, rank_hosts, previous, source, self.cfg)
                if entry is not None:
                    idle_base, evidence = entry
                    self.emit_admission(profile, key, op, states, idle_base, evidence, drained=True,
                                        tree_previous=previous if local_tree else None)
                    return
        if ring_consistent and reference is not None:
            if profile.idle is None:
                profile.idle = IdleEntry()
            if multiple_hosts and world > 2 and self.cfg.rolling_baseline:
                idle = profile.idle.observe(reference, states, rank_hosts, base, source, self.cfg)
            if source == 'dynamic':
                if max(e['duration_ns'] for e in states.values()) <= base * 1e6:
                    profile.anchors.append(reference)
                else:
                    anchors = tuple(profile.anchors)
            # Completed cooperative calls constrain relative clocks even
            # during calibration. Never use the target call as its own
            # witness; exclude first-call setup and anomalous service.
            if ((source == 'initial' and profile.count > previous_count)
                    or (source == 'dynamic' and max(e['duration_ns'] for e in states.values())
                        <= base * (1 + self.cfg.slow_threshold) * 1e6)):
                profile.service_anchors.append(reference)
                if not hasattr(profile, 'release_transitions'):
                    profile.release_transitions = deque(maxlen=2 * profile.service_anchors.maxlen + 1)
                if transition is not None:
                    profile.release_transitions.append(transition)
                else:
                    profile.release_transitions.clear()
        paired_review = False
        if (ring_probe and key[0] == 'allreduce' and key[3] == 'ring' and key[1] > 0
                and previous and rank_hosts and world > 2 and len(states) == world
                and source == 'dynamic' and base > 0
                and (ring_consistent or all(operation_profile(e) == key for e in states.values()))):
            if duration_bounds is None:
                durations = [e['duration_ns'] for e in states.values()]
                duration_bounds = min(durations), max(durations)
            low, high = duration_bounds
            threshold = (1 + self.cfg.slow_threshold) * 1e6
            eligible = high < self.cfg.hang_s * 1e9 and low > base * threshold
            # Compare extrema with their own historical distributions. A
            # shorter-than-worst member does not rule out common pressure.
            # This second screen can request direct phase verification only.
            paired_review = (cross_host and self.cfg.rolling_baseline and
                             0 < profile.fast_reference < base and
                             profile.fast_reference * threshold < low <= base * threshold
                             < high < self.cfg.hang_s * 1e9)
        else:
            eligible = False
        # An independently confirmed call may still be the first observation
        # of a sustained episode. Run the normal eligible voters against the
        # same evidence. Never re-submit a confirmed call for later credit.
        if independent:
            if profile.service is not None:
                profile.service.invalidate()
            profile.detections['ring:service_op'] = op
            self.emit(independent)
            if not (eligible or paired_review):
                return
        # Do not let an admission vote preempt an independent service review.
        waiting_entry = None
        # Local peers can witness fresh admission skew even when a slow
        # completion poll inflates the group baseline on just one host.
        # Preserve that evidence without changing the operator's S1 gate.
        if (not independent and previous and world > 2 and self.cfg.rolling_baseline and idle is None
                and key and key[0] == 'allreduce' and key[3] == 'ring' and key[1] > 0
                and len(states) == world and rank_hosts
                and (ring_consistent or all(operation_profile(e) == key for e in states.values()))):
            if profile.skew is None:
                profile.skew = EntrySkew()
            note = profile.skew.observe(states, previous, rank_hosts, base, self.cfg, op,
                                        source == 'dynamic')
            if note:
                item = result_common(self.comm, op, 'slow')
                item.update(note, group='ring-entry', operation_profile=dict(zip(PROFILE_FIELDS, key)))
                self.emit(item)
        if (not independent and source == 'dynamic' and key and key[0] == 'allreduce' and key[3] in ('ring', 'tree')
                and world > 2 and len(states) == world and previous and rank_hosts
                and max(event['duration_ns'] for event in states.values()) > base * (1 + self.cfg.slow_threshold) * 1e6):
            evidence = fresh_cohort(states, rank_hosts, previous, base, self.cfg)
            if evidence and all(operation_profile(event) == key for event in states.values()):
                if not paired_review and not split_pending:
                    # Only discharged same-clock peers are independent entry
                    # witnesses. Do not let inherited queue time vote for S1.
                    ballots = {}
                    if key[3] == 'ring' and len(evidence[0]) == 1:
                        actor = evidence[0][0]
                        at = states[actor]['start_mono_ns']
                        peers = [r for r in states if r != actor and rank_hosts.get(actor)
                                 and rank_hosts.get(r) == rank_hosts[actor]]
                        if (len(peers) >= 2 and states[actor]['duration_ns'] <= base * 1e6
                                and previous[actor][1] <= at):
                            for r in peers:
                                peer = states[r]
                                if (type(previous[r][1]) is int and
                                        previous[r][1] <= peer['start_mono_ns'] < at <= peer['mono_ns']
                                        and peer['duration_ns'] - states[actor]['duration_ns'] > base * 1e6):
                                    ballots[str(r)] = actor
                            if len(ballots) * 2 <= len(peers):
                                ballots.clear()
                    self.emit_admission(profile, key, op, states, base, evidence, entry_ballots=ballots,
                                        tree_previous=previous if local_tree else None)
                    return
                waiting_entry = evidence
            # If the whole group entered while its previous call was still
            # outstanding, total lifetime can be almost entirely queue time.
            # A normal remaining service interval supplies no independent
            # slowdown witness. Do not let the window fallback reintroduce it.
            # Compare intervals locally, never absolute clocks between nodes.
            if (not split_pending and base > 0 and all(operation_profile(e) == key for e in states.values())
                    and queued_normal_service(states, rank_hosts, previous, base)):
                if profile.service is not None:
                    profile.service.invalidate()
                return
        if (ring_probe and key[0] == 'allreduce' and key[3] == 'ring' and key[1] > 0
                and world > 2 and previous and rank_hosts and len(states) == world
                and source == 'dynamic' and base > 0 and self.cfg.rolling_baseline
                and all(operation_profile(e) == key for e in states.values())):
            # A queued consumer can show reciprocal pressure on every
            # channel over many calls. Repetition is not an independent
            # service witness. Stop before any whole-call vote or fallback.
            ceiling = pending_ceiling(states, base * (1 + self.cfg.slow_threshold) * 1e6)
            if ceiling and not independent:
                if profile.service is not None:
                    profile.service.invalidate()
                if not stream:
                    note = result_common(self.comm, op, 'observation')
                    note.update(ceiling, kind='undetermined', roots=[], group='ring-service',
                                method='input_boundary', evidence_scope='common_service_bound',
                                t_base_ms=base, operation_profile=dict(zip(PROFILE_FIELDS, key)),
                                reason='input not ready; no independent common service excess')
                    self.emit(note)
                return
            if profile.service_signal is None:
                profile.service_signal = ServiceSignal()
            signal = profile.service_signal.observe(
                states, rank_hosts, previous, base, op, self.cfg, reference=reference,
                transition=transition, snapshots=snapshots, clocks=clocks, pressure=pressure,
                allow_proof=not (independent or idle or waiting_entry or split or split_pending
                                 or phase_candidate or stream or input_note
                                 or admission and (admission.delayed_rank is not None
                                                   or admission.confirmed_rank is not None)))
            if signal and not independent:
                confirmed = signal.get('service_confirmed') is True
                note = result_common(self.comm, op, 'slow' if confirmed else 'observation')
                note.update(signal, operation_profile=dict(zip(PROFILE_FIELDS, key)))
                self.emit(note)
                if confirmed:
                    if profile.service is not None:
                        profile.service.invalidate()
                    return
        # Preserve bilateral per-operation evidence before reducing to one
        # window representative. Only an independently stalled service can vote.
        # Local to this operation. Service and role evaluation consume the
        # exact same complete graph. Never reuse a score across operations.
        roles = same_rank = score = None
        if eligible or paired_review:
            try:
                score = graph_wait_scores(states)
            except ValueError:
                score = None
            if score and score['scores'] is not None:
                if profile.role_run is None:
                    profile.role_run = RoleRun()
                if snapshots:
                    same_rank = common_rank_vote(states, snapshots, rank_hosts, clocks, base,
                                                 self.cfg.ring_wait_gap)
                bounds_history = tuple(a for a in profile.service_anchors if a[0] < op and
                                           all(r in a[1] and type(states[r].get("start_mono_ns")) is int and a[1][r][1] <= states[r]['start_mono_ns'] for r in states))
                if paired_review:
                    if profile.paired_review is None:
                        profile.paired_review = RoleRun()
                    # Keep this vote separate from both ordinary service
                    # alerts and late-admission votes. Only a complete,
                    # directionally verified mixed episode can override
                    # the ordinary window path.
                    review = profile.paired_review
                    trial = review.observe(states, rank_hosts, previous, bounds_history,
                                           snapshots, clocks, base, op, self.cfg, score, same_rank)
                    if trial and trial['kind'] == 'undetermined':
                        item = result_common(self.comm, op, 'slow')
                        item.update(trial, window=int(self.window), t_base_ms=base,
                                    matched_min_base_ms=profile.fast_reference,
                                    baseline=source, t_min_ms=low/1e6, t_max_ms=high/1e6,
                                    slowdown_ratio=high/1e6/base-1,
                                    operation_profile=dict(zip(PROFILE_FIELDS, key)))
                        review.check_edges(item, states, rank_hosts, previous, bounds_history,
                                           snapshots, clocks, self.cfg)
                        if independent:
                            return
                        if item.get('kind') in ('S3', 'undetermined'):
                            if profile.service is not None:
                                profile.service.invalidate()
                            profile.detections['ring:service_op'] = op
                            self._emit_roles(profile, review, item, split, phase_candidate, rank_hosts, score)
                            return
                else:
                    profile.role_run.release_boundary = op if transition is not None else None
                    profile.role_run.transitions = tuple(getattr(profile, 'release_transitions', ()))
                    roles = profile.role_run.observe(states, rank_hosts, previous, bounds_history,
                                                     snapshots, clocks, base, op, self.cfg, score, same_rank)
        if independent:
            if roles is not None:
                # Advance only genuine observations on the ordinary path.
                # Do not seed a pending retrospective claim or emit twice.
                roles.update(op_count=op, t_base_ms=base)
                profile.role_run.check_edges(roles, states, rank_hosts, previous, bounds_history,
                                             snapshots, clocks, self.cfg, profile.paired_history)
            return
        if waiting_entry:
            item = result_common(self.comm, op, 'slow')
            item.update(kind='undetermined', roots=[], compute_candidates=list(waiting_entry[0]),
                        group='ring-entry', entry_gap_ms=waiting_entry[1], t_base_ms=base,
                        matched_min_base_ms=profile.fast_reference,
                        reason='late admission with unresolved residual service')
            item['operation_profile'] = dict(zip(PROFILE_FIELDS, key))
            if not self._before_service_window(profile, item, split, states, rank_hosts, phase_candidate):
                self.emit(item)
            return
        if (key and key[0] == 'allreduce' and key[3] == 'ring' and world > 2
                and len(states) == world and rank_hosts and previous and ring_probe and cross_host and profile.count):
            if profile.service is None:
                profile.service = ServiceWindows(self.cfg)
            entry = fresh_arrivals(states, rank_hosts, previous)
            # Preserve the stronger same-rank, post-entry phase proof
            # when a clock envelope is available. A whole-call direction
            # cannot separate two phases on the very same rank.
            if not ring_consistent or same_rank is not None:
                profile.service.invalidate()
            else:
                if roles is None and (split is not None or phase_candidate):
                    candidate = result_common(self.comm, op, 'slow')
                    candidate.update(kind='undetermined', roots=[], group='ring-service',
                                     window=int(self.window),
                                     operation_profile=dict(zip(PROFILE_FIELDS, key)))
                    if admission is not None and admission.confirmed_rank is not None:
                        candidate['compute_candidates'] = [admission.confirmed_rank]
                    elif phase_candidate:
                        # The two independently verified roles belong to
                        # this operation even below the whole-call gate.
                        # Retain the pair, never a fabricated extra vote.
                        candidate['compute_candidates'] = phase_candidate['compute_candidates']
                    if self._before_service_window(profile, candidate, split, states, rank_hosts,
                                                   phase_candidate):
                        return
                selected = profile.service.consider(
                    op, states, entry, source == 'dynamic', self.cfg,
                    fast_base=profile.fast_reference, snapshots=snapshots,
                    hosts=rank_hosts, anchors=anchors, previous=previous, clocks=clocks,
                    _operation_score=score)
                if profile.service.observation is not None:
                    item = result_common(self.comm, op, 'slow')
                    item.update(profile.service.observation, window=int(self.window),
                                operation_profile=dict(zip(PROFILE_FIELDS, key)))
                    self.emit(item)
                if roles is not None:
                    profile.service.invalidate()
                elif selected:
                    return
        elif profile.service is not None:
            # The first healthy call after a different collective cannot
            # contribute entry evidence, but does not contradict a stall.
            profile.service.consider(op, states, None, source == 'dynamic', self.cfg)
        if roles is not None:
            profile.detections['ring:service_op'] = op
            ds = [e['duration_ns'] / 1e6 for e in states.values()]
            item = result_common(self.comm, op, 'slow')
            item.update(roles, window=int(self.window), t_base_ms=base, baseline=source,
                        t_min_ms=min(ds), t_max_ms=max(ds), slowdown_ratio=(max(ds)-base)/base,
                        operation_profile=dict(zip(PROFILE_FIELDS, key)))
            earlier = profile.role_run.corroborate(
                item, states, rank_hosts, previous, bounds_history, snapshots, clocks, self.cfg)
            if earlier:
                self.emit(earlier)
            profile.role_run.check_edges(item, states, rank_hosts, previous, bounds_history,
                                         snapshots, clocks, self.cfg, profile.paired_history)
            if (item['kind'] == 'detected' and item.get('method') == 'paired_ring_roles'
                    and item.get('evidence_scope') == 'whole_call' and not item.get('compute_candidates')
                    and len(item.get('communication_candidates', ())) == 1 and not split and not phase_candidate
                    and item.get('max_overlap_ms') == 0 and base > 0 and
                    item.get('min_fresh_service_ms', 0) > base * (1 + self.cfg.slow_threshold)
                    and previous and previous.keys() == states.keys() and
                    all(type(previous[r][1]) is int and previous[r][1] <= e['start_mono_ns']
                        and not (e.get('_phase_capacity_lost') or e.get('_terminal_conflict')
                                 or e.get('_stream_span')) for r,e in states.items())):
                ballots = _service_ballots(states, self.cfg.ring_wait_gap)
                if len(ballots) * 2 > len(states[0].get('channels', ())):
                    item.update(service_ballots=ballots, service_basis='whole_group_direction')
            self._emit_roles(profile, profile.role_run, item, split, phase_candidate, rank_hosts, score, earlier)
            return
        if key and source == 'initial':
            return
        # An entire queued suffix can have a large shared lifetime and a
        # persistent direction even at normal throughput. The window fallback
        # must clear the same slow gate on the non-overlapping interval.
        # Keep independent phase proofs and direct entry evidence above.
        if (ring_probe and world > 2 and source == 'dynamic' and self.cfg.rolling_baseline
                and key and key[0] == 'allreduce' and key[3] == 'ring'
                and previous and idle is None and split is None and len(states) == world
                and base > 0 and min(e['duration_ns'] for e in states.values())
                > base * (1 + self.cfg.slow_threshold) * 1e6
                and all(operation_profile(e) == key for e in states.values())
                and queued_normal_service(states, rank_hosts, previous,
                                          base * (1 + self.cfg.slow_threshold))):
            return
        phased_tree = tree_probe and cross_host and self.cfg.tree_cross_host_phases
        groups, warnings = ([], []) if phased_tree else slow_groups(states, world, rank_hosts)
        tree_base = ring_base = None
        tree_bounds = None
        if (tree_probe and key[0] == 'allreduce' and key[3] == 'tree' and key[1] > 0
                and source == 'dynamic' and self.cfg.single_operation_proof and self.cfg.rolling_baseline
                and world > 2 and len(states) == world and len(hosts) == 1 and all(hosts)
                and previous and all(operation_profile(e) == key for e in states.values())):
            run = service_episode(profile.tree_episode, op, states, previous, base, self.cfg,
                                  fast=profile.fast_reference)
            profile.tree_episode = run
            if run and run[2] >= max(3, self.cfg.repeats):
                _, owner, support, gap, residual = run
                item = result_common(self.comm, op, 'slow')
                item.update(kind='S2', roots=[owner], communication_roots=[owner], compute_roots=[],
                            method='tree_consecutive_service', group='tree-wait', baseline='dynamic',
                            t_base_ms=profile.fast_reference, window=int(window), detections=support,
                            first_supporting_op=op-support+1, tree_wait_gap=gap,
                            min_post_release_ms=residual/1e6, operation_profile=dict(zip(PROFILE_FIELDS, key)))
                self.emit(item)
                return
        if tree_probe and source == 'dynamic' and profile.fastest_total_ms:
            fastest = profile.fast_reference
            if uniform_slowdown(states, rank_hosts or {}, fastest, self.cfg.slow_threshold,
                               previous_ends, admission):
                tree_base = fastest
                groups = [group for group in groups if group[0] != 'tree-chain']
                groups.append(('tree-wait', sorted(states), None))
            elif admission is not None and admission.confirmed_rank is not None and (snapshots or clocks is not None):
                bounds = tree_phase(states, snapshots, rank_hosts or {}, admission.confirmed_rank, clocks)
                if bounds is not None:
                    tree_bounds = bounds
                    tree_base = fastest
                    groups.append(('tree-mixed', sorted(states), None))
        if (ring_probe and cross_host and source == 'dynamic' and profile.fastest_total_ms
                and admission is not None):
            fastest = profile.fast_reference
            all_slow = min(event['duration_ns'] for event in states.values()) > fastest * (1 + self.cfg.slow_threshold) * 1e6
            if all_slow:
                if admission.confirmed_rank is not None:
                    ring_base = fastest
                    groups = [('ring-mixed', sorted(states), None)]
                elif admission.delayed_rank is None and admission.spread_ns <= max(3_000_000, fastest * 1e6):
                    ring_base = fastest
                    groups = [('ring-wait', sorted(states), None)]
        if not groups and not phased_tree:
            item = result_common(self.comm, op, 'coverage')
            item.update(kind='undetermined', roots=[], reason='slow comparison unavailable', warnings=warnings)
            self.emit(item)
        for label, members, channel in groups:
            if len(members) < 2:
                continue
            durations = [states[r]['duration_ns'] for r in members]
            if ring_probe and label == 'ring' and source == 'dynamic':
                if profile.uniform_run is None:
                    profile.uniform_run = UniformRingRun()
                profile.uniform_run.add(states, op, self.window, base, self.cfg)
            if label == 'tree-mixed' and cross_host:
                score = (tree_bounds.limits is not None, tree_bounds.confirmed_admission,
                         tree_bounds.tail_ns, -op)
            else:
                score = (min(durations) if label in ('tree-wait', 'ring-mixed', 'ring-wait') else
                         max(durations) - min(durations)), -op
            pair = bool(ring_probe and world == 2 and label == 'ring' and source == 'dynamic')
            dp_vote = None
            if pair and max(durations) > base * (1 + self.cfg.slow_threshold) * 1e6:
                dp_vote = pair_vote(states, snapshots, rank_hosts or {}, base,
                                    self.cfg.slow_threshold, profile.pair_scale)
                if dp_vote:
                    # A validated bilateral stall can have near-zero duration skew.
                    score = max(durations), -op
            verified = idle if label == 'ring' and len(members) == world else None
            if label == 'ring' and key and key[0] == 'allreduce' and world > 2 and self.cfg.rolling_baseline:
                # Keep a verified admission over a larger, non-anomalous
                # skew from the queued suffix of that same window.
                qualifies = verified is not None or max(durations) > base * (1 + self.cfg.slow_threshold) * 1e6
                score = (qualifies, score)
            slot = label
            if (label == 'ring' and world == 2 and len(states) == 2 and source == 'dynamic' and key
                    and key[0] in ('allreduce', 'allgather', 'reducescatter')
                    and not dp_vote and max(durations) > base * (1 + self.cfg.slow_threshold) * 1e6):
                fresh = local_pair_gap(states, rank_hosts, previous, base, self.cfg)
                if fresh:
                    # Reserve one independent admission slot. A genuine service
                    # stall (including a bilateral vote) keeps its own winner.
                    slot, score = 'ring-entry', (fresh, -op)
            if slot not in profile.winners or score > profile.winners[slot][0]:
                bounds = phase_boundaries(states, snapshots, rank_hosts or {}) if label == 'ring' and snapshots else None
                if label == 'tree-mixed':
                    bounds = tree_bounds
                group_base = tree_base if label in ('tree-wait', 'tree-mixed') else base
                if label in ('ring-mixed', 'ring-wait'):
                    group_base = ring_base
                vote = None
                if (ring_probe and snapshots and label in ('ring', 'ring-mixed') and
                        min(durations) > 4 * group_base * 1e6):
                    vote = common_rank_vote(states, snapshots, rank_hosts or {}, clocks,
                                            group_base, self.cfg.ring_wait_gap)
                    if label == 'ring-mixed' and vote != admission.confirmed_rank:
                        vote = None
                if pair:
                    vote = dp_vote
                if verified is not None:
                    group_base = verified[0]
                predecessor = ({r: t[1] for r, t in previous.items()}
                               if previous and label == 'ring' else None)
                independent_suffix = None
                if local_shard and label == 'ring' and source == 'dynamic':
                    independent_suffix = local_service_split(
                        states, snapshots, rank_hosts, previous, admission, group_base, self.cfg)
                profile.winners[slot] = (score, op, states, members, channel, group_base,
                                          source, bounds, admission, adjacent, vote, pair, rank_hosts,
                                          anchors, verified, predecessor, independent_suffix, first_proof)

    def _emit_roles(self, profile, voter, item, split, pending, hosts, score, earlier=None):
        """Keep the voter attached to its evidence; never combine vote counts.

        The same call may have independently qualified on both paths. Record
        the secondary proof under the same unconfirmed row only if *both*
        sets of owners agree exactly. Each voter checks its own operation
        sequence, signature and topology. A formal result ends both runs of
        pending claims, so an operation cannot be confirmed a second time.
        """
        phase = profile.split_votes
        result = reconcile(item, split)
        # Finish arbitration before projecting observations to the public
        # role lists. Never hide a corroborated second source. Unconfirmed
        # input evidence remains traceable with its global mapping, but is
        # not an independent candidate or a retrospectively claimed vote.
        def emit_primary():
            row = voter.confirmed_history(item, hosts, self.cfg, earlier)
            if (row.get('admission_status') in ('observed_once', 'unproved_excess')
                    and row.get('service_confirmed') and row.get('kind') in ('detected', 'undetermined')
                    and row.get('compute_candidates')
                    and not row.get('roots') and not row.get('confirmed_prior_ops')
                    and not row.get('compute_roots') and not row.get('late_entry_ranks')
                    and (row.get('phase_witness') or {}).get('edge_observations', 0) <= 1):
                row['late_entry_ranks'] = row['compute_candidates']
                row['compute_candidates'] = []
                if row['admission_status'] == 'observed_once':
                    row['reason'] = 'service established, new admission observation awaits corroboration'
                voter.pending_roles = None
                if phase is not None:
                    phase.pending_roles = None
            self.emit(row)
        if phase is None:
            emit_primary()
            return
        tops = score.get('forced_top_ranks', ()) if score else ()
        owner = tops[0] if len(tops) == 1 and score['top_gap'] >= self.cfg.ring_wait_gap else None
        if result is split and (owner is None or owner in split['communication_roots']):
            voter.pending_roles = None
            self.emit(phase.confirmed_history(split, hosts, self.cfg, earlier))
            return
        if (pending and pending['op_count'] == item['op_count']
                and item['kind'] in ('undetermined', 'detected')
                and not item.get('roots') and not item.get('provisional')
                and (owner is None or owner in pending['communication_candidates'])
                and all(set(item.get(k, ())) == set(pending[k])
                        for k in ('compute_candidates', 'communication_candidates'))):
            proof = dict(pending, comm_hash=item['comm_hash'], operation_profile=item['operation_profile'])
            phase.confirmed_history(proof, hosts, self.cfg)
            if phase.pending_roles:
                # Parent already carries the identifiers and both candidate
                # sets, including the global rank mapping applied at emit().
                item['phase_witness'] = {k: v for k, v in pending.items() if k not in
                                         ('roots', 'compute_candidates', 'communication_candidates',
                                          'group', 't_base_ms')}
        else:
            phase.pending_roles = None
            # Agreement on a current formal verdict closes retrospective
            # claims but preserves genuine adjacent observations.
            agrees = (split and item['kind'] == 'S3'
                      and all(set(item.get(k, ())) == set(split[k])
                              for k in ('compute_roots', 'communication_roots')))
            if (pending or split) and not agrees:
                phase.edge = None
        emit_primary()

    def _before_service_window(self, profile, candidate, split, states, hosts=None, pending=None):
        """Resolve this operation before a window can discard or replace it.

        A completed two-phase proof and the strongest round in a time
        window are different units of evidence. Check this call's direct
        roles and unique directional owner. Never use an older winner to
        validate or veto it, or erase an unrelated pending operation.
        """
        if not split and pending:
            # Only enrich a pending admission. Its own proof must name the
            # same late members. Do not overrule an independent directional
            # veto, or use this operation in a future confirmation.
            score = graph_wait_scores(states)
            tops = score['forced_top_ranks']
            owners = pending['communication_candidates']
            voter = profile.split_votes
            if len(tops) == 1 and score['top_gap'] >= self.cfg.ring_wait_gap and tops[0] not in owners:
                voter.edge = voter.pending_roles = None
                candidate.update(communication_candidates=list(tops),
                                 reason='independent phase and operation role evidence disagree')
                self.emit(candidate)
                return True
            if (candidate.get('kind') != 'undetermined' or candidate.get('roots')
                    or candidate['op_count'] != pending['op_count']
                    or set(candidate.get('compute_candidates', ())) != set(pending['compute_candidates'])):
                voter.edge = voter.pending_roles = None
                return False
            candidate.update(pending, reason='waiting for independent service confirmation')
            self.emit(voter.confirmed_history(candidate, hosts, self.cfg))
            return True
        if not split or any(candidate.get(k) != split.get(k)
                            for k in ('comm_hash', 'op_count', 'operation_profile')):
            return False
        score = graph_wait_scores(states)
        tops = score['forced_top_ranks']
        if (len(tops) == 1 and score['top_gap'] >= self.cfg.ring_wait_gap
                and tops[0] not in split['communication_roots']):
            candidate['communication_candidates'] = list(tops)
        result = reconcile(candidate, split)
        if result is candidate:
            candidate['reason'] = 'independent phase and operation role evidence disagree'
            if profile.split_votes is not None:
                profile.split_votes.edge = profile.split_votes.pending_roles = None
        else:
            if profile.split_votes is not None:
                profile.split_votes.confirmed_history(result, hosts, self.cfg)
            profile.detections['ring:service_op'] = result['op_count']
        self.emit(result)
        return True

    def emit_admission(self, profile, key, op, states, base, evidence, *, drained=False, detail=None, independent=False,
                       tree_previous=None, entry_ballots=None):
        started = time.perf_counter_ns()
        ranks, gap_ms = evidence
        # Keep one vote sequence per member of a continuous episode.
        # Only complete, individually witnessed admissions carry it over.
        # A healthy call, another signature or a gap breaks continuity.
        if len(ranks) == 1:
            if profile.last_single_op != op - 1:
                profile.single_votes.clear()
            profile.last_single_op = op
            profile.entry_votes = None
            rank = ranks[0]
            support = profile.single_votes.get(rank)
            if support is None:
                support = profile.single_votes[rank] = AdmissionSupport()
        else:
            profile.single_votes.clear()
            profile.last_single_op = None
            if profile.entry_votes is None:
                profile.entry_votes = AdmissionSupport()
            support = profile.entry_votes
        count = support.observe(ranks, op, states[0]['mono_ns'], self.cfg.baseline_s * 1e9)
        durations = [event['duration_ns'] / 1e6 for event in states.values()]
        item = result_common(self.comm, op, 'slow')
        item.update(group=f'{key[3]}-entry', window=int(self.window), t_base_ms=base,
                    t_max_ms=max(durations), t_min_ms=min(durations),
                    slowdown_ratio=(max(durations)-base)/base, detections=count, baseline='dynamic',
                    method=f'{key[3]}_late_entry_set', supporting_ops=list(support.operations),
                    evidence_scope='collective_admission', entry_check='verified_local_entry',
                    entry_gap_ms=gap_ms, operation_profile=dict(zip(PROFILE_FIELDS, key)))
        if detail:
            item.update(detail)
        if entry_ballots:
            item['entry_ballots'] = entry_ballots
        # A late supplier is identifiable from the collective alone. Its
        # local reason is a separate claim, even when admission repeats.
        if self.cfg.single_operation_proof and key[3] == 'ring' and 'input_origin' not in item:
            item.update(input_origin='unobserved', late_entry_ranks=list(ranks))
        if drained:
            item['baseline_queue'] = 'drained'
        # Retain the existing explanation fields for users comparing S1 records.
        if key[3] == 'ring':
            item.update(rate_metric=self.cfg.rate_metric,
                        rate_scores=comparable_rate_scores(states, sorted(states), None, self.cfg.rate_metric))
        item['location_latency_ms'] = (time.perf_counter_ns() - started) / 1e6
        if not independent and count < self.cfg.repeats:
            item.update(kind='detected', roots=[], candidate_kind='S1',
                        compute_candidates=list(ranks), reason='waiting for independent late admission evidence')
        else:
            item.update(kind='S1', roots=list(ranks), compute_roots=list(ranks), communication_roots=[])
        if tree_previous and profile.branch_refs:
            # The arrival proof remains valid on its own. Only a repeated
            # witness in the reduction subgraph independent of that arrival
            # can justify a second role. Never count channels as repetitions.
            prior = [x for seq,x in profile.branch_refs if seq < op]
            unresolved = set()
            owner = branch_owner(states, ranks, tree_previous, base, prior, self.cfg,
                                 unresolved=unresolved)
            prev = profile.branch_vote
            profile.branch_vote = None
            if owner is None and unresolved and item['kind'] == 'S1':
                item.update(kind='undetermined', roots=[], compute_roots=[],
                            compute_candidates=list(ranks), late_entry_ranks=list(ranks),
                            communication_candidates=sorted(unresolved),
                            evidence_scope='collective_admission',
                            reason='late input observed, independent branch service unresolved')
            if owner is not None:
                vote = (tuple(ranks), owner)
                streak = prev[2]+1 if prev and prev[:2] == (op-1,vote) else 1
                profile.branch_vote = op, vote, streak
                if item['kind'] == 'S1' and min(streak,count) >= max(3,self.cfg.repeats):
                    item.update(kind='S3', method='tree_independent_reduction',
                                roots=sorted([*ranks,owner]), communication_roots=[owner],
                                detections=min(streak,count), evidence_scope='independent_subtree',
                                supporting_ops=list(support.operations)[-streak:])
                elif item['kind'] == 'S1' or streak >= self.cfg.repeats:
                    # Preserve component evidence without publishing an
                    # exclusive root while the second role is under review.
                    item.update(kind='undetermined', roots=[], compute_roots=[],
                                compute_candidates=list(ranks), late_entry_ranks=list(ranks),
                                communication_candidates=[owner],
                                reason='independent branch pressure needs confirmation')
        self.emit(item)

    def decisions(self):
        for key, profile in sorted(self.profiles.items()):
            if profile.service is not None:
                service = profile.service.flush(self.window, self.cfg)
                if service is not None:
                    op, states, fields = service
                    profile.detections['ring:service_op'] = max(op, profile.detections.get('ring:service_op', -1))
                    item = result_common(self.comm, op, 'slow')
                    item.update(fields, operation_profile=dict(zip(PROFILE_FIELDS, key)))
                    yield key, 'ring-service', states, item
            # A queued tail cannot corroborate the admission in this window.
            # Keep both only when the other lane has independent service evidence.
            winners = profile.winners
            if 'ring-entry' in winners and 'ring' in winners:
                other = winners['ring']
                if not other[10] and min(e['duration_ns'] for e in other[2].values()) <= (
                        1 + self.cfg.slow_threshold) * other[5] * 1e6:
                    del winners['ring']
            for label, data in sorted(winners.items(), key=lambda kv: (
                    'ring' if kv[0] == 'ring-entry' else kv[0], kv[1][1])):
                if label == 'ring-entry':
                    label = 'ring'
                _, op, states, members, channel, base, source, bounds, admission, adjacent, vote, pair, rank_hosts, anchors, verified, predecessor, independent_suffix, first_proof = data
                item = None
                if adjacent and label == 'ring' and source == 'dynamic':
                    item = overlapping_wait(self.comm, op, states, adjacent, base, profile, self.window, self.cfg)
                if item is None:
                    item = slow_decision(self.comm, op, states, label, self.window, members, channel,
                                         base, source, profile.detections, self.cfg, rank_hosts, anchors, verified, predecessor)
                if pair:
                    if profile.pair is None:
                        profile.pair = PairVotes()
                    item = profile.pair.refine(item, vote, op, self.window, self.cfg.repeats)
                elif label in ('ring', 'ring-wait'):
                    voter = profile.ring_wait
                    if label == 'ring-wait':
                        if profile.uniform_wait is None:
                            profile.uniform_wait = RingWaitAttribution(
                                self.cfg.ring_wait_gap, self.cfg.slow_threshold,
                                self.cfg.ring_wait_phases, self.cfg.alpha)
                        voter = profile.uniform_wait
                    item = voter.refine(item, states, op, self.window, bounds)
                    if label == 'ring' and profile.uniform_run is not None:
                        item = profile.uniform_run.refine(item, op, self.window, self.cfg.repeats)
                elif label == 'ring-mixed' and item:
                    if profile.ring_mixed is None:
                        profile.ring_mixed = RankMixedWait(self.cfg.ring_wait_gap)
                    item = profile.ring_mixed.refine(item, states, op, self.window, admission.confirmed_rank)
                elif label in ('tree-wait', 'tree-mixed') and item:
                    if label not in profile.tree_wait:
                        profile.tree_wait[label] = TreeWaitAttribution(self.cfg.tree_wait_gap)
                    item = profile.tree_wait[label].refine(item, states, op, self.window, bounds)
                if not pair and label in ('ring', 'ring-mixed') and (vote is not None or profile.common_rank):
                    if profile.common_rank is None:
                        profile.common_rank = CommonRankWait()
                    item = profile.common_rank.refine(item, vote, op, self.window, self.cfg.repeats)
                if item:
                    if label in ('ring', 'ring-wait', 'ring-mixed'):
                        item = confirm_local_split(item, independent_suffix)
                        # Distinguish candidates from confirmed causes before fusion.
                        finalize_ring_roots(item)
                        item = confirm_first_send(item, first_proof)
                    if (label == 'ring' and len(states) == 2 and item.get('entry_check') == 'verified_local_entry'
                            and predecessor and rank_hosts and getattr(self, 'capture_admission', False)):
                        item['_wait'] = dict(host=rank_hosts[0],
                            start=max(min(e['start_mono_ns'] for e in states.values()), max(predecessor.values())),
                            end=max(e['start_mono_ns'] for e in states.values()),
                            release=min(e['mono_ns'] for e in states.values()))
                    if pair and item.get('roots'):
                        item['pair_entry_ns'] = [states[r].get('start_mono_ns') for r in (0, 1)]
                    if self.cadence and self.cadence.enabled:
                        item['pair_window_ns'] = self.window_ns
                        item['pair_calibration_ops'] = self.cadence.SAMPLES - 1
                    if key:
                        item['operation_profile'] = dict(zip(PROFILE_FIELDS, key))
                    yield key, label, states, item
            profile.winners.clear()

    def flush(self):
        for _, _, _, item in self.decisions():
            self.emit(item)


def _locate_progress(hang, states, world, tree_references, threshold_ns):
    # Use one decision function for a live stall and its recorded plateau.
    if str(states[0].get('algorithm', '')).lower() == 'tree':
        hang.update(tree_hang(states, tree_references, threshold_ns))
        return
    groups, errors = comparable_groups(states, world)
    comparisons = []
    for label, members, cid in groups:
        channel_sets = [set(channel_map(states[r])) for r in members]
        same_channels = cid is not None or (channel_sets and all(x == channel_sets[0] for x in channel_sets))
        scores = {r: count_score(states[r], cid) if same_channels else None for r in members}
        comparisons.append({'group': label, 'roots': min_candidates(scores), 'scores': scores})
    comparable = bool(comparisons and any(c['roots'] for c in comparisons))
    hang.update(kind='H3' if comparable else 'undetermined',
                roots=sorted({r for c in comparisons for r in c['roots']}),
                comparisons=comparisons, warnings=errors,
                reason=('minimum send+recv counts; tied ranks are all candidates' if comparable
                        else 'no comparable per-rank channel counts'))
    if comparable:
        # A two-member Ring provides only one peer witness. A zero
        # counter cannot distinguish waiting for input from a stalled
        # primitive. A tie across the entire group is also uninformative.
        candidates = hang['roots']
        zero_pair = (world == 2 and any(
            c['scores'].get(rank) == 0 for c in comparisons for rank in candidates))
        # A zero minimum can also mean queued behind an upstream operation.
        # For a tie the later frontier alone cannot prove that *each* tied
        # member started serving this collective. A complete wait probe
        # distinguishes local execution from mere enqueue in this case.
        unobserved = (len(candidates) > 1 and len(candidates) < world
                        and all(e.get('wait_probe') for e in states.values())
                        and any(any(c['scores'].get(r) == 0 for c in comparisons)
                                and not states[r].get('_plateau_wait')
                                and not any(ch.get('wait_data_spins') or ch.get('wait_credit_spins')
                                            for ch in states[r]['channels'])
                                for r in candidates))
        # Only compare like-for-like channels on a proper subset tie.
        # Store the observations for the reporting stage, leave the engine's
        # plateau, start and convergence checks in force.
        if not unobserved and 1 < len(candidates) < world and same_channels and label == 'ring':
            ballots = []
            channels = {r: channel_map(states[r]) for r in candidates}
            for k in sorted(channel_sets[0]):
                sample = {r: count_score({'channels': [channels[r][k]]}, k) for r in candidates}
                if any(v is None for v in sample.values()):
                    continue
                local = min_candidates(sample)
                if len(local) == 1:
                    ballots.append(dict(group='ring', channel_id=k, roots=local))
            if ballots:
                hang['progress_ballots'] = ballots
        if unobserved:
            hang.update(kind='undetermined', roots=[], candidate_kind='H3',
                        candidate_ranks=candidates, evidence_scope='progress_only',
                        reason='tied progress minima lack individual kernel execution evidence')
        elif zero_pair or len(candidates) == world:
            hang.update(kind='undetermined', roots=[], candidate_kind='H3',
                        candidate_ranks=candidates, evidence_scope='progress_only',
                        reason=('two-rank zero progress has no independent witness of kernel start'
                                if zero_pair else 'identical progress does not isolate a rank'))


def _admission_result(hang, delayed):
    ranks = sorted(delayed)
    hang.update(kind='H1' if len(ranks) == 1 else 'undetermined',
                roots=ranks if len(ranks) == 1 else [], late_entry_ranks=ranks,
                entry_gap_ms=min(delayed.values()) / 1e6,
                phase='admission', provisional=True, evidence_scope='local_absence',
                reason='same-host peer reached the hang threshold before these ranks entered')
    if len(ranks) > 1:
        hang.update(candidate_kind='H1', candidate_ranks=ranks)


def _snapshot_histories(records, threshold_ns):
    samples = {}
    snapshots = (e for e in records if e['event'] == 'snapshot')
    for event in sorted(snapshots, key=lambda e: (e['rank'], e['mono_ns'])):
        if event['rank'] not in samples:
            samples[event['rank']] = ProgressHistory()
        samples[event['rank']].add(event, threshold_ns)
    return samples


def _active_progress(hang, states, hosts, records, previous, samples, references, threshold_ns):
    # Age includes queue residence. A count minimum can locate a stall only
    # after each participant has independently witnessed no progress since
    # both local admission and retirement of the preceding operation.
    _locate_progress(hang, states, len(states), references, threshold_ns)
    if hang['kind'] != 'H3':
        return
    if samples is None:
        samples = _snapshot_histories(records, threshold_ns)
    evidence = stalled_interval(states, hosts, threshold_ns, previous, samples, active=True)
    if evidence is None:
        hang.update(kind='undetermined', candidate_kind='H3',
                    candidate_ranks=hang['roots'], roots=[], evidence_scope='progress_only',
                    reason='a progress minimum without a sustained post-admission, post-queue plateau')
        return
    _, width = evidence
    hang.update(min_local_stall_ms=width / 1e6, evidence_scope='active_progress_plateau')


def _recovered_progress(hang, states, hosts, records, previous, samples, references, threshold_ns, delayed):
    world = len(states)
    if (sum(e['event'] == 'complete' for e in records) != world
            or operation_signature_partition(states, world, None)['status'] != 'consistent'):
        return None
    if samples is None:
        samples = _snapshot_histories(records, threshold_ns)
    if delayed:
        witnesses = witnessed_admission(delayed, states, hosts, threshold_ns, previous, samples)
        if not witnesses:
            return None
        recovered = dict(hang, observed_after_completion=True, admission_witnesses=witnesses)
        _admission_result(recovered, delayed)
        # All ranks eventually provided a matching completion. This proves
        # the admission delay, not why a process reached the collective late.
        recovered.update(evidence_scope='pre_entry_timeout', provisional=False,
                         verified_condition='late_entry_timeout')
        return recovered
    evidence = stalled_interval(states, hosts, threshold_ns, previous, samples)
    if evidence is None:
        return None
    frozen, width = evidence
    recovered = dict(hang, observed_after_completion=True, min_local_stall_ms=width / 1e6,
                     evidence_scope='pre_completion_plateau',
                     observed_elapsed_ms=max(e['duration_ns'] for e in frozen.values()) / 1e6)
    _locate_progress(recovered, frozen, world, references, threshold_ns)
    return recovered


def analyze_comm(comm: str, events: list[dict], cfg: Config, *, tree_references=(), clocks=None,
                 prior_complete=None, progress_history=None) -> list[dict]:
    sizes = {e['world_size'] for e in events}
    if len(sizes) != 1:
        return [{'comm_hash': comm, 'category': 'invalid', 'reason': 'inconsistent world_size'}]
    world = sizes.pop()
    by_op: dict[int, list[dict]] = defaultdict(list)
    dropped: dict[int, list[dict]] = defaultdict(list)
    # Include init and heartbeat to distinguish an observed but lagging rank.
    history = defaultdict(list)
    rank_hosts = {}
    closed = set()
    losses = {}
    for e in events:
        if e['event'] == 'exchange':
            continue
        # Directional PP ordinals cannot advance a collective's rank frontier.
        if e.get('native_p2p'):
            continue
        history[e['rank']].append(e)
        if e['event'] == 'comm_init':
            rank_hosts[e['rank']] = e.get('host')
        if e['event'] == 'comm_end':
            closed.add(e['rank'])
        if e['event'] == 'rank_stream_lost':
            losses[e['rank']] = e
        if e['event'] == 'dropped':
            dropped[e['op_count']].append(e)
        if e['event'] in ('entered', 'snapshot', 'complete'):
            by_op[e['op_count']].append(e)
    latest_progress = {}
    for rank, hist in history.items():
        progress = [e for e in hist if 'op_count' in e]
        latest_progress[rank] = max((e['op_count'] for e in progress), default=0)

    output: list[dict] = []
    diagnosed_exit = False
    gap_boundaries = []
    for event in events:
        if event['event'] == 'coverage_gap':
            boundary = event.get('op_count')
            gap_boundaries.append(boundary if type(boundary) is int and boundary >= 0 else 0)
            output.append({'comm_hash': comm, 'op_count': event.get('op_count'),
                           'rank': event['rank'], 'category': 'coverage_gap',
                           'kind': 'undetermined', 'roots': [],
                           'reason': event.get('reason', 'untraced activity')})
    completed: list[tuple[int, dict[int, dict], int]] = []
    earliest_incomplete = None
    unobserved_collective = None
    previous_op = None
    continuous_after_exclusion = True
    tree_references = deque(tree_references, maxlen=4)
    for op in sorted(by_op.keys() | dropped.keys()):
        if unobserved_collective is not None and op != previous_op + 1:
            continuous_after_exclusion = False
        previous_op = op
        records = by_op.get(op, [])
        if gap_boundaries and op > min(gap_boundaries):
            item = result_common(comm, op, 'invalid')
            item.update(kind='undetermined', roots=[],
                        reason='an earlier coverage gap may have broken cross-rank operation alignment',
                        coverage_gap_after_op_count=min(gap_boundaries))
            output.append(item)
            if earliest_incomplete is None:
                earliest_incomplete = op
            continue
        if op in dropped:
            reason = recorded_exclusion(records, dropped[op], world)
            if reason:
                output.append(exclusion_report(comm, op, reason))
                if reason == UNOBSERVED_COLLECTIVE and unobserved_collective is None:
                    unobserved_collective = op
                continue
            item = result_common(comm, op, 'invalid')
            item.update(kind='undetermined', roots=[], reason='telemetry explicitly dropped',
                        dropped=[{'rank': e['rank'], 'reason': e.get('reason')} for e in dropped[op]])
            output.append(item)
            if earliest_incomplete is None:
                earliest_incomplete = op
            continue
        # Prefer complete over a stale snapshot regardless of logging order.
        states = {}
        for r in {e['rank'] for e in records}:
            rr = [e for e in records if e['rank'] == r]
            done = [e for e in rr if e['event'] == 'complete']
            state = latest_by_rank(done or rr)[r]
            if done and cfg.baseline_scope == 'signature':
                for sample in rr:
                    if sample['event'] == 'snapshot':
                        state = carry_progress_sample(state, sample)
            states[r] = state
        measured = [e for e in states.values() if e['event'] in ('snapshot', 'complete')]
        is_barrier = bool(measured) and all(barrier(e) for e in measured)
        all_complete = len(states) == world and all(e['event'] == 'complete' for e in states.values())
        previous, prior_complete = prior_complete, states if all_complete else None
        blocked_by = earliest_incomplete if earliest_incomplete is not None else unobserved_collective
        if any(fence_record(e) for e in records):
            enters = [e for e in records if e['event'] == 'entered']
            entries = {e['rank']: e for e in enters}
            terminals = [e for e in records if e['event'] == 'complete']
            if (len(enters) == len(entries) and len(terminals) == world and fence_completion(states, world) and
                    all(matches_fence_entry(entries.get(rank), e)
                        for rank, e in states.items() if fence_record(e))):
                continue
            if all_complete:
                item = result_common(comm, op, 'invalid')
                item.update(kind='undetermined', roots=[], reason='inconsistent launch fence evidence')
                output.append(item)
            if earliest_incomplete is None:
                earliest_incomplete = op
            continue
        if unobserved_collective is not None and earliest_incomplete is None:
            mismatch = blocked_signature_mismatch(comm, op, states, world, unobserved_collective)
            if mismatch:
                output.append(mismatch)
            terminals = [e for e in records if e['event'] == 'complete']
            if continuous_after_exclusion and len(terminals) == world and completion_checkpoint(states, world, cfg):
                unobserved_collective = None
                continue
        if not all_complete and not is_barrier and earliest_incomplete is None:
            earliest_incomplete = blocked_by if blocked_by is not None else op
        if any(e.get('op') == 'P2PAllPeers' for e in records):
            item = result_common(comm, op, 'unsupported')
            item.update(kind='undetermined', roots=[],
                        reason='all-peer P2P progress is not a validated Ring or Tree diagnosis')
            output.append(item)
            continue
        if blocked_by is None and not all_complete and not is_barrier:
            disagreement = admission_mismatch(comm, op, states, world)
            if disagreement:
                output.append(disagreement)
                continue
        if not measured or is_barrier:
            continue
        if all_complete and blocked_by is None:
            mismatch = completed_mismatch(comm, op, states, world)
            if mismatch:
                output.append(mismatch)
                continue
            # Rank 0's local completion clock defines window boundaries.
            if max(event['duration_ns'] for event in states.values()) < cfg.hang_s * 1e9:
                completed.append((op, states, states[0]['mono_ns']))
                if str(states[0].get('algorithm', '')).lower() == 'tree':
                    tree_references.append(states)
        if losses and not diagnosed_exit and blocked_by is None and not all_complete:
            eviction = exit_witnesses(op, states, losses, rank_hosts)
            if eviction:
                output.append(with_exit_witnesses(result_common(comm, op, 'rank_liveness'), eviction))
                diagnosed_exit = True
                continue
        if not all_complete and closed and not losses and closed.difference(states):
            output.append(dict(result_common(comm, op, 'coverage_gap'), kind='undetermined', roots=[],
                               missing_trace_ranks=sorted(closed.difference(states)),
                               reason='closed rank streams lack this operation'))
            continue
        long_events = [e for e in measured if e['duration_ns'] >= cfg.hang_s * 1e9]
        if not long_events:
            continue
        locate_start = time.perf_counter_ns()
        hang = result_common(comm, op, 'hang')
        hang['threshold_s'] = cfg.hang_s
        hang['observed_elapsed_ms'] = max(e['duration_ns'] for e in long_events) / 1e6
        if blocked_by is not None:
            hang.update(kind='undetermined', roots=[], blocked_by_op_count=blocked_by,
                        reason='an earlier operation is incomplete; later rank differences may be consequences')
            add_late_entry_evidence(hang, states, world, rank_hosts, cfg.hang_s)
            hang['location_latency_ms'] = (time.perf_counter_ns() - locate_start) / 1e6
            output.append(hang)
            continue
        unknown = [r for r in range(world) if r not in history]
        missing = [r for r in range(world) if r not in states and r in history and latest_progress[r] < op]
        advanced = [r for r in range(world) if r not in states and latest_progress.get(r, 0) >= op]
        if unknown or advanced:
            hang.update(kind='undetermined', roots=[], unknown_ranks=unknown,
                        missing_trace_ranks=advanced, reason='missing telemetry cannot establish entry state')
        elif len(missing) > 1:
            # Absence in this domain alone cannot distinguish upstream waiters,
            # lost telemetry and several independent failures. Keep all candidates.
            hang.update(kind='undetermined', roots=[], candidate_kind='H1',
                        candidate_ranks=missing, missing_ranks=missing, evidence_scope='local_absence',
                        reason='multiple ranks lack entry evidence, upstream dependency unresolved')
        elif missing:
            hang.update(kind='H1', roots=missing, missing_ranks=missing, evidence_scope='local_absence',
                        provisional=True,
                        reason='last observed operation count is behind; stale logs/process death can look identical')
        elif len(states) != world:
            hang.update(kind='undetermined', roots=[], reason='incomplete rank evidence')
        else:
            finished = sorted(r for r, e in states.items() if e['event'] == 'complete')
            # Preserve the per-rank operation metadata even when all ranks
            # hang and channel counts cannot be compared. This is evidence,
            # not an automatic classification or root-cause decision.
            fields = signature_fields(states)
            signatures = {r: [e.get(x) for x in fields] for r, e in states.items()}
            hang['operation_signatures'] = signatures
            # A completion after the hang threshold is not evidence that this
            # rank was un-hung: an error/abort can release a pending callback.
            not_hung = [r for r in finished if states[r]['duration_ns'] < cfg.hang_s * 1e9]
            delayed, immature = admission_phase(states, rank_hosts, cfg.hang_s * 1e9)
            consistent_entry = operation_signature_partition(states, world, None, ENTRY_FIELDS)['status'] == 'consistent'
            if len(finished) == world:
                recovered = _recovered_progress(hang, states, rank_hosts, records, previous,
                                                progress_history, tree_references, cfg.hang_s * 1e9, delayed)
                if recovered is not None:
                    recovered['location_latency_ms'] = (time.perf_counter_ns() - locate_start) / 1e6
                    output.append(recovered)
                if recovered and recovered.get('verified_condition') == 'late_entry_timeout':
                    # A live watcher may already have emitted the provisional
                    # observation. Record its disposition on the recovery row
                    # instead of counting a second fault for the same operation.
                    hang.update(verified_condition='late_entry_timeout',
                                evidence_scope='pre_entry_timeout',
                                admission_witnesses=recovered['admission_witnesses'])
                    if recovered['kind'] == 'H1':
                        hang['confirmed_kind'] = 'H1'
                hang.update(kind='resolved', roots=[], reason='all ranks completed in the input')
                add_late_entry_evidence(hang, states, world, rank_hosts, cfg.hang_s)
            elif delayed and consistent_entry:
                _admission_result(hang, delayed)
            elif not_hung:
                # Progress asymmetry alone is not a signature mismatch. In
                # particular, a partial batch can contain successes and lagging
                # snapshots while every participant submitted identical work.
                partition = operation_signature_partition(states, world, None, ENTRY_FIELDS)
                if partition['status'] == 'minority':
                    hang.update(kind='H2', roots=partition['minority_ranks'],
                                operation_signature_groups=partition['groups'],
                                signature_majority_ranks=partition['majority_ranks'],
                                signature_heuristic='strict_majority_assumed_correct',
                                reason='inconsistent collective signatures during partial completion')
                else:
                    hang.update(kind='undetermined', roots=[], completed_ranks=not_hung,
                                reason='partial completion without verified signature mismatch')
            elif finished:
                hang.update(kind='undetermined', roots=[],
                            reason='some completions occurred only after the hang threshold; success is unknown')
            else:
                partition = operation_signature_partition(states, world)
                hang['operation_signature_groups'] = partition['groups']
                if partition['status'] == 'minority':
                    hang.update(kind='H2', roots=partition['minority_ranks'],
                                signature_majority_ranks=partition['majority_ranks'],
                                signature_heuristic='strict_majority_assumed_correct',
                                reason='all ranks are hung and minority operation signatures differ from a strict majority')
                    hang['location_latency_ms'] = (time.perf_counter_ns() - locate_start) / 1e6
                    output.append(hang)
                    continue
                if partition['status'] in ('incomplete', 'ambiguous'):
                    hang.update(kind='undetermined', roots=[],
                                reason=('incomplete operation signatures' if partition['status'] == 'incomplete'
                                        else 'conflicting operation signatures have no strict majority'))
                    hang['location_latency_ms'] = (time.perf_counter_ns() - locate_start) / 1e6
                    output.append(hang)
                    continue
                if immature:
                    hang.update(kind='undetermined', roots=[], phase='admission_transition',
                                admission_unobserved_ranks=immature,
                                reason='insufficient progress observation after admission')
                    hang['location_latency_ms'] = (time.perf_counter_ns() - locate_start) / 1e6
                    output.append(hang)
                    continue
                _active_progress(hang, states, rank_hosts, records, previous,
                                 progress_history, tree_references, cfg.hang_s * 1e9)
        hang['location_latency_ms'] = (time.perf_counter_ns() - locate_start) / 1e6
        output.append(hang)

    if (losses and not diagnosed_exit and earliest_incomplete is not None
            and unobserved_collective is None and not gap_boundaries
            and not any(x.get('kind') in ('H2', 'H3') and (x.get('op_count') or 0) >= earliest_incomplete
                        for x in output)):
        def exit_states(seq):
            if seq in dropped:
                return None
            entries = by_op.get(seq, ())
            result = latest_by_rank(entries)
            result.update(latest_by_rank([e for e in entries if e['event'] == 'complete']))
            return result

        later = interrupted_after_prefix(
            earliest_incomplete, exit_states, losses, rank_hosts, world,
            lambda e: fence_record(e) or barrier(e))
        if later:
            seq, witnesses = later
            item = with_exit_witnesses(result_common(comm, seq, 'rank_liveness'), witnesses)
            item.update(first_unconfirmed_op=earliest_incomplete, completed_by_survivors_through=seq - 1)
            output.append(item)
            diagnosed_exit = True
        else:
            seq = earliest_incomplete
            proof = terminal_admission(
                seq, exit_states(seq-1), exit_states(seq), losses, rank_hosts, world,
                lambda e: fence_record(e) or barrier(e))
            if proof:
                item = result_common(comm, seq, 'rank_liveness')
                item.update(proof)
                output.append(item)
                diagnosed_exit = True
    if losses and not diagnosed_exit:
        departed = sorted(rank for rank, loss in losses.items() if loss.get('process_exited'))
        item = result_common(comm, None, 'rank_liveness' if departed else 'coverage_gap')
        item.update(kind='undetermined', roots=[], candidate_ranks=departed,
                    rank_streams=[{'rank': rank, 'last_op_count': loss['op_count'],
                                   'process_exited': loss.get('process_exited', False)}
                                  for rank, loss in sorted(losses.items())],
                    reason=('verified process exit without a subsequent collective witness' if departed
                            else 'rank stream ended without verified process exit'))
        if departed:
            item['candidate_kind'] = 'rank_exit'
        output.append(item)

    slow = SlowWindows(comm, cfg, output.append)
    for op, states, _ in sorted(completed, key=lambda x: x[2]):
        snapshots = None
        if cfg.ring_wait_phases and (states[0].get('wait_probe') is True or states[0].get('tree_wait_probe') is True):
            snapshots = defaultdict(list)
            for event in by_op[op]:
                if event['event'] == 'snapshot' and (event.get('wait_probe') is True or event.get('tree_wait_probe') is True):
                    snapshots[event['rank']].append(event)
        slow.add(op, states, world, rank_hosts, snapshots, clocks)
    if cfg.flush_last_window:
        slow.flush()
    return output


def analyze(events: list[dict], cfg: Config, *, rank_maps=None, clocks=None, interrupted_ranks=None) -> list[dict]:
    grouped = defaultdict(list)
    for event in events:
        comm = str(event['comm_hash'])
        if rank_maps is not None and (event['event'] == 'comm_init' or comm not in grouped):
            rank_maps.observe(event)
        if rank_maps is not None and event.get('_sequence_scope'):
            rank_maps.observe_sequence(event)
        grouped[comm].append(event)
    output = []
    for comm, records in sorted(grouped.items()):
        if any(r['event'] == 'exchange' for r in records):
            if __package__:
                from .alltoall import replay as replay_exchanges
            else:
                from alltoall import replay as replay_exchanges
            replay_exchanges(records, output.append, cfg=cfg, interrupted_ranks=interrupted_ranks)
            records = [r for r in records if r['event'] != 'exchange']
        if records:
            output.extend(analyze_comm(comm, records, cfg, clocks=clocks))
    return output



def annotate_live_latency(item: dict, events: list[dict], faults: list[dict],
                          observer_host: str, detection_ns: int) -> dict:
    """Measure only when injection and observer share the Linux monotonic clock.

    For each marker, infer the target collective as one greater than the last
    entered collective on that rank before the marker. Refuse ambiguous comms.
    """
    matches = []
    for fault in faults:
        rank, host, when = fault.get('rank'), fault.get('host'), fault.get('mono_ns')
        if type(rank) is not int or type(when) is not int or host != observer_host or when > detection_ns:
            continue
        rank_events = [e for e in events if e['rank'] == rank and e['mono_ns'] <= when
                       and e['event'] in ('comm_init', 'entered')]
        comms = {str(e['comm_hash']) for e in rank_events}
        if len(comms) != 1 or item.get('comm_hash') not in comms:
            continue
        before = [e['op_count'] for e in rank_events if e['event'] == 'entered']
        target = max(before, default=0) + 1
        if item.get('op_count') == target:
            matches.append(fault)
    if matches:
        fault = max(matches, key=lambda f: f['mono_ns'])
        item = dict(item)
        item['detection_latency_ms'] = (detection_ns - fault['mono_ns']) / 1e6
        item['timing_note'] = ('same-host CLOCK_MONOTONIC injection to analyzer observation; '
                               'includes file polling and assumes one active communicator')
        item['fault_marker'] = {'kind': fault.get('kind'), 'rank': fault['rank'],
                                'host': fault['host'], 'iteration': fault.get('iteration')}
    return item


def load_fault_markers(paths: list[Path]) -> list[dict]:
    markers = []
    for path in paths:
        files = sorted(path.rglob('*.ndjson')) if path.is_dir() else [path]
        for f in files:
            try:
                lines = f.read_bytes().splitlines(keepends=True)
                for line in lines:
                    if not line.endswith(b'\n'):
                        continue
                    event = json.loads(line)
                    if isinstance(event, dict):
                        markers.append(event)
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                print(f'{f}: fault marker: {exc}', file=sys.stderr)
    return markers


def multiplier_threshold(value, name):
    """Public values are total durations. Config retains the historical excess ratio."""
    try:
        multiplier = float(value)
    except (ValueError, TypeError):
        multiplier = float('nan')
    if not math.isfinite(multiplier) or multiplier <= 1:
        raise ValueError(f'{name} must be a finite multiplier greater than 1')
    return multiplier - 1.0


def slow_settings(*, multiplier=None, threshold=None, repeats=None):
    """Resolve once on startup, with explicit arguments winning per setting."""
    if threshold is not None:
        if multiplier is not None:
            raise ValueError('choose only one of --slow-threshold and --slow-multiplier')
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError('--slow-threshold must be finite and nonnegative')
    elif multiplier is not None:
        threshold = multiplier_threshold(multiplier, '--slow-multiplier')
    else:
        threshold = multiplier_threshold(
            os.getenv('CCLD_SLOW_MULTIPLIER', 1 + Config.slow_threshold), 'CCLD_SLOW_MULTIPLIER')
    if repeats is None:
        try:
            repeats = int(os.getenv('CCLD_SLOW_REPEATS', Config.repeats))
        except ValueError:
            raise ValueError('CCLD_SLOW_REPEATS must be a positive integer') from None
    if type(repeats) is not int or repeats < 1:
        raise ValueError('--repeats or CCLD_SLOW_REPEATS must be a positive integer')
    return threshold, repeats


def add_decision_arguments(p):
    p.add_argument('--hang-s', type=float, default=300)
    p.add_argument('--window-s', type=float, default=60)
    p.add_argument('--baseline-ms', type=float, required=True)
    slow = p.add_mutually_exclusive_group()
    slow.add_argument('--slow-multiplier', type=float, metavar='M',
                      help='completed operation must exceed M times its baseline (M > 1, CCLD_SLOW_MULTIPLIER, default 4)')
    slow.add_argument('--slow-threshold', type=float, metavar='DELTA',
                      help='legacy excess ratio, e.g. 3 means a total of 4 times baseline')
    p.add_argument('--repeats', type=int,
                   help='slow detections required (CCLD_SLOW_REPEATS, default 2). DP2 direction still requires two confirmations')
    p.add_argument('--alpha', type=float, default=.4)
    p.add_argument('--beta', type=float, default=.6)
    p.add_argument('--baseline-rounds', type=int, default=100)
    p.add_argument('--baseline-skip', type=int, default=0, help='exclude initial warmup rounds from dynamic baseline')
    p.add_argument('--slow-warmup-ops', type=int, default=0,
                   help='skip these initial completed operations per communicator for slow analysis')
    p.add_argument('--baseline-s', type=float, default=120)
    p.add_argument('--freeze-baseline', action='store_true',
                   help='retain the initial calibration without subsequent rolling updates')
    p.add_argument('--baseline-scope', choices=('communicator', 'signature'), default='communicator',
                   help='learn independently by operation signature and wait for each baseline')
    p.add_argument('--rate-metric', choices=('paper', 'delta'), default='paper')
    p.add_argument('--ring-wait-gap', type=float, default=0.2,
                   help='minimum normalized directional wait score gap')
    p.add_argument('--single-operation-proof', action='store_true',
                   help='allow an independent one-call proof on cross-host Rings with phase evidence')
    p.add_argument('--ring-wait-phases', action='store_true',
                   help='require same-host post-entry wait snapshots for mixed Ring slowdown')
    p.add_argument('--tree-wait-gap', type=float, default=0.2,
                   help='minimum relative difference between the top Tree wait scores')


def decision_config(p, args, flush_last_window=False):
    try:
        threshold, repeats = slow_settings(multiplier=getattr(args, 'slow_multiplier', None),
                                           threshold=args.slow_threshold, repeats=args.repeats)
    except ValueError as exc:
        p.error(str(exc))
    if (any(not math.isfinite(x) or x <= 0 for x in
            (args.hang_s, args.window_s, args.baseline_ms, args.baseline_s, args.ring_wait_gap, args.tree_wait_gap)) or
            args.baseline_rounds < 1 or args.baseline_skip < 0 or args.slow_warmup_ops < 0 or
            not (0 <= args.alpha < args.beta <= 1)):
        p.error('durations, baseline and counts must be positive; require 0 <= alpha < beta <= 1')
    single = getattr(args, 'single_operation_proof', False)
    if single and (not args.ring_wait_phases or args.baseline_scope != 'signature'
                   or getattr(args, 'freeze_baseline', False)):
        p.error('--single-operation-proof requires --ring-wait-phases and a rolling --baseline-scope signature')
    return Config(args.hang_s, args.window_s, args.baseline_ms, threshold,
                  repeats, args.alpha, args.beta, args.baseline_rounds, args.baseline_s,
                  args.rate_metric, flush_last_window, args.baseline_skip, args.ring_wait_gap,
                  args.slow_warmup_ops, args.baseline_scope, args.ring_wait_phases, args.tree_wait_gap,
                  getattr(args, 'tree_cross_host_phases', False), rolling_baseline=not getattr(args, 'freeze_baseline', False),
                  single_operation_proof=single)


def _follow_key(item, mapping):
    # Two independent intervals on the same op can both be unresolved.
    # Re-reading one interval must not suppress the other, or create votes.
    phase = item.get('method') if item.get('evidence_scope') == 'input_phase' else None
    return (item.get('comm_hash'), item.get('op_count'), item.get('category'),
            item.get('kind'), item.get('group'), item.get('window'), item.get('rank'),
            tuple(item.get('roots', [])), mapping, phase)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths', nargs='+', type=Path, help='JSONL, native .ccldbin or archived .ccldt files or directories')
    add_decision_arguments(p)
    add_output_arguments(p)
    p.add_argument('--flush-last-window', action='store_true', help='analyze incomplete last window (offline experiments)')
    p.add_argument('--follow', action='store_true', help='poll for complete new JSONL lines')
    p.add_argument('--fault-events', nargs='*', type=Path, default=[], help='injector .ndjson files/directories for same-host live latency')
    p.add_argument('--poll-s', type=float, default=1)
    args = p.parse_args()
    if args.follow and args.group_summary:
        p.error('--group-summary requires a completed input')
    try:
        maps = RankMaps(args.rank_map)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    if not math.isfinite(args.poll_s) or args.poll_s <= 0:
        p.error('--poll-s must be positive')
    cfg = decision_config(p, args, args.flush_last_window)
    emitted = set()
    reported_problems = set()
    while True:
        files = []
        for path in args.paths:
            if path.is_dir() and not (any(path.rglob('*.ccldt')) or any(path.rglob('*.ccldbin'))):
                files.extend(path.rglob('*.jsonl'))
            else:
                files.append(path)
        files = sorted(set(files))
        events, problems = load_records(files, allow_partial=args.follow)
        for problem in problems:
            if not args.follow or problem not in reported_problems:
                print(problem, file=sys.stderr)
                reported_problems.add(problem)
        if problems and any(p.suffix in ('.ccldt', '.ccldbin') or p.is_dir() for p in files):
            return 1  # never diagnose a subset after a corrupt archive
        markers = load_fault_markers(args.fault_events) if args.follow else []
        output = []
        for item in analyze(events, cfg, rank_maps=maps):
            if args.follow and sys.platform.startswith('linux') and item.get('category') in ('hang', 'slow'):
                item = annotate_live_latency(item, events, markers, socket.gethostname(), time.monotonic_ns())
            if args.follow:
                key = _follow_key(item, maps.resolve(str(item.get('comm_hash')))[0])
                if key in emitted:
                    continue
                emitted.add(key)
            output.append(item)
        for line in format_rows(output, maps, args):
            print(line, flush=True)
        if not args.follow:
            return 1 if problems else 0
        time.sleep(args.poll_s)


if __name__ == '__main__':
    raise SystemExit(main())
