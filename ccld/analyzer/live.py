"""Pull CCL-D events from training nodes and diagnose collectives in memory."""
import argparse
import asyncio
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import heapq
import json
import math
from pathlib import Path
import signal
import sys
import time

from .ccld_analyze import (acknowledged_exclusion, add_decision_arguments, add_late_entry_evidence,
                           admission_mismatch, aligned_exclusion, analyze_comm, barrier, carry_progress_sample,
                           blocked_signature_mismatch, completed_mismatch, fence_completion, fence_record,
                           completion_checkpoint, decision_config, exclusion_report, matches_fence_entry, result_common,
                           SlowWindows, UNOBSERVED_COLLECTIVE)
from .clock_bounds import LiveClockBounds
from .alltoall import ExchangeBook
from .exchange_batch import dispatch as exchange_dispatch
from .tree_hang import tie_direction, common_prefix
from .hang_evidence import interrupted_after_prefix, terminal_admission, exit_witnesses, with_exit_witnesses, ProgressHistory
from .results import RankMaps
from .cross_domain import CrossDomainWaits, missing_at
from .wait_history import WaitHistory, TRANSPARENT
from .tree_s1_vote import CLASSIFIED, vote
from ..tools.decode_async_wait import RECORD_BYTES, WaitDecoder, indexed_events
from ..tools.decode_ccld_binary import ChannelMetrics
from ..tools.live_transport import MAX_PULL, connections, job_token, pull, sample_clock
from ..tools.pathvector.pp_attribution import PipelineLive


class SlowWindow(SlowWindows):
    def flush(self):
        tree_states, tree_decisions = defaultdict(dict), defaultdict(list)
        for key, label, states, item in self.decisions():
            if label.startswith('tree:') and item['kind'] in CLASSIFIED:
                tree_states[key][item['op_count']] = states
                tree_decisions[key].append(item)
                item = dict(item, kind='group_candidate', group_kind=item['kind'],
                            root_scope='tree_layer', candidate_ranks=item['roots'], roots=[])
            self.emit(item)
        for key, decisions in tree_decisions.items():
            outcome = self.tree_decision(tree_states[key], decisions)
            if 'operation_profile' in decisions[0]:
                outcome['operation_profile'] = decisions[0]['operation_profile']
            self.emit(outcome)

    def tree_decision(self, states_by_op, decisions):
        ops = sorted(states_by_op)
        op = ops[0] if len(ops) == 1 else None
        item = result_common(self.comm, op, 'slow')
        item.update(kind='undetermined', roots=[], root_scope='communicator', window=self.window,
                    method='tree_s1_channel_vote')
        if op is None:
            item.update(operation_counts=ops, status='incomplete', reason='Tree groups selected different operations')
            return item
        started = time.perf_counter_ns()
        try:
            outcome = vote(states_by_op[op], decisions)
        except ValueError as exc:
            item.update(status='incomplete', reason=str(exc))
            return item
        item.update(outcome)
        item['location_latency_ms'] = (time.perf_counter_ns() - started) / 1e6
        if outcome['status'] == 'candidate':
            item['kind'] = 'S1'
        return item


def _carry_snapshot(event, previous):
    """Carry either an existing progress witness or a validated zero prefix."""
    if type(event) is dict and event.get('start_mono_ns') == previous.get('start_mono_ns'):
        if previous.get('_progress_seen') or previous.get('first_progress_observed_mono_ns') is not None:
            out = event.copy()
            out['_progress_seen'] = True
            return out
        channels = previous.get('channels')
        if type(channels) is ChannelMetrics and previous.get('n_channels') and len(channels) == previous['n_channels']:
            # Exposed or mutable channels use the normal decoder below.
            summary = channels.counter_summary()
            if summary is not None:
                out = event.copy()
                if summary[1]:
                    out['_progress_seen'] = True
                else:
                    out['_last_zero_ns'] = max(event.get('_last_zero_ns', 0), previous['mono_ns'])
                return out
    return carry_progress_sample(event, previous)


class Communicator:
    MAX_PENDING = 2048
    # Same upper bound on sample count as 16 fully occupied histories.
    PHASE_SAMPLES_PER_MEMBER = 16 * 32
    MAX_PHASE_SNAPSHOTS = 32
    RANK_LOSS_GRACE_NS = 1_000_000_000

    def __init__(self, comm, world, cfg, emit, clocks=None):
        self.comm, self.world, self.cfg, self.output = comm, world, cfg, emit
        self.rank_maps = RankMaps()
        self.clocks = clocks
        self.observed = {}
        self.rank_hosts = {}
        self.ended = set()
        self.rank_losses = {}
        self.rank_loss_check = None
        self.pending = defaultdict(dict)
        self.progress_history = {}
        self.prior_complete = None
        self.reported_h3 = None
        self.phase_samples = {} if cfg.ring_wait_phases or cfg.tree_cross_host_phases else None
        self.phase_size = 0
        self.phase_lost = set()
        self.completed_by_time = []
        self.tree_references = deque(maxlen=4)
        self.rank0_entry_ns = 0
        self.next_op = 1
        self.last_hang = None
        self.reported_stall = None
        self.absence_transition = None
        self.heartbeats = {}
        self.unobserved_collective = None
        self.last_blocked_signature = None
        self.admission_reported = None
        self.window = SlowWindow(comm, cfg, self.emit)
        self.inputs = {}
        self.gap = False

    def emit(self, item):
        if '_wait' in item:
            _, mapping = self.rank_maps.resolve(self.comm)
            owners = getattr(self, 'rolling_owners', {})
            members = ((item['send_local'], item['recv_local']) if 'pair_ordinal' in item
                       else (0, 1))
            wait = item['_wait']
            if (not mapping or owners.get(members[0]) is None or
                    (not wait.get('aligned') and owners[members[0]] != owners.get(members[1]))):
                item.pop('_wait')
            else:
                wait.update(node=owners[members[0]], members=[mapping[r] for r in members])
                if not wait.get('aligned') and self.clocks:
                    offsets = self.clocks.offset(wait['host'], wait['start'], wait['release'])
                    if offsets:
                        lo, hi = offsets
                        wait.update(aligned=True, start=wait['start']+hi, end=wait['end']+lo,
                                    end_hi=wait['end']+hi, release=wait['release']+hi)
                if wait.get('aligned'):
                    wait.update(host='reference', node=-1)
        self.output(self.rank_maps.enrich(item))

    def mark_gap(self, op, reason, **fields):
        if self.gap:
            return
        self.gap = True
        self.pending.clear()
        self.progress_history.clear()
        self.prior_complete = None
        if self.phase_samples is not None:
            self.phase_samples.clear()
            self.phase_size = 0
            self.phase_lost.clear()
        self.completed_by_time.clear()
        self.tree_references.clear()
        self.window.profiles.clear()
        self.inputs.clear()
        item = {'category': 'coverage_gap', 'kind': 'undetermined', 'roots': [],
                'comm_hash': self.comm, 'op_count': op, 'reason': reason}
        self.emit(dict(item, **fields))

    def add(self, event):
        rank, op, kind = event['rank'], event['op_count'], event['event']
        if event['world_size'] != self.world:
            self.mark_gap(op, 'inconsistent communicator size')
            return
        if kind == 'comm_init':
            self.rank_maps.observe(event)
            if rank in self.observed:
                self.mark_gap(op, 'duplicate rank stream for a communicator')
            self.observed[rank] = 0
            self.rank_hosts[rank] = event.get('host')
            # Native polled streams publish idle heartbeats. Legacy inputs
            # without polling metadata acquire this capability on first use.
            if event.get('poll_us', 0):
                self.heartbeats[rank] = 0
        elif rank not in self.observed or rank in self.ended:
            self.mark_gap(op, 'event outside an initialized rank stream')
            return
        if kind == 'entered' and event.get('_sequence_scope'):
            self.rank_maps.observe_sequence(event, limit=2*self.MAX_PENDING)
        if kind == 'heartbeat':
            self.heartbeats[rank] = max(self.heartbeats.get(rank, 0), event['mono_ns'])
        if kind == 'rank_stream_lost':
            self.ended.add(rank)
            if not self.gap:
                self.rank_losses[rank] = event
                self.rank_loss_check = None
            return
        if kind == 'comm_end':
            self.ended.add(rank)
        if op > self.observed[rank]:
            self.observed[rank] = op
        if self.gap:
            return
        if kind == 'dropped':
            states = self.pending.get(op)
            skipped = acknowledged_exclusion(states.get(rank) if states is not None else None, event)
            if skipped is not None:
                states[rank] = skipped
                return
            if (event.get('reason') == UNOBSERVED_COLLECTIVE and op >= self.next_op and
                    (states is None or rank not in states) and len(self.pending) < self.MAX_PENDING):
                self.pending[op][rank] = event
                return
            self.mark_gap(op, event.get('reason', 'missing telemetry'))
        elif kind == 'coverage_gap':
            self.mark_gap(op, event.get('reason', 'missing telemetry'))
        elif kind in ('entered', 'snapshot', 'complete'):
            if op < self.next_op:
                self.mark_gap(op, 'telemetry arrived after the operation closed')
                return
            # Drain a complete prefix before declaring loss due to a large read.
            # Do not evaluate partial hangs while the transport is catching up.
            if (op not in self.pending and len(self.pending) + len(self.completed_by_time) >= self.MAX_PENDING
                    and len(self.pending.get(self.next_op, ())) == self.world):
                self.evaluate(False)
                if self.gap:
                    return
            states = self.pending[op]
            previous = states.get(rank)
            prior_kind = previous['event'] if previous is not None else None
            if prior_kind == 'dropped':
                skipped = acknowledged_exclusion(event, previous)
                if skipped is None:
                    self.mark_gap(op, 'operation exclusion does not match its entry')
                else:
                    states[rank] = skipped
                return
            if prior_kind == 'skipped':
                self.mark_gap(op, 'progress after an explicit exclusion')
                return
            # A launch fence must carry its coverage tag on at least one side.
            if (previous is not None and ('coverage' in event or 'coverage' in previous)
                    and (fence_record(event) or fence_record(previous))):
                if kind == 'entered' and previous['event'] == 'complete' and not previous.get('_entry_matched'):
                    if matches_fence_entry(event, previous):
                        states[rank] = dict(previous, _entry_matched=True)
                        return
                    self.mark_gap(op, 'launch fence completion does not match its entry')
                    return
                if kind != 'complete' or not matches_fence_entry(previous, event):
                    self.mark_gap(op, 'launch fence completion does not match its entry')
                    return
                event = dict(event, _entry_matched=True)
            # Join at terminal time, including across a variable number of
            # intermediate snapshots. Never move a marker to another call.
            if kind == 'entered' and '_input_scope' in event and self.cfg.single_operation_proof:
                if len(self.inputs) >= self.MAX_PENDING and op not in self.inputs:
                    self.inputs.pop(next(iter(self.inputs)))
                marks = self.inputs.setdefault(op, {})
                marks[rank] = event['_input_scope'] if rank not in marks else None
            if kind == 'complete' and op in self.inputs:
                marks = self.inputs[op]
                mark = marks.pop(rank, None)
                if not marks:
                    self.inputs.pop(op)
                if (isinstance(mark, tuple) and len(mark) == 5
                        and mark[-1] == event.get('start_mono_ns')):
                    event = dict(event, _input_scope=mark)
            if kind == 'snapshot':
                # A single timed-out snapshot can witness someone's absence.
                # A counter plateau needs at least two observations.
                threshold = self.cfg.hang_s * 1e9
                if event['duration_ns'] >= threshold or prior_kind == 'snapshot':
                    samples = self.progress_history.get(op)
                    if samples is None:
                        samples = self.progress_history[op] = {}
                    history = samples.get(rank)
                    if history is None:
                        history = samples[rank] = ProgressHistory()
                        if prior_kind == 'snapshot':
                            history.add(previous, threshold)
                    if (prior_kind == 'snapshot' and self.cfg.baseline_scope == 'signature'
                            and type(event) is dict and type(previous) is dict):
                        advanced = history.extend_snapshot(event, previous, threshold)
                        if advanced is not None:
                            states[rank] = advanced
                            if (self.phase_samples is not None and
                                    (advanced.get('wait_probe') is True or advanced.get('tree_wait_probe') is True)):
                                self._record_phase(op, rank, advanced)
                            # This operation already occupied a pending slot.
                            return
                    history.add(event, threshold)
            elif kind == 'complete' and prior_kind == 'complete':
                event = dict(event, _terminal_conflict=True)
            if (previous is None or kind == 'complete' or
                    (prior_kind != 'complete' and event['mono_ns'] >= previous['mono_ns'])):
                if prior_kind == 'snapshot' and self.cfg.baseline_scope == 'signature':
                    event = (_carry_snapshot(event, previous) if kind == 'snapshot'
                             else carry_progress_sample(event, previous))
                states[rank] = event
            if (kind == 'snapshot' and self.phase_samples is not None
                    and (event.get('wait_probe') is True or event.get('tree_wait_probe') is True)):
                self._record_phase(op, rank, event)
            if len(self.pending) + len(self.completed_by_time) > self.MAX_PENDING:
                self.mark_gap(op, 'too many operations waiting for complete rank coverage')

    def _take_phases(self, op, states=None):
        """Release the operation on retirement, including non-diagnostic paths."""
        if self.phase_samples is None:
            return None
        if op in self.phase_lost:
            self.phase_lost.remove(op)
            if states is not None:
                states[0] = dict(states[0], _phase_capacity_lost=True)
        samples = self.phase_samples.pop(op, None)
        if samples:
            self.phase_size -= sum(map(len, samples.values()))
        return samples

    def _record_phase(self, op, rank, event):
        # Arrival order across agents is unrelated to the lifetime of a
        # collective. Charge actual snapshots, not a full history per key.
        if op in self.phase_lost:
            return
        samples = self.phase_samples.get(op)
        if samples is None:
            samples = self.phase_samples[op] = {}
        series = samples.get(rank)
        if series is None:
            series = samples[rank] = []
        if len(series) == self.MAX_PHASE_SNAPSHOTS:
            # Preserve DP2's prefix before the peer arrives and the latest tail.
            if (event.get('tree_wait_probe') and str(event.get('algorithm')).lower() == 'tree'
                    and self.cfg.single_operation_proof
                    and len(series) >= 6):
                # Bound storage exactly as before. Retain the first sample
                # and the latest tail. Thin the densest interior region,
                # preserving actual timestamps rather than interpolating.
                idx = min(range(1, len(series)-3),
                          key=lambda i: series[i+1]['mono_ns'] - series[i-1]['mono_ns'])
            else:
                idx = 8 if self.world == 2 and event.get('wait_probe') else 0
            del series[idx]
        elif self.phase_size >= self.PHASE_SAMPLES_PER_MEMBER * self.world:
            # Never silently reassemble a suffix as a complete history.
            self._take_phases(op)
            self.phase_lost.add(op)
            return
        else:
            self.phase_size += 1
        series.append(event)

    def diagnose_hang(self, states, *, previous=None, samples=None):
        if not any(e.get('duration_ns', 0) >= self.cfg.hang_s * 1e9 for e in states.values()):
            return
        progress = [{'comm_hash': self.comm, 'rank': rank, 'world_size': self.world,
                     'op_count': op, 'mono_ns': 0, 'event': 'comm_init',
                     'host': self.rank_hosts.get(rank)} for rank, op in self.observed.items()]
        prefix = None
        if (self.cfg.single_operation_proof and self.phase_samples and len(states) == self.world
                and states[0].get('tree_wait_probe') and str(states[0].get('algorithm')).lower() == 'tree'
                and states[0]['op_count'] not in self.phase_lost
                and self.reported_h3 != states[0]['op_count']):
            prefix = common_prefix(states, self.rank_hosts, samples, previous,
                                   self.phase_samples.get(states[0]['op_count']), self.cfg.hang_s * 1e9)
            if prefix:
                samples = prefix
        for item in analyze_comm(self.comm, progress + list(states.values()), self.cfg,
                                 tree_references=self.tree_references, prior_complete=previous,
                                 progress_history=samples):
            if item['category'] != 'hang':
                continue
            if (item.get('observed_after_completion') and item.get('phase') != 'admission'
                    and item['op_count'] == self.reported_h3):
                continue
            if (item.get('method') == 'tree_normalized_progress' and self.phase_samples
                    and item['op_count'] not in self.phase_lost):
                tie_direction(item, states, self.rank_hosts, samples, previous,
                              self.phase_samples.get(item['op_count']), self.cfg.hang_s * 1e9,
                              self.cfg.tree_wait_gap)
            if prefix and item.get('observed_after_completion') and item.get('kind') == 'H3':
                item['before_first_completion'] = True
            if item.get('phase') == 'admission_transition' and self.last_hang and (
                    self.last_hang[0] == item['op_count'] and self.last_hang[1] == 'H1'):
                continue
            if item['kind'] == 'resolved':
                add_late_entry_evidence(item, states, self.world, self.rank_hosts, self.cfg.hang_s)
            if (self.last_hang is not None and self.last_hang[:2] == (item['op_count'], 'H1')
                    and item['kind'] == 'H2'):
                known_signatures = {
                    tuple(signature) for signature in item.get('operation_signatures', {}).values()
                    if all(value is not None and value != '' for value in signature)
                }
                if len(known_signatures) <= 1:
                    continue
            # The age of a group-wide wait cannot be assigned to the last
            # missing participant. A later entrant must itself have waited
            # through the timeout before a shrinking set becomes a root.
            if item.get('candidate_kind') == 'H1' and len(item.get('missing_ranks', ())) > 1:
                self.absence_transition = item['op_count'], tuple(item['missing_ranks'])
            if (item['kind'] == 'H1' and item.get('missing_ranks') and self.absence_transition is not None
                    and self.absence_transition[0] == item['op_count']):
                joined = set(self.absence_transition[1]) - set(item['missing_ranks'])
                if any(states.get(r, {}).get('duration_ns', 0) < self.cfg.hang_s * 1e9
                       for r in joined):
                    item.update(kind='undetermined', candidate_kind='H1',
                                candidate_ranks=item['missing_ranks'], roots=[],
                                reason='waiting for a full timeout after other missing ranks entered')
            if item['kind'] == 'H1' and len(item.get('missing_ranks', ())) == 1:
                # A caught-up reader can still be behind a producer's local
                # queue. A peer's timeout alone dates the wait, not the
                # absence. Require the missing producer's own progress stamp
                # to span a same-host wait before naming that rank.
                r = item['missing_ranks'][0]
                host = self.rank_hosts.get(r)
                starts = [e['start_mono_ns'] for peer, e in states.items()
                          if host and self.rank_hosts.get(peer) == host
                          and type(e.get('start_mono_ns')) is int
                          and e.get('duration_ns', 0) >= self.cfg.hang_s * 1e9]
                if r in self.heartbeats and host and any(self.rank_hosts.get(peer) == host for peer in states):
                    if not starts or self.heartbeats.get(r, 0) < min(starts) + self.cfg.hang_s * 1e9:
                        item.update(kind='undetermined', candidate_kind='H1',
                                    candidate_ranks=[r], roots=[],
                                    reason='absence not yet witnessed by a fresh same-host progress stamp')
                    else:
                        item['absence_check'] = 'same_host_heartbeat'
            # A provisional absence set remains available to explicit wait-edge
            # matching even when it is unsafe to promote the set to roots.
            key = (item['op_count'], item.get('candidate_kind', item['kind']),
                   tuple(item.get('missing_ranks', item.get('candidate_ranks', item['roots']))))
            if item['kind'] == 'undetermined' and key[1] == 'H1' and len(key[2]) == 1:
                # One remaining candidate is not yet a verified absence edge.
                key = key[0], 'pending_absence', key[2]
            if item['kind'] == 'undetermined' and key[1] == 'H3':
                # A pending progress candidate cannot suppress a later proven
                # H3 with the same minimum or invalidate cross-domain history.
                key = key[0], 'pending_progress', key[2]
            if key != self.last_hang:
                self.last_hang = key
                if (getattr(self.window, 'capture_admission', False) and self.world == len(states) == 2
                        and item['kind'] == 'H1' and item.get('verified_condition') == 'late_entry_timeout'
                        and self.rank_hosts.get(0) and self.rank_hosts.get(0) == self.rank_hosts.get(1)
                        and all(type(e.get('start_mono_ns')) is int for e in states.values())):
                    starts = [e['start_mono_ns'] for e in states.values()]
                    item['_wait'] = dict(host=self.rank_hosts[0], start=min(starts), end=max(starts),
                                         release=min(e['mono_ns'] for e in states.values()))
                if item['kind'] in ('H1', 'H2', 'H3'):
                    self.reported_stall = item['op_count']
                    if item['kind'] == 'H3':
                        self.reported_h3 = item['op_count']
                self.emit(item)

    def report_blocked_signature(self, states):
        item = blocked_signature_mismatch(self.comm, self.next_op, states, self.world, self.unobserved_collective)
        if item is not None and item != self.last_blocked_signature:
            self.last_blocked_signature = item
            self.emit(item)

    def surviving_snapshots(self, loss):
        rank, last_op = loss['rank'], loss['last_op_count']
        samples = {}
        # Abrupt termination can discard multiple queued records. The last
        # received ordinal is a lower bound on the rank's execution.
        for op, states in self.pending.items():
            if op < last_op or states.get(rank, {}).get('event') in ('complete', 'skipped'):
                continue
            samples.update({(op, peer): event['mono_ns'] for peer, event in states.items()
                            if peer not in self.ended and event['event'] == 'snapshot'})
        return samples

    def evaluate_rank_losses(self, caught_up, observer_ns=None):
        shut_down = len(self.ended) == self.world
        if not caught_up and not shut_down:
            return
        losses = [{'rank': rank, 'last_op_count': item['op_count'], 'process_exited': item['process_exited']}
                  for rank, item in sorted(self.rank_losses.items())]
        verified = [item for item in losses if item['process_exited']]
        diagnosed = (self.last_hang is not None and self.last_hang[0] >= self.next_op and
                     self.last_hang[1] in ('H2', 'H3'))
        if verified and len(self.observed) == self.world and not self.gap:
            # On a caught-up cut, all node records before the snapshot have
            # arrived. A witness may already be in the same pulled batch.
            op = self.next_op
            states = self.pending.get(op, {})
            if not any(e['event'] in ('skipped', 'dropped') or fence_record(e) for e in states.values()):
                witnesses = exit_witnesses(op, states, self.rank_losses, self.rank_hosts)
                if not witnesses and not diagnosed and self.unobserved_collective is None:
                    later = interrupted_after_prefix(
                        op, self.pending.get, self.rank_losses, self.rank_hosts, self.world,
                        lambda e: fence_record(e) or barrier(e))
                    if later:
                        op, witnesses = later
                if witnesses:
                    item = with_exit_witnesses(result_common(self.comm, op, 'rank_liveness'), witnesses)
                    if op > self.next_op:
                        item.update(first_unconfirmed_op=self.next_op, completed_by_survivors_through=op - 1)
                    fields = {k: v for k, v in item.items()
                              if k not in ('comm_hash', 'op_count', 'reason')}
                    self.mark_gap(op, item['reason'], rank_streams=losses, **fields)
                    return

                if (shut_down and not diagnosed and self.unobserved_collective is None
                        and self.admission_reported != op):
                    proof = terminal_admission(
                        op, self.prior_complete, states, self.rank_losses, self.rank_hosts,
                        self.world, lambda e: fence_record(e) or barrier(e))
                    if proof:
                        self.mark_gap(op, rank_streams=losses, **proof)
                        return

        stamped = any(e.get('host') and e.get('process_exited') for e in self.rank_losses.values())
        if not shut_down and stamped:
            return
        roots = []
        if verified and not shut_down and not diagnosed and len(self.observed) == self.world:
            now = time.monotonic_ns() if observer_ns is None else observer_ns
            current = {item['rank']: self.surviving_snapshots(item) for item in verified}
            if self.rank_loss_check is None:
                self.rank_loss_check = now, current
            seen, prior = self.rank_loss_check
            if now - seen < self.RANK_LOSS_GRACE_NS:
                return
            # Let terminal records drain before attributing a disrupted
            # collective. Require live peer evidence newer than the first
            # caught-up view, comparing timestamps only on that peer.
            roots = [rank for rank, samples in current.items()
                     if any(when > prior[rank].get(key, -1) for key, when in samples.items())]
        self.rank_losses.clear()
        self.rank_loss_check = None
        if roots:
            self.mark_gap(None, 'verified process exit with surviving peers in outstanding collective work',
                          category='rank_liveness', kind='rank_exit', roots=roots, rank_streams=losses)
        else:
            reason = ('rank stream ended without verified process exit' if not verified else
                      'rank process exited without evidence of an interrupted collective')
            fields = {}
            if verified and stamped:
                fields.update(category='rank_liveness', candidate_kind='rank_exit',
                              candidate_ranks=[e['rank'] for e in verified])
            self.mark_gap(None, reason, rank_streams=losses, **fields)

    def evaluate(self, allow_partial_hang, observer_ns=None):
        if self.gap:
            return
        while (states := self.pending.get(self.next_op)) is not None:
            kinds = {e['event'] for e in states.values()}
            lifecycle_only = any(fence_record(e) for e in states.values())
            if len(states) != self.world or not kinds <= {'complete', 'skipped'}:
                if self.ended and not self.rank_losses and self.ended.difference(states):
                    self.mark_gap(self.next_op, 'closed rank streams lack this operation',
                                  missing_trace_ranks=sorted(self.ended.difference(states)))
                    return
                # A final replay batch can contain both the conflicting API
                # entries and subsequent process deaths. Keep the independent
                # signature finding and continue reporting the coverage gap.
                if (self.rank_losses and (allow_partial_hang or len(self.ended) == self.world)
                        and self.unobserved_collective is None and self.admission_reported != self.next_op
                        and not (self.last_hang and self.last_hang[:2] == (self.next_op, 'H2'))):
                    mismatch = admission_mismatch(self.comm, self.next_op, states, self.world,
                                                  on_stream_loss=True)
                    if mismatch and mismatch['kind'] == 'H2':
                        self.admission_reported = self.next_op
                        self.emit(mismatch)
                if (allow_partial_hang and not self.rank_losses and not lifecycle_only
                        and not kinds.intersection(('skipped', 'dropped'))):
                    if self.unobserved_collective is not None:
                        self.report_blocked_signature(states)
                    elif self.admission_reported != self.next_op:
                        mismatch = admission_mismatch(self.comm, self.next_op, states, self.world)
                        if mismatch:
                            self.admission_reported = self.next_op
                            self.emit(mismatch)
                        else:
                            self.diagnose_hang(states, previous=self.prior_complete,
                                               samples=self.progress_history.get(self.next_op))
                break
            op = self.next_op
            reason = aligned_exclusion(states, self.world) if 'skipped' in kinds else None
            if 'skipped' in kinds and reason is None:
                self.mark_gap(op, 'operation exclusions did not align across ranks')
                return
            if lifecycle_only:
                if not fence_completion(states, self.world):
                    self.mark_gap(op, 'inconsistent launch fence evidence')
                    return
                if not all(e.get('_entry_matched') for e in states.values() if fence_record(e)):
                    break
            if self.unobserved_collective is not None and not (reason or lifecycle_only) and not allow_partial_hang:
                break
            if self.unobserved_collective is not None and not (reason or lifecycle_only):
                self.report_blocked_signature(states)
            self.next_op += 1
            del self.pending[op]
            samples = self.progress_history.pop(op, None)
            previous, self.prior_complete = self.prior_complete, states
            start = states[0]['mono_ns' if states[0]['event'] == 'skipped' else 'start_mono_ns']
            if start < self.rank0_entry_ns:
                self.mark_gap(op, 'rank-0 entry times were out of order')
                return
            self.rank0_entry_ns = start
            if reason:
                self._take_phases(op)
                self.emit(exclusion_report(self.comm, op, reason))
                if reason == UNOBSERVED_COLLECTIVE and self.unobserved_collective is None:
                    self.unobserved_collective = op
                continue
            if lifecycle_only:
                self._take_phases(op)
                continue
            if self.unobserved_collective is not None:
                self._take_phases(op)
                if completion_checkpoint(states, self.world, self.cfg):
                    self.unobserved_collective = None
                    self.last_blocked_signature = None
                continue
            if all(barrier(e) for e in states.values()):
                self._take_phases(op)
                continue
            mismatch = completed_mismatch(self.comm, op, states, self.world)
            if mismatch:
                self._take_phases(op)
                if self.admission_reported != op:
                    self.emit(mismatch)
            else:
                self.diagnose_hang(states, previous=previous, samples=samples)
                # A live Hang already accounts for this exact operation.
                # Keep its recovery record but do not also count its duration
                # as an independent slow vote or teach it to the baseline.
                if op == self.reported_stall or any(
                        e['duration_ns'] >= self.cfg.hang_s * 1e9 for e in states.values()):
                    self._take_phases(op)
                    continue
                heapq.heappush(self.completed_by_time, (states[0]['mono_ns'], op, states))
                if str(states[0].get('algorithm', '')).lower() == 'tree':
                    self.tree_references.append(states)
        if self.rank_losses:
            self.evaluate_rank_losses(allow_partial_hang, observer_ns)
            if self.gap:
                return
        # Sampling cyclic slots can observe a later op's completion first.
        # A future rank-0 completion cannot precede its own entry, and the
        # finalized entries above advance in operation order.
        watermark = math.inf if len(self.ended) == self.world else self.rank0_entry_ns
        while self.completed_by_time and self.completed_by_time[0][0] <= watermark:
            _, op, states = heapq.heappop(self.completed_by_time)
            snapshots = self._take_phases(op, states)
            try:
                self.window.add(op, states, self.world, self.rank_hosts, snapshots, self.clocks)
            except ValueError as exc:
                self.mark_gap(op, str(exc))
                break


class LiveAnalysis:
    def __init__(self, cfg, emit, pipeline_layout=None, pipeline_warmup_pairs=0):
        self.pipeline = (PipelineLive(pipeline_layout, emit, pipeline_warmup_pairs)
                         if pipeline_layout is not None else None)
        self.cfg, self.emit = cfg, self.pipeline.annotate if self.pipeline is not None else emit
        self.rolling_pairs = False
        self.comms = {}
        self.exchanges = ExchangeBook(emit, on_complete=self._exchange_complete, cfg=cfg)
        self.cross_domain = CrossDomainWaits()
        self.history = WaitHistory()
        self.cut_time = None
        self.clocks = LiveClockBounds() if (cfg.tree_cross_host_phases or cfg.ring_wait_phases) else None
        self.events = Counter()
        self.completed = Counter()
        self.first_complete_ns = None
        self.gaps = 0

    def _exchange_complete(self, op, members):
        # Match the rank-level units of completed_operations. Declarations
        # alone, partial masks and duplicate bits never count as completion.
        self.completed[op] += members
        if self.first_complete_ns is None:
            self.first_complete_ns = time.monotonic_ns()

    def add(self, event):
        kind = event['event']
        self.events[kind] += 1
        if kind in ('exchange','comm_init','comm_end','rank_stream_lost'):
            self.exchanges.add(event)
            if kind == 'exchange':
                return
        if self.pipeline is not None:
            self.pipeline.add(event)
        if event.get('native_p2p'):
            if self.rolling_pairs:
                from .rolling_pairs import NativePairs
                state = self.comms.get(event['comm_hash'])
                if state is None:
                    self.gaps += 1
                    self.emit(dict(category='coverage_gap', kind='undetermined', roots=[],
                                   comm_hash=event['comm_hash'], reason='native endpoint without registration'))
                else:
                    if not hasattr(state, 'native_pairs'):
                        state.native_pairs = NativePairs()
                    state.native_pairs.add(state, event)
            if kind == 'complete':
                self.completed[event['op']] += 1
            return
        if self.history.tickets and (kind in ('entered', 'complete') or
                                     event.get('wait_source') in TRANSPARENT):
            self.history.observe(event, self.cut_time if self.cut_time is not None else time.monotonic_ns())
        if kind == 'wait_observation':
            if self.pipeline is None or not (event['producer_op'] & (1 << 63)):
                self.cross_domain.add(event)
            return
        if kind == 'complete':
            self.completed[event['op']] += 1
            if self.first_complete_ns is None:
                self.first_complete_ns = time.monotonic_ns()
        comm = event['comm_hash']
        if comm not in self.comms:
            self.comms[comm] = Communicator(comm, event['world_size'], self.cfg, self.emit, self.clocks)
            self.comms[comm].window.capture_admission = self.rolling_pairs
        self.comms[comm].add(event)

    def add_decoded(self, event):
        """Consume one privately owned rolling-decoder event.

        A plateau cannot change membership, an operation's pending slot or
        its high-water mark. No coalescing across timestamps: each event
        still updates the hang clock, phase history and sample budget.
        Any observer, fence, loss, new counter vector or elapsed timeout
        goes through ordinary ingestion.
        """
        if (event['event'] == 'snapshot' and self.pipeline is None and not self.history.tickets
                and self.cfg.baseline_scope == 'signature' and type(event) is dict
                and 'coverage' not in event and not event.get('native_p2p')):
            comm = self.comms.get(event['comm_hash'])
            op = event['op_count']
            rank = event['rank']
            if (comm and not comm.gap and event['world_size'] == comm.world
                    and rank not in comm.ended and comm.next_op <= op <= comm.observed.get(rank, -1)):
                ranks = comm.progress_history.get(op)
                if ranks and (history := ranks.get(rank)) is not None:
                    states = comm.pending.get(op)
                    prior = states.get(rank) if states else None
                    if (type(prior) is dict and prior['event'] == 'snapshot' and 'coverage' not in prior
                            and history.extend_snapshot(event, prior, self.cfg.hang_s * 1e9,
                                                        owned=True) is not None):
                        self.events['snapshot'] += 1
                        states[rank] = event
                        if (comm.phase_samples is not None and
                                (event.get('wait_probe') is True or event.get('tree_wait_probe') is True)):
                            comm._record_phase(op, rank, event)
                        return
        self.add(event)

    def _ordinary(self, decoder, records):
        for _, event in indexed_events(decoder, records, range(0, len(records), RECORD_BYTES)):
            self.add(event)

    def receive(self, endpoint, records):
        if records:
            if (type(endpoint.decoder) is WaitDecoder and type(self).add is LiveAnalysis.add
                    and exchange_dispatch(self, endpoint.decoder, records, self._ordinary)):
                return
            self._ordinary(endpoint.decoder, records)

    def evaluate(self, allow_partial_hang=True, *, observer_ns=None, resolve=True):
        self.absent = {}
        now = time.monotonic_ns() if observer_ns is None else observer_ns
        if allow_partial_hang:
            self.exchanges.poll()
        if allow_partial_hang and self.pipeline is not None:
            self.pipeline.observe_tp(self.comms)
            self.pipeline.evaluate(now, poll=False)
        for comm, state in list(self.comms.items()):
            if self.rolling_pairs and hasattr(state, 'native_pairs'):
                state.native_pairs.evaluate(state, allow_partial_hang)
            state.evaluate(allow_partial_hang, observer_ns)
            if state.admission_reported is not None:
                self.history.invalidate(comm, state.admission_reported)
            if allow_partial_hang and state.last_hang:
                n, kind, ranks = state.last_hang
                if kind == 'H1' and n != state.admission_reported and len(ranks) == 1 and missing_at(state, n, ranks[0]):
                    self.absent[comm, n] = ranks[0]
                if kind in ('H2', 'H3'):
                    self.history.invalidate(comm, n)
            if len(state.ended) == state.world:
                if state.pending:
                    state.mark_gap(state.next_op, 'rank streams closed with incomplete operations')
                if self.cfg.flush_last_window and not state.gap:
                    state.window.flush()
                self.gaps += int(state.gap)
                del self.comms[comm]
        if allow_partial_hang and resolve:
            if self.pipeline is not None:
                self.pipeline.evidence.sync(self.pipeline.global_absent(self.absent), now)
                self.pipeline.evidence.poll(now)
                invalid = self.pipeline.gapped | {c for c, s in self.comms.items() if s.gap or s.ended}
                ready = self.history.cut(self.absent, now, invalid, self.emit)
                keys = self.history.request(ready, now, self.pipeline, self.emit)
                proofs = {k:self.history.proof(k, now, self.comms) for k in keys}
                self.history.commit(proofs, now, self.pipeline, self.emit)
            self.cross_domain.evaluate(self.comms, self.emit, self.pipeline)

    async def process(self, allow_partial_hang):
        self.evaluate(allow_partial_hang)

    async def finish(self, endpoints):
        for endpoint in endpoints:
            endpoint.decoder.finish()

    async def close(self):
        self.exchanges.close()


@dataclass
class Endpoint:
    host: str
    port: int
    cursor: int = 0
    epoch: bytes = b''
    decoder: WaitDecoder = field(default_factory=lambda: WaitDecoder(defer_channels=True))

    def accept(self, response, analysis):
        name = f'{self.host}:{self.port}'
        if self.epoch and self.epoch != response.epoch:
            raise ValueError(f'{name} agent restarted')
        if response.failed:
            raise ValueError(f'{name} reported an incomplete rank stream')
        if not response.oldest <= self.cursor <= response.end:
            raise ValueError(f'{name} telemetry cursor fell outside the retained buffer')
        self.epoch = response.epoch
        analysis.receive(self, response.records)
        self.cursor += response.count
        return self.cursor == response.end


async def monitor(endpoints, token, analysis, poll_s, timeout, stop):
    async with connections(endpoints) as streams:
        await monitor_streams(endpoints, token, analysis, poll_s, timeout, stop, streams)


class _PullRound:
    """Drain peers fairly inside one already fetched, validated cut.

    Each source is FIFO. Do not evaluate between slices, compare clocks,
    or accept the next network response. Whole-node bursts can otherwise evict
    earlier operations whose last peer is already in the same cut.
    """
    def __init__(self):
        self.inputs = []

    def receive(self, endpoint, records):
        if records:
            self.inputs.append((endpoint, records))

    def ranges(self):
        block = 128 * RECORD_BYTES
        if len(self.inputs) < 2 or not any(
                len(raw) > block and 15 in raw[8::RECORD_BYTES] for _, raw in self.inputs):
            for ep, raw in self.inputs:
                yield ep, raw, 0, len(raw)
            return
        active = deque((ep, raw, 0) for ep, raw in self.inputs)
        while active:
            ep, raw, pos = active.popleft()
            yield ep, raw, pos, min(pos+block,len(raw))
            if pos+block < len(raw):
                active.append((ep, raw, pos+block))

    @staticmethod
    def route(analysis, ep, raw, start, stop):
        # Borrow only this FIFO slice. Native ingest never retains a pointer
        # into the response. Custom receivers keep the original bytes API.
        if (type(analysis) is LiveAnalysis and 'receive' not in vars(analysis)
                and 'add' not in vars(analysis) and type(ep.decoder) is WaitDecoder
                and exchange_dispatch(analysis, ep.decoder, raw, analysis._ordinary, start, stop)):
            return
        analysis.receive(ep,raw[start:stop])

    def dispatch(self, analysis):
        for args in self.ranges():
            self.route(analysis,*args)

    async def overlap(self, analysis, read):
        # Yield only to network I/O. The next cut is immutable bytes in
        # a Future. Neither endpoint cursors nor decoders are touched by it.
        for args in self.ranges():
            if not read.done():
                await asyncio.sleep(0)
            self.route(analysis,*args)


class _IngressBalance:
    """Decode comparable fractions of queued work, never change source order.

    An equal number of records does not represent equal training progress.
    Different endpoints can emit different numbers of transfer parts. The
    fraction only schedules decoding. It is never evidence of a dependency,
    a missing rank, a completed operation or a timeout.
    """
    def __init__(self, limit=MAX_PULL):
        self.limit = limit
        self.kept = {}
        self.ends = {}
        self.peak = self.deferred_reads = self.rounds = 0

    def hold(self, ep):
        # A full local page can service the next round. Don't request the
        # same bytes twice. Refresh every caught-up source on every poll.
        return (self.ends.get(id(ep), ep.cursor) > ep.cursor and
                len(self.kept.get(id(ep), b'')) >= self.limit * RECORD_BYTES)

    def schedule(self, batch, endpoints, complete, missing):
        if not self.kept and (complete or missing or len(endpoints) < 2 or
                not any(15 in raw[8::RECORD_BYTES] for _, raw in batch.inputs)):
            return
        incoming = {id(e): raw for e, raw in batch.inputs}
        rows = [(ep, self.kept.pop(id(ep), b'') + incoming.get(id(ep), b''))
                for ep in endpoints]
        # Never delay a caught-up decision or cross a disconnected cut.
        if complete or missing:
            batch.inputs = [(e, raw) for e, raw in rows if raw]
            return
        debts = [len(raw)//RECORD_BYTES + self.ends[id(ep)] - ep.cursor
                 for ep, raw in rows]
        depth = max(debts)
        self.rounds += 1
        batch.inputs = []
        for (ep, raw), debt in zip(rows, debts):
            if not raw:
                continue
            # A sparse source makes progress too. A source with the largest
            # backlog always gets a full page. Per source, at most two pages
            # (one old suffix and one new response) survive until next poll.
            quota = max(min(128, self.limit),
                        (self.limit*debt + depth-1)//depth)
            cut = quota * RECORD_BYTES
            batch.inputs.append((ep, raw[:cut]))
            if len(raw) > cut:
                self.kept[id(ep)] = raw[cut:]
        self.peak = max(self.peak, self.size())

    def size(self):
        return sum(map(len, self.kept.values()))//RECORD_BYTES




# Idle budget detects dead agents; a shrinking, sealed backlog gets a
# separate bounded drain. Advancing wall time alone never certifies coverage.
class _FinalDrain:
    def __init__(self, now, idle=10., maximum=90.):
        self.idle, self.stall, self.limit = idle, now+idle, now+maximum
        self.fence = None
        self.remaining = None

    def observe(self, now, endpoints, results, healthy, known_ends=None):
        if healthy:
            if self.fence is None:
                self.fence = tuple(known_ends[id(e)] for e in endpoints) if known_ends else tuple(
                    r.end for r in results)
            left = sum(max(0, bound-e.cursor) for bound, e in zip(self.fence, endpoints))
            # Never renew a lease with unrelated new traffic or retries.
            if self.remaining is not None and left < self.remaining:
                self.stall = now+self.idle
            self.remaining = left
        return now >= min(self.stall, self.limit)


async def monitor_streams(endpoints, token, analysis, poll_s, timeout, stop, streams):
    startup_deadline = time.monotonic() + 15
    shutdown_deadline = None
    ready = False
    previous_unreachable = []
    peak_pending = peak_node_pending = polls = prefetches = 0
    fetch_s = route_s = decide_s = 0.
    ahead = None
    balance = _IngressBalance() if (type(analysis) is LiveAnalysis and
                                      not getattr(analysis, 'capture', None)) else None
    def fetch():
        return asyncio.gather(*(asyncio.sleep(0, result=None) if balance and balance.hold(e)
                                else pull(e.host, e.port, token, e.cursor, timeout, connection=stream)
                                for e, stream in zip(endpoints, streams)), return_exceptions=True)

    def report(pending):
        book = getattr(analysis, 'exchanges', None)
        print('CCLD_PULL_STATS', json.dumps(dict(
              native_ingest_records=getattr(getattr(book,'router',None),'accepted',0),
              packed_exchange_records=getattr(book, 'packed_records', 0),
              packed_exchange_seals=getattr(book, 'packed_seals', 0),
              packed_exchange_fallbacks=getattr(book, 'packed_fallbacks', 0),
              balance_rounds=balance.rounds if balance else 0,
              deferred_reads=balance.deferred_reads if balance else 0,
              peak_buffered=balance.peak if balance else 0,
              current_buffered=balance.size() if balance else 0,
              polls=polls, peak_pending=peak_pending,
              peak_node_pending=peak_node_pending, final_pending=pending,
              records=sum(e.cursor for e in endpoints), overlapping_pulls=prefetches,
              fetch_wait_s=fetch_s, dispatch_s=route_s, decision_s=decide_s,
              shared_bytes=getattr(analysis, 'shared_bytes', 0),
              pipe_bytes=getattr(analysis, 'pipe_bytes', 0))), file=sys.stderr, flush=True)

    while True:
        if stop.is_set() and shutdown_deadline is None:
            shutdown_deadline = _FinalDrain(time.monotonic())
        tick_start = time.monotonic()
        results = await (ahead if ahead is not None else fetch())
        ahead = None
        loaded = time.monotonic()
        fetch_s += loaded - tick_start
        complete, active, unreachable = True, 0, []
        pending = 0
        polls += 1
        batch = _PullRound()
        local_only = False
        for endpoint, result in zip(endpoints, results):
            if result is None and balance and balance.hold(endpoint):
                # No new network response. Cursors were validated when the
                # bytes entered the FIFO. This cut cannot finalize a hang.
                local_only = True
                complete = False
                balance.deferred_reads += 1
                left = balance.ends[id(endpoint)] - endpoint.cursor
                pending += left
                peak_node_pending = max(peak_node_pending, left)
                continue
            if isinstance(result, (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError)):
                unreachable.append(f'{endpoint.host}:{endpoint.port}')
                continue
            if isinstance(result, BaseException):
                raise result
            try:
                complete &= endpoint.accept(result, batch)
            except ValueError:
                report(None)
                raise
            active += result.active
            if balance:
                balance.ends[id(endpoint)] = result.end
            left = result.end - endpoint.cursor
            pending += left
            peak_node_pending = max(peak_node_pending, left)
        if balance:
            balance.schedule(batch, endpoints, complete, unreachable)
        try:
            if (pending and not unreachable and type(analysis) is LiveAnalysis
                    and shutdown_deadline is None and not stop.is_set()
                    and not getattr(analysis, "capture", None)
                    and any(15 in raw[8::RECORD_BYTES] for _,raw in batch.inputs)):
                ahead = fetch()
                prefetches += 1
                await batch.overlap(analysis, ahead)
            else:
                batch.dispatch(analysis)
        except BaseException:
            if ahead is not None:
                ahead.cancel()
                await asyncio.gather(ahead, return_exceptions=True)
            report(None)
            raise
        peak_pending = max(peak_pending, pending)
        if ready and unreachable != previous_unreachable:
            if unreachable:
                print('CCL-D temporarily missing nodes: ' + ', '.join(unreachable), file=sys.stderr, flush=True)
            else:
                print('CCL-D reached all node agents again', file=sys.stderr, flush=True)
        previous_unreachable = unreachable
        caught_up = complete and not unreachable
        if getattr(analysis,'capture',None):
            analysis.capture.record(results,caught_up)
        # A single outstanding pull is safe when all cursors are known,
        # the current cut is incomplete and no agent has failed. Its result
        # cannot update any cursor or influence this cut's proof.
        dispatched = time.monotonic()
        route_s += dispatched - loaded
        if (ahead is None and pending and not unreachable and hasattr(analysis, 'shared_bytes')
                and not stop.is_set() and shutdown_deadline is None):
            ahead = fetch()
            prefetches += 1
        try:
            await analysis.process(allow_partial_hang=caught_up)
        except BaseException:
            if ahead is not None:
                ahead.cancel()
                await asyncio.gather(ahead, return_exceptions=True)
            report(None)
            raise
        decide_s += time.monotonic() - dispatched
        if getattr(analysis,'pressure',None):
            analysis.pressure.add(1000*(time.monotonic()-tick_start),caught_up)
        if not unreachable:
            if not ready:
                print('CCLD_ANALYZER_READY', file=sys.stderr, flush=True)
                ready = True
            if caught_up and stop.is_set() and not active:
                await analysis.finish(endpoints)
                # Agent-side unread records at the sampled heads. No extra pull.
                report(pending)
                return
        if (not ready and time.monotonic() > startup_deadline) or (
                shutdown_deadline is not None and shutdown_deadline.observe(
                    time.monotonic(), endpoints, results, not unreachable,
                balance.ends if local_only else None)):
            report(pending)
            pending = ', '.join(unreachable) if unreachable else 'undrained rank streams'
            raise ValueError(f'could not establish complete telemetry from {pending}')
        delay = poll_s if unreachable or complete else 0
        if complete and not unreachable:
            delay = max(0.,poll_s-(time.monotonic()-tick_start))
        if delay and not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), delay)
            except asyncio.TimeoutError:
                pass
        else:
            await asyncio.sleep(min(delay, 0.05))


def address(value):
    host, sep, port = value.rpartition(':')
    if not sep or not host or not port.isascii() or not port.isdecimal() or not 1 <= int(port) < 65536:
        raise argparse.ArgumentTypeError('node endpoint must be HOST:PORT')
    return Endpoint(host.strip('[]'), int(port))


def emit(item):
    from .results import report_roots
    item = report_roots(item)
    now = time.monotonic_ns()
    if item.get('category') in ('rank_liveness', 'hang', 'slow', 'cross_domain', 'collective_mismatch'):
        from ..tools.trace_agent import notify
        notify('observer')
        item = dict(item, observer_mono_ns=now, timing_note='analyzer local observation time')
    print(json.dumps(item), flush=True)


async def refresh_clocks(endpoints, token, clocks, stop):
    async with connections(endpoints) as streams:
        while not stop.is_set():
            results = await asyncio.gather(*(sample_clock(e.host, e.port, token, .25, connection=stream)
                                             for e, stream in zip(endpoints, streams)),
                                           return_exceptions=True)
            for endpoint, sample in zip(endpoints, results):
                if isinstance(sample, Exception):
                    continue
                if not endpoint.epoch or endpoint.epoch == sample.epoch:
                    clocks.add((endpoint.host, endpoint.port), sample)
            try:
                await asyncio.wait_for(stop.wait(), .1)
            except asyncio.TimeoutError:
                pass


async def run(args, cfg):
    if not getattr(args, 'incident_jsonl', None):
        return await _run(args, cfg, emit)
    from .incidents import IncidentFeed, open_new
    with open_new(args.incident_jsonl) as stream:
        feed = IncidentFeed(stream)
        def both(row):
            emit(row)
            feed(row)
        return await _run(args, cfg, both)


async def _run(args, cfg, emit):
    stop = asyncio.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(signum, stop.set)
    token = job_token()
    from .capacity import PressureWatch, budget, select_profile
    auto = args.decode_workers == 'auto'
    if args.domain_workers:
        from .domain_online import DomainAnalysis
        analysis = DomainAnalysis(cfg, emit, args.domain_workers)
    elif auto or args.record_owner_cuts:
        layout = json.loads(args.pipeline_layout.read_text())
        if auto:
            bound = budget(args.analysis_cores)
            plan = select_profile(json.loads(args.owner_profile.read_text()),layout,
                                  args.poll_s*1000,bound,cfg,args.pipeline_warmup_pairs) if args.owner_profile else dict(
                                      workers=1,reason='uncalibrated_inline',feasible=None)
            emit(dict(category='owner_plan', **plan))
            from .hierarchy import HierarchicalAnalysis
            analysis = HierarchicalAnalysis(cfg,emit,plan['workers'],layout,args.pipeline_warmup_pairs)
            if 'elastic_v1' in layout and args.owner_profile:
                options=[c['workers'] for c in plan['candidates'] if c['valid']]
                try:
                    costs={c['workers']:c['service_p95_ms'] for c in plan['candidates'] if c['valid']}
                    analysis.enable_control(options,args.poll_s*1000,costs)
                except BaseException:
                    await analysis.close()
                    raise
        else:
            analysis = make_analysis(cfg,emit,args.decode_workers,False,layout,args.pipeline_warmup_pairs)
        analysis.pressure = PressureWatch(args.poll_s*1000,emit)
    else:
        analysis = make_analysis(cfg, emit, args.decode_workers, args.coalesce_completed,
                                 args.pipeline_layout, args.pipeline_warmup_pairs)
    sampler = None
    if analysis.clocks is not None and len(args.node) > 1:
        sampler = asyncio.create_task(refresh_clocks(args.node, token, analysis.clocks, stop))
    try:
        if args.record_owner_cuts:
            from .calibrate import Capture
            analysis.capture = Capture(args.record_owner_cuts,layout,args.poll_s*1000)
        await monitor(args.node, token, analysis, args.poll_s, args.timeout_s, stop)
    finally:
        if sampler is not None:
            stop.set()
            await sampler
        if getattr(analysis,'capture',None):
            analysis.capture.close()
        await analysis.close()
    if hasattr(analysis, 'hierarchy_stats'):
        emit(dict(category='hierarchy_summary', **analysis.hierarchy_stats()))
        incomplete, gaps = analysis.incomplete, analysis.gaps
    else:
        incomplete = len(analysis.comms)
        gaps = analysis.gaps + sum(comm.gap for comm in analysis.comms.values())
    emit({'category': 'summary', 'nodes': len(args.node), 'events': dict(analysis.events),
          'completed_operations': dict(analysis.completed),
          'first_complete_observer_mono_ns': analysis.first_complete_ns,
          'incomplete_communicators': incomplete,
          'communicators_with_gaps': gaps})


def make_analysis(cfg, emit, workers, coalesce_completed=False, pipeline_layout=None, pipeline_warmup_pairs=0):
    if pipeline_layout is not None:
        layout = pipeline_layout if isinstance(pipeline_layout,dict) else json.loads(pipeline_layout.read_text())
        if (layout.get('aggregate_concurrent_pp') or layout.get('pp_review_limit') or layout.get('pp_review_total')) and not layout.get('dense_batch_v1'):
            raise ValueError('PP review controls require dense_batch_v1')
        if layout.get('dense_batch_v1') or 'elastic_v1' in layout:
            from .hierarchy import HierarchicalAnalysis
            if coalesce_completed:
                raise ValueError('hierarchical PP requires complete lifecycle records')
            return HierarchicalAnalysis(cfg, emit, workers, layout, pipeline_warmup_pairs)
    if workers == 1:
        return LiveAnalysis(cfg, emit, pipeline_layout, pipeline_warmup_pairs)
    if pipeline_layout is not None:
        from .hierarchy import HierarchicalAnalysis
        if coalesce_completed:
            raise ValueError('hierarchical PP requires complete lifecycle records')
        return HierarchicalAnalysis(cfg, emit, workers, pipeline_layout, pipeline_warmup_pairs)
    from .parallel import ParallelAnalysis
    return ParallelAnalysis(cfg, emit, workers, coalesce_completed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--incident-jsonl', type=Path, help='additional operator view in a new file, preserving the primary stream')
    p.add_argument('--node', type=address, action='append', required=True, help='one HOST:PORT per training node')
    p.add_argument('--poll-s', type=float, default=.2)
    p.add_argument('--timeout-s', type=float, default=2.)
    p.add_argument('--domain-workers', type=int, default=0,
                   help='online domain owners (1-32), independent from decode-only workers')
    p.add_argument('--decode-workers', type=lambda s: s if s=='auto' else int(s), default=1,
                   help='auto with a layout, 1 for serial, N for communicator owners with a pipeline layout or rank decoders without one')
    p.add_argument('--owner-profile', type=Path, help='native measured replay profile for auto')
    p.add_argument('--analysis-cores', type=int, help='CPU ceiling, including coordinator')
    p.add_argument('--record-owner-cuts', type=Path, help='private raw sample for offline calibration')
    p.add_argument('--pipeline-layout', type=Path,
                   help='registered communicator membership for native point-to-point pairing')
    p.add_argument('--pipeline-warmup-pairs', type=int, default=0,
                   help='exclude this many startup PP pairs per direction from alerts')
    p.add_argument('--coalesce-completed', action='store_true',
                   help='fold progress superseded by completion within a decoder batch')
    add_decision_arguments(p)
    p.add_argument('--tree-cross-host-phases', action='store_true',
                   help='bound node clock offsets for phased Tree slowdown analysis')
    args = p.parse_args()
    if any(not math.isfinite(x) or x <= 0 for x in (args.poll_s, args.timeout_s)):
        p.error('poll and timeout intervals must be positive')
    if len({(e.host, e.port) for e in args.node}) != len(args.node):
        p.error('node endpoints must be distinct')
    if args.pipeline_layout is not None and args.coalesce_completed:
        p.error('hierarchical PP requires complete lifecycle records')
    if args.pipeline_warmup_pairs < 0 or (args.pipeline_warmup_pairs and args.pipeline_layout is None):
        p.error('--pipeline-warmup-pairs requires --pipeline-layout and a nonnegative pair count')
    if (args.decode_workers=='auto' or args.record_owner_cuts) and not args.pipeline_layout:
        p.error('automatic planning and native capture require a pipeline layout')
    if args.owner_profile and args.decode_workers!='auto':
        p.error('--owner-profile requires --decode-workers auto')
    if args.decode_workers != 'auto' and args.decode_workers < 1:
        p.error('--decode-workers must be positive')
    if not 0 <= args.domain_workers <= 32 or (args.domain_workers and (
            args.pipeline_layout or args.decode_workers != 1 or args.coalesce_completed or args.record_owner_cuts)):
        p.error('--domain-workers requires ordinary online analysis without decode-only workers or PP layout')
    if args.coalesce_completed and args.decode_workers == 1:
        p.error('--coalesce-completed requires multiple decode workers')
    try:
        asyncio.run(run(args, decision_config(p, args, flush_last_window=True)))
    except (ValueError, OSError) as exc:
        emit({'category': 'coverage_gap', 'kind': 'undetermined', 'roots': [], 'reason': str(exc)})
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
