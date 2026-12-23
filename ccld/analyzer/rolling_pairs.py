"""Native directional endpoints for rolling Watch. Never subtract raw clocks across hosts."""
from collections import OrderedDict, deque
import hashlib
import json
from statistics import median

from .admission import vote_horizon_ns


class NativePairs:
    """Per communicator, join Send/Recv by direction and native peer ordinal.

    The ordinary collective sequence and the high-bit local P2P sequence are
    unrelated. A plan completion is only an upper bound on endpoint release.
    """
    def __init__(self):
        self.pending = {}
        self.last = {}
        self.baselines = OrderedDict()
        self.announced = set()
        self.disabled = False
        self.unaligned = set()

    def gap(self, state, reason):
        if not self.disabled:
            state.emit(dict(comm_hash=state.comm, category='coverage_gap', kind='undetermined',
                            group='native_p2p', roots=[], reason=reason))
        self.disabled = True
        self.pending.clear()

    def add(self, state, event):
        if self.disabled or state.gap:
            return
        r, peer, q = event['rank'], event.get('peer'), event.get('peer_ordinal')
        if (event.get('op') not in ('Send', 'Recv') or r not in state.observed or r in state.ended
                or type(peer) is not int or peer == r or not 0 <= peer < state.world
                or event.get('world_size') != state.world or type(q) is not int or q < 1):
            return self.gap(state, 'invalid native endpoint identity')
        a, b = (r, peer) if event['op'] == 'Send' else (peer, r)
        kind = event['event']
        if kind == 'snapshot':
            return
        if kind not in ('entered', 'complete'):
            return self.gap(state, 'missing native endpoint evidence')
        key = (a, b, q)
        prev = self.last.get((a, b))
        if prev and q <= prev[0]:
            return self.gap(state, 'repeated or reversed native pair ordinal')
        if key not in self.pending and len(self.pending) >= state.MAX_PENDING:
            return self.gap(state, 'native endpoint join capacity exhausted')
        pair = self.pending.setdefault(key, {})
        sig = event.get('count'), event.get('datatype')
        if kind == 'entered':
            if r in pair:
                return self.gap(state, 'duplicate native endpoint')
            pair[r] = (event['mono_ns'], event['op_count'], sig, None)
        else:
            if (r not in pair or pair[r][:3] != (event.get('start_mono_ns'), event['op_count'], sig)
                    or pair[r][3] is not None or event['mono_ns'] < pair[r][0]):
                return self.gap(state, 'unmatched native endpoint completion')
            pair[r] = (*pair[r][:3], event['mono_ns'])
        # Finish in directional order even if plan completions arrive out of order.
        if len(pair) != 2 or any(v[3] is None for v in pair.values()):
            return
        while True:
            prev = self.last.get((a, b))
            if prev:
                q = prev[0] + 1
            else:
                q = min(n for i, j, n in self.pending if (i, j) == (a, b))
            key = (a, b, q)
            pair = self.pending.get(key)
            if not pair or len(pair) != 2 or any(v[3] is None for v in pair.values()):
                return
            del self.pending[key]
            self.last[a, b] = (q, {r: v[3] for r, v in pair.items()})
            if pair[a][2] != pair[b][2] or None in pair[a][2]:
                return self.gap(state, 'inconsistent native peer signature')
            self.complete(state, key, pair, prev)
            self.announced.discard(key)
            self.announced.discard(('exit', key))
            if self.disabled:
                return

    @staticmethod
    def fields(state, key, pair):
        a, b, q = key
        return dict(comm_hash=state.comm, group='native_p2p', send_local=a, recv_local=b,
                    pair_ordinal=q, endpoint_ops={str(r): v[1] for r, v in pair.items()},
                    completion_scope='plan_event', roots=[])

    def complete(self, state, key, pair, prev):
        a, b, q = key
        cfg = state.cfg
        row = self.fields(state, key, pair)
        if key in self.announced:
            state.emit(dict(row, category='hang', kind='resolved', op_count=pair[a][1], reason='both endpoints completed'))
        host = state.rank_hosts.get(a)
        owners = getattr(state, 'rolling_owners', {})
        local = host and host == state.rank_hosts.get(b) and owners.get(a) == owners.get(b)
        offsets = {a: (0, 0), b: (0, 0)}
        if not local:
            # Translate *bounds*, never midpoint estimates. Duplicate hostnames
            # in distinct input streams cannot establish clock identity.
            for r in pair:
                h = state.rank_hosts.get(r)
                floor = min(pair[r][0], prev[1][r]) if prev else pair[r][0]
                offset = (h and host != state.rank_hosts.get(b) and state.clocks and
                          state.clocks.offset(h, floor, pair[r][3]))
                if not offset:
                    if (a, b) not in self.unaligned:
                        self.unaligned.add((a, b))
                        state.emit(dict(row, category='observation', kind='clock_unavailable',
                                        reason='direction matched without comparable admission clocks'))
                    return
                offsets[r] = offset
            row['clock_evidence'] = 'bounded_offsets'
        early, late = sorted(pair, key=lambda r: pair[r][0] + offsets[r][0])
        start = pair[early][0] + offsets[early][1]
        start_lo = pair[early][0] + offsets[early][0]
        if prev:
            start = max(start, *(prev[1][r] + offsets[r][1] for r in pair))
            start_lo = max(start_lo, *(prev[1][r] + offsets[r][0] for r in pair))
        end = pair[late][0] + offsets[late][0]
        end_hi = pair[late][0] + offsets[late][1]
        release = min(v[3] + offsets[r][1] for r, v in pair.items())
        if min(v[3] + offsets[r][0] for r, v in pair.items()) < end_hi:
            return
        row.update(op_count=pair[late][1], observed_after_completion=True)
        wait = dict(host=host, start=start, end=end, end_hi=end_hi, release=release,
                    aligned=not local)
        gap = max(0, end - start)
        sig = (a, b, pair[a][2])
        if sig not in self.baselines:
            if len(self.baselines) >= state.MAX_PENDING:
                self.baselines.popitem(last=False)
            self.baselines[sig] = [0, deque(maxlen=cfg.baseline_rounds), deque(maxlen=cfg.repeats)]
        self.baselines.move_to_end(sig)
        count, reference, votes = self.baselines[sig]
        self.baselines[sig][0] += 1
        if count < cfg.slow_warmup_ops or not prev:
            # Early direction initialization may include lazy graph compilation.
            # A completed cold pair has no prior release reference.
            return
        if gap >= cfg.hang_s * 1e9:
            votes.clear()
            state.emit(dict(row, category='hang', kind='H1', roots=[late], entry_gap_ms=gap/1e6,
                            phase='admission', evidence_scope='native_pair_late_entry',
                            threshold_s=cfg.hang_s, _wait=wait))
            return
        if count < cfg.baseline_skip:
            return
        # Model ordinary pipeline skew separately per direction and payload.
        # Neither short, already queued calls nor long outliers train the reference.
        if start >= end:
            return
        service = release - end
        sample = max(end_hi - start_lo, service)
        if len(reference) < cfg.baseline_rounds:
            reference.append(sample)
            return
        base = median(reference)
        limit = base * (1 + cfg.slow_threshold)
        if sample <= limit:
            reference.append(sample)
            return
        if service > limit:
            # The plan may contain other work. Do not name the peer as a cause.
            if local:
                state.emit(dict(row, category='propagation', kind='plan_wait', candidate_ranks=[],
                                _wait=dict(host=host, start=end, end=release, release=release, plan=True)))
            return
        if gap <= limit:
            return
        if votes and (late != votes[-1][0] or not 0 < end - votes[-1][2] <= vote_horizon_ns(cfg)):
            votes.clear()
        votes.append((late, q, end))
        row.update(category='slow', method='native_pair_admission', entry_gap_ms=gap/1e6,
                   t_base_ms=base/1e6, detections=len(votes), _wait=wait)
        if len(votes) >= cfg.repeats:
            row.update(kind='S1', roots=[late], compute_roots=[late],
                       attributed_pair_ordinals=[v[1] for v in votes])
        else:
            row.update(kind='detected', candidate_kind='S1', compute_candidates=[late])
        state.emit(row)

    def evaluate(self, state, caught):
        closed = len(state.ended) == state.world
        if self.disabled or state.gap or not self.pending or not (caught or closed):
            return
        for key, pair in self.pending.items():
            a, b, q = key
            prev = self.last.get((a, b))
            if len(pair) != 1 or not prev or q != prev[0] + 1:
                continue
            r = next(iter(pair))
            missing = b if r == a else a
            host = state.rank_hosts.get(r)
            owners = getattr(state, 'rolling_owners', {})
            if (not host or host != state.rank_hosts.get(missing) or owners.get(r) != owners.get(missing)
                    or pair[r][3] is not None
                    or state.rank_maps.resolve(state.comm)[0] != 'verified'):
                continue
            row = self.fields(state, key, pair)
            start = max(pair[r][0], *prev[1].values())
            row.update(op_count=pair[r][1], missing_ranks=[missing], observed_local=r)
            lost = state.rank_losses.get(missing, {})
            other = state.rank_losses.get(r, {})
            survived = max(state.heartbeats.get(r, 0), other.get('mono_ns', 0)
                           if other.get('process_exited') and other.get('host') == host
                           and not other.get('partial_record') else 0)
            if (lost.get('process_exited') and not lost.get('partial_record')
                    and lost.get('host') == host and start <= lost['mono_ns'] < survived):
                if ('exit', key) not in self.announced:
                    self.announced.add(('exit', key))
                    state.emit(dict(row, category='rank_liveness', kind='rank_exit', roots=[missing],
                                    evidence_scope='peer_exit_with_outstanding_endpoint',
                                    peer_endpoint_observed=False, exit_witness_ranks=[r]))
            elif (not closed and not lost and key not in self.announced and
                  survived - start >= state.cfg.hang_s * 1e9):
                self.announced.add(key)
                state.emit(dict(row, category='hang', kind='H1', provisional=True,
                                candidate_ranks=[missing], threshold_s=state.cfg.hang_s,
                                evidence_scope='pending_native_endpoint'))
        if closed:
            self.gap(state, 'unfinished native endpoint at stream closure')


class WaitChains:
    """Join sparse endpoint evidence across communicator owners at a read cut.

    Order by logical admission, never by the order in which workers reply.
    Same-rank submission order and overlapping waits admit a propagation
    hypothesis, not proof that two compute streams were synchronized.
    """
    def __init__(self, capacity=4096):
        self.capacity = capacity
        self.events = OrderedDict()
        self.dirty = False
        self.truncated = False

    def discard(self, comm):
        if comm is None:
            self.events.clear()
        self.truncated = True
        if comm is not None:
            for k in list(self.events):
                if k[0] == comm:
                    del self.events[k]

    def observe(self, row):
        w = row.pop('_wait')
        if (row.get('rank_mapping_status') != 'verified' or row.get('provisional')
                or row.get('parallel_domain') not in ('TP', 'PP', 'DP', 'CP', 'EP', 'DP_CP')
                or w['end'] <= w['start'] or w['release'] < w['end']):
            return
        roots = row.get('global_roots') or row.get('global_compute_candidates') or []
        if not w.get('plan') and (len(roots) != 1 or roots[0] not in w['members']):
            return
        # An endpoint observed in two domains is not two independent root votes.
        row['root_scope'] = 'local_admission' if roots else 'plan_only'
        ref = {k: row[k] for k in ('comm_hash', 'op_count', 'parallel_domain', 'pair_ordinal',
                                    'send_local', 'recv_local') if k in row}
        w.update(ref=ref, late=roots[0] if roots else None, confirmed=bool(row.get('global_roots')))
        key = row['comm_hash'], row['op_count'], row.get('send_local')
        if key in self.events and self.events[key]['confirmed']:
            return
        self.events[key] = w
        # A later corroborating admission may explicitly identify the first
        # vote. Never manufacture ordinals in between, or promote other peers.
        if w['confirmed'] and row.get('kind') == 'S1':
            pp = 'pair_ordinal' in row
            support = set(row.get('attributed_pair_ordinals' if pp else 'supporting_ops') or ())
            if len(support) > 1:
                for old_key, old in reversed(self.events.items()):
                    if old_key[0] != key[0] or old_key[2] != key[2] or old['late'] != w['late']:
                        continue
                    n = old['ref'].get('pair_ordinal' if pp else 'op_count')
                    if n in support:
                        old['confirmed'] = True
                        support.remove(n)
                        if not support:
                            break
        if len(self.events) > self.capacity:
            self.events.popitem(last=False)
            self.truncated = True
        self.dirty = True

    @staticmethod
    def relation(parent, child):
        # Same late rank can submit the next operation asynchronously. For
        # another participant, require the preceding pair's release witness.
        if parent['late'] == child['late'] and child['late'] is not None:
            return 'ordered_admissions'
        if parent['release'] <= child['end']:
            return 'plan_overlap' if child.get('plan') or parent.get('plan') else 'shared_waiter'

    def decisions(self):
        if not self.dirty:
            return
        self.dirty = False
        # Sparse DAG. Each rank contributes the latest compatible edge. Keep
        # alternative branches separate; never infer a unique root by counting paths.
        by_rank = {}
        chains = {}
        sources = {}
        for key, w in sorted(self.events.items(), key=lambda kv: (kv[1]['end'], kv[0])):
            edges, origins, intervals = [], set(), []
            observed = w['members'] if w.get('plan') else (w['late'],)
            for rank in observed:
                newest = None
                lane = by_rank.get((w['node'], w['host'], rank), ())
                for parent_key in reversed(lane):
                    parent = self.events[parent_key]
                    if parent['end'] <= w['start']:
                        break
                    if newest is not None and parent.get('end_hi', parent['end']) < newest:
                        break
                    if (parent_key[0] == key[0] or parent.get('end_hi', parent['end']) >= w['end']
                            or not sources.get(parent_key)):
                        continue
                    reason = self.relation(parent, w)
                    if not reason:
                        continue
                    edges.append(dict(parent['ref'], via_global_rank=rank, relation=reason))
                    origins.update(sources[parent_key])
                    intervals.append((max(parent['start'], w['start']), parent['end']))
                    newest = parent['end'] if newest is None else newest
            for rank in w['members']:
                by_rank.setdefault((w['node'], w['host'], rank), []).append(key)
            sources[key] = origins or ({key} if w['late'] is not None else set())
            if not edges:
                continue
            # Union, not a sum: the same blocked time can appear on both endpoints.
            covered, high = 0, w['start']
            for lo, hi in sorted(intervals):
                covered += max(0, hi - max(high, lo))
                high = max(high, hi)
            candidates = [dict(self.events[k]['ref'], global_rank=self.events[k]['late'],
                               local_confirmed=self.events[k]['confirmed']) for k in sorted(origins)]
            version = (edges, candidates)
            if version == w.get('last'):
                continue
            w['last'] = version
            group = tuple(sorted(origins))
            if group not in chains:
                chains[group] = dict(category='propagation', kind='wait_chain', roots=[], global_roots=[],
                    attribution_status='candidate', upstream_candidates=candidates, impacts=[],
                    history_truncated=self.truncated, evidence_scope='ordered_overlapping_waits')
            chains[group]['impacts'].append(dict(w['ref'], predecessors=edges,
                local_late_global=w['late'], overlap_ns=covered, uncovered_ns=w['end']-w['start']-covered))
        for chain in chains.values():
            # Crash recovery deduplicates the same graph, not every later extension.
            raw = json.dumps(chain, sort_keys=True, separators=(',', ':')).encode()
            chain['chain_id'] = hashlib.sha256(raw).hexdigest()[:24]
            yield chain
