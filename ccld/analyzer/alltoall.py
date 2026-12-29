"""Reconcile native exchange declarations, independent of Dense operation order."""
from collections import OrderedDict, Counter
from array import array
from bisect import insort
from itertools import groupby

if __package__:
    from .results import exchange_advice
    from .exchange_batch import Packed, decode_record
    from .exchange_progress import Observations, ExchangeTracker, validate
else:
    from results import exchange_advice
    Packed = ()
    from exchange_progress import Observations, ExchangeTracker, validate

UNKNOWN = (1 << 64) - 1


def _row(e):
    n, r, off = e['world_size'], e['rank'], e['peer_base']
    if (type(n) is not int or type(r) is not int or type(off) is not int or
            not 0 <= r < n or not 0 <= off < n or not 0 < e['op_count'] < 1 << 63
            or e['op'] not in ('AllToAll', 'AllToAllv', 'GroupedP2P')
            or not 0 < e['start_mono_ns'] <= e['mono_ns']):
        raise ValueError('invalid exchange identity')
    validate(e)
    if e['phase'] == 'declared':
        if off % 112 or len(e['pairs']) != min(112, n-off):
            raise ValueError('invalid exchange block')
        row = array('Q')
        for pair in e['pairs']:
            if len(pair) != 2:
                raise ValueError('missing exchange direction')
            for x in pair:
                if x is not None and not (type(x) is int and 0 <= x < UNKNOWN):
                    raise ValueError('invalid declared byte count')
                row.append(UNKNOWN if x is None else x)
        return row
    mask = e['mask']
    if (e['phase'] not in ('plan_seen', 'unobserved', 'peer_snapshot') or off % 32 or
            e['op'] == 'GroupedP2P' or type(mask) is not int or not 0 < mask <
            1 << (2*min(32, n-off)) or 0 <= r-off < 32 and mask & (3 << (2*(r-off)))):
        raise ValueError('invalid plan evidence')


class _Operation:
    def __init__(self, n, op):
        self.n, self.op = n, op
        self.starts, self.rows, self.seen = {}, {}, {}
        self.gaps, self.conflict, self.reported = False, False, False
        self.first_unobserved = None
        self.cells = 0
        self.matched = self.unknown = self.mismatches = 0
        self.examples = []
        self.involved = set()
        self.cover = None
        self.directions = 0
        self.probe = Observations()
        self.seq = None

    def _compare(self, src, dst, send, recv):
        if UNKNOWN in (send, recv):
            self.unknown += 1
        elif send != recv:
            self.mismatches += 1
            # Both sets refer to all conflicts, independent of display sampling.
            self.involved.update((src, dst))
            if self.cover is None:
                self.cover = {src, dst}
            elif self.cover:
                self.cover.intersection_update((src, dst))
            item = (src, dst, send, recv)
            if len(self.examples) < 16 or item < self.examples[-1]:
                insort(self.examples, item)
                if len(self.examples) > 16:
                    self.examples.pop()
        else:
            self.matched += 1

    def add(self, e, row):
        r, base, stamp = e['rank'], e['peer_base'], e['start_mono_ns']
        if (self.n != e['world_size'] or self.op != e['op']
                or self.starts.setdefault(r, stamp) != stamp):
            self.conflict = True
            return
        self.seq = e['op_count']
        used = self.probe.cells
        self.conflict |= self.probe.add(e)
        self.cells += self.probe.cells - used
        if e['phase'] == 'peer_snapshot':
            return
        key = r, base
        if row is None:
            if e['phase'] == 'unobserved':
                self.gaps = True
                if self.first_unobserved is None:
                    # This is a gap in the observation, never proof that this
                    # rank failed. Retain one bounded, native diagnostic.
                    why = e.get('reason')
                    self.first_unobserved = dict(
                        rank=r, peer_base=base, direction_mask=e['mask'],
                        reason=why[:64] if isinstance(why, str) and why else 'unspecified')
                return
            prior = self.seen.get(key, 0)
            self.directions += bin(e['mask'] & ~prior).count('1')
            if not prior:
                self.cells += 1
            self.seen[key] = prior | e['mask']
            return
        if key in self.rows:
            self.conflict |= self.rows[key] != row
            return
        self.rows[key] = row
        self.cells += len(row)//2
        if self.op == 'GroupedP2P':
            return
        # A pair is checked exactly once, as the second matching fragment
        # arrives. Row totals alone cannot detect compensating permutations.
        owner, idx = divmod(r, 112)
        for j in range(len(row)//2):
            peer = base+j
            other = self.rows.get((peer, owner*112))
            if other is None:
                continue
            self._compare(r, peer, row[2*j], other[2*idx+1])
            if peer != r:
                self._compare(peer, r, other[2*idx], row[2*j+1])

    def complete_rows(self):
        rows = 1 if self.op == 'GroupedP2P' else self.n
        return len(self.rows) == rows*((self.n+111)//112)

    def finished(self):
        if self.conflict:
            return True
        if not self.complete_rows():
            return False
        if self.op == 'GroupedP2P':
            return True
        return (self.gaps or self.directions == 2*self.n*(self.n-1)
                or (self.op == 'AllToAll' and all(not any(row) for row in self.rows.values())))



def _attach_majority(x, row, mapping):
    """Use complete declarations only. Run only on a new native H2 discrepancy."""
    if not (x.n>=3 and x.complete_rows() and not x.unknown and not x.conflict
            and row.get('rank_mapping_status')=='verified' and x.cover is not None):
        return
    if not x.cover and row.get('mismatch_edges_omitted'):
        # The human-readable list is truncated. Count each distinct partner
        # once from the complete declarations, without materializing a graph.
        counts, links = Counter(), 0
        for (i, base), values in x.rows.items():
            for pos in range(0, len(values), 2):
                j = base + pos // 2
                if j <= i:
                    continue
                other, off = x.rows[j, i//112*112], 2*(i%112)
                if values[pos] != other[off+1] or values[pos+1] != other[off]:
                    counts[i] += 1
                    counts[j] += 1
                    links += 1
        leaders = counts.most_common(2)
        if (len(leaders)==2 and leaders[0][1]>leaders[1][1] and 2*leaders[0][1]>links):
            actor, n = leaders[0]
            row['inference'] = dict(method='conflict_incidence', local=actor, member=mapping[actor],
                                    support=n, total=links, runner_up=leaders[1][1])
        return
    if len(x.cover)==1:
        culprit,=x.cover
        row['inference'] = dict(method='single_common_endpoint', conflicts=x.mismatches,
                                local=culprit, member=mapping[culprit])
        return
    if x.mismatches!=1 or len(x.examples)!=1:
        return
    src,dst,sent,expected=x.examples[0]
    votes=[]
    for side,(actor,current,other) in enumerate(((src,sent,expected),(dst,expected,sent))):
        totals=[0]*x.n
        for (r,base),values in x.rows.items():
            totals[r]+=sum(values[side::2])
        amount,count=Counter(a for i,a in enumerate(totals) if i!=actor).most_common(1)[0]
        if count<2 or 2*count<=x.n-1 or amount==0:
            continue
        amended=totals[actor]-current+other
        if amended==amount:
            vote=actor
        elif totals[actor]==amount:
            vote=(dst,src)[side]
        else:
            continue
        votes.append(dict(axis=('send','receive')[side], voter=actor, suspect=vote,
                          peer_count=count, compared=x.n-1, target_bytes=amount,
                          original_bytes=totals[actor], repaired_bytes=amended))
    choices={v['suspect'] for v in votes}
    if len(choices)==1:
        culprit,=choices
        row['inference']=dict(method='peer_total_majority', local=culprit,
                              member=mapping[culprit], votes=votes)

class ExchangeBook:
    """One per analysis run. Evidence loss cannot create a mismatch or a root."""
    def __init__(self, emit, *, include_normal=False, max_ops=4096, max_cells=2**20, on_complete=None, cfg=None):
        self.emit, self.include_normal = emit, include_normal
        self.on_complete = on_complete
        self.max_ops, self.max_cells = max_ops, max_cells
        self.pending, self.recent = OrderedDict(), OrderedDict()
        self.ready = set()
        self.maps, self.ends, self.world, self.invalid = {}, {}, {}, set()
        self.cells = 0
        self.hosts, self.exits = {}, {}
        self.global_world = {}
        self.cfg = cfg
        self.trackers = {}
        # Only an admission boundary. It must never enter service baselines.
        self.partial_boundaries = {}
        self.admitted = {}
        self.loss = set()
        self.packed_records = self.packed_seals = self.packed_fallbacks = 0

    def _tracker(self, comm):
        if comm not in self.trackers:
            self.trackers[comm] = ExchangeTracker(self.cfg)
        self.trackers[comm].hosts = self.hosts.get(comm,{})
        return self.trackers[comm]

    def _diagnosis(self, comm, n, row):
        mapping = self.maps.get(comm,{})
        ok = len(mapping) == n == len(set(mapping.values())) and comm not in self.invalid
        row.update(rank_scope='communicator', rank_mapping_status='verified' if ok else 'unresolved')
        for field in ('roots','compute_roots','communication_roots','candidate_ranks','upstream_roots',
                      'overlap_ranks','observed_overlap_ranks','admission_unknown_ranks'):
            if field in row:
                row['global_'+field] = [mapping[r] for r in row[field]] if ok else None
        for edge in row.get('stalled_edges',()):
            edge.update(global_src=mapping[edge['src']] if ok else None,
                        global_dst=mapping[edge['dst']] if ok else None)
        self.emit(row)

    def _remember_admission(self, comm, x):
        """A complete set of matching submissions proves admission, not completion.

        Terminal rows may be buffered when the process dies. Reject a corrupt
        prefix even if the successor has very strong independent witnesses.
        Retain only the last per-rank starts, never another peer matrix.
        """
        o = x.probe
        if (x.gaps or o.bad_clock or x.n < 3 or len(x.starts) != x.n
                or x.starts.keys() != o.previous.keys()):
            return
        for (rank, idx), (done, _, _, _) in o.terminal.items():
            base, offset = divmod(idx, 224)
            if done != x.rows[rank, base*112][offset]:
                return
        for (rank, idx), (done, *_) in o.pending.items():
            base, offset = divmod(idx, 224)
            if done > x.rows[rank, base*112][offset]:
                return
        self.admitted[comm] = (x.seq, dict(x.starts))

    def _remember_partial(self, comm, x):
        """One missing final row, all survivors prove their own exact transfers.

        Called on a closed, conflict-free exchange with all declarations.
        Receiver completion and sender completion are not interchangeable:
        the missing rank's local end stays unknown. Retain no peer matrix.
        """
        o = x.probe
        if x.n < 3 or x.gaps or o.bad_clock or len(o.ends) != x.n - 1:
            return
        missing, = set(range(x.n)) - o.ends.keys()
        death = self.exits.get(comm, {}).get(missing)
        if (not death or not death.get('host') or death['host'] != self.hosts.get(comm, {}).get(missing)
                or x.starts[missing] > death['mono_ns'] or len(o.terminal) != 2*(x.n-1)**2):
            return
        for (rank, idx), (done, _, _, _) in o.terminal.items():
            base, offset = divmod(idx, 224)
            period = o.pending.get((rank, idx))
            if (rank == missing or x.rows[rank, base*112][offset] != done
                    or (period and period[0] > done)):
                return
        self.partial_boundaries[comm] = (x.seq, missing)

    def _interrupted_exchange(self, comm, x, r, lost, partial=False):
        """Infer an interrupted exchange from selective receiver waits.

        The launcher may tear down every receiver before the collector records
        the exit. Compare *within* each receiver, never order remote clocks.
        Queued operations and repeated snapshots cannot cast extra votes.
        """
        if x.seq == 1 or x.starts.keys() != x.probe.previous.keys():
            return
        prev = self._tracker(comm).predecessors.get(x.seq - 1)
        if not partial and (not prev or r not in prev['ends'] or
                            (lost is not None and prev['ends'][r] > lost['mono_ns'])):
            return
        idx = 2*r+1
        obs = x.probe
        support, observed = [], []
        demand = 0
        # Asynchronous plans can strand unrelated transfers behind a missing
        # send. Combine receiver observations by sender identity, not by the
        # number of outstanding directions on a particular plan.
        active, direct = [], []
        delivered = repeated = 0
        for peer in x.starts:
            key = (peer, idx)
            done_mask = obs.rx_complete.get(peer, 0)
            item = obs.pending.get(key)
            # Data from the supposedly absent sender contradicts absence.
            if key in obs.terminal or (done_mask >> r) & 1 or (item and item[0]):
                return
            expected = x.rows[peer, r//112*112][idx % 224]
            if expected == UNKNOWN and lost is None:
                return
            if not expected or expected == UNKNOWN:
                continue
            demand += 1
            if not item:
                continue
            done, first, last, w0, w1 = item
            observed.append(peer)
            if w1 >= w0 and first >= x.starts[peer]:
                active.append(peer)
            if not w1 or w1 < w0 or first < x.starts[peer]:
                continue
            # A single sample is informative if the other non-empty
            # inbound transfers have already finished on this receiver.
            # Sparse exchanges may instead provide a sustained data wait.
            others = 0
            for j in x.starts:
                if j != peer:
                    b = x.rows[peer,j//112*112][2*(j%112)+1]
                    if b == UNKNOWN:
                        return
                    if b:
                        others |= 1 << j
            # A completed positive receive rules out another absent sender.
            # Count independent ranks only, never repeated snapshots.
            finished = done_mask & others
            repeated |= delivered & finished
            delivered |= finished
            direct.append(peer)
            isolated = others and finished == others
            held = (last-first >= self._tracker(comm).hang and w1 > w0)
            if lost is None and not held:
                continue
            if isolated or (held and not others):
                support.append(peer)
        mapping = self.maps[comm]
        if len(support) < 2 or len(support)*2 <= len(observed):
            if lost is None or len(active)*2 <= demand:
                return
            # Two independent isolated waits plus a majority of active
            # zero-byte receives, or a majority of positive waits in which
            # every alternative sender has delivered to two distinct peers.
            # Neither queued-only transfers nor process loss can vote alone.
            alternatives = ((1 << x.n) - 1) ^ (1 << r)
            distributed = (len(direct)*2 > demand and repeated == alternatives)
            if len(support) < 2 and not distributed:
                return
            return dict(kind='H1', root_kind='H1', roots=[r], compute_roots=[],
                        communication_roots=[], interrupted_by='rank_exit', provisional=False,
                        attribution_status='inferred', exit_witness_ranks=sorted(direct),
                        global_exit_witness_ranks=sorted(mapping[p] for p in direct),
                        observed_receivers=len(observed), expected_receivers=demand,
                        active_receivers=len(active), isolated_receivers=len(support),
                        confirmation_basis='verified_exit_and_joint_receiver_evidence',
                        evidence_scope='closed_stream_and_exchange_demand',
                        reason='multiple independent waits converge on the unique absent sender')
        if lost is None:
            # No death certificate. Count each non-empty receiver once,
            # including those with missing snapshots in the denominator.
            if len(support)*2 <= demand:
                return
            return dict(kind='H1', root_kind='H1', roots=[r], provisional=False,
                        attribution_status='inferred', evidence_scope='interrupted_prefix',
                        confirmation_basis='unique_missing_sender_and_sustained_receiver_wait',
                        missing_sender_witnesses=sorted(support), expected_receivers=demand,
                        process_exit_verified=False,
                        reason='persistent selective wait for one absent sender; exit unverified')
        return dict(kind='H1', root_kind='H1', roots=[r], compute_roots=[],
                    communication_roots=[], interrupted_by='rank_exit',
                    provisional=False, attribution_status='inferred',
                    exit_witness_ranks=sorted(support),
                    global_exit_witness_ranks=sorted(mapping[p] for p in support),
                    observed_receivers=len(observed),
                    confirmation_basis='verified_exit_and_selective_receiver_wait',
                    evidence_scope='closed_stream_and_exchange_demand',
                    reason='unique absent participant exited with corroborated unfinished receives')

    def _admission_cut(self, comm, x, r, lost):
        """Only identify a missing submission, never claim a device wait.

        At close every other stream must independently cross the same native
        boundary. A process exit is not by itself a witness. Do not compare
        last stream counters (they can include Dense ops) or remote clocks.
        """
        prev = self._tracker(comm).predecessors.get(x.seq - 1)
        if not prev or len(prev['ends']) != x.n or prev['ends'][r] > lost['mono_ns']:
            return
        # A stream change removes the explicit link. A completed cut across
        # the entire group also orders the two submissions on a shared clock.
        linked = all(k == x.seq - 1 for k in x.probe.previous.values())
        exits, hosts = self.exits[comm], self.hosts[comm]
        if not linked and (any(hosts.get(p) != lost['host'] for p in x.starts)
                           or max(prev['ends'].values()) > min(x.starts.values())):
            return
        demand = local_demand = 0
        for peer, start in x.starts.items():
            end = exits.get(peer)
            local = hosts.get(peer) == lost['host']
            # Remote streams certify their own predecessor and successor.
            # Only peers on the dead rank's host certify relative exit order.
            if (not end or not end.get('host') or end['host'] != hosts.get(peer)
                    or end['mono_ns'] <= start or start < prev['starts'][peer]
                    or (local and end['mono_ns'] <= lost['mono_ns'])):
                return
            expected = x.rows[peer, r//112*112][2*(r%112)+1]
            if expected == UNKNOWN:
                return
            if expected:
                demand += 1
                local_demand += int(local)
        if local_demand < 2:
            return
        return dict(kind='H1', root_kind='H1', roots=[r], compute_roots=[],
                    communication_roots=[], attribution_status='inferred',
                    interrupted_by='rank_exit', provisional=False, coverage_ok=False,
                    process_exit_verified=True, predecessor_op_count=x.seq-1,
                    predecessor_local_end_verified=True, expected_receivers=demand,
                    predecessor_evidence=('same_stream' if linked else 'group_drained_on_same_host'),
                    evidence_scope='process_exit_and_exchange_admission',
                    confirmation_basis='verified_exit_and_unique_exchange_admission_gap',
                    reason='one process exited before local peers and alone missed the next submission; device wait unverified')

    def _exit_verdict(self, comm, x, *, final=False):
        """Join a verified death to exactly one interrupted exchange.

        A stream carries multiple ordinal spaces. Neither the last Dense
        ordinal nor socket EOF establishes which native exchange stopped.
        Require a contiguous native predecessor and a unique missing row.
        Separate receiver waits from a sealed gap in host submissions.
        """
        tail = getattr(self, '_interrupted_tail', None)
        if ((comm not in self.exits and not tail) or comm in self.invalid or comm in self.loss
                or x.op == 'GroupedP2P' or x.gaps or x.conflict or x.probe.bad_clock
                or x.mismatches or x.unknown or x.n < 2 or x.seq is None
                or len(x.starts) != x.n-1 or len(x.probe.previous) != x.n-1
                or len(x.rows) != (x.n-1)*((x.n+111)//112)):
            return
        missing = set(range(x.n)) - x.starts.keys()
        if len(missing) != 1:
            return
        r, = missing
        lost = self.exits.get(comm, {}).get(r)
        hosts = self.hosts.get(comm, {})
        mp = self.maps.get(comm, {})
        if len(mp) != x.n or len(set(mp.values())) != x.n:
            return
        partial = x.seq != 1 and x.seq-1 not in self._tracker(comm).predecessors
        admission_only = partial and self.partial_boundaries.get(comm) != (x.seq-1, r)
        if partial:
            if not lost or any(link != x.seq-1 for link in x.probe.previous.values()):
                return
            if admission_only:
                ordinal, starts = self.admitted.get(comm, (None, {}))
                if (not final or ordinal != x.seq-1 or starts[r] > lost['mono_ns']
                        or any(starts[p] > stamp for p, stamp in x.starts.items())):
                    return
        if lost is None:
            if tail and tail.get((comm, r)) == x.seq-1:
                return self._interrupted_exchange(comm, x, r, None)
            return
        if not lost.get('host') or hosts.get(r) != lost['host']:
            return
        # A transfer from an allegedly absent sender is a contradiction,
        # even if a different surviving receiver still shows a wait.
        for peer in x.starts:
            key = peer, 2*r+1
            if (key in x.probe.terminal or x.probe.rx_complete.get(peer, 0) & (1 << r)
                    or (key in x.probe.pending and x.probe.pending[key][0])):
                return
        witnesses = []
        for (peer, idx), (done, first, last, w0, w1) in x.probe.pending.items():
            if (idx != 2*r+1 or peer == r or (peer,idx) in x.probe.terminal
                    or hosts.get(peer) != lost['host'] or last <= lost['mono_ns']
                    or last <= first or w1 <= w0):
                continue
            base = r//112*112
            expected = x.rows[peer,base][2*(r-base)+1]
            if expected != UNKNOWN and done < expected:
                witnesses.append(peer)
        # Without verified predecessor transfers, queued successors alone
        # prove nothing. Independent consumers must actually be executing the
        # new receives, with increasing waits past the local producer's death.
        if admission_only and len(witnesses) < 2:
            return
        if witnesses:
            result = dict(kind='H1',roots=[r],compute_roots=[],communication_roots=[],
                          interrupted_by='rank_exit',provisional=False,
                          exit_witness_ranks=sorted(witnesses),
                          global_exit_witness_ranks=sorted(mp[p] for p in witnesses),
                          confirmation_basis='verified_process_exit_and_surviving_receivers',
                          reason='absent participant exited while peers still waited for its data',
                          evidence_scope='rank_liveness_and_peer_progress')
        else:
            result = self._interrupted_exchange(comm, x, r, lost, partial)
        if not result and final and not partial:
            result = self._admission_cut(comm, x, r, lost)
        if result and admission_only:
            result.update(attribution_status='inferred', root_kind='H1', coverage_ok=False,
                          predecessor_op_count=x.seq-1, predecessor_local_end_verified=False,
                          process_exit_verified=True,
                          predecessor_evidence='matching_submissions_and_same_stream_successors',
                          confirmation_basis='verified_exit_and_active_successor_receives',
                          reason='unique absent sender after matching submissions; independent receivers still waiting after exit')
        elif result and partial:
            result.update(attribution_status='inferred', root_kind='H1', coverage_ok=False,
                          predecessor_op_count=x.seq-1, predecessor_local_end_verified=False,
                          predecessor_evidence='all_survivor_transfers_and_same_stream_successors',
                          reason='first missing submission after peer-verified transfers; local predecessor end unverified')
        return result

    def poll(self):
        # Called only after a caught-up round. No decisions from fetch latency.
        for (comm,seq,local),x in self.pending.items():
            if local is not None or comm in self.loss or comm in self.invalid or (comm, seq, local) in self.ready:
                continue
            if x.reported:
                continue
            tracker = self._tracker(comm)
            owner = x
            if isinstance(x, Packed):
                if x.sealed:
                    continue
                if comm not in self.exits:
                    if hasattr(x, 'may_hang'):
                        if not x.may_hang(tracker.hang):
                            continue
                    elif not any(q[2]-q[1] >= tracker.hang for q in x.probe.pending.values()):
                        continue
                # Validate a point-in-time view. Polling a possible hang must
                # not permanently turn subsequent snapshots into per-edge
                # Python events. The owner keeps the FIFO and announcement set.
                x = owner.unpack(_Operation, _row)
            if comm in self.exits and self._exit_verdict(comm, x):
                self._result((comm,seq,local),x,'verified exit')
                owner.reported = True
                continue
            if not x.probe.pending:
                continue
            result = tracker.in_flight(x)
            if result:
                self._diagnosis(comm,x.n,dict(result,category='exchange',comm_hash=comm,
                    op_count=seq,op=x.op,exchange_status='pending',plan_coverage='pending',
                    evidence_scope='peer_progress'))


    def _result(self, key, x, why):
        comm, seq, local = key
        complete = x.complete_rows()
        verified = not x.conflict and comm not in self.invalid
        n = x.n
        if not verified:
            status = 'conflicting_identity'
        elif local is not None:
            status = 'candidate' if complete else 'incomplete'
        elif not complete:
            status = 'incomplete'
        elif x.mismatches:
            status = 'byte_mismatch'
        elif x.unknown:
            status = 'unknown_bytes'
        else:
            status = 'consistent'
        no_work = (complete and x.op == 'AllToAll' and not isinstance(x,Packed) and
                   all(not any(row) for row in x.rows.values()))
        target = 0 if no_work else 2*n*(n-1)
        scope = ('unavailable' if local is not None or not verified else
                 'incomplete' if x.gaps or x.directions != target else
                 'no_remote_work' if not target else 'remote_plans_observed')
        verdict = None
        evidence = 'unavailable'
        if (status == 'consistent' and scope == 'incomplete' and why == 'end of available evidence'
                and comm in self.exits and comm not in self.loss):
            self._remember_admission(comm, x)
            self._remember_partial(comm, x)
        if status == 'consistent' and scope == 'remote_plans_observed':
            evidence = x.probe.validate_final(x)
            if evidence not in ('complete','legacy'):
                scope = 'incomplete'
            elif evidence == 'complete' and comm not in self.loss:
                verdict = self._tracker(comm).finish(x)
        if (self.on_complete is not None and status == 'consistent'
                and scope == 'remote_plans_observed'):
            self.on_complete(x.op, n)
        if (status in ('candidate','consistent') and not self.include_normal and not verdict
                and scope != 'incomplete' and not x.probe.announced):
            return
        mismatch = status == 'byte_mismatch'
        row = dict(category='exchange', comm_hash=comm, op_count=seq, op=x.op,
                   kind='H2' if mismatch else 'undetermined', roots=[],
                   evidence_scope='native_declaration' if local is None else 'local_mesh',
                   exchange_status=status, plan_coverage=scope,
                   observed_directions=x.directions, expected_directions=target if local is None else None,
                   checked_edges=x.matched+x.mismatches, unknown_edges=x.unknown,
                   mismatch_count=x.mismatches if verified else None, reason=why)
        gap = getattr(x, 'first_unobserved', None)
        if gap is not None:
            mapping = self.maps.get(comm, {})
            mapped = (comm not in self.invalid and len(mapping) == n == len(set(mapping.values())))
            row['first_unobserved'] = dict(
                gap, global_rank=mapping.get(gap['rank']) if mapped else None)
            if why == 'exchange evidence reconciled':
                row['reason'] = 'missing peer observation'
        if x.probe.announced:
            # A live cut cannot know whether subsequent records will be
            # complete. Always close the cut explicitly, even if no final
            # root was proven. Closure does not upgrade a provisional root.
            row['earlier_provisional'] = sorted(x.probe.announced)
        if status == 'incomplete' and why != 'exchange evidence capacity exceeded':
            exit_proof = self._exit_verdict(comm, x, final=why == 'end of available evidence')
            if exit_proof:
                row.update(exit_proof)
                self._diagnosis(comm,n,row)
                return
        if evidence != 'unavailable':
            row['peer_coverage'] = evidence
        if verdict:
            row.update(verdict, evidence_scope='peer_progress')
            self._diagnosis(comm, n, row)
            return
        if local is not None:
            row.update(rank=local, unknown_directions=sum(v == UNKNOWN for a in x.rows.values() for v in a))
        if mismatch:
            mapping = self.maps.get(comm, {})
            unique = len(set(mapping.values())) == len(mapping)
            valid = unique and len(mapping) == n
            row.update(rank_scope='communicator',
                       rank_mapping_status='verified' if valid else 'unresolved' if unique else 'conflict',
                       global_roots=[] if valid else None,
                       mismatch_edges_omitted=x.mismatches-len(x.examples))
            row['mismatch_edges'] = [dict(src=i, dst=j, send_bytes=a, recv_bytes=b,
                                           global_src=mapping[i] if valid else None,
                                           global_dst=mapping[j] if valid else None)
                                     for i,j,a,b in x.examples]
            row['candidate_ranks'] = sorted(x.involved)
            row['global_candidate_ranks'] = ([mapping[r] for r in row['candidate_ranks']]
                                              if valid else None)
            # A vertex covering all contradictions is a conditional explanation.
            # Incomplete evidence cannot justify this reduction.
            if not x.unknown:
                row['single_rank_cover'] = sorted(x.cover)
                row['global_single_rank_cover'] = ([mapping[r] for r in row['single_rank_cover']]
                                                    if valid else None)
            row['reason'] = 'sender and receiver declared different byte counts'
            if comm not in self.loss:
                _attach_majority(x, row, mapping)
        self.emit(exchange_advice(row))

    def _expand(self, key, x):
        if hasattr(self,'router'):
            self.router.forget(x)
        self.packed_fallbacks += 1
        self.pending[key] = ordinary = x.unpack(_Operation, _row)
        self.cells += ordinary.cells - x.cells
        return ordinary

    def add_packed(self, lib, raw, header, kind, active=0):
        """Only the native wire validator may call this method."""
        comm, seq, r, n = f'{header[0]:016x}', header[1], header[6], header[7]
        if self.world.setdefault(comm,n) != n:
            self.invalid.add(comm)
        key = comm, seq, None
        if key in self.recent or key in self.ready:
            return
        x = self.pending.get(key)
        if x is None:
            x = self.pending[key] = Packed(seq, 'AllToAll' if header[-1]==1 else 'AllToAllv', n)
        if not isinstance(x, Packed):
            return self.add(decode_record(raw))
        self.packed_records += 1
        before = x.cells
        if kind in (5, 7):
            if not x.snapshot(raw, header, kind == 7, active):
                self._expand(key, x)
                return self.add(decode_record(raw))
            self.cells += x.cells - before
            self._bound()
            return
        ok = x.push(lib, raw, header, kind)
        self.cells += x.cells - before
        if not ok:
            self._advance(key, self._expand(key, x))
            return
        if x.sealed:
            self.packed_seals += 1
            self._reconcile(key)
        self._bound()

    def _advance(self, key, x):
        if x.finished():
            self._reconcile(key)
        elif x.complete_rows() and x.mismatches and not x.reported:
            self._result(key,x,'declarations available before completion')
            x.reported = True
        self._bound()

    def _bound(self):
        while self.cells > self.max_cells or len(self.pending) > self.max_ops:
            self._finish(next(iter(self.pending)), 'exchange evidence capacity exceeded')

    def _reconcile(self, key):
        # A completed successor can arrive before its predecessor seals.
        # Hold it only for an actual open predecessor of the same communicator.
        # Held evidence still counts towards both pending budgets.
        comm, seq, local = key
        if local is None and (comm, seq-1, None) in self.pending:
            self.ready.add(key)
            return
        self._finish(key, 'exchange evidence reconciled')

    def _finish(self, key, why):
        # Iterative drain also handles pressure eviction and close().
        while key in self.pending:
            self.ready.discard(key)
            self._retire(key, why)
            if key[2] is not None:
                return
            key = (key[0], key[1]+1, None)
            if key not in self.ready:
                return
            why = 'exchange evidence reconciled'

    def _retire(self, key, why):
        pending = self.pending[key]
        if isinstance(pending, Packed) and not pending.sealed:
            self._expand(key, pending)
        x = self.pending.pop(key)
        self.cells -= x.cells
        if not x.reported:
            self._result(key, x, why)
        self.recent[key] = None
        if len(self.recent) > self.max_ops:
            self.recent.popitem(last=False)

    def add(self, e):
        event = e['event']
        if event not in ('comm_init','comm_end','exchange','rank_stream_lost'):
            return
        comm, r, n = e['comm_hash'], e['rank'], e['world_size']
        if self.world.setdefault(comm,n) != n:
            self.invalid.add(comm)
        if event == 'comm_init':
            g = e.get('global_rank')
            if type(r) is not int or not 0 <= r < n:
                self.invalid.add(comm)
                return
            if e.get('host'):
                if self.hosts.setdefault(comm,{}).setdefault(r,e['host']) != e['host']:
                    self.invalid.add(comm)
            if g is not None:
                mp = self.maps.setdefault(comm, {})
                gw = e.get('global_world_size')
                if (type(g) is not int or type(gw) is not int or not 0 <= g < gw or n > gw
                        or self.global_world.setdefault(comm,gw) != gw or mp.setdefault(r,g) != g):
                    self.invalid.add(comm)
        elif event == 'rank_stream_lost':
            if (e.get('process_exited') is True and not e.get('partial_record')
                    and type(e.get('mono_ns')) is int and e['mono_ns'] > 0):
                self.exits.setdefault(comm,{}).setdefault(r,e)
        if event in ('comm_end','rank_stream_lost'):
            closed = self.ends.setdefault(comm, set())
            closed.add(r)
            if len(closed) == n and not getattr(self, "_ordered_replay", False):
                self.close(comm)
        elif event == 'exchange':
            if e['phase'] == 'source_loss':
                self.loss.add(comm)
                self.emit(dict(comm_hash=comm, category='exchange', rank=r, kind='undetermined',
                               roots=[], exchange_status='incomplete', plan_coverage='incomplete',
                               missing_records=e['missing_records'], reason='exchange telemetry overflow'))
                return
            row = _row(e)
            key = comm, e['op_count'], r if e['op']=='GroupedP2P' else None
            if key in self.recent or key in self.ready:
                return
            x = self.pending.get(key)
            if x is None:
                x = self.pending[key] = _Operation(n,e['op'])
            if isinstance(x, Packed):
                before = x.cells
                if e['phase']=='peer_snapshot' and x.observe_snapshot(e):
                    self.cells += x.cells - before
                    self._bound()
                    return
                x = self._expand(key, x)
            before = x.cells
            x.add(e, row)
            self.cells += x.cells-before
            self._advance(key, x)

    def close(self, comm=None):
        # Finalize by native ordinal, including when transport delivery
        # interleaves a successor with an unfinished preceding exchange.
        for key in sorted(self.pending, key=lambda k: k[1]):
            if comm is None or key[0] == comm:
                self._finish(key, 'end of available evidence')
        for c in list(self.world) if comm is None else [comm]:
            self.maps.pop(c,None)
            self.hosts.pop(c,None)
            self.exits.pop(c,None)
            self.ends.pop(c,None)
            self.world.pop(c,None)
            self.trackers.pop(c,None)
            self.partial_boundaries.pop(c,None)
            self.admitted.pop(c,None)
            self.loss.discard(c)
            self.global_world.pop(c,None)
            self.invalid.discard(c)
        for key in list(self.recent):
            if comm is None or key[0] == comm:
                del self.recent[key]



def _replay_key(e):
    # The native serial, grouped-local serial and loss counter never alias.
    if e['event'] == 'comm_init':
        return (e['comm_hash'], 0, 0, -1)
    if e['event'] == 'rank_stream_lost':
        return (e['comm_hash'], 1, 0, e['rank'])
    if e.get('phase') == 'source_loss':
        return (e['comm_hash'], 1, e['op_count'], e['rank'])
    local = e['rank'] if e['op'] == 'GroupedP2P' else -1
    return (e['comm_hash'], 2, e['op_count'], local)


def _reconcile_ordered(events, emit, include_normal, cfg=None, interrupted_tail=None):
    """Examine all fragments of a sealed operation before deciding.

    A file per rank naturally separates the first and last member by a
    whole training run. Only live ingestion should use arrival-order eviction.
    """
    book = ExchangeBook(emit, include_normal=include_normal, cfg=cfg)
    book._ordered_replay = True
    book._interrupted_tail = interrupted_tail
    for comm, records in groupby(events, key=lambda e: e['comm_hash']):
        for (_, kind, seq, local), batch in groupby(records, key=_replay_key):
            if kind != 2:
                for e in batch:
                    book.add(e)
                continue
            operation = None
            for e in batch:
                row = _row(e)
                if operation is None:
                    operation = _Operation(e['world_size'], e['op'])
                if book.world.setdefault(comm, e['world_size']) != e['world_size']:
                    book.invalid.add(comm)
                operation.add(e, row)
            key = comm, seq, None if local < 0 else local
            reason = ('exchange evidence reconciled' if operation.finished()
                      else 'end of available evidence')
            book._result(key, operation, reason)
        book.close(comm)


def replay(records, emit, *, include_normal=False, cfg=None, interrupted_ranks=None):
    """Use the caller's in-memory archive without copying any payloads."""
    selected = (e for e in records if e['event'] in ('comm_init', 'exchange', 'rank_stream_lost'))
    ordered = sorted(selected, key=_replay_key)
    tail = None
    if interrupted_ranks:
        # Peers can enqueue later exchanges before this one completes.
        # Require the first missing ordinal after this sender's own last
        # native exchange. A later row from that sender rules out a tail.
        tail = {(e['comm_hash'], e['rank']): e['op_count'] for e in ordered
                if e['event'] == 'exchange' and e['op'] in ('AllToAll', 'AllToAllv')
                and e['rank'] in interrupted_ranks}
    _reconcile_ordered(ordered, emit, include_normal, cfg, tail)


def _archive_order(events):
    """External sort for the streaming audit CLI. Never modify the trace."""
    import json
    import sqlite3
    from contextlib import closing

    # SQLite's private temporary database is removed on close. Sort only
    # registrations and exchanges, not the much larger Dense stream.
    with closing(sqlite3.connect('')) as db:
        db.execute('CREATE TABLE audit(c TEXT, k INTEGER, seq INTEGER, r INTEGER, data TEXT)')
        db.executemany('INSERT INTO audit VALUES (?,?,?,?,?)',
                       ((*_replay_key(e), json.dumps(e, separators=(',', ':')))
                        for e in events if e['event'] in ('comm_init', 'exchange', 'rank_stream_lost')))
        for (data,) in db.execute('SELECT data FROM audit ORDER BY c, k, seq, r'):
            yield json.loads(data)


def main():
    import argparse
    import json
    from pathlib import Path
    from ..tools.trace_storage import events, sources

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    args=parser.parse_args()
    ordered = _archive_order(events(sources(args.path)))
    _reconcile_ordered(ordered, lambda row: print(json.dumps(row), flush=True), True)


if __name__ == '__main__':
    main()
