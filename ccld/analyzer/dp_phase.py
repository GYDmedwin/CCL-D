"""Optional post-completion DP diagnosis. A local late entrant is not a source."""
from collections import OrderedDict

MS = 1_000_000


def positive(n):
    return type(n) is int and n > 0


class DpPhaseView:
    """Join a verified one-item enqueue interval to a directional Ring result.

    Times inside a rank are compared only with clocks from the same host.
    The coordinator clock is used only to expire stored records. No result
    feeds the live source graph. The parent verdict owns its revision ID.
    """

    def __init__(self, policy, hosts, emit):
        self.policy, self.hosts, self.emit = policy, hosts, emit
        self.admission, self.primary = OrderedDict(), OrderedDict()

    def _put(self, table, key, value, now):
        table[key] = now, value
        table.move_to_end(key)
        while len(table) > self.policy.limit or now - next(iter(table.values()))[0] > self.policy.ttl:
            table.popitem(last=False)

    def fence(self, row, now):
        c, n, rank = row.get('comm_hash'), row.get('op_count'), row.get('global_rank')
        if (row.get('event') != 'input_fence' or row.get('coalesced') is not True
                or type(row.get('batch_index')) is not int or row['batch_index'] != 0 or not positive(row.get('batch_size')) or row['batch_size'] != 1
                or not positive(row.get('batch_gen')) or not positive(row.get('call_id'))
                or not positive(n) or type(rank) is not int or rank < 0
                or not self.policy._active(c, 'dp', rank)
                or len(self.policy.groups[c][1]) != 2):
            return
        begin, end, entry = (row.get(k) for k in ('enqueue_started_ns','enqueue_returned_ns','entry_ns'))
        if not (all(map(positive, (begin,end,entry))) and begin + MS <= end <= entry):
            return
        key = (c,n,rank)
        proof = (begin,end,entry,row['call_id'],row['batch_gen'])
        if key in self.admission and self.admission[key][1] != proof:
            proof = None
        self._put(self.admission, key, proof, now)
        for uid, (expiry, record) in list(self.policy.pending.items()):
            if record['target'] == (c,n) and now <= expiry:
                if not proof:
                    self._withdraw(record, uid, now, 'conflicting_fence')
                elif not record['links']:
                    self._decide(record, uid, now)

    def _withdraw(self, record, uid, now, reason):
        if record.pop('phase_issued', False):
            self.emit(dict(event='dp_phase_withdrawn', parent_verdict_id=uid, reason=reason,
                           observed_ns=now, roots=[], root_space='global'))

    def observe(self, item, now):
        event = item.get('event')
        if event == 'source_decision' and item.get('axis') == 'dp':
            dst = item.get('comm_hash'), item.get('op_count')
            rank = item.get('rank')
            roots = item.get('roots')
            if (not positive(dst[1]) or type(rank) is not int
                    or not self.policy._active(dst[0], 'dp', rank)):
                return
            if item.get('phase')=='in_flight' and item.get('kind')=='S3':
                comp = item.get('compute_roots')
                if (not item.get('supersedes') or not isinstance(comp,list) or len(comp)!=1
                        or type(comp[0]) is not int or not self.policy._active(dst[0],'dp',comp[0])
                        or item.get('communication_roots')!=[rank] or roots!=sorted(set(comp+[rank]))):
                    return
            elif roots!=[rank]:
                return
            self._put(self.primary, dst, True, now)
            for uid, (_, record) in self.policy.pending.items():
                if record['target'] == dst:
                    self._withdraw(record, uid, now, 'live_source')
        elif event in ('coverage_gap', 'rank_stream_lost'):
            for uid, (_, record) in self.policy.pending.items():
                if record['target'][0] in self.policy.invalid:
                    self._withdraw(record, uid, now, 'coverage_gap')
        elif event in ('ring_verdict', 'ring_downstream_attached', 'ring_attachment_withdrawn'):
            uid = item.get('supersedes',item.get('verdict_id'))
            entry = self.policy.pending.get(uid)
            if entry:
                record = entry[1]
                if record['links']:
                    self._withdraw(record, uid, now, 'upstream_link')
                else:
                    self._decide(record, uid, now)

    def _decide(self, record, uid, now):
        row = record['original']
        c, n = record['target']
        kind = row['kind']
        if (record.get('phase_issued') or kind not in ('S1','S2','S3')
                or row.get('root_space') != 'communicator' or not positive(n)
                or not self.policy._active(c, 'dp') or (c,n) in self.primary):
            return
        members = self.policy.groups[c][1]
        hosts = self.hosts.get(c, {})
        times = row.get('pair_entry_ns', ())
        if (len(members) != 2 or len(times) != 2 or not all(map(positive, times))
                or not isinstance(hosts.get(0), str) or not hosts.get(0) or hosts[0] != hosts.get(1)
                or list(members) != row.get('members')):
            return
        comp, comm = row.get('compute_roots',[]), row.get('communication_roots',[])
        if (len(comp) != int(kind in ('S1','S3')) or len(comm) != int(kind in ('S2','S3'))
                or any(type(r) is not int or r not in (0,1) for r in comp+comm)
                or row.get('roots') != sorted(set(comp+comm))):
            return
        if comm and (row.get('method') not in ('pair_send_before_peer','pair_post_entry_wait')
                     or not positive(row.get('pair_confirmations')) or row['pair_confirmations'] < 2):
            return
        evidence = {}
        if comp:
            late = comp[0]
            since, proof = self.admission.get((c,n,members[late]),(0,None))
            if not proof or now - since > self.policy.ttl:
                return
            begin, end, entry, serial, gen = proof
            prior = times[1-late]
            overlap = end - max(prior,begin)
            if entry != times[late] or prior >= entry or overlap < MS or 4*overlap < 3*(entry-prior):
                return
            evidence = dict(enqueue_overlap_ns=overlap, entry_skew_ns=entry-prior,
                            batch_gen=gen, call_id=serial)
        record['phase_issued'] = True
        self.emit(dict(event='dp_phase_decision', axis='dp', kind=kind, phase='post_completion',
                       parent_verdict_id=uid, observed_ns=now, comm_hash=c, op_count=n,
                       root_space='global', roots=sorted(members[i] for i in row['roots']),
                       compute_roots=[members[i] for i in comp],
                       communication_roots=[members[i] for i in comm],
                       method=row.get('method') if comm else 'bound_enqueue_interval',
                       **evidence))
