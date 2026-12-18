"""Preserve simultaneous late-admission alternatives on a single global rank.

A later local entry orders observations, never substitutes for a wait edge.
Neither host clocks on different machines nor injection labels enter this index.
"""
from collections import OrderedDict


class RankEvidence:
    def __init__(self, emit, capacity=4096, ttl_ns=30_000_000_000):
        self.pending = OrderedDict()
        self.capacity, self.ttl_ns, self.emit = capacity, ttl_ns, emit

    def notice(self, item, now):
        if item.get('scope') != 'host_pre_enqueue_late' or item.get('presentation') == 'downstream':
            return
        if item['event']=='boundary_evidence' and item.get('axis')=='cp':
            rank=item['rank']
            endpoints=item.get('endpoint',())
            if item.get('cp_operation')=='SendRecv' and len(endpoints)==2 and rank in endpoints:
                src,dst=endpoints
                direction,other=('send',dst) if rank==src else ('recv',src)
                endpoint=(item['comm_hash'],direction,other,item['op_count'])
            elif item.get('cp_operation')=='AllGather':
                endpoint=(item['comm_hash'],item['op_count'])
            else:
                return
        elif item['event'] == 'pp_root':
            rank = item['source_rank']
            endpoint = (item['comm'], item['direction'], item['peer'], item['ordinal'])
        elif item['event'] == 'classification' and len(item.get('ranks', [])) == 1:
            rank = item['ranks'][0]
            endpoint = (item['comm'], item['op'])
        else:
            return
        slot = self.pending.setdefault(rank, dict(since=now, endpoints={}, seen={}))
        if endpoint in slot['endpoints']:
            return
        slot['endpoints'][endpoint] = item['axis']
        if len(slot['endpoints']) > 64:
            self.finish(rank, 'rank_evidence_fan_in')
        elif len(slot['endpoints']) > 1 and len(set(slot['endpoints'].values())) > 1:
            self.report(rank, 'domain_ambiguous')
        if len(self.pending) > self.capacity:
            self.finish(next(iter(self.pending)), 'rank_evidence_capacity')

    def entry(self, row, members):
        rank = members[row['rank']]
        slot = self.pending.get(rank)
        if not slot:
            return
        if row.get('native_p2p'):
            key = (row['comm_hash'], row['op'].lower(), members[row['peer']], row['peer_ordinal'])
        else:
            key = (row['comm_hash'], row['op_count'])
        if key in slot['endpoints']:
            slot['seen'].setdefault(key, row['mono_ns'])

    def report(self, rank, reason):
        slot = self.pending[rank]
        axes = slot['endpoints']
        seen = slot['seen']
        fields = dict(event='rank_evidence', kind=reason, rank=rank, roots=[],
                      candidates=[dict(axis=axis, key=list(k)) for k, axis in axes.items()],
                      comm=None, op=None)
        if reason == 'rank_local_order':
            first = min(seen.values())
            leaders = [k for k,v in seen.items() if v == first]
            fields['offsets_ns'] = [seen[k] - first for k in axes]
            fields['first_observed_axis'] = axes[leaders[0]] if len(leaders)==1 else None
            fields['basis'] = 'same_rank_admissions_only'
        self.emit(fields)

    def finish(self, rank, reason):
        slot = self.pending[rank]
        if len(set(slot['endpoints'].values())) > 1 or reason.startswith('rank_evidence_'):
            self.report(rank, reason)
        del self.pending[rank]

    def poll(self, now, gaps, drain=False):
        for rank, slot in list(self.pending.items()):
            if any(k[0] in gaps for k in slot['endpoints']):
                self.finish(rank, 'incomplete_domain')
            elif len(slot['seen']) == len(slot['endpoints']):
                self.finish(rank, 'rank_local_order')
            elif drain or now - slot['since'] >= self.ttl_ns:
                self.finish(rank, 'unresolved_domain')


class RankView:
    """An advisory, reversible operator view. Never feeds the evidence graph.

    The DP comparability contract is explicit. Equal op numbers alone are
    meaningless for unregistered schedules. Concurrent alerts stay distinct.
    """
    def __init__(self, emit, aligned_dp=False, settle_ns=120_000_000, limit=4096):
        self.emit = emit
        self.aligned_dp, self.settle_ns, self.limit = aligned_dp, settle_ns, limit
        self.dp = OrderedDict()
        self.agreements = OrderedDict()

    def send(self, kind, now, ranks, **details):
        self.emit(dict(event='operator_view', kind=kind, comm=None, op=None,
                       observed_ns=now, roots=[], ranks=list(ranks), **details))

    def accept(self, row, first_op, now):
        event = row['event']
        if event == 'classification' and row.get('reason') == 'multiple_missing_upstream_unresolved':
            candidates = row.get('candidate_global_ranks', ())
            if len(candidates) > 1 and not row.get('roots') and not row.get('ranks'):
                self.send('absence_snapshot', now, [], axis=row['axis'], comm_hash=row['comm_hash'],
                          op_count=row['op_count'], candidate_kind='H1', evidence_scope='local_absence',
                          candidate_global_ranks=list(candidates), advisory=True)
            return
        if event == 'rank_evidence':
            endpoints = [r for r in row['candidates'] if r['axis'] in ('pp','tp')]
            if {r['axis'] for r in endpoints} != {'pp','tp'}:
                return
            key = row['rank'], tuple(endpoints[0]['key'])
            if row['kind'] == 'domain_ambiguous' and key not in self.agreements:
                self.agreements[key] = None
                self.send('same_rank_late', now, [row['rank']], candidates=endpoints,
                          domain='unresolved', basis='concurrent_admission_evidence')
                if len(self.agreements) > self.limit:
                    self.agreements.popitem(last=False)
            elif row['kind'] in ('incomplete_domain','rank_evidence_fan_in','rank_evidence_capacity'):
                self.send('agreement_withdrawn', now, [row['rank']], candidates=endpoints)
            return
        if (not self.aligned_dp or event != 'classification' or row.get('axis') != 'dp'
                or not row.get('scope') or row.get('presentation') == 'downstream'):
            return
        comm = row['comm']
        relative = row['op'] - first_op[comm]
        slot = self.dp.setdefault(relative, dict(start=now, members={}, sent=None))
        self.dp.move_to_end(relative)
        members = slot['members']
        previous = members.get(comm)
        scope = row['scope']
        ranks = row.get('ranks', ())
        precise = scope in ('host_pre_enqueue_late','compute_input_pending') and len(ranks) == 1
        if previous is None or precise:
            members[comm] = (tuple(ranks), scope, precise)
        if slot['sent'] and (len(members) != 1 or members[comm][0] != slot['sent']):
            self.send('dp_withdrawn', now, slot['sent'], relative=relative)
            slot['sent'] = None
        if len(self.dp) > self.limit:
            old, removed = self.dp.popitem(last=False)
            self.send('dp_history_capacity', now, [], relative=old)

    def poll(self, now, gaps, final=False):
        for relative, slot in list(self.dp.items()):
            members = slot['members']
            invalid = bool(gaps.intersection(members))
            if invalid and slot['sent']:
                self.send('dp_withdrawn', now, slot['sent'], relative=relative)
                slot['sent'] = None
            elapsed = now - slot['start']
            if len(members) == 1 and not invalid and not slot['sent'] and elapsed >= self.settle_ns:
                c, (ranks, scope, precise) = next(iter(members.items()))
                if precise:
                    self.send('isolated_dp', now, ranks, relative=relative, comm_hash=c, scope=scope)
                    slot['sent'] = ranks
            if final or elapsed >= 30_000_000_000:
                if not slot['sent']:
                    self.send('dp_unresolved', now, [], relative=relative,
                              candidates=[dict(comm=c, ranks=list(r), scope=s)
                                          for c,(r,s,_) in members.items()])
                del self.dp[relative]
