#!/usr/bin/env python3
"""Format CCL-D diagnoses. Also usable standalone on existing analysis.jsonl."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, OrderedDict
from functools import lru_cache
from pathlib import Path

RANK_LISTS = ('roots', 'exit_witness_ranks', 'upstream_roots', 'overlap_ranks', 'observed_overlap_ranks', 'compute_roots', 'communication_roots', 'compute_candidates',
              'communication_candidates', 'candidate_ranks', 'single_rank_cover', 'missing_ranks', 'unknown_ranks', 'late_entry_ranks', 'confirmed_input_ranks', 'admission_unobserved_ranks', 'local_entry_outliers',
              'data_wait_observers', 'progress_tie')
ADVICE = ('root_kind', 'attributed_ops', 'attribution_at_op', 'global_observed_late_ranks', 'global_priority_ranks', 'attribution_status', 'rank_conclusion', 'priority_ranks')
HEAD = ('kind', 'global_roots', *ADVICE, 'roots', 'comm_hash', 'op_count', 'category',
        'parallel_domain', 'domain_source', 'domain_candidates', 'parallel_operation', 'operation_source',
        'sequence_members', 'sequence_status', 'observed_operation', 'rank_mapping_status', 'rank_scope', 'group', 'candidate_kind', 'rank', 'global_rank')
INTERMEDIATE = {'detected', 'group_candidate', 'skipped', 'resolved', 'overlapping_wait'}


def _reported_cover(row):
    """Some older reports kept only global IDs and an extract of the conflicting edges.
    Use the IDs already in the report only if *all* edges independently agree.
    This does not verify a communicator map or establish a root.
    """
    edges = row.get('mismatch_edges')
    mapped = row.get('global_single_rank_cover')
    if (not isinstance(mapped, list) or not isinstance(edges, list) or not edges
            or row.get('mismatch_count') != len(edges)
            or row.get('unknown_edges') or row.get('mismatch_edges_omitted')):
        return None
    names, cover = {}, None
    for e in edges:
        if (not isinstance(e, dict) or any(type(e.get(k)) != int or e[k] < 0
                                          for k in ('send_bytes', 'recv_bytes'))
                or e['send_bytes'] == e['recv_bytes']):
            return None
        pair = set()
        for end in ('src', 'dst'):
            local, global_id = e.get(end), e.get('global_' + end)
            if (not valid_rank(local) or not valid_rank(global_id)
                    or names.setdefault(local, global_id) != global_id):
                return None
            pair.add(local)
        cover = pair if cover is None else cover & pair
    ranks = sorted(cover)
    if (len(set(names.values())) == len(names) and all(map(valid_rank, mapped))
            and [names[r] for r in ranks] == mapped):
        return ranks


def _conflict_example(row, mapped):
    edges = row.get('mismatch_edges')
    if not isinstance(edges, list) or not edges or not isinstance(edges[0], dict):
        return ''
    e = edges[0]
    src, dst = e.get('src'), e.get('dst')
    sent, expected = e.get('send_bytes'), e.get('recv_bytes')
    if (not valid_rank(src) or not valid_rank(dst) or type(sent) != int
            or type(expected) != int or min(sent, expected) < 0 or sent == expected):
        return ''
    a, b = e.get('global_src'), e.get('global_dst')
    route = (f'全局 rank {a} → {b}' if mapped and valid_rank(a) and valid_rank(b)
             else f'组内 rank {src} → {dst}')
    check = (f'发送端 sendcounts[{dst}] 和接收端 recvcounts[{src}]（下标为组内编号）'
             if row.get('op') == 'AllToAllv' else '收发两端的单对端 count 和数据类型')
    return f'{route}，声明发送 {sent} B，预期接收 {expected} B。请核对{check}。'


def with_inferred_root(item):
    """Reporting only. Never feed these estimates back into the diagnostic graph."""
    row = dict(item)
    evidence = row.get('inference') or {}
    if (row.get('kind')!='H2' or row.get('category')!='exchange'
            or row.get('exchange_status')!='byte_mismatch'
            or row.get('roots') or row.get('global_roots')
            or row.get('rank_mapping_status')!='verified' or row.get('unknown_edges')
            or row.get('provisional') or not evidence):
        return row
    local,member=evidence['local'],evidence['member']
    if evidence.get('method')=='conflict_incidence':
        n, total = evidence['support'], evidence['total']
        if (n <= evidence['runner_up'] or 2*n <= total or _rank_pairs(row).get(local)!=member):
            return row
        row.update(roots=[local], global_roots=[member], attribution_status='inferred',
                   priority_ranks=[local], global_priority_ranks=[member],
                   rank_conclusion=f'{n}/{total} 对冲突指向全局 rank {member}（组内 rank {local}）。')
        return row
    candidates=row.get('single_rank_cover') or []
    mapped=row.get('global_single_rank_cover') or []
    if (len(candidates)!=len(mapped) or dict(zip(candidates,mapped)).get(local)!=member):
        return row
    if evidence['method']=='peer_total_majority':
        vote=evidence['votes'][0]
        axis='发送' if vote['axis']=='send' else '接收'
        basis=f"{vote['peer_count']}/{vote['compared']} 个对照成员的{axis}总量相同，只有一种修正符合多数。"
    elif evidence['method']=='single_common_endpoint':
        basis=f"{evidence['conflicts']} 条冲突共同指向该成员。"
    else:
        return row
    row.update(roots=[local], global_roots=[member], attribution_status='inferred',
               priority_ranks=[local], global_priority_ranks=[member],
               rank_conclusion=f'推定根因是全局 rank {member}（组内 rank {local}）。'+basis)
    return row


def exchange_advice(item):
    """Refresh the actionable answer only after checking the current rank map."""
    if (item.get('category') != 'exchange' or item.get('kind') != 'H2'
            or item.get('exchange_status') != 'byte_mismatch'):
        return item
    row = dict(item)
    if (row.get('attribution_status') == 'inferred' and row.get('roots')
            and row.get('rank_mapping_status') == 'verified' and row.get('global_roots')):
        return row
    for key in ('priority_ranks', 'global_priority_ranks', 'rank_conclusion', 'attribution_status'):
        row.pop(key, None)
    cover = row.get('single_rank_cover')
    mapped = row.get('global_single_rank_cover')
    identified = row.get('rank_mapping_status') == 'verified'
    if cover is None and not row.get('rank_mapping_status') and mapped is not None:
        cover = _reported_cover(row)
        identified = cover is not None
    row['priority_ranks'] = []
    row['global_priority_ranks'] = []
    if row.get('roots') or row.get('global_roots'):
        return row
    if cover is None or row.get('unknown_edges'):
        status = 'incomplete'
        text = '部分字节声明缺失。请先核对各端发送量与接收量，暂不能缩小排查范围。'
    elif len(cover) == 1:
        row['priority_ranks'] = list(cover)
        if (identified and isinstance(mapped, list)
                and len(mapped) == 1 and valid_rank(mapped[0])):
            row['global_priority_ranks'] = list(mapped)
            target = f'全局 rank {mapped[0]}（组内 rank {cover[0]}）'
        else:
            target = f'组内 rank {cover[0]}（全局编号待核实）'
        status = 'conditional_single_rank'
        count = row.get('mismatch_count')
        amount = f'{count} 条' if type(count) == int and count > 0 else '所有'
        text = (f'优先排查{target}。{amount}收发长度冲突都涉及该成员，且只有它满足这一条件。'
                '若仅一个成员配置有误，可定位到该成员。多端出错也可能产生相同现象。')
    elif cover:
        status = 'ambiguous_endpoints'
        row['priority_ranks'] = list(cover)
        if (identified and isinstance(mapped, list)
                and len(mapped) == len(cover) and all(valid_rank(r) for r in mapped)):
            row['global_priority_ranks'] = list(mapped)
            target = f'全局 rank {mapped}'
        else:
            target = f'组内 rank {cover}（全局编号待核实）'
        text = f'请同时核对{target}。冲突两端都可能填错，仅凭字节声明无法确定哪一端。'
    else:
        status = 'no_single_rank_explanation'
        text = '没有单个成员能解释全部冲突。请按冲突边逐对核对收发字节数。'
    if status in ('conditional_single_rank', 'ambiguous_endpoints'):
        text += _conflict_example(row, identified) or '请核对收发字节数。'
    row.update(attribution_status=status, rank_conclusion=text)
    return {**{k: row[k] for k in HEAD if k in row}, **row}


def valid_rank(value):
    return type(value) is int and 0 <= value < 2147483647



def _majority(ballots):
    """A witness has one ballot per role. An ambiguous ballot cannot break a tie."""
    by_source = {}
    for witness, choice in ballots:
        if not valid_rank(choice):
            continue
        if by_source.setdefault(witness, choice) != choice:
            by_source[witness] = None
    counts = Counter(c for c in by_source.values() if c is not None)
    if not counts:
        return
    rank, support = counts.most_common(1)[0]
    total = len(by_source)
    if support >= 2 and support * 2 > total:
        return dict(local=rank, support=support, total=total,
                    alternatives={str(k): v for k, v in counts.items() if k != rank},
                    split=total-sum(counts.values()))


def _decisions(row, kind):
    """One operation only. Do not pool compute and communication votes in S3."""
    votes = {'compute': [], 'communication': [], 'participant': []}
    comp, comm, rank = votes.values()
    if kind == 'H1':
        for target, peer in (row.get('admission_witnesses') or {}).items():
            if valid_rank(peer) and int(target) != peer:
                comp.append((('peer', peer), int(target)))
                if (row.get('verified_condition') == 'late_entry_timeout'
                        and int(target) in (row.get('late_entry_ranks') or [])):
                    comp.append((('late', int(target)), int(target)))
        for target, peers in (row.get('exit_witnesses') or {}).items():
            comp.extend((('peer', p), int(target)) for p in peers
                        if valid_rank(p) and p != int(target))
    if kind == 'H2':
        groups = row.get('operation_signature_groups') or []
        if len(groups) == 2 and not row.get('unknown_ranks') and not row.get('missing_ranks'):
            a, b = sorted((set(g['ranks']) for g in groups), key=len)
            if len(a) == 1 and a.isdisjoint(b):
                rank.extend((('signature', i), next(iter(a))) for i in b)
        # Each divergent link supports its two possible endpoints. A unique
        # strict majority must also beat the runner-up. Reversed pairs vote once.
        edges = row.get('mismatch_edges') or []
        if (edges and not row.get('unknown_edges') and not row.get('mismatch_edges_omitted')
                and len(edges) == row.get('mismatch_count')):
            links = {tuple(sorted((e['src'], e['dst']))) for e in edges
                     if e['src'] != e['dst'] and e['send_bytes'] != e['recv_bytes']}
            counts = Counter(i for link in links for i in link)
            if counts:
                (w, n), *rest = counts.most_common()
                if n >= 2 and 2*n > len(links) and (not rest or rest[0][1] < n):
                    yield 'participant', dict(local=w, support=n, total=len(links),
                          alternatives={str(k):v for k,v in rest}, split=0, basis='conflict_incidence')
                    return
    if kind == 'S1' and row.get('entry_check') == 'verified_local_entry':
        for peer, target in (row.get('entry_ballots') or {}).items():
            if int(peer) != target and target in (row.get('compute_candidates') or ()):
                comp.append((('peer', int(peer)), target))
    if kind in ('H1','S1','S3'):
        for target, proof in (row.get('receiver_ballots') or {}).items():
            peers=set(proof.get('receivers') or [])
            eligible=proof.get('positive_peers', 0)
            src=int(target)
            if (src in (row.get('candidate_ranks') or []) and src not in peers and
                    all(map(valid_rank, peers)) and proof.get('fresh_excess_ns', 0)>0 and
                    2 <= len(peers) <= eligible and 2*len(peers) > eligible):
                comp.extend((('peer', p), src) for p in peers)
        for target, proof in (row.get('matched_receivers') or {}).items():
            comp.extend((('peer', p), int(target)) for p in proof.get('receivers', ())
                        if valid_rank(p) and p != int(target))
    if kind in ('H3','S2','S3'):
        for channel, actor in (row.get('service_ballots') or {}).items():
            comm.append((('channel', int(channel)), actor))
        for e in row.get('stalled_edges') or ():
            if valid_rank(e.get('dst')) and e['dst'] != e.get('src'):
                comm.append((('peer', e['dst']), e['src']))
    if kind == 'H3':
        for c in row.get('progress_ballots') or row.get('comparisons') or ():
            if len(c.get('roots', ())) == 1 and c.get('group') is not None:
                comm.append((('progress', c['group'], c.get('channel_id')), c['roots'][0]))
    if kind in ('S1','S2','S3'):
        # The detector already resets supporting_ops when its evidence or
        # ownership changes. A sample window is NOT one additional vote.
        history = row.get('supporting_ops') or []
        if (row.get('evidence_scope') == 'local_admission_skew' or
                row.get('entry_check') == 'verified_local_entry' or
                row.get('method') == 'paired_ring_roles'):
            for role, ballot in (('compute', comp), ('communication', comm)):
                actors = row.get(role+'_roots') or row.get(role+'_candidates') or []
                if len(actors) == 1 and ((role=='compute' and kind!='S2')
                        or (role=='communication' and kind!='S1' and row.get('method')=='paired_ring_roles')):
                    ballot.extend((('operation', q), actors[0]) for q in history
                                  if type(q) is int and 0 < q <= row['op_count'])
    for role, ballot in votes.items():
        result = _majority(ballot)
        if result:
            yield role, result


def _rank_pairs(row):
    mapping = {}
    for k in RANK_LISTS:
        local, mapped = row.get(k), row.get('global_'+k)
        if not local or mapped is None:
            continue
        if not isinstance(mapped, list) or len(mapped) != len(local):
            return {}
        for a, b in zip(local, mapped):
            if not (valid_rank(a) and valid_rank(b)) or mapping.setdefault(a,b) != b:
                return {}
    for key in ('mismatch_edges', 'stalled_edges'):
        for e in row.get(key) or ():
            for side in ('src','dst'):
                a, b = e.get(side), e.get('global_'+side)
                if b is None:
                    continue
                if not (valid_rank(a) and valid_rank(b)) or mapping.setdefault(a,b) != b:
                    return {}
    return mapping if len(set(mapping.values())) == len(mapping) else {}


def _role_support(row):
    # Decide only how to report an existing detector nomination. Never feed a
    # reported rank back into baseline learning, alert timing or propagation.
    if (row.get('category') != 'slow' or row.get('roots') or row.get('global_roots')
            or row.get('compute_candidates') or row.get('service_ballots')
            or row.get('method') != 'paired_ring_roles'
            or row.get('max_overlap_ms') != 0 or row.get('local_entry_outliers')):
        return
    actors = row.get('communication_candidates') or []
    if len(actors) != 1 or not valid_rank(actors[0]):
        return
    actor = actors[0]
    if row.get('kind') == 'detected' and row.get('evidence_scope') == 'whole_call':
        # bounded_wait_deficits already requires equal work and inward
        # pressure from BOTH neighbors on each contributing channel.
        counts = row.get('wait_deficit_support') or {}
        total = (row.get('operation_profile') or {}).get('n_channels')
        support = counts.get(str(actor))
        if (len(counts) == 1 and type(total) is int and type(support) is int
                and 2 <= support <= total and 2 * support > total):
            return dict(local=actor, support=support, total=total, basis='bilateral_channels')
    if (row.get('kind') == 'undetermined' and row.get('evidence_scope') == 'release_relative'
            and row.get('admission_status') == 'bounded'
            and row.get('service_scope') == 'after_admission'):
        ops = row.get('service_supporting_ops') or []
        if (len(ops) >= 2 and ops == row.get('supporting_ops')
                and all(type(q) is int and q > 0 for q in ops)
                and ops == sorted(set(ops)) and ops[-1] == row.get('op_count')):
            return dict(local=actor, support=len(ops), total=len(ops), basis='post_admission_operations')


def _report_roots(item):
    """Emit majority roots after diagnosis. Never use them to explain another operation."""
    if (item.get('rank_mapping_status') != 'verified' or item.get('provisional')
            or item.get('category') == 'coverage_gap' or item.get('attribution_status') == 'inferred'):
        return item
    try:
        paired = _role_support(item)
    except (TypeError, AttributeError, ValueError):
        return item
    kind = item.get('kind')
    if paired:
        kind = 'S2'
    elif kind == 'resolved' and item.get('verified_condition') == 'late_entry_timeout':
        kind = item.get('confirmed_kind')
    elif (kind == 'undetermined' and item.get('service_basis')=='whole_group_direction'
            and item.get('method')=='ring_service_and_local_admission' and item.get('service_ballots')):
        kind='S2'
    elif (kind == 'undetermined' and item.get('candidate_kind')=='S1'
            and item.get('admission_series') and item.get('entry_scope')=='fresh_admission'
            and item.get('peer_coverage')=='complete' and item.get('exchange_status')=='consistent'
            and not item.get('roots') and not item.get('stalled_edges')):
        proof = item['admission_series']
        src = proof['rank']
        member = _rank_pairs(item).get(src)
        if member is None or item.get('candidate_ranks') != [src]:
            return item
        vote = dict(local=src, member=member, support=len(proof['receivers']),
                    total=proof['positive_peers'], basis='distinct_receivers_across_admissions')
        return dict(item, kind='S1', root_kind='S1', roots=[src], global_roots=[member],
                    compute_roots=[src], global_compute_roots=[member],
                    attribution_status='inferred', global_observed_late_ranks=[member],
                    inference=dict(method='repeated_admission_and_receiver_majority',
                                   roles=dict(compute=vote),
                                   before=dict(kind='undetermined', roots=[], global_roots=[])),
                    rank_conclusion=f'多次独立晚到，且多数接收方观测到对应等待，推定全局 rank {member} 晚到。')
    elif (kind == 'undetermined' and item.get('candidate_kind')=='S1'
            and item.get('entry_scope')=='fresh_admission' and item.get('receiver_ballots')
            and item.get('peer_coverage')=='complete' and item.get('exchange_status')=='consistent'):
        # A majority identifies the late participant. Only a separate,
        # unqueued local admission gap permits single-episode inference.
        votes = dict(_decisions(item, 'S1')).get('compute')
        if not votes:
            return item
        member = _rank_pairs(item).get(votes['local'])
        if member is None:
            return item
        src = votes['local']
        proof = item['receiver_ballots'].get(str(src), {})
        if (proof.get('isolated_after_drain') is True
                and item.get('candidate_ranks') == [src] and not item.get('roots')
                and not item.get('admission_bounds') and not item.get('stalled_edges')):
            return dict(item, kind='S1', root_kind='S1', roots=[src], global_roots=[member],
                        compute_roots=[src], global_compute_roots=[member],
                        attribution_status='inferred', global_observed_late_ranks=[member],
                        inference=dict(method='isolated_admission_and_receiver_majority',
                                       roles=dict(compute=dict(votes, member=member,
                                                              total=proof['positive_peers'])),
                                       before=dict(kind='undetermined', roots=[], global_roots=[])),
                        reason='isolated late admission after drain with receiver majority',
                        rank_conclusion=f'上轮已结束，多数接收方的等待与本次入场偏差一致，推定全局 rank {member} 晚到。')
        return dict(item, attribution_status='observed_late_only',
                    global_observed_late_ranks=[member],
                    rank_conclusion=f'全局 rank {member} 本次晚到，等待独立操作佐证。')
    elif kind == 'detected':
        kind = item.get('candidate_kind')
        if not kind and item.get('method') == 'paired_ring_roles':
            kind = 'S3' if item.get('compute_candidates') else 'S2'
    elif kind == 'rank_exit' and item.get('evidence_scope')=='process_exit_and_surviving_collective':
        kind = 'H1'
    if kind not in ('H1','H2','H3','S1','S2','S3'):
        return item
    if kind == 'H2' and item.get('category') == 'exchange':
        if item.get('exchange_status')!='byte_mismatch' or item.get('unknown_edges'):
            return item
        if item.get('inference'):
            selected = with_inferred_root(item)
            if selected.get('attribution_status')=='inferred':
                return dict(selected, root_kind=kind)
    # A prior verdict is not another vote. Keep it for audit when the
    # majority of distinct witnesses points to a different participant.
    fallback = item
    if (item.get('roots') and len(item['roots']) == 1 and item.get('global_roots')
            and item.get('kind') != kind):
        fallback = dict(item, root_kind=kind)
    try:
        decisions = {'communication': paired} if paired else dict(_decisions(item, kind))
        if not decisions:
            return fallback
        if item.get('service_ballots'):
            service = decisions.get('communication', {}).get('local')
            if service not in (item.get('communication_candidates') or ()) or service in (item.get('compute_candidates') or ()):
                return fallback
        mapping = _rank_pairs(item)
        if not mapping or any(x['local'] not in mapping for x in decisions.values()):
            return fallback
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return fallback
    row = dict(item)
    selected = set()
    for role in ('compute','communication','participant'):
        v = decisions.get(role)
        explicit = item.get(role+'_roots') or []
        if v is not None:
            v['member'] = mapping[v['local']]
            actors = [v['local']]
            if role!='participant':
                row[role+'_roots'] = actors
                row['global_'+role+'_roots'] = [v['member']]
        else:
            actors = explicit
        selected.update(actors)
    if kind == 'S3' and not (row.get('compute_roots') and row.get('communication_roots')):
        return fallback
    if (not selected or not selected.issubset(mapping)
            or (set(item.get('roots') or []) == selected and
                (kind != 'S3' or all(item.get(k) == row.get(k)
                                     for k in ('compute_roots', 'communication_roots'))))):
        return fallback
    roots = sorted(selected)
    members = [mapping[x] for x in roots]
    before = {k:item[k] for k in ('roots','global_roots','compute_roots','global_compute_roots',
                                   'communication_roots','global_communication_roots') if k in item}
    row.update(roots=roots, global_roots=members, root_kind=kind, attribution_status='inferred',
               priority_ranks=roots, global_priority_ranks=members,
               inference=dict(method='evidence_majority', roles=decisions, before=before),
               rank_conclusion='多数证据推定全局 rank '+', '.join(map(str, members))+'。')
    return row



def report_roots(item):
    """Expose supported occurrences without inventing earlier alerts or timestamps."""
    row = _report_roots(item)
    kind = row.get('root_kind', row.get('kind'))
    if (kind not in ('S1', 'S2') or row.get('provisional') or
            row.get('rank_mapping_status') != 'verified' or
            len(row.get('roots') or ()) != 1 or len(row.get('global_roots') or ()) != 1):
        return row
    op = row.get('op_count')
    if type(op) is not int:
        return row
    rank = row['roots'][0]
    if row.get('category') == 'exchange':
        proof = (row.get('matched_receivers') or {}).get(str(rank), {})
        prior = row.get('prior_receiver_vote') or {}
        if kind != 'S1':
            return row
        if proof.get('basis') == 'fresh_admission_and_receiver_contrast':
            ops = proof.get('operations')
        elif (prior.get('rank') == rank and row.get('compute_roots') == [rank]
              and row.get('entry_scope') == 'late_admission'
              and row.get('attribution_status') != 'inferred'):
            ops = [prior.get('op_count'), op]
        else:
            return row
    elif (kind == 'S1' and (row.get('entry_check') == 'verified_local_entry' or
                             row.get('evidence_scope') == 'local_admission_skew') and
          row.get('compute_roots') == [rank] and (
              not row.get('communication_candidates') or
              (row.get('entry_check') == 'verified_local_entry' and
               row.get('method') == 'ring_late_entry_set' and
               sorted(row['communication_candidates']) == [0, 1] and
               len(row.get('rate_scores') or {}) == 2))):
        ops = row.get('supporting_ops')
    elif (kind == 'S2' and row.get('method') == 'paired_ring_roles'
          and row.get('communication_roots') == [rank] and not row.get('compute_candidates')
          and not row.get('compute_roots')):
        ops = row.get('service_supporting_ops') or row.get('supporting_ops')
    else:
        return row
    # These lists come from the detector's identity-checked vote history.
    # Never fill gaps or assign a prior operation just because it is nearby.
    if (not isinstance(ops, (list,tuple)) or len(ops) < 2 or ops[-1] != op
            or any(type(q) is not int or q <= 0 for q in ops)
            or any(p >= q for p,q in zip(ops,ops[1:]))):
        return row
    return dict(row, attributed_ops=list(ops), attribution_at_op=op)

def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate mapping for {key}')
        result[key] = value
    return result


@lru_cache(maxsize=4)
def domain_map(path):
    """Load a job-local group description once, never in the training hot path."""
    data = json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique_pairs)
    world = data['world_size']
    if not valid_rank(world) or not world or not isinstance(data['groups'], list):
        raise ValueError('invalid domain map header')
    exact, layout = {}, {}
    for group in data['groups']:
        role, ranks = group['axis'], group['ranks']
        if (role not in ('TP', 'PP', 'DP', 'CP', 'EP', 'DP_CP', 'ETP', 'EDP')
                or not isinstance(ranks, list) or not ranks
                or not all(valid_rank(r) and r < world for r in ranks)
                or len(set(ranks)) != len(ranks)):
            raise ValueError('invalid domain map membership')
        comm = group.get('comm_hash')
        sp = group.get('sp_ops', [])
        if not isinstance(sp, list) or (sp and (not comm or role != 'TP'
                or any(type(n) is not int or n <= 0 for n in sp))):
            raise ValueError('SP requires operation ordinals on a named TP communicator')
        if comm is not None:
            if not isinstance(comm, str) or not comm or comm in exact:
                raise ValueError('duplicate or invalid communicator binding')
            exact[comm] = (role, tuple(ranks), frozenset(sp))
        else:
            layout.setdefault(frozenset(ranks), set()).add(role)
    return world, exact, layout


def parallel_domain(item, comm, mapping, world):
    """Topology is not model semantics. Use only externally bound identities."""
    path = os.environ.get('CCLD_DOMAIN_MAP')
    axis = str(item.get('axis', '')).upper()
    fields = dict(parallel_domain='unknown', domain_source='unregistered')
    axes = ('TP', 'PP', 'DP', 'CP', 'EP', 'DP_CP', 'ETP', 'EDP')
    if axis in axes:
        fields.update(parallel_domain=axis, domain_source='registered_axis')
    if item.get('rank_mapping_status') == 'conflict' and not mapping:
        return dict(parallel_domain='unknown', domain_source='conflict')
    if not path or not mapping:
        return fields
    try:
        expected, exact, layouts = domain_map(path)
    except (OSError, ValueError, KeyError, TypeError):
        return dict(parallel_domain='unknown', domain_source='invalid_map')
    conflict = dict(parallel_domain='unknown', domain_source='conflict')
    if world is not None and expected != world:
        return conflict
    members = tuple(mapping[r] for r in range(len(mapping)))
    if comm in exact:
        role, ranks, sp = exact[comm]
        if members != ranks or (axis in axes and axis != role):
            return conflict
        fields.update(parallel_domain=role, domain_source='communicator_map')
        profile = item.get('operation_profile')
        if not isinstance(profile, dict):
            profile = {}
        op = str(profile.get('op', item.get('op', ''))).lower().replace('_', '')
        if type(item.get('op_count')) is int and item['op_count'] in sp and op in ('allgather', 'reducescatter'):
            fields['parallel_operation'] = 'SP'
        return fields
    possible = layouts.get(frozenset(members), set())
    if axis in axes:
        return fields if not possible or axis in possible else conflict
    if len(possible) == 1 and world == expected:
        return dict(parallel_domain=next(iter(possible)), domain_source='member_layout')
    if possible:
        fields.update(domain_source='ambiguous' if len(possible) > 1 else 'world_unverified',
                      domain_candidates=sorted(possible))
    return fields


class RankMaps:
    """One training job. Resolve only complete, injective communicator maps."""
    def __init__(self, path=None):
        self.sequence = OrderedDict()
        self.size, self.world, self.members, self.conflicts = {}, {}, {}, set()
        if path:
            data = json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique_pairs)
            if not isinstance(data, dict):
                raise ValueError('rank map must be an object keyed by comm_hash')
            for comm, ranks in data.items():
                if (not comm or not isinstance(ranks, list) or not ranks or
                        not all(map(valid_rank, ranks)) or len(ranks) != len(set(ranks))):
                    raise ValueError(f'invalid or duplicate global ranks for {comm}')
                self.members[comm] = dict(enumerate(ranks))
                self.size[comm] = len(ranks)

    def observe_sequence(self, event, limit=None):
        """Keep a bounded bitmap in live mode. Offline evidence shares the input lifetime."""
        if (event.get('event') != 'entered' or event.get('_sequence_scope') != 'SP'
                or event.get('op') not in ('AllGather','ReduceScatter')):
            return
        c, seq = str(event['comm_hash']), event['op_count']
        n, rank = event['world_size'], event['rank']
        if not (type(seq) is int and seq > 0 and valid_rank(rank)
                and type(n) is int and 1 < n <= 2**20 and rank < n):
            return
        key = c, seq
        table = getattr(self, 'sequence', None)
        if table is None:
            self.sequence = table = OrderedDict()
        info = (event['op'].lower(), n)
        sig, mask = table.get(key, (info, 0))
        # Conflicting or duplicate entries invalidate just this operation.
        bit = 1 << rank
        table[key] = (sig, -1 if sig != info or mask & bit else mask | bit)
        if limit is not None and len(table) > limit:
            table.popitem(last=False)

    def sequence_label(self, row, c, mapping):
        """A group's layout alone cannot tell SP and TP apart."""
        proof = getattr(self, 'sequence', {}).get((c, row.get('op_count')))
        if not proof or not mapping:
            return
        (kind, n), mask = proof
        profile = row.get('operation_profile') or {}
        actual = str(profile.get('op', row.get('op', ''))).lower().replace('_','')
        if (n != len(mapping) or mask < 0 or (actual and actual != kind)
                or row.get('parallel_domain') not in ('TP', 'unknown')
                or row.get('domain_source') in ('conflict', 'invalid_map')
                or ('domain_candidates' in row and 'TP' not in row['domain_candidates'])):
            row.pop('parallel_operation', None)
            row['sequence_status'] = 'conflict'
            return
        if mask == (1 << n) - 1:
            row.update(parallel_domain='TP', parallel_operation='SP',
                       operation_source='megatron_scope', sequence_members=n)
            if row.get('domain_source') in ('unregistered', 'ambiguous', 'world_unverified'):
                row['domain_source'] = 'megatron_scope'
                row.pop('domain_candidates', None)
        elif row.get('kind') == 'H1':
            # Never ascribe an unsubmitted call to a missing participant.
            row.update(sequence_status='partial', observed_operation='SP',
                       sequence_members=bin(mask).count('1'))

    def observe(self, e):
        c = str(e['comm_hash'])
        n = e['world_size']
        if self.size.setdefault(c, n) != n:
            self.conflicts.add(c)
        if e.get('event') != 'comm_init' or 'global_rank' not in e:
            return
        g, w, r = e['global_rank'], e.get('global_world_size'), e['rank']
        if (not valid_rank(g) or not valid_rank(r) or r >= n or
                (w is not None and (type(w) is not int or w < n or g >= w or w > 2147483647 or
                                    self.world.setdefault(c, w) != w))):
            self.conflicts.add(c)
            return
        if self.members.setdefault(c, {}).setdefault(r, g) != g:
            self.conflicts.add(c)

    def resolve(self, c):
        m = self.members.get(c, {})
        if (c in self.conflicts or len(set(m.values())) != len(m) or
                (c in self.world and any(g >= self.world[c] for g in m.values()))):
            return 'conflict', None
        if not m or len(m) != self.size.get(c):
            return 'unresolved', None
        return 'verified', m

    def enrich(self, item):
        return exchange_advice(self._enrich(item))

    def _enrich(self, item):
        if (item.get('rank_scope', 'communicator') != 'communicator' or 'comm_hash' not in item
                or not any(k in item for k in RANK_LISTS + ('rank',))):
            return item
        c = str(item['comm_hash'])
        if c not in self.size and item.get('rank_scope') == 'communicator' and item.get(
                'rank_mapping_status') in ('verified', 'conflict', 'unresolved'):
            # Formatting already enriched results must not erase the recorded identity.
            if 'parallel_domain' not in item:
                item = dict(item, **parallel_domain(item, c, None, None))
            return {**{k: item[k] for k in HEAD if k in item}, **item}
        if (c not in self.size and 'rank_mapping_status' not in item
                and 'single_rank_cover' not in item and item.get('global_single_rank_cover') is not None
                and item.get('category') == 'exchange' and item.get('kind') == 'H2'
                and item.get('exchange_status') == 'byte_mismatch'):
            return item
        status, mapping = self.resolve(c)
        fields = {k: item[k] for k in RANK_LISTS if k in item}
        if any(not isinstance(rs, list) for rs in fields.values()):
            raise ValueError('expected rank lists in communicator result')
        if 'rank' in item and item['rank'] is not None:
            fields['rank'] = [item['rank']]
        if mapping and (item.get('rank_mapping_status') == 'conflict'
                        or any(not valid_rank(r) or r not in mapping for rs in fields.values() for r in rs)
                        or (item.get('group') == 'ring' and item.get('rate_scores')
                            and set(map(str, mapping)) != set(map(str, item['rate_scores'])))):
            status, mapping = 'conflict', None
        if mapping and item.get('rank_mapping_status') == 'verified':
            for k, rs in fields.items():
                old = item.get('global_' + k)
                if old is not None and [mapping[r] for r in rs] != ([old] if k == 'rank' else old):
                    status, mapping = 'conflict', None
                    break
        row = dict(item, rank_scope='communicator', rank_mapping_status=status)
        for name in ('domain_candidates', 'parallel_operation', 'operation_source',
                     'sequence_members', 'sequence_status', 'observed_operation'):
            row.pop(name, None)
        row.update(parallel_domain(row, c, mapping, self.world.get(c)))
        self.sequence_label(row, c, mapping)
        if row.get('channel_witnesses'):
            row['channel_witnesses'] = [
                dict(w, global_rank=mapping.get(w['rank']) if mapping and valid_rank(w.get('rank')) else None)
                for w in row['channel_witnesses']]
        if row.get('stalled_edges'):
            row['stalled_edges'] = [dict(edge,
                    global_src=mapping.get(edge['src']) if mapping else None,
                    global_dst=mapping.get(edge['dst']) if mapping else None)
                    for edge in row['stalled_edges']]
        if row.get('mismatch_edges'):
            row['mismatch_edges'] = [dict(edge,
                    global_src=mapping[edge['src']] if mapping else None,
                    global_dst=mapping[edge['dst']] if mapping else None)
                    for edge in row['mismatch_edges']]
        for key, ranks in fields.items():
            value = [mapping[r] for r in ranks] if mapping else None
            row['global_' + key] = value[0] if key == 'rank' and value else value
        return {**{k: row[k] for k in HEAD if k in row}, **row}


def compact(row):
    header = {k: row[k] for k in HEAD if k in row}
    op = (row.get('operation_profile') or {}).get('op')
    if op:
        header['op'] = op
    if row.get('category') == 'exchange':
        for k in ('exchange_status', 'op', 'plan_coverage', 'peer_coverage', 'stalled_edges',
                  'upstream_op_count', 'upstream_roots', 'global_upstream_roots', 'chain', 'chain_truncated', 'mismatch_edges', 'mismatch_count',
                  'mismatch_edges_omitted', 'inference', 'single_rank_cover', 'global_single_rank_cover', 'missing_records', 'first_unobserved',
                  'interrupted_by', 'exit_witness_ranks', 'global_exit_witness_ranks'):
            if k in row:
                header[k] = row[k]
    for k in ('inference', 'reason', 'baseline_warning', 'entry_check', 'evidence_scope', 'method', 'provisional', 'confirmation_basis', 'input_origin', 'input_boundary', 'service_status',
              'verified_condition', 'confirmed_kind', 'confirmed_at_op', 'corroborates_op', 'confirmed_prior_ops',
              'entry_scope', 'service_scope', 'service_confirmed', 'admission_status',
              'admission_proof', 'detection_scope', 'predecessor_op_count',
              'predecessor_local_end_verified', 'predecessor_evidence',
              'observed_receivers', 'active_receivers', 'isolated_receivers', 'expected_receivers',
              'process_exit_verified', 'recovered_prefix', 'missing_status_nodes', 'unsealed_nodes'):
        if k in row:
            header[k] = row[k]
    for k in ('compute_candidates', 'candidate_ranks', 'missing_ranks', 'unknown_ranks',
              'compute_roots', 'communication_roots', 'communication_candidates', 'late_entry_ranks', 'confirmed_input_ranks', 'local_entry_outliers'):
        if not row.get(k) or row[k] == row.get('roots'):
            continue
        if k == 'communication_candidates' and row.get('kind') == 'S1':
            continue
        header[k] = row[k]
        if row.get('global_' + k) is not None:
            header['global_' + k] = row['global_' + k]
    return header


def dumps(item):
    return json.dumps(item, ensure_ascii=False, separators=(',', ':'))


def add_output_arguments(parser):
    parser.add_argument('--rank-map', type=Path, help='JSON {comm_hash: [global rank in communicator order, ...]}')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--summary-only', action='store_true', help='compact JSONL, omit intermediate decisions')
    mode.add_argument('--report', action='store_true', help='text report, first line is the result, then nonrepeated evidence')
    mode.add_argument('--group-summary', action='store_true', help='one JSON line per communicator, operation signature and kind')


def format_rows(rows, maps, args):
    groups = {}
    for original in rows:
        row = report_roots(maps.enrich(original))
        if ((args.summary_only or args.group_summary) and original.get('kind') in INTERMEDIATE and not row.get('root_kind')
                and not (args.summary_only and original.get('verified_condition'))):
            continue
        if args.group_summary:
            profile = row.get('operation_profile')
            exchange_op = row.get('op') if row.get('category') == 'exchange' else None
            key = (row.get('comm_hash'), row.get('category'), row.get('kind'), row.get('group'),
                   json.dumps(profile, sort_keys=True), row.get('rank_mapping_status'),
                   bool(row.get('provisional')), exchange_op, row.get('parallel_domain'),
                   row.get('domain_source'), row.get('parallel_operation'), tuple(row.get('domain_candidates', ())),
                   row.get('attribution_status'), row.get('root_kind'),
                   tuple(row.get('global_observed_late_ranks') or ()),
                   tuple(row.get('priority_ranks') or ()),
                   tuple(row.get('global_priority_ranks') or ()))
            header, counts = groups.setdefault(key, (
                {k: row[k] for k in HEAD if k in row and k not in
                 ('global_roots', 'roots', 'op_count', 'rank', 'global_rank',
                  'candidate_kind', 'attributed_ops', 'attribution_at_op')}, Counter()))
            if row.get('provisional'):
                header['provisional'] = True
            if exchange_op:
                header['op'] = exchange_op
            if profile:
                header['operation_profile'] = profile
            counts[tuple(row.get('roots', ())), tuple(row.get('global_roots') or ())] += 1
        elif args.report:
            first = {k: v for k, v in compact(row).items()
                     if k in ('kind', 'global_roots', *ADVICE, 'roots', 'comm_hash', 'op_count', 'op',
                              'rank_mapping_status', 'candidate_kind', 'category', 'provisional',
                              'confirmed_at_op', 'confirmed_kind', 'verified_condition')}
            detail = {k: v for k, v in row.items() if k not in first}
            if 'op' in first and row.get('operation_profile'):
                detail['operation_profile'] = {k: v for k, v in row['operation_profile'].items() if k != 'op'}
            for k in ('compute_roots', 'communication_roots', 'missing_ranks'):
                if not row.get(k) or row[k] == row.get('roots'):
                    detail.pop(k, None)
                    detail.pop('global_' + k, None)
            yield ' '.join(f'{k}={dumps(v)}' for k, v in first.items())
            for k, v in detail.items():
                if v is not None and v != [] and v != {}:
                    yield f'  {k}={dumps(v)}'
        else:
            yield dumps(compact(row) if args.summary_only else row)
    for header, counts in groups.values():
        header['records'] = sum(counts.values())
        # A histogram of per-record sets, never their union as a new diagnosis.
        header['root_sets'] = [dict(global_roots=list(g) if header.get('rank_mapping_status') == 'verified' else None,
                                    roots=list(r), records=n) for (r, g), n in counts.most_common()]
        yield dumps(header)


def read_rows(path):
    with path.open(encoding='utf-8') as src:
        for i, line in enumerate(src, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or 'category' not in row or 'event' in row:
                raise ValueError(f'{path}:{i}: expected analyzer output, not a telemetry stream')
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis', type=Path)
    add_output_arguments(parser)
    args = parser.parse_args()
    try:
        maps = RankMaps(args.rank_map)
        for line in format_rows(read_rows(args.analysis), maps, args):
            print(line)
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
