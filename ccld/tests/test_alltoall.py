import copy
import unittest

from ccld.analyzer.alltoall import ExchangeBook
from ccld.analyzer.ccld_analyze import analyze, Config
from ccld.analyzer.live import LiveAnalysis
from ccld.tools.decode_ccld_binary import Event, decode_record


def row(rank, n=3, base=0, op='AllToAllv', seq=1):
    return dict(event='exchange', op=op, comm_hash='a', op_count=seq,
                rank=rank, world_size=n, mono_ns=17, start_mono_ns=17,
                phase='declared', peer_base=base, pairs=[
                    [rank+2*j, j+2*rank] for j in range(base, min(base+112,n))])


def review(inputs, **limits):
    out = []
    b = ExchangeBook(out.append, include_normal=True, **limits)
    for e in inputs:
        b.add(e)
    b.close()
    return out


class ExchangeTests(unittest.TestCase):
    def test_exchange_keeps_every_participant_independent_of_sample_limit(self):
        n = 16
        rows = [dict(row(i, n, op='AllToAll'),pairs=[[260,260] if i==9 else [256,256]]*n)
                for i in range(n)]
        regs = [dict(event='comm_init',comm_hash='a',world_size=n,rank=i,
                     global_rank=(i+5)%n,global_world_size=n) for i in range(n)]
        one, = review(regs+rows)
        two, = review(regs+rows[::-1])
        self.assertEqual(one['mismatch_count'],30)
        self.assertEqual(one['candidate_ranks'], list(range(n)))
        self.assertEqual(one['global_candidate_ranks'], [(i+5)%n for i in range(n)])
        self.assertEqual(one['roots'],[])
        self.assertEqual(one['single_rank_cover'],[9])
        self.assertEqual(one['global_single_rank_cover'],[14])
        self.assertEqual(one['global_priority_ranks'],[14])
        self.assertEqual(one['global_roots'],[])
        self.assertEqual(one['attribution_status'],'conditional_single_rank')
        self.assertIn('全局 rank 14',one['rank_conclusion'])
        self.assertEqual(one['mismatch_edges_omitted'],14)
        self.assertEqual(len(one['mismatch_edges']),16)
        self.assertEqual(one,two)

    def test_single_rank_cover_is_conditional_and_never_a_root(self):
        rows = [row(i,n=4) for i in range(4)]
        rows[0]['pairs'][2][0]+=1
        a, = review(rows)
        self.assertEqual(a['single_rank_cover'],[0,2])
        self.assertEqual(a['global_priority_ranks'],[])
        self.assertEqual(a['roots'],[])
        rows[3]['pairs'][1][0]+=1
        b, = review(rows)
        self.assertEqual(b['single_rank_cover'],[])
        self.assertEqual(b['candidate_ranks'],[0,1,2,3])
        rows[1]['pairs'][1][1]=None
        c, = review(rows)
        self.assertNotIn('single_rank_cover',c)

    def test_exchange_output_modes_and_external_map(self):
        import json
        from types import SimpleNamespace
        from ccld.analyzer.results import RankMaps,format_rows
        src = [row(i) for i in range(3)]
        src[0]['pairs'][1][0]+=1
        src[0]['pairs'][2][0]+=1
        hit, = review(src)
        maps = RankMaps()
        for i in range(3):
            maps.observe(dict(event='comm_init',comm_hash='a',world_size=3,rank=i,
                              global_rank=i+10,global_world_size=16))
        def output(flag,rows):
            args=SimpleNamespace(summary_only=flag=='summary',report=flag=='text',group_summary=flag=='group')
            return list(format_rows(rows,maps,args))
        self.assertTrue(output('text',[hit])[0].startswith('kind='))
        compact=json.loads(output('summary',[hit])[0])
        self.assertEqual(hit['global_priority_ranks'],[])
        self.assertEqual(compact['global_priority_ranks'],[10])
        self.assertIsNone(hit['global_roots'])
        self.assertEqual(compact['global_roots'], [10])
        self.assertEqual(compact['roots'], [0])
        self.assertEqual(compact['attribution_status'], 'inferred')
        self.assertIn('全局 rank 10',output('text',[hit])[0])
        self.assertEqual(json.loads(output('group',[hit])[0])['global_priority_ranks'],[10])
        self.assertEqual(compact['global_single_rank_cover'],[10])
        self.assertEqual(compact['global_candidate_ranks'],[10,11,12])
        groups=output('group',[hit,dict(hit,op='AllToAll')])
        self.assertEqual(len(groups),2)
        self.assertEqual({json.loads(s)['op'] for s in groups},{'AllToAll','AllToAllv'})


    def test_old_report_can_recover_a_hint_without_promoting_identity(self):
        from ccld.analyzer.results import RankMaps
        edges = [dict(src=0,dst=i,global_src=16,global_dst=i+16,
                      send_bytes=31,recv_bytes=33) for i in (1,2)]
        extract = dict(category='exchange',op='AllToAllv',kind='H2',comm_hash='c',
                       exchange_status='byte_mismatch',roots=[],global_roots=[],
                       global_single_rank_cover=[16],mismatch_count=2,mismatch_edges=edges)
        enrich = RankMaps().enrich
        r = enrich(extract)
        self.assertEqual(r['global_priority_ranks'], [16])
        self.assertEqual(r['global_roots'], [])
        self.assertNotEqual(r.get('rank_mapping_status'), 'verified')
        for text in ('全局 rank 16', '31 B', '33 B', 'sendcounts[1]', 'recvcounts[0]'):
            self.assertIn(text, r['rank_conclusion'])
        for patch in (dict(mismatch_edges=edges[:1]),dict(mismatch_count=3),
                      dict(global_single_rank_cover=[17]),dict(rank_mapping_status='conflict'),
                      dict(mismatch_edges=[edges[0],dict(edges[1],global_src=27)]),
                      dict(unknown_edges=1),dict(mismatch_edges_omitted=1)):
            self.assertEqual(enrich(dict(extract, **patch))['global_priority_ranks'], [])
        both = enrich(dict(extract, mismatch_edges=edges[:1], mismatch_count=1,
                           global_single_rank_cover=[16,17]))
        self.assertEqual(both['global_priority_ranks'],[16,17])
        self.assertEqual(both['attribution_status'],'ambiguous_endpoints')
        self.assertEqual(both['roots'],[])

    def test_block_permutations(self):
        events = [row(i,113,b) for i in range(113) for b in (0,112)]
        for inputs in (events, events[::-1]):
            x, = review(inputs)
            self.assertEqual((x['exchange_status'],x['checked_edges']),('consistent',113**2))
            self.assertEqual(x['plan_coverage'],'incomplete')
        self.assertEqual(review(events[:-1])[0]['exchange_status'],'incomplete')

    def test_balanced_permutation_and_online(self):
        events = [row(i) for i in range(3)]
        events[0]['pairs'][1][0],events[0]['pairs'][2][0] = 4,2
        out = []
        online = LiveAnalysis(Config(),out.append)
        for e in events:
            online.add(e)
        offline = analyze(events,Config())
        self.assertEqual(out,offline)
        self.assertFalse(online.comms)
        self.assertEqual(out[0]['kind'],'H2')
        self.assertEqual(out[0]['mismatch_count'],2)
        self.assertEqual(out[0]['roots'],[])
        self.assertIsNone(out[0]['mismatch_edges'][0]['global_src'])

    def test_no_join_across_groups(self):
        a,b,c = [row(i) for i in range(3)]
        c['comm_hash']='b'
        self.assertTrue(all(x['exchange_status']=='incomplete' for x in review([a,b,c])))
        self.assertFalse(any(x['kind']=='H2' for x in review([a,b,c],max_ops=1)))

    def test_no_blaming_absent_or_unknown(self):
        events=[row(i) for i in range(3)]
        events[0]['pairs'][1][0]=None
        self.assertEqual(review(events)[0]['exchange_status'],'unknown_bytes')
        events[0]['pairs'][1][0]=0
        self.assertEqual(review(events)[0]['exchange_status'],'byte_mismatch')
        self.assertNotEqual(review(events[:2])[0]['kind'],'H2')

    def test_mixed_identity_and_duplicate(self):
        a,b,c = [row(i) for i in range(3)]
        self.assertEqual(review([a,a,b,c])[0]['checked_edges'],9)
        bad = copy.deepcopy(a)
        bad['pairs'][1][0]=99
        self.assertEqual(review([a,b,bad,c])[0]['exchange_status'],'conflicting_identity')
        self.assertEqual(review([a,b,dict(c,op='AllToAll')])[0]['exchange_status'],'conflicting_identity')

    def test_group_is_local_only(self):
        events=[row(i,op='GroupedP2P') for i in range(3)]
        events[0]['pairs'][1][0]=111
        got=review(events)
        self.assertEqual([x['exchange_status'] for x in got],['candidate']*3)
        self.assertEqual(analyze(events,Config()),[])

    def test_repeated_plan_does_not_fill_another_direction(self):
        events=[row(i) for i in range(3)]
        e=dict(events[0],phase='plan_seen',mask=12)
        x,=review([e,e]+events)
        self.assertEqual(x['observed_directions'],2)
        self.assertEqual(x['plan_coverage'],'incomplete')
        with self.assertRaises(ValueError):
            review([dict(e,mask=1)])

    def test_oversize_and_corrupt_fragment(self):
        e=Event(magic=0x444C4343,version=1,type=15,reserved=0x31413241,mode=2,
                seq=1,nowNs=10,startNs=10,nranks=8,frameGroups=1,frameChannels=8)
        self.assertEqual(decode_record(bytes(e))['pairs'],[[0,0]]*8)
        for k,v in [('reserved',0),('frameChannels',7),('seq',2**63),('mode',5)]:
            bad=Event.from_buffer_copy(bytes(e))
            setattr(bad,k,v)
            with self.assertRaises(ValueError):
                decode_record(bytes(bad))

    def test_capacity_is_a_gap(self):
        got=review([row(0),row(1),row(2)],max_cells=1)
        self.assertEqual(got[0]['exchange_status'],'incomplete')
        self.assertFalse(got[0]['roots'])


    def test_drop_signal_cannot_advance_dense(self):
        e=Event(magic=0x444C4343,version=1,type=15,reserved=0x31413241,mode=4,
                seq=5,nowNs=10,startNs=10,nranks=8,frameGroups=4,count=3)
        rows = []
        live = LiveAnalysis(Config(),rows.append)
        live.add(decode_record(bytes(e)))
        self.assertEqual(rows[0]['missing_records'],3)
        self.assertNotIn('op_count',rows[0])
        self.assertFalse(live.comms)

class SealedExchangeTests(unittest.TestCase):
    def test_rank_major_replay_beyond_live_window(self):
        # A full rank file is read before the next one. An ordinal need not
        # fit inside the 4096-operation live frontier to survive replay.
        events = [row(r, n=2, seq=s) for r in range(2) for s in range(1,4099)]
        events[0]['pairs'][1][0] += 1
        hits = analyze(events, Config())
        self.assertEqual(len(hits), 4098)
        self.assertTrue(all(r['exchange_status'] in ('consistent','byte_mismatch') for r in hits))
        self.assertEqual([(r['op_count'],r['mismatch_count']) for r in hits if r['kind']=='H2'], [(1,1)])

    def test_sealed_order_check_all_evidence(self):
        from ccld.analyzer.alltoall import replay, _archive_order, _reconcile_ordered
        events = [row(i,n=2) for i in range(2)]
        events += [dict(e, phase='plan_seen', mask=(3 if e['rank'] else 12)) for e in events]
        events += [dict(event='comm_init',comm_hash='a',world_size=2,rank=i,
                        global_rank=1-i,global_world_size=2) for i in range(2)]
        events[0]['pairs'][1][0] += 1
        out = []
        replay(events, out.append)
        via_cli = []
        _reconcile_ordered(_archive_order(reversed(events)), via_cli.append, True)
        self.assertEqual(out, via_cli)
        self.assertEqual(out[0]['global_candidate_ranks'], [1,0])
        self.assertEqual(out[0]['plan_coverage'], 'remote_plans_observed')
        # A contradictory late duplicate invalidates a closed archive.
        events.append(row(0,n=2))
        bad, = analyze(events, Config())
        self.assertEqual(bad['exchange_status'], 'conflicting_identity')
        self.assertFalse(bad['roots'])

    def test_online_counts_only_verified_native_rank_completions(self):
        out = []
        live = LiveAnalysis(Config(), out.append)
        events = [row(i, n=2) for i in range(2)]
        for e in events:
            live.add(e)
        self.assertFalse(live.completed)
        for r in (0,0,1,1):
            live.add(dict(events[r], phase='plan_seen', mask=3 if r else 12))
        self.assertEqual(live.completed, {'AllToAllv': 2})
        self.assertIsNotNone(live.first_complete_ns)
        self.assertFalse(out)
