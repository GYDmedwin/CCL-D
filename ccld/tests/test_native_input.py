"""Single-call attribution needs input-phase evidence independent of elapsed time."""
from dataclasses import replace
import struct
import unittest

from ccld.analyzer.ccld_analyze import SlowWindows
from ccld.tests.test_mixed_episode import CFG, HOSTS, MS, group
from ccld.tests.test_split_adversarial import Bounds
from ccld.tools.decode_ccld_binary import Event, decode_record

def evidence(delay, mode, cfg=CFG, drop=False, *, service=3, change=None):
    rows=[]
    t=SlowWindows('a',replace(cfg,single_operation_proof=True),rows.append)
    for op in range(1,8):
        start=10*op
        d=delay if op==7 else 0
        states,ss=group(op,start,start+d+(service if d else 4),delay=d,sender=None)
        if d:states[2]['channels'][0]['first_data_wait_observed_mono_ns']=(start+1)*MS
        for r,e in states.items():
            if r==4 and drop and op==5:continue
            t0=e['start_mono_ns']
            wait=(d*MS if r==1 else 0)
            release=t0-50000-(wait if mode!='pre' else 0)
            e['_input_scope']=(t0-100000-wait,release,10000+(wait if mode=='cpu' else 0),1,t0)
        if change:
            change(op,states)
        t.add(op,states,len(states),HOSTS,ss,Bounds())
    t.flush()
    return rows


class Attribution(unittest.TestCase):
    def test_matched_elapsed(self):
        # 11 ms total is below the whole-call screen of 4*4 ms.
        cpu, = evidence(8,'cpu')
        wait, = evidence(8,'pre')
        paused, = evidence(8,'sleep')
        self.assertEqual((cpu['kind'],cpu['roots'],cpu['input_origin']), ('S1',[1],'active_thread'))
        self.assertEqual((wait['kind'],wait['roots'],wait['late_entry_ranks']),('undetermined',[],[1]))
        self.assertEqual((paused['roots'],paused['input_origin']),([], 'unresolved'))
        self.assertGreater(cpu['active_thread_lower_ms'],cpu['post_release_limit_ms'])
        self.assertEqual(wait['input_origin'],'predecessor_wait')
        for row in (wait,paused,cpu):
            self.assertAlmostEqual(row['input_sync_overlap_ms']+row['input_residual_ms'],row['input_wait_lower_ms'])
            self.assertLessEqual(row['active_thread_lower_ms'],row['input_residual_ms'])

    def test_missing_and_custom_policy(self):
        for rows in (evidence(8,'cpu',drop=True), evidence(8,'cpu',replace(CFG,slow_threshold=200)),
                     evidence(8,'sleep'),evidence(8,'pre'),evidence(20,'pre')):
            self.assertFalse([r for r in rows if r.get('roots')],rows)

    def test_input_component_is_not_an_exclusive_root(self):
        from ccld.analyzer.results import RankMaps
        # A separate service delay prevents a whole-call confirmation.
        row, = evidence(8, 'cpu', service=5)
        self.assertEqual((row['confirmed_input_ranks'],row['service_status']), ([1], 'unresolved'))
        self.assertFalse(row['roots'])
        rank_map = RankMaps()
        for r in range(8):
            rank_map.observe(dict(event='comm_init', comm_hash='a', world_size=8,
                                  rank=r, global_rank=2*r+1, global_world_size=16))
        mapped = rank_map.enrich(row)
        self.assertEqual(mapped['global_confirmed_input_ranks'], [3])
        self.assertFalse(mapped['global_roots'])

    def test_activity_outside_the_wait_does_not_count(self):
        def earlier(op,states):
            if op == 7:
                e = states[1]
                start = e['start_mono_ns']
                e['_input_scope'] = (start-30*MS, start-25*MS, 8*MS, 2, start)
        row, = evidence(8, 'cpu', change=earlier)
        self.assertEqual(row['active_thread_lower_ms'],0)
        self.assertFalse(row['roots'])

    def test_counter_without_edge_or_consumed_after_call(self):
        for issue in ('edge','wrong_start','impossible_cpu','partial','terminal'):
            def invalidate(op,states):
                if op != 7:
                    return
                if issue == 'edge':
                    del states[2]['channels'][0]['first_data_wait_observed_mono_ns']
                elif issue == 'partial':
                    del states[5]['_input_scope']
                elif issue == 'terminal':
                    states[2]['_terminal_conflict'] = True
                else:
                    v = list(states[1]['_input_scope'])
                    if issue == 'wrong_start':
                        v[-1] -= 1
                    else:
                        v[2] = v[-1] - v[1] + 1
                    states[1]['_input_scope'] = tuple(v)
            with self.subTest(issue=issue):
                self.assertFalse([r for r in evidence(8,'cpu',change=invalidate) if r.get('roots')])


    def test_active_prefix_and_unexplained_remainder(self):
        # 3 ms of real execution cannot explain 8 ms of supply deficit.
        def mixed(op,states):
            if op == 7:
                e = states[1]
                b, r, _, a, t = e['_input_scope']
                e['_input_scope'] = b, r, 3*MS, a, t
        row, = evidence(8,'cpu',change=mixed)
        self.assertFalse(row['roots'])
        self.assertEqual(row['input_origin'], 'unresolved')

    def test_unobserved_before_sync_entry(self):
        def unknown(op,states):
            if op == 7:
                e = states[1]
                _, r, c, a, t = e['_input_scope']
                e['_input_scope'] = t-2*MS, r, c, a, t
        row, = evidence(8,'pre',change=unknown)
        self.assertFalse(row['roots'])
        self.assertEqual(row['input_origin'], 'sync_overlap')
        self.assertGreater(row['input_residual_ms'], row['post_release_limit_ms'])

    def test_inline_marker(self):
        event = Event(magic=0x444c4343,version=1,type=2,hash=11,seq=5,rank=4,nranks=8,
                      op=b'AllReduce',nowNs=82)
        raw = bytes(event)
        self.assertEqual(len(raw),2088)
        self.assertNotIn('_input_scope',decode_record(raw))
        def join(*args):
            return decode_record(raw[:232]+struct.pack('<8s7Q',b'hipInV1',*args)+raw[296:])
        for kind in (1,2,3):
            self.assertEqual(join(40,65,10,kind,5,11,82)['_input_scope'],(40,65,10,kind,82))
        for idx, bad in enumerate((66,83,18,9,8,12,81)):
            fields = [40,65,10,1,5,11,82]
            fields[idx] = bad
            self.assertNotIn('_input_scope',join(*fields))
        event.op=b'AllGather'
        raw=bytes(event)
        self.assertNotIn('_input_scope',join(40,65,10,1,5,11,82))

    def test_node_coverage_denominator(self):
        from ccld.tools.live_transport import NodeBuffer
        node = NodeBuffer(4)
        e = Event(type=2, op=b'AllReduce')
        b = bytes(e)
        node.observe_input(b)
        for api in (1,2,3,99):
            node.observe_input(b[:232] + struct.pack('<8s7Q',b'hipInV1',40,65,10,api,5,11,82) + b[296:])
        e.op=b'AllGather'
        node.observe_input(bytes(e))
        self.assertEqual(dict(node.host_input),
                         dict(rank_entries=5,tagged=3,device=1,stream=1,event=1))

    def test_unmarked_supplier_has_no_proven_origin(self):
        def remove(op,states):
            for e in states.values():
                e.pop('_input_scope', None)
        rows=evidence(20,'cpu',change=remove)
        self.assertTrue(rows)
        self.assertTrue(all(x.get('input_origin') == 'unobserved'
                            and x['late_entry_ranks']==[1] for x in rows), rows)
