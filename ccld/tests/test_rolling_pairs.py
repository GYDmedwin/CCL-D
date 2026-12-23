"""Watch must preserve admissions, source identity and uncertainty."""
from types import SimpleNamespace
import unittest

from ccld.analyzer.ccld_analyze import Config, analyze
from ccld.analyzer.live import LiveAnalysis
from ccld.analyzer.rolling_pairs import WaitChains
from ccld.tests.test_pair_admission import event, CFG

MS = 1_000_000


class Admissions(unittest.TestCase):
    def test_larger_queued_suffix_does_not_erase_the_origin(self):
        data = [dict(event='comm_init', rank=r, global_rank=r, host='h', op_count=0,
                     mono_ns=0, comm_hash='a', world_size=2) for r in range(2)]
        for n in range(1, 12):
            t = n*100
            if n in (8, 10):
                # Genuine peer wait followed by a larger raw skew. The next
                # entrant was only two ms behind the previous completion.
                t -= 100
                data.extend([event(n, 0, t+1, t+33), event(n, 1, t+33, t+34)])
            else:
                gap = 30 if n in (7, 9) else 0
                data.extend([event(n, 0, t, t+gap+1), event(n, 1, t+gap, t+gap+1)])
        rows = [r for r in analyze(data, CFG) if r.get('kind') == 'S1']
        self.assertEqual([(r['op_count'], r['supporting_ops']) for r in rows], [(9, [7, 9])])


class PairWatch(unittest.TestCase):
    def setUp(self):
        self.rows = []
        self.engine = LiveAnalysis(Config(baseline_rounds=2, repeats=2, hang_s=.5), self.rows.append)
        self.engine.rolling_pairs = True
        for r in (0, 1):
            self.send('comm_init', r, 0, 0, global_rank=r+4, global_world_size=8, host='a')
        self.c = self.engine.comms['a']
        self.c.rolling_owners = {0: 0, 1: 0}

    def send(self, kind, r, n, t, **fields):
        self.engine.add(dict(event=kind, comm_hash='a', rank=r, world_size=2, op_count=n,
                             mono_ns=t * MS, **fields))

    def endpoint(self, q, r, t, end, src=0, count=128):
        f = dict(native_p2p=True, peer=1-r, peer_ordinal=q, op='Send' if r==src else 'Recv',
                 count=count, datatype='float16')
        n = (1 << 63) + 10*q + r + 2*src
        self.send('entered', r, n, t, **f)
        if end:
            self.send('complete', r, n, end, start_mono_ns=t*MS, **f)

    def traffic(self, shift=0, skew=40):
        # A full stream can land before the peer's first block.
        for r in (1, 0):
            for q in range(1, 6):
                t = q*100 + shift*r
                d = 1 if q < 4 else skew
                self.endpoint(q, r, t+(0 if r else d), t+d+1)
                self.endpoint(q, r, t+60+r, t+62, src=1)

    def test_reverse_direction_is_independent(self):
        self.traffic()
        self.assertEqual([r['kind'] for r in self.rows], ['detected', 'S1'])
        r = self.rows[-1]
        self.assertEqual((r['send_local'],r['global_roots'],r['attributed_pair_ordinals']), (0,[4],[4,5]))
        self.assertNotEqual(*r['endpoint_ops'].values())

    def test_clocks_need_evidence(self):
        self.c.rank_hosts[1] = 'b'
        self.c.rolling_owners[1] = 1
        self.traffic(90_000)
        self.assertEqual({r['kind'] for r in self.rows}, {'clock_unavailable'})

    def test_offset_bounds(self):
        self.c.rank_hosts[1] = 'b'
        self.c.rolling_owners[1] = 1
        self.c.clocks = SimpleNamespace(offset=lambda h, *_: (-90_000*MS,)*2 if h == 'b' else (0, 0))
        self.traffic(90_000)
        self.assertEqual(self.rows[-1]['global_roots'], [4])
        self.assertEqual(self.rows[-1]['entry_gap_ms'], 40)

    def test_disjoint_clocks_and_wide_uncertainty_do_not_vote(self):
        self.c.rank_hosts[1] = 'b'
        self.c.rolling_owners[1] = 1
        self.c.clocks = SimpleNamespace(offset=lambda *args: (-50*MS, 50*MS))
        self.traffic()
        self.assertFalse(self.rows)

    def test_mismatch_and_duplicate_do_not_vote(self):
        self.endpoint(1, 0, 2, 4)
        self.endpoint(1, 1, 1, 4, count=1)
        self.traffic()
        self.assertEqual([r['category'] for r in self.rows], ['coverage_gap'])

    def test_exit_requires_independent_observer(self):
        self.traffic()
        self.rows.clear()
        self.endpoint(6, 1, 610, None)
        self.send('rank_stream_lost', 0, 0, 710, process_exited=True, host='a')
        self.engine.evaluate()
        self.assertFalse(any(r.get('pair_ordinal') for r in self.rows))
        self.send('heartbeat', 1, 0, 730)
        self.engine.evaluate()
        self.engine.evaluate()
        self.assertEqual([r['global_roots'] for r in self.rows if r.get('pair_ordinal')], [[4]])

    def test_pending_is_provisional_until_observed(self):
        self.traffic()
        self.rows.clear()
        self.endpoint(6, 1, 610, None)
        self.send('heartbeat', 1, 0, 1300)
        self.engine.evaluate(False)
        self.assertFalse(self.rows)
        self.engine.evaluate()
        self.engine.evaluate()
        self.assertEqual(len(self.rows), 1)
        self.assertTrue(self.rows[0]['provisional'])
        self.assertFalse(self.rows[0]['roots'])


class Chains(unittest.TestCase):
    def add(self, book, role, first, last, actor, other, node=0):
        book.observe(dict(comm_hash=role, op_count=2, parallel_domain=role, rank_mapping_status='verified',
                          global_roots=[actor], _wait=dict(start=first, end=last, release=last+1,
                          host='h', node=node, members=[actor,other])))

    def test_out_of_order_rebuild_and_reentry(self):
        b = WaitChains()
        self.add(b, 'DP', 50, 160, 7, 3)
        self.add(b, 'PP', 12, 120, 3, 7)
        self.add(b, 'TP', 20, 100, 3, 2)
        row, = b.decisions()
        self.assertEqual(len(row['impacts']), 2)
        self.assertEqual(row['upstream_candidates'][0]['parallel_domain'], 'TP')
        self.assertEqual(row['impacts'][-1]['uncovered_ns'], 40)
        self.assertEqual(row['impacts'][-1]['predecessors'][0]['via_global_rank'], 7)
        self.assertFalse(list(b.decisions()))
        b.discard('PP')
        self.add(b, 'DP', 50, 160, 7, 3)
        self.assertFalse(list(b.decisions()))

    def test_shared_membership_is_insufficient(self):
        for actor, t, node in ((5,50,0), (7,130,0), (7,50,1), (7,100,0)):
            b = WaitChains()
            self.add(b,'PP',10,100,3,7)
            self.add(b,'DP',t,160,actor,3,node)
            self.assertFalse(list(b.decisions()))

    def test_ties_stay_ambiguous_and_overlap_is_charged_once(self):
        b = WaitChains()
        self.add(b,'PP',20,100,3,7)
        self.add(b,'TP',25,100,4,7)
        self.add(b,'DP',30,160,7,2)
        row, = b.decisions()
        self.assertEqual(len(row['upstream_candidates']), 2)
        self.assertEqual(row['impacts'][0]['overlap_ns'],70)
