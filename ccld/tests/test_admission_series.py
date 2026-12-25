"""A receiver has one vote across releases, not one per poll."""
from types import SimpleNamespace
import unittest

from ccld.analyzer.alltoall import ExchangeBook, replay
from ccld.analyzer.exchange_progress import ExchangeTracker
from ccld.analyzer.results import report_roots
from ccld.tests.test_exchange_boundaries import CFG, OPS, MS, exchange, init, run


class Series(unittest.TestCase):
    def simulate(self, delays, witnesses, prior=None, context=None, skip=(), conflicting=False):
        tr = ExchangeTracker(CFG)
        tr.hosts = dict.fromkeys(range(8), 'one')
        prev = dict(seq=0, starts=dict.fromkeys(range(8), MS), ends=dict.fromkeys(range(8), 2*MS),
                    op='AllToAllv', load=4096)
        for i,(delay,peers) in enumerate(zip(delays,witnesses), 1):
            s = i*20*MS
            starts = dict.fromkeys(range(8),s)
            starts[1] += round(delay*MS)
            if prior is not None:
                prev['starts'][1] = prev['starts'][0]+round(prior*MS)
            if context:
                prev['load'] = context[i-1]
            ends = dict.fromkeys(range(8),starts[1]+MS)
            trace = {(r,2*j+1):(4096,100 if r in peers and j==1 else 1,1,2)
                     for r in range(8) for j in range(8) if r!=j}
            x = SimpleNamespace(n=8,op='AllToAllv',seq=i,starts=starts,
                                probe=SimpleNamespace(ends=ends,terminal=trace))
            cur = dict(seq=i, starts=starts, ends=ends, op=x.op, load=4096)
            u = {}
            tr._fresh_entry(x,None if i in skip else prev,cur,{},u,{},{})
            prev = cur
        u.setdefault(1,10*MS)
        if conflicting:
            u[3]=9*MS
        return tr._series(cur,u,{})

    def test_independent_fragments(self):
        everyone = [0,2,3,4,5,6,7]
        for delays,counts in [([3,3,6],[7,7,7]),([5,5,6],[2,3,4]),
                              ([3,0,3],[5,0,5]),([1.4,3,1.4],[6,4,6])]:
            proof=self.simulate(delays,[everyone[:i] for i in counts])
            self.assertEqual(proof['rank'],1)
            self.assertGreater(proof['independent_ns'],proof['threshold_ns'])
            self.assertEqual(len(proof['receivers']),max(counts))

    def test_no_offset_replay_or_repeated_minorities(self):
        full = [[0,2,3,4,5,6,7]]*3
        self.assertIsNone(self.simulate([3,3,5],full,prior=5))
        self.assertIsNone(self.simulate([3,3,5],full,skip=(2,)))
        self.assertIsNone(self.simulate([3,3,5],full,conflicting=True))
        self.assertIsNone(self.simulate([3,3,5],full,context=[4096,8,4096]))
        self.assertIsNone(self.simulate([5,5,5],[[0,2,3]]*3))
        self.assertIsNone(self.simulate([0,2,5],full))
        self.assertIsNone(self.simulate([0,2,2],full))

    def test_inference_is_report_only(self):
        for op in OPS:
            records=init()+[e for q in range(1,16)
                            for e in exchange(op,q,q*10,late={9:3,12:3,15:5}.get(q,0))]
            for live in (False, True):
                rows=[]
                if live:
                    book=ExchangeBook(rows.append,cfg=CFG)
                    for e in records:
                        book.add(e)
                    book.close()
                else:
                    replay(records[::-1],rows.append,cfg=CFG)
                self.assertFalse(any(r['roots'] for r in rows))
                hit=next(r for r in rows if r.get('admission_series'))
                self.assertEqual(hit['admission_series']['operations'],[9,12,15])
                row=report_roots(hit)
                self.assertEqual(row['global_roots'],[14])
                self.assertEqual(row['attribution_status'],'inferred')
                self.assertEqual(row,report_roots(row))
                for delta in (dict(provisional=True),dict(peer_coverage='partial'),
                              dict(candidate_ranks=[2,3]),dict(rank_mapping_status='unresolved')):
                    self.assertFalse(report_roots(dict(hit,**delta))['roots'])
    def test_an_unchanged_phase_offset_cannot_renew_its_own_evidence(self):
        for op in OPS:
            # The first exchange starts out of phase, before any predecessor
            # is observed. All subsequent peer waits are real. Without a
            # change in offset, none locates a new independent incident.
            records=init()+[e for q in range(1,14) for e in exchange(op,q,q*10,late=5)]
            for live in (True,False):
                self.assertFalse(run(records,live))
            records=init()+[e for q in range(1,24)
                            for e in exchange(op,q,q*10,late=(5 if q>=10 else 0))]
            for live in (True,False):
                rows=run(records,live)
                self.assertTrue(rows)
                self.assertEqual(rows[0]['global_roots'],[14])
                self.assertEqual(rows[0]['matched_receivers']['2']['onset_op_count'],10)
                self.assertLess(max(r['op_count'] for r in rows),10+CFG.baseline_rounds)
