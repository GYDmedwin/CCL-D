"""Reject near misses in backward admission attribution at a TP queue."""
from types import SimpleNamespace as NS
import unittest

from ccld.analyzer.dense_runtime.backward import pending, send_queue
from ccld.analyzer.dense_runtime.chain import Chain, MS


def rnd(ranks, start, closed=False):
    entries = {r: dict(op='AllReduce', count=64, mono_ns=start) for r in ranks}
    return NS(entered=entries, bad=False, closed=closed, first=start, last={})


class BackwardQueue(unittest.TestCase):
    def setUp(self):
        self.graph = Chain()
        self.now = 950 * MS
        groups = dict(dp=[5, 9], pp=[1, 5], tp=[0, 1, 2], other=[0, 4], mid=[1, 7])
        self.m = NS(
            members={c: dict(enumerate(gs)) for c, gs in groups.items()},
            hosts={(c, r): 'host' for c, gs in groups.items() for r in range(len(gs))},
            invalid=set(), rounds={}, done=dict(dp=3, other=3, mid=3),
            time=lambda c, r, t: (t,t))
        self.g = self.graph.back
        for rank, pp, dp in [(5,[1,5],groups['dp']), (1,[1,5],groups['mid']), (0,[0,3],groups['other'])]:
            self.graph.layout[rank] = dict(g=rank, node='host', pp=pp, dp=dp, first=64,
                                           tp=groups['tp'], nb=1, tie=0)
        for i in range(1,4):
            self.m.rounds['dp',i] = rnd([0,1], 100*i*MS, True)
        self.m.rounds['dp',4] = rnd([1], 404*MS)
        self.m.rounds['mid',4] = rnd([1], 405*MS)
        self.m.rounds['other',4] = rnd([0,1], 430*MS)
        for i in range(1,8):
            self.g.observe(('pp',i,1),('Send',0,i,32,(50*i+1)*MS))
        self.graph.remember(dict(event='source',kind='H1',roots=[5],comm_hash='dp',op_count=4))
        self.k = ('pp',19,0)
        self.graph.live[self.k] = ('Recv',1,8,32,390*MS)
        self.graph.notice(dict(event='pulse26',k=self.k,g=1,node='host',b=391*MS,
                               f=400*MS,t=900*MS),self.m,self.now)
        self.local = dict(event='source',node='host',comm_hash='tp',op_count=50,
                          stage='prefix',kind='H1',roots=[1])
        self.row = dict(event='source',comm_hash='other',op_count=4,stage='prefix',kind='H3',roots=[0])
        self.probes = [[610*MS,620*MS,'pending',7],[890*MS,900*MS,'pending',7]]
        self.receipt = dict(event='tp_queue',gap=('tp',50,1),src=('tp',51,0),dst=('other',4,0),
                            via=0,node='host',begin=420*MS,wait=425*MS,entry=430*MS,
                            observed=431*MS,at=910*MS,probes=self.probes)

    def trace(self, ready=None):
        self.graph.notice(self.receipt,self.m,self.now)
        return self.g.path(self.graph,self.m,self.row,self.now,ready or {})

    def bridge(self):
        affected = self.g.path(self.graph,self.m,self.local,self.now,{})
        self.assertEqual((affected['event'],affected['root_rank']),('affected',5))
        self.graph.remember(affected)

    def test_two_hops_and_ready_veto(self):
        self.assertIsNone(self.trace())
        self.bridge()
        result = self.trace()
        self.assertEqual(result['relation'],'dp_pp_tp_dp')
        self.assertEqual(result['frontier'],[('dp',4)])
        self.assertIsNone(self.trace({('other',4,0):True}))

    def test_native_missing_send_only(self):
        row = dict(self.local,comm_hash='mid',op_count=4)
        del row['node']
        self.assertEqual(self.g.path(self.graph,self.m,row,self.now,{})['relation'],'dp_pp_dp')
        self.graph.live['pp',20,1] = ('Send',0,8,32,410*MS)
        self.assertIsNone(self.g.path(self.graph,self.m,row,self.now,{}))

    def test_stale_pulse_or_changed_owner(self):
        self.bridge()
        self.assertIsNone(self.g.path(self.graph,self.m,self.local,self.now+200*MS,{}))
        self.m.hosts['other',0] = 'new'
        self.assertIsNone(self.trace())

    def test_invalidated_step_or_lane(self):
        self.bridge()
        self.m.invalid.add('pp')
        self.assertIsNone(self.trace())
        self.m.invalid.clear()
        self.graph.live[self.k] = ('Recv',1,9,32,390*MS)
        self.assertIsNone(self.trace())

    def test_changed_schedule(self):
        self.bridge()
        self.m.rounds['dp',3].entered[0]['mono_ns'] += 5*MS
        self.assertIsNone(self.trace())

    def test_expired_generation_or_completion(self):
        self.bridge()
        self.probes[-1][-1] += 1
        self.assertFalse(pending(self.probes,self.now))
        self.assertIsNone(self.trace())
        self.probes[-1][-1] -= 1
        self.m.rounds['dp',4].closed = True
        self.assertIsNone(self.trace())

    def test_queue_must_be_contiguous(self):
        out = []
        rows = {('tp',i):rnd([0,2],(i-9)*10*MS) for i in (50,51)}
        rows['tp',51].entered[0]['mono_ns'] = 420*MS
        m = NS(rounds=rows,hang=1000*MS,members=self.m.members,done={'tp':49},invalid=set())
        p, q = self.receipt['src'], self.receipt['dst']
        edge = [0,p,q,425*MS,431*MS,False,[420*MS,0],[430*MS,0],self.probes]
        links = NS(agent=NS(live=m),direct={(p,q):edge},send=out.append)
        send_queue(links,self.now)
        self.assertEqual(len(out),1)
        rows['tp',50].entered.pop(2)
        send_queue(links,self.now)
        self.assertEqual(len(out),1)


if __name__ == '__main__':
    unittest.main()
