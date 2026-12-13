"""Regression cases for in-flight PP evidence and rank-level revisions."""
import unittest

from ccld.tools.pathvector.pp_evidence import Evidence, MS, PhaseProgress, confirmed_waiters
from ccld.tools.pathvector.pp_attribution import PpPairs


class TestPpRetention(unittest.TestCase):

    def row(self, comm, ordinal, send, kind='entered'):
        return dict(event=kind, op='Send' if send else 'Recv', rank=int(not send),
                    peer=int(send), peer_ordinal=ordinal, count=4, bytes=16,
                    comm_hash=comm, op_count=(1<<63)+ordinal)

    def test_retire_both_endpoints_before_live_record(self):
        events=[]
        q=PpPairs(capacity=3,emit=events.append)
        q.add(self.row('a',1,False),0,(10,20))
        for ordinal in range(1,4100):
            for kind in ('entered','complete'):
                for direction in (True,False):
                    q.add(self.row('b',ordinal,direction,kind),MS,(11,21))
        self.assertEqual(len(q.pairs),3)
        self.assertEqual(len(q.by_endpoint),5)
        root,=list(q.candidates(520*MS,lambda _:True))
        self.assertEqual(root['source_rank'],10)
        self.assertEqual(q.evicted_open,0)
        self.assertEqual(events,[])

    def test_only_confirmed_participants_defer_the_pp_claim(self):
        a={4:('active',True), 5:('not_entered',False), 6:('active',False), 7:('active',True)}
        self.assertEqual(confirmed_waiters(tuple(a),a,a,[5]),(4,7))
        b=dict(a)
        b[5]=('active',True)
        self.assertFalse(confirmed_waiters(tuple(a),a,b,[5]))
        self.assertFalse(confirmed_waiters(tuple(a),a,a,[5,6]))
        q=PpPairs()
        q.collective_wait=lambda r: ('b',994) if r==4 else None
        q.add(self.row('a',1,False),0,(4,12))
        self.assertFalse(list(q.candidates(510*MS,lambda _:True)))
        q.collective_wait=None
        self.assertFalse(list(q.candidates(680*MS,lambda _:True)))
        root,=list(q.candidates(770*MS,lambda _:True))
        self.assertEqual(root['source_rank'],4)

    def test_open_capacity_loss_has_an_identity(self):
        events=[]
        q=PpPairs(capacity=2,emit=events.append)
        for c in ('a','b','c'):
            q.add(self.row(c,1,False),1,(1,2))
        self.assertEqual(q.evicted_open,1)
        self.assertEqual((events[0]['category'],events[0]['comm_hash'],events[0]['ordinal']),
                         ('coverage_gap','a',1))

    def test_all_lanes_blocked_is_not_silent(self):
        events=[]
        progress=PhaseProgress(8,lambda *r:events.append(r))
        key=(16,2,3,1)
        progress.update(key,12,0,MS)
        for t in (530,2100,4000):
            self.assertFalse(progress.allow(key,t*MS,0,500*MS))
        self.assertEqual([e[0] for e in events],['pipeline_collective_wait'])
        progress.update(key,0,11,4090*MS)
        self.assertFalse(progress.allow(key,4100*MS,0,500*MS))
        self.assertTrue(progress.allow(key,4170*MS,0,500*MS))

    def test_prior_exchange_does_not_hide_a_persistent_second_fault(self):
        events=[]
        q=PpPairs(emit=events.append)
        a=self.row("a",1,False)
        b=self.row("a",1,True)
        c=dict(a,rank=2,peer=1)
        for row in (a,b,c):
            q.add(row,0,(0,1,2))
        self.assertFalse(list(q.candidates(520*MS,lambda _:True)))
        self.assertEqual(events[0]["kind"],"pp_concurrent_wait")
        q.add(dict(a,event="complete"),600*MS,(0,1,2))
        self.assertFalse(list(q.candidates(610*MS,lambda _:True)))
        root,=list(q.candidates(700*MS,lambda _:True))
        self.assertEqual(root["source_rank"],1)
        self.assertEqual(root["peer"],2)

    def test_crossing_the_gate_never_promotes_other_families(self):
        p=PhaseProgress(8,lambda *a:None)
        p.update(('replica1',0,1,1),8,7,MS)
        p.update(('replica2',0,1,1),8,0,MS)
        self.assertTrue(p.allow(('replica1',0,1,1),600*MS,0,500*MS))
        self.assertFalse(p.allow(('replica2',0,1,1),600*MS,0,500*MS))


class TestWaiterBinding(unittest.TestCase):
    def setUp(self):
        self.log=[]
        self.q=Evidence(16,self.log.append)
        self.key=('c',22)

    def edge(self,i,waiter=6,active=True,now=900):
        self.q.wait(dict(comm_hash='c',op_count=22,producer_comm='a',
                         producer_op=(1<<63)+i,producer_rank=1,wait_id=i,active=active),
                    waiter,now*MS)

    def root(self,i,rank):
        self.q.root(dict(comm='a',peer=6,source_rank=rank,witness=['a',(1<<63)+i,1],
                         observed_ns=510*MS))

    def test_one_revision_when_both_directions_agree(self):
        self.root(1,3); self.root(2,3)
        self.assertEqual(self.q.begin(self.key,6,560*MS),{})
        for i in (1,2):
            self.edge(i);self.edge(i,active=False)
        self.q.poll(950*MS);self.q.poll(990*MS)
        event,=self.log
        self.assertEqual(event['pp_source_ranks'],[3])
        self.assertEqual(len(event['pp_witnesses']),2)

    def test_distinct_sources_are_preserved(self):
        self.root(1,3); self.root(2,8)
        self.edge(1);self.edge(2)
        x=self.q.begin(self.key,6,990*MS)
        self.assertEqual(x['pp_source_ranks'],[3,8])
        self.assertEqual(x['presentation'],'multiple_sources')
        self.assertNotIn('pp_root',x)

    def test_wrong_waiter_and_cleared_wait_are_not_causes(self):
        self.root(1,3);self.edge(1)
        self.assertEqual(self.q.begin(self.key,5,920*MS),{})
        self.edge(1,active=False,now=960)
        self.assertEqual(self.q.begin(self.key,6,990*MS),{})

    def test_expired_link_and_gapped_source_cannot_reappear(self):
        self.root(1,3);self.edge(1)
        self.q.gapped.add('a')
        self.assertEqual(self.q.begin(self.key,6,920*MS),{})
        self.q.poll(4100*MS)
        self.assertFalse(self.q.pending)
        self.assertFalse(self.q.roots)
