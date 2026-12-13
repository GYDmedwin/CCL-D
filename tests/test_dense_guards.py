"""Synthetic monotonic times, no accelerator or controller required."""
import asyncio
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/dense-hierarchy"))
from fault_observer import Observer, MS


class Guards(unittest.TestCase):
    def setUp(self):
        self.o = Observer.__new__(Observer)
        with patch.dict(os.environ, WORLD_SIZE="64", DENSE_PP="2", DENSE_TP="4",
                        DENSE_ADAPTIVE_WAIT="1", CCLD_HANDOFF_ADMISSION="1"):
            self.o.init_state()
        self.o.events = Counter()
        self.o.groups["d"] = ("dp", tuple(range(8)))
        self.o.first_op["d"] = 1
        self.o.latest.update({("d",r):1 for r in range(8)})

    def event(self, n, rank, kind, dt, value=0):
        t = (n*3000+dt)*MS
        self.o.ingest(dict(comm_hash="d", rank=rank, world_size=8, event=kind, op="AllReduce",
                           op_count=n, count=2**24, datatype="ncclFloat32", part=0, parts=1,
                           mono_ns=t, primitive_progress=value), t)

    def sample(self, n, missing=(), duration=700, stop=None, bad=None):
        for i in range(8):
            if i not in missing:
                self.event(n,i,'entered',i)
        op = self.o.operations["d",n]
        self.o.learn_cut(True)
        for dt in range(20,duration,40):
            for i in op.entered:
                if i == bad:
                    continue
                self.event(n,i,"snapshot",dt,dt if stop is None else min(dt,stop))
        return op

    def answer(self, n, op, age=700):
        now=(n*3000+age)*MS
        return asyncio.run(self.o.classify("d",n,op,now))

    def close(self, n, op, duration=700):
        if op.review_ns < duration*MS:
            op.reported.add('candidate')
            self.o.record_review(op,self.answer(n,op,duration))
        for r in range(8):
            self.event(n,r,"complete",duration)
        self.o.learn_cut(True)
        del self.o.operations['d',n]

    def test_long_clean_services_reach_steady_state(self):
        for n in range(2,22):
            op=self.sample(n)
            self.close(n,op)
        self.assertEqual(self.o.events['guard_accepted_review'],6)
        self.assertEqual(op.review_ns,935*MS)
        for key, data in self.o.timing.profiles.items():
            self.assertEqual(len(data[0]),19)
            if key[0]=='entry':
                self.assertEqual(data[1],int(7*MS*1.25))
        late=self.sample(22,missing=(0,))
        self.assertEqual(late.review_ns,200*MS)

    def test_stalled_or_unobserved_cannot_train(self):
        for n in range(3,15):
            op=self.sample(n,stop=120 if n%2 else None,bad=None if n%2 else 4)
            self.close(n,op)
        self.assertFalse(self.o.timing.profiles)

    def test_earlier_bad_review_is_sticky(self):
        op=self.sample(3)
        self.o.record_review(op,dict(reason='handoff_unavailable'))
        self.close(3,op)
        self.assertFalse(self.o.timing.profiles)

    def test_incomplete_cut(self):
        op=self.sample(3)
        self.o.learn_cut(False)
        self.close(3,op)
        self.assertFalse(self.o.timing.profiles)

    def cursor(self,rank,n=1,stamp=655):
        t=(6000+stamp)*MS
        self.o.probe(dict(key=('d',n,rank), state='admission',
                          verified_since=t,verified_until=t+MS),t+2*MS)

    def test_unknown_delayed_confirmed_and_stale(self):
        op=self.sample(2,missing=(1,4))
        self.assertFalse(self.answer(2,op).get('candidate_ranks'))
        self.cursor(1)
        self.cursor(4)
        self.assertEqual(self.answer(2,op)['candidate_global_ranks'],[1,4])
        self.cursor(1,n=2,stamp=670)
        self.cursor(1,n=1,stamp=680)
        self.assertFalse(self.answer(2,op).get('candidate_ranks'))
        self.event(2,1,'entered',680)
        self.assertEqual(self.answer(2,op)['ranks'],[4])
        self.assertFalse(self.answer(2,op,1000)['ranks'])

    def test_previous_operation_or_future_clock_cannot_certify(self):
        op=self.sample(2,missing=(7,))
        for t in (-1,760):
            self.cursor(7,stamp=t)
            self.assertFalse(self.answer(2,op)['ranks'])

    def test_pp_prefix_cannot_substitute_a_peer_ordinal(self):
        self.o.groups['p']=('pp',(0,8))
        def row(member,seq,ordinal,direction):
            return dict(event='entered',op=direction,count=128,bytes=256,rank=member,
                        peer=1-member,peer_ordinal=ordinal,op_count=(1<<63)+seq,
                        comm_hash='p',native_p2p=True)
        def proof(n,when):
            self.o.probe(dict(key=('p',n,1),state='admission',
                              verified_since=when*MS,verified_until=(when+1)*MS), (when+1)*MS)
        for i in range(2):
            self.o.ingest(row(i,1,1,'Send' if not i else 'Recv'),10*MS)
            self.o.ingest(row(i,2,1,'Recv' if not i else 'Send'),12*MS)
        self.o.ingest(row(0,3,2,'Send'),40*MS)
        self.assertFalse(list(self.o.p2p.candidates(600*MS,lambda _:True)))
        proof(2,650)
        roots=list(self.o.p2p.candidates(675*MS,lambda _:True))
        self.assertEqual([(r['ordinal'],r['source_rank']) for r in roots],[(2,8)])
        proof(3,720)
        self.assertFalse(self.o.confirmed_pp("p",8,610*MS,750*MS))
        self.o.ingest(row(1,4,2,'Recv'),760*MS)
        proof(4,810)
        self.assertFalse(self.o.confirmed_pp("p",8,610*MS,820*MS))

    def test_no_alignment_on_foreign_node(self):
        self.o.remote=type('R',(),{'bounds':{0:(-20,30),1:(-20,30)}})()
        row=dict(key=('d',1,4),state='admission',query_begin_ns=800*MS,ns=801*MS)
        self.o.align_cursor(row,1)
        self.assertNotIn('verified_since',row)
        self.o.align_cursor(row,0)
        self.assertEqual(row['verified_since'],800*MS-20)

    def test_conflicting_payload_cannot_train(self):
        op=self.sample(3)
        op.signatures[2]=(123,'ncclFloat32')
        self.close(3,op)
        self.assertFalse(self.o.timing.profiles)

    def test_stagnation_is_not_masked_by_long_service_reference(self):
        for n in range(2,13):
            self.close(n,self.sample(n))
        op=self.sample(13, duration=510, stop=200)
        self.assertGreater(op.review_ns, 500*MS)
        self.assertTrue(self.o.due(op,(39000+510)*MS))
        self.assertEqual(op.review_ns,500*MS)
        self.assertEqual(self.o.events['guard_early_review'],1)
