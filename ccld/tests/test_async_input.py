"""Bounded stream evidence must not turn ordinary queueing into compute blame."""
from dataclasses import replace
import struct
import unittest
from ccld.tests.test_mixed_episode import CFG, HOSTS, MS, group
from ccld.tests.test_split_adversarial import Bounds
from ccld.analyzer.ccld_analyze import SlowWindows
from ccld.analyzer.async_input import interval
from ccld.tools.decode_ccld_binary import Event, decode_record
from ccld.tools.decode_async_wait import WaitDecoder
from ccld.tools.live_transport import NodeBuffer


def scenario(edit=None, clocks=None, extra=0):
    rows = []
    w = SlowWindows('a',replace(CFG,single_operation_proof=True),rows.append)
    for op in range(1,8):
        start = op*30
        states, ss = group(op,start,start+(15+extra if op==7 else 3),sender=None)
        for r,e in states.items():
            t=e['start_mono_ns']
            e['_stream_span']=(0,t+1000,0,t+80000)
        if op==7:
            t=states[1]['start_mono_ns']
            states[1]['_stream_span']=(0,t+40000,t+12*MS,t+13*MS)
            states[2]['channels'][0]['first_data_wait_observed_mono_ns']=t+MS
        if edit:
            edit(states,op)
        w.add(op,states,len(states),HOSTS,ss,clocks or Bounds())
    w.flush()
    return [r for r in rows if r.get('input_origin') in ('async_wait_interval','stream_backlog','queue_before_wait')]


class TestAsyncInput(unittest.TestCase):
    def test_exposed(self):
        r,=scenario()
        self.assertEqual(r['input_origin'],'async_wait_interval')
        self.assertEqual(r['confirmed_input_ranks'],[1])
        self.assertEqual(r['exposed_wait_lower_ms'],11)
        self.assertEqual(r['data_wait_observers'],[2])
        self.assertFalse(r['roots'])
        self.assertEqual(r['service_status'],'within_reference')

    def test_residual_service_needs_review(self):
        r,=scenario(extra=50)
        self.assertEqual(r['service_status'],'unresolved')
        self.assertFalse(r['roots'])

    def test_direct_has_no_producer_identity(self):
        def mark(states,op):
            for e in states.values():
                e['_stream_prefix']=True
                e['_stream_span']=(0,e['start_mono_ns'],*e['_stream_span'][2:])
        row,=scenario(mark)
        self.assertEqual(row['input_origin'],'stream_backlog')
        self.assertEqual(row['input_boundary'],'submission_stream')
        self.assertFalse(row['roots'])
        self.assertEqual(row['confirmed_input_ranks'],[1])

    def test_incomplete_or_ambiguous(self):
        for issue in ('shared_queue','no_wait','two_sources','mixed_scope','loss','bad_edge',
                      'negative','missing','invalid_reference','late_peer','rollover'):
            def modify(s,op):
                if op==6 and issue=='invalid_reference':
                    s[3].pop('_stream_span')
                if op!=7:
                    return
                t=s[1]['start_mono_ns']
                if issue=='shared_queue':
                    for e in s.values():
                        u=e['start_mono_ns']
                        e['_stream_span']=(u+11*MS,u+12*MS,0,u+13*MS)
                if issue=='no_wait':
                    s[2]['channels'][0].pop('first_data_wait_observed_mono_ns')
                if issue=='two_sources':
                    s[3]['_stream_span']=s[1]['_stream_span']
                if issue=='mixed_scope':
                    s[3]['comm_hash']='b'
                if issue=='loss':
                    s[1]['_terminal_conflict']=True
                if issue=='bad_edge':
                    s[2]['channels'][0]['recv_count']-=1
                if issue=='negative':
                    s[1]['_stream_span']=(0,t+4*MS,t+3*MS,t+6*MS)
                if issue=='missing':
                    s[0].pop('_stream_span')
                if issue=='late_peer':
                    s[4]['_stream_span']=(0,s[4]['start_mono_ns']+11*MS,0,s[4]['start_mono_ns']+13*MS)
                if issue=='rollover':
                    s[3]['_stream_span']=(0,t-20*MS,t-10*MS,t-5*MS)
            with self.subTest(issue=issue):
                self.assertFalse(scenario(modify))
        self.assertFalse(scenario(clocks=Bounds(unavailable=True)))
        self.assertFalse(scenario(clocks=Bounds(error=50)))

    def test_link_check(self):
        e=Event(magic=0x444c4343,version=1,type=4,hash=12,seq=8,rank=1,nranks=8,
                nowNs=170,startNs=50,windowNs=120,nChannels=1,op=b'AllReduce',
                algorithm=b'Ring',reason=b'ring_wait_v1')
        def decode(key, stamps, magic=b'hipWv1'):
            raw=bytes(e)
            return decode_record(raw[:248]+struct.pack('<8s5Q',magic,key,*stamps)+raw[296:])
        key=12^8^50
        span=(53,65,95,120)
        self.assertEqual(interval(decode(key,span)),span)
        self.assertIsNone(interval(decode(key+1,span)))
        for bad in [(0,0,95,120),(72,65,90,120),(53,65,123,120),(0,99,0,180)]:
            self.assertIsNone(interval(decode(key,bad)))

    def test_submission_marker_requires_a_bound_start(self):
        e=Event(magic=0x444c4343,version=1,type=4,hash=12,seq=8,rank=1,nranks=8,
                nowNs=170,startNs=50,windowNs=120,nChannels=1,op=b'AllReduce',
                algorithm=b'Ring',reason=b'ring_wait_v1')
        raw=bytes(e)
        def decode(stamps):
            return decode_record(raw[:248]+struct.pack('<8s5Q',b'hipPv1',12^8^50,*stamps)+raw[296:])
        self.assertTrue(decode((0,50,88,130))['_stream_prefix'])
        for bad in [(53,65,95,120),(0,53,95,120),(0,50,40,130),(0,50,80,0)]:
            self.assertIsNone(interval(decode(bad)))

    def test_template_does_not_replay_a_past_dependency(self):
        node=NodeBuffer(2)
        dec=WaitDecoder()
        e=Event(magic=0x444c4343,version=1,type=4,hash=12,seq=8,rank=1,nranks=8,
                nowNs=170,startNs=50,windowNs=120,nChannels=1,op=b'AllReduce',
                algorithm=b'Ring',reason=b'ring_wait_v1')
        b=bytes(e)
        raw=b[:248]+struct.pack('<8s5Q',b'hipWv1',12^8^50,0,60,90,130)+b[296:]
        node.observe_stream(raw)
        self.assertEqual(node.stream_input,dict(rank_completions=1,paired=1,ready=1))
        self.assertTrue(interval(dec._record(e,raw)))
        e.seq+=1
        self.assertIsNone(interval(dec._record(e,bytes(e)[:248]+raw[248:])))

    def test_exclusive_prior_queue_is_not_the_wait_or_a_root(self):
        def backlog(s,op):
            if op==7:
                t=s[1]['start_mono_ns']
                s[1]['_stream_span']=(t+11*MS,t+12*MS,0,t+13*MS)
        row,=scenario(backlog)
        self.assertEqual(row['input_origin'],'queue_before_wait')
        self.assertEqual(row['wait_interval_lower_ms'],0)
        self.assertEqual(row['exposed_wait_lower_ms'],10)
        self.assertFalse(row['producer_verified'] or row['roots'])

    def test_queue_cannot_borrow_the_wait_reference(self):
        def queue(s,op):
            for e in s.values():
                t=e['start_mono_ns']
                e['_stream_span']=(t+2*MS,t+2100000,0,t+2200000)
        self.assertFalse(scenario(queue))

    def test_sources_do_not_change_fault_kind(self):
        for state,reason in (('pending','source_pending_at_wait_boundary'),('ready','source_ready'),
                             ('unknown','source_unobserved')):
            def attach(states,op):
                states[1]['_source_at_record']=state
            row,=scenario(attach)
            self.assertEqual(row['input_dependency_support'],reason)
            self.assertFalse(row['roots'] or row['producer_verified'])
        self.assertFalse(scenario(lambda x,i: x[1].update(_source_at_record='bad')))

    def test_producer_wire(self):
        e=Event(magic=0x444c4343,version=1,type=4,hash=12,seq=8,rank=1,nranks=8,
                nowNs=170,startNs=50,windowNs=120,nChannels=1,op=b'AllReduce',
                algorithm=b'Ring',reason=b'ring_wait_v1')
        raw=bytes(e)
        def decode(magic):
            return decode_record(raw[:248]+struct.pack('<8s5Q',magic,12^8^50,51,63,88,130)+raw[296:])
        self.assertEqual(decode(b'hipWv2R')['_source_at_record'],'ready')
        self.assertEqual(decode(b'hipWv2B')['_source_at_record'],'pending')
        self.assertNotIn('_source_at_record',decode(b'hipWv1'))
        self.assertNotIn('_source_at_record',decode(b'hipWv2X'))
