"""Replay and live rank-death evidence, late arrivals and queue carry-over."""
import unittest
from collections import Counter

from ccld.analyzer.alltoall import ExchangeBook, replay
from ccld.analyzer.ccld_analyze import Config, slow_decision

MS = 10**6
OPS = ('AllToAll', 'AllToAllv')
CFG = Config(baseline_rounds=8, baseline_skip=1, baseline_scope='signature',
             repeats=2, hang_s=5, window_s=0.07, ring_wait_phases=True)


def event(r, seq, ms, event='exchange', **fields):
    return dict(event=event, comm_hash='cafedead', rank=r, world_size=6, op_count=seq,
                mono_ns=ms*MS, **fields)


def init():
    return [event(r, 0, 1, 'comm_init', host='a', global_rank=12+r, global_world_size=24)
            for r in range(6)]


def exchange(op, seq, t, late=0, skip=False, corroborate=True, zero=False):
    def size(i, j):
        if zero and i == 2:
            return 0
        return 4096 if op == 'AllToAll' else 4096 * (1 + (i+2*j) % 5)
    for r in range(6):
        if skip and r == 2:
            continue
        start = t + (late if r == 2 else 0)
        fields = dict(op=op, start_mono_ns=start*MS, peer_base=0)
        yield event(r, seq, start, phase='declared', pairs=[
            [size(r, j), size(j, r)] for j in range(6)], **fields,
            **({'previous_exchange':seq-1} if seq > 1 else {}))
        if skip:
            for dt in (2, 30):
                yield event(r, seq, t+dt, phase='peer_snapshot', mask=32,
                            peer_progress=[[5,1,2,0,dt,0]], **fields)
            continue
        arcs = []
        for j in range(6):
            if j != r:
                wait = late*1000 + 100 if j == 2 and corroborate else 100
                arcs.extend([[2*j,2,2,size(r,j),0,100],
                             [2*j+1,2,2,size(j,r),wait,100]])
        yield event(r, seq, t+late+1, phase='plan_seen', peer_progress=arcs,
                    mask=sum(1 << a[0] for a in arcs), **fields)


def run(records, live):
    rows = []
    if live:
        book = ExchangeBook(rows.append, cfg=CFG)
        for e in records:
            book.add(e)
        book.poll()
        book.poll()
        book.close()
    else:
        replay(records[::-1], rows.append, cfg=CFG)
    return [r for r in rows if r['roots'] and not r.get('provisional')]


class BoundaryProof(unittest.TestCase):
    def test_death_with_receivers_is_not_a_timeout(self):
        for op in OPS:
            records = init() + list(exchange(op,1,10)) + list(exchange(op,2,20,skip=True))
            lost = event(2, 858, 25, 'rank_stream_lost', host='a', process_exited=True,
                         partial_record=False)
            for live in (False,True):
                rows = run(records + [lost], live)
                self.assertEqual([(f['kind'],f['op_count'],f['global_roots']) for f in rows],
                                  [('H1',2,[14])])
                self.assertEqual(rows[0]['global_exit_witness_ranks'], [12,13,15,16,17])
                self.assertEqual(rows[0]['exchange_status'], 'incomplete')
                for patch in [dict(process_exited=False),dict(partial_record=True),
                              dict(host='b'),dict(mono_ns=55*MS),dict(rank=3)]:
                    self.assertFalse(run(records+[dict(lost,**patch)], live))
                self.assertFalse(run([e for e in records if e['op_count'] != 1]+[lost],live))
                self.assertFalse(run([e for e in records if not (e['op_count']==2 and e['rank']==4)]+[lost],live))
                self.assertFalse(run(records[:-10]+[lost],live))
                no_demand = init()+list(exchange(op,1,10))+list(exchange(op,2,20,skip=True,zero=True))
                self.assertFalse(run(no_demand+[lost],live))

    def test_short_service_window_does_not_disable_admission(self):
        from ccld.tests.test_exchange_proof import fixture
        cfg = Config(baseline_rounds=4, repeats=1, hang_s=3, window_s=.05)
        for prior in (5,6,30):
            out = []
            start = [e for q in range(1,prior+1) for e in fixture(q)]
            replay(start+list(fixture(prior+1,4,None,100)),out.append,cfg=cfg)
            self.assertEqual(len(out), 1)
            if prior == 5:
                self.assertEqual(out[0]['admission_reference_count'], 4)
                self.assertEqual(out[0]['roots'], [])
            else:
                self.assertEqual((out[0]['kind'],out[0]['roots']), ('S1',[4]))

    def test_clock_domain_boundaries(self):
        # The delayed sender's machine is apparently "earlier" by a day.
        for op in OPS:
            records = init()+[e for q in range(1,12)
                              for e in exchange(op,q,10*q,late=6 if q >= 10 else 0)]
            for e in records:
                if e['rank'] >= 4:
                    if e['event'] == 'comm_init':
                        e['host'] = 'remote'
                    for key in ('mono_ns', 'start_mono_ns'):
                        if key in e:
                            e[key] += 86400*1000*MS
            for live in (False, True):
                rows = run(records, live)
                self.assertEqual([(f['kind'],f['global_roots']) for f in rows], [('S1',[14])])
                self.assertEqual(rows[0]['matched_receivers']['2']['receivers'], [0,1,3])
                no_local = [dict(e,peer_progress=[a[:4]+[100,a[5]] for a in e['peer_progress']])
                            if e.get('phase')=='plan_seen' and e['rank']<4 else e for e in records]
                self.assertFalse(run(no_local, live))


    def test_repeat_requires_a_fresh_admission_and_peer_wait(self):
        for op in OPS:
            records = init()+[e for q in range(1,10) for e in exchange(op,q,10*q)]
            one = records+list(exchange(op,10,100,late=6))
            for live in (False,True):
                self.assertFalse(run(one,live))
                self.assertFalse(run(one+list(exchange(op,11,110,late=6,corroborate=False)),live))
                rows = run(one+list(exchange(op,11,110,late=6)),live)
                self.assertEqual([(f['kind'],f['global_roots']) for f in rows], [('S1',[14])])
                self.assertEqual(rows[0]['matched_receivers']['2']['operations'], [10,11])
                # A queued running start with an unchanged skew has no new cause.
                self.assertFalse(run(one+list(exchange(op,11,106,late=6)),live))
                self.assertFalse(run(one+list(exchange(op,12,120,late=6)),live))
                remote = [dict(e,host='b') if e['rank']==2 and e['event']=='comm_init' else e
                          for e in one]
                self.assertFalse(run(remote+list(exchange(op,11,110,late=6)), live))


class AdmissionContext(unittest.TestCase):
    def test_no_votes_across_dissimilar_predecessor_contexts(self):
        votes = Counter()
        def observe(op, idle):
            t = op * 1000 * MS
            states = {}
            for r in range(6):
                start = t + (12*MS if r==1 else 0)
                end = t + 13*MS
                states[r] = dict(mono_ns=end, start_mono_ns=start, duration_ns=end-start,
                                 op='AllGather',count=128,datatype='ncclInt64',algorithm='Ring',
                                 protocol='Simple',n_channels=1,reduction_op='',
                                 channels=[dict(id=0, send_rate=1., recv_rate=1.)])
            return slow_decision('ag',op,states,'ring',op,list(states),None,1,
                                 'dynamic',votes,CFG,{r:'a' for r in states},
                                 predecessor={r:t-idle*MS for r in states})
        self.assertFalse(observe(1,25)['roots'])
        self.assertFalse(observe(2,700)['roots'])
        self.assertEqual(observe(3,710)['roots'],[1])
