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

    def test_interruption_before_launcher_cleanup(self):
        # Receivers had useful evidence before teardown. They cannot publish
        # another sample after all their workers have been terminated.
        for op in OPS:
            prefix = init() + list(exchange(op,1,10))
            decl = [e for e in exchange(op,2,20,skip=True) if e['phase']=='declared']
            lost = event(2, 77, 55, 'rank_stream_lost', host='a',
                         process_exited=True, partial_record=False)
            def snap(e, blocked=(2,)):
                a = [[2*j+1,1,2,0,19,0] if j in blocked else [2*j+1,2,2,n,0,10]
                     for j,(_,n) in enumerate(e['pairs']) if j!=e['rank']]
                return dict(e, mono_ns=35*MS, phase='peer_snapshot', peer_progress=a,
                            mask=sum(1<<z[0] for z in a))
            a, b = map(snap,decl[:2])
            for live in (True,False):
                proof = prefix+decl+[a,b,lost]
                rows = run(proof,live)
                self.assertEqual([(r['kind'],r['global_roots']) for r in rows],[('H1',[14])])
                self.assertEqual(rows[0]['global_exit_witness_ranks'], [12,13])
                self.assertEqual(rows[0]['attribution_status'], 'inferred')
                for changes in (dict(process_exited=False),dict(partial_record=True),
                                dict(host='b'),dict(mono_ns=9*MS)):
                    self.assertFalse(run(proof[:-1]+[dict(lost,**changes)],live))
                # A duplicate poll, competing unfinished sources, and data
                # received from the supposedly absent sender are not a quorum.
                for extra in ([dict(a,mono_ns=38*MS)], [snap(decl[1],(2,4))],
                              [b,snap(decl[2],())]):
                    self.assertFalse(run(prefix+decl+[a]+extra+[lost],live))
                self.assertFalse(run(init()+decl+[a,b,lost],live))
                self.assertFalse(run(prefix+decl[:-1]+[a,b,lost],live))

    def test_interrupted_tail_needs_sustained_selective_receivers(self):
        for op in OPS:
            prefix = init()+list(exchange(op,1,10))
            decl = [e for e in exchange(op,2,20,skip=True) if e['phase']=='declared']
            def snap(e, ms, blocked=(2,)):
                arcs = [[2*j+1,1,2,0,ms,0] if j in blocked else [2*j+1,2,2,n,0,10]
                        for j,(_,n) in enumerate(e['pairs']) if j!=e['rank']]
                return dict(e, mono_ns=ms*MS, phase='peer_snapshot', peer_progress=arcs,
                            mask=sum(1<<z[0] for z in arcs))

            def trial(events, ranks=(2,)):
                rows = []
                replay(events, rows.append, cfg=CFG, interrupted_ranks=ranks)
                return [e for e in rows if e.get("roots")]

            first = [snap(e,30) for e in decl]
            late = [snap(e,5100) for e in decl]
            proof = prefix+decl+first+late
            verdict, = trial(proof)
            self.assertEqual((verdict['kind'], verdict['global_roots']), ('H1', [14]))
            self.assertEqual(verdict['attribution_status'], 'inferred')
            self.assertFalse(verdict['process_exit_verified'])
            self.assertNotIn('interrupted_by', verdict)
            self.assertEqual(verdict['missing_sender_witnesses'], [0,1,3,4,5])
            self.assertFalse(trial(proof, ()))
            self.assertFalse(trial(proof, (3,)))
            self.assertFalse(trial(prefix+decl))
            self.assertFalse(trial(prefix+decl+first+[snap(e,40) for e in decl]))
            self.assertFalse(trial(prefix+decl+first+late[:2]*3))
            self.assertFalse(trial(prefix+decl+[snap(e,t,(2,4)) for e in decl for t in (30,5100)]))
            queued = [e for e in exchange(op,3,5200,skip=True) if e['phase']=='declared']
            self.assertEqual([r['op_count'] for r in trial(proof+queued)], [2])
            self.assertFalse(trial(prefix+decl+first+late[:-1]+[snap(decl[-1],5100,())]))
            self.assertFalse(trial(proof+list(exchange(op,3,5200))))
            self.assertFalse(trial(init()+decl+first+late))
            self.assertFalse(trial([e for e in proof if e['rank']!=3 or e['op_count']!=2]))

    def test_drained_peer_span_does_not_double_charge_entry_jitter(self):
        # All ranks finish before the new wave. Peer jitter can make the
        # statistical extrapolation later than every actual peer launch.
        for op in OPS:
            records = init()+[e for q in range(1,10) for e in exchange(op,q,10*q)]
            def wave(q, t, wait=True):
                for e in exchange(op,q,t,late=5,corroborate=wait):
                    delta = (0,100,0,400,700,900)[e['rank']]*1000
                    e['start_mono_ns'] += delta
                    if e['phase']=='declared':
                        e['mono_ns'] += delta
                    yield e
            for live in (False,True):
                def trial(b, wait=True):
                    return run(records + list(wave(10,b,wait)) +
                               list(exchange(op,11,b+10)) +
                               list(wave(12,2*b,wait)),live)
                rows = trial(1000)
                self.assertEqual([(x['kind'],x['global_roots']) for x in rows],[('S1',[14])])
                self.assertEqual(rows[0]['matched_receivers']['2']['operations'],[10,12])
                self.assertFalse(trial(1000,False))

    def test_single_isolated_vote_is_report_only(self):
        from ccld.analyzer.results import report_roots
        for op in OPS:
            records = init()+[e for q in range(1,10) for e in exchange(op,q,10*q)]
            for start, wait, expected in ((1000,True,[14]),(100,True,[]),(1000,False,[])):
                rows = []
                stream = ExchangeBook(rows.append,cfg=CFG)
                for r in records + list(exchange(op,10,start,late=5,corroborate=wait)):
                    stream.add(r)
                stream.close()
                out = [report_roots(r) for r in rows]
                self.assertEqual([g for x in out for g in x['global_roots']],expected)
                if not expected:
                    continue
                self.assertFalse(any(r['roots'] for r in rows))
                row = next(r for r in out if r['global_roots'])
                self.assertEqual(row['attribution_status'],'inferred')
                self.assertEqual((row['kind'],row['root_kind']),('S1','S1'))
                self.assertEqual(report_roots(row),row)
                self.assertEqual(row['inference']['roles']['compute']['support'],5)
                raw = next(r for r in rows if r.get('receiver_ballots'))
                for change in (dict(peer_coverage='partial'),dict(rank_mapping_status='unresolved'),
                               dict(candidate_ranks=[2,3]),dict(provisional=True)):
                    self.assertFalse(report_roots(dict(raw,**change))['roots'])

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


    def test_earlier_drain_cannot_depend_on_a_later_stall(self):
        from ccld.analyzer.results import report_roots
        for op in OPS:
            history = init()+[e for seq in range(1,10) for e in exchange(op,seq,10*seq)]
            def decisions(t, delay, positive=True, live=False, queued=False):
                data = history+list(exchange(op,10,t,late=delay,corroborate=positive))
                if queued:
                    # Same late call, but its preceding exchange kept it
                    # blocked until the exact next submission.
                    data = [dict(e, mono_ns=(t+delay)*MS)
                            if e.get("phase")=="plan_seen" and e["op_count"]==9
                            and e["rank"]==2 else e for e in data]
                out = []
                if live:
                    b = ExchangeBook(out.append, cfg=CFG)
                    for row in data:
                        b.add(row)
                    b.close()
                else:
                    replay(data[::-1], out.append, cfg=CFG)
                return [item['global_roots'] for row in out for item in [report_roots(row)]
                        if item.get('global_roots') and item.get('op_count')==10
                        and not item.get('provisional')]
            for live in (False,True):
                # Prior completion at 91, peers at 191. Arrival severity
                # cannot retroactively shrink that 100 ms idle boundary.
                for delay in (5,10,20,50,80,100):
                    self.assertEqual(decisions(191, delay, live=live), [[14]])
                self.assertFalse(decisions(191, 50, positive=False, live=live))
                self.assertFalse(decisions(191, 1, live=live))
                self.assertFalse(decisions(191, 50, live=live, queued=True))
                self.assertFalse(decisions(100, 6, live=live))

    def test_receiver_history_fills_only_missing_controls_after_drain(self):
        from ccld.analyzer.results import report_roots
        op = 'AllToAllv'
        def trial(*, prior_parts=2, competing=False, many=False, delay=50, when=191):
            data = init()+[e for seq in range(1,10) for e in exchange(op,seq,10*seq)]
            for e in data:
                for edge in e.get('peer_progress', ()):
                    edge[2] = prior_parts
            # Two direct witnesses. Receiver 3 has no other transfer with
            # two parts in this wave. Receivers 4 and 5 see no extra wait.
            for e in exchange(op,10,when,late=delay):
                for edge in e.get('peer_progress', ()):
                    idx = edge[0]
                    if e['rank'] in (4,5) and idx == 5:
                        edge[4] = 100
                    if e['rank'] == 3 and idx%2 and idx != 5:
                        edge[2] = 4
                        if idx == 1 and competing:
                            edge[2], edge[4] = 2, delay*1000
                        if many:
                            edge[4] = delay*1000
                data.append(e)
            rows = []
            replay(data[::-1], rows.append, cfg=CFG)
            return [item for row in rows for item in [report_roots(row)]
                    if item.get('global_roots') and item.get('op_count')==10]
        row, = trial()
        self.assertEqual(row['global_roots'], [14])
        ballot = row['receiver_ballots']['2']
        self.assertEqual(ballot['contemporary_receivers'], [0,1])
        self.assertEqual(ballot['receivers'], [0,1,3])
        self.assertEqual(set(ballot['historical_receivers']), {'3'})
        self.assertEqual(ballot['positive_peers'], 5)
        self.assertFalse(trial(prior_parts=4))
        self.assertFalse(trial(competing=True))
        self.assertFalse(trial(many=True))
        self.assertFalse(trial(delay=6, when=100))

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
