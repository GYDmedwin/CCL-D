"""Exchange controls with shifted clocks, sparse traffic and shuffled archives."""
import unittest
from ccld.analyzer.ccld_analyze import Config, analyze
from ccld.analyzer.alltoall import ExchangeBook, replay
from ccld.analyzer.live import LiveAnalysis
from ccld.tools.decode_ccld_binary import Event, decode_record


def fixture(seq, late=None, stalled=None, duration=1, previous=True, n=5):
    for r in range(n):
        if seq == 1:
            yield dict(event='comm_init', op_count=0, mono_ns=1, comm_hash='ab', rank=r, world_size=n,
                       global_rank=(r+2)%n, global_world_size=n)
        # Different hosts' offsets exceed the injected latency by orders of magnitude.
        start = (seq*10+r*100000+(duration if late==r else 0))*10**6
        msg = dict(event='exchange', op_count=seq, comm_hash='ab', rank=r,
                   world_size=n, op='AllToAllv', start_mono_ns=start, peer_base=0)
        def arc(a,b):
            return (a+2*b)%7*1024
        yield dict(msg,phase='declared', pairs=[[arc(r,j),arc(j,r)] for j in range(n)],
                   mono_ns=start, **({'previous_exchange':seq-1} if previous and seq>1 else {}))
        out=[]
        for p in range(n):
            if p==r:
                continue
            service = 750000 if (r,p)==stalled else 100
            waited = 640000 if (p,r)==stalled or late==p else 100
            out.extend([[2*p,2,1,arc(r,p),0,service],[2*p+1,2,1,arc(p,r),waited,100]])
        span = duration if late!=r else 1
        yield dict(msg,phase='plan_seen', mask=sum(1<<a[0] for a in out),peer_progress=out,
                   mono_ns=start+span*10**6)


def base():
    return [e for i in range(1,7) for e in fixture(i)]


class ExchangeProofTests(unittest.TestCase):
    def test_direction_and_entry_are_independent(self):
        for late,edge,kind,roots in [(None,(1,2),'S2',[1]),(4,None,'S1',[4]),
                                      (4,(1,2),'S3',[1,4])]:
            data=base()+list(fixture(7,late,edge,100))
            for batch in (data,data[::-1],data+data):
                rows=[]
                replay(batch,rows.append)
                self.assertEqual([(d['kind'],d['roots']) for d in rows],[(kind,roots)])
                self.assertEqual(rows[0]['global_roots'],[(r+2)%5 for r in roots])

    def test_same_stream_required_and_no_duplicate_blame(self):
        before=base()+list(fixture(7,None,(1,2),100))
        for flag in (False,True):
            result=[]
            replay(before+list(fixture(8,duration=90,previous=flag)),result.append)
            self.assertEqual([x['kind'] for x in result],['S2']+['propagation']*int(flag))
            if flag:
                self.assertEqual(result[-1]['roots'],[])
                self.assertEqual(result[-1]['upstream_op_count'],7)

    def test_data_wait_alone_or_service_alone_is_insufficient(self):
        for miss in [1,2]:
            events=base()+list(fixture(7,None,(1,2),100))
            for e in events:
                if e.get('op_count')==7 and e['rank']==miss and 'peer_progress' in e:
                    for p in e['peer_progress']:
                        p[4:]=[0,10]
            self.assertEqual(analyze(events,Config()),[])

    def test_truncated_counts_fail_closed(self):
        events=base()+list(fixture(7,None,(1,2),100))
        events[-1]['peer_progress'][0][3]+=1
        row,=analyze(events,Config())
        self.assertFalse(row['roots'])
        self.assertEqual(row['peer_coverage'],'inconsistent')

    def test_wire_roundtrip_and_bad_mask(self):
        m=Event(magic=0x444c4343,version=1,type=15,reserved=0x31413241,
                mode=1,seq=2,nowNs=11,startNs=9,nranks=2,frameChannels=2,frameGroups=6,bytes=12)
        c=m.channels[1]
        c.id=514
        c.parent=257
        c.send=100
        c.recv=100
        c.sendChanges=15
        c.recvDelta=12
        self.assertEqual(decode_record(bytes(m))['peer_progress'],[[2,2,1,100,15,0],[3,2,1,100,0,12]])
        m.bytes=4
        with self.assertRaises(ValueError):
            decode_record(bytes(m))


    def test_out_of_order_completion_preserves_exact_predecessor(self):
        # Two pull batches finish in reverse order. Also cover the case
        # where the older batch had not even started at the time of seal.
        for n5 in (0, 1, len(list(fixture(5)))-1):
            out = []
            engine = LiveAnalysis(Config(hang_s=.5), out.append)
            older = list(fixture(5))
            for e in [e for e in base() if e['op_count'] < 5] + older[:n5] + list(fixture(6)) + older[n5:]:
                engine.add(e)
            rows = [e for e in fixture(7) if e['phase'] == 'declared']
            for e in rows:
                if e['rank'] != 1:
                    engine.add(e)
            for i in (0, 1):
                for r in (2, 3):
                    e = rows[r]
                    engine.add(dict(e, phase='peer_snapshot', mask=1<<3,
                                    peer_progress=[[3,1,1,0,i,0]],
                                    mono_ns=e['mono_ns']+i*600000000))
                engine.evaluate()
            self.assertEqual([(r['kind'],r['op_count'],r['global_roots']) for r in out],
                             [('H1',7,[3])])

    def test_buffered_chain_and_pressure(self):
        first = list(fixture(7, None, (1,2), 100))
        next_op = list(fixture(8, duration=90))
        out = []
        book = ExchangeBook(out.append)
        for e in base()+first[:-1]+next_op+next_op:
            book.add(e)
        self.assertEqual(book.ready, {('ab', 8, None)})
        self.assertEqual(out, [])
        book.add(first[-1])
        self.assertEqual([r['kind'] for r in out], ['S2', 'propagation'])
        self.assertEqual(out[-1]['chain'], [7,8])
        self.assertEqual(book.cells, 0)
        self.assertFalse(book.ready)

        # A missing seal cannot pin an unbounded chain or supply a false edge.
        for limit in (2, 4096):
            out = []
            book = ExchangeBook(out.append, max_ops=limit)
            for e in base()+first[:-1]+next_op+list(fixture(9)):
                book.add(e)
                self.assertLessEqual(len(book.pending), limit)
            book.close()
            self.assertTrue(any(r.get('plan_coverage') == 'incomplete' for r in out))
            self.assertFalse(any(r.get('roots') or r.get('kind') == 'propagation' for r in out))
            self.assertFalse(book.ready or book.pending or book.cells or book.trackers)

    def test_inflight_zero_byte_progress_and_delayed_polls(self):
        # Only a sustained unfinished send, with a matching receiver spinning
        # for data, can produce the prospective H3.
        for missing in (False, True):
            out=[]
            engine=LiveAnalysis(Config(hang_s=.5),out.append)
            for e in base():
                engine.add(e)
            records=[e for e in fixture(7) if e['phase']=='declared']
            for e in records:
                if not missing or e['rank']!=1:
                    engine.add(e)
            for i in (0,0,1):
                for r,idx in ([(2,3),(3,3)] if missing else [(1,4),(2,3)]):
                    e=records[r]
                    engine.add(dict(e,phase='peer_snapshot',mask=1<<idx,
                        peer_progress=[[idx,1,1,0,i if idx%2 else 0,0]],
                        mono_ns=e['mono_ns']+i*600000000))
                engine.evaluate()
                self.assertEqual(len(out), i)
            self.assertEqual(out[0]['kind'],'H1' if missing else 'H3')
            self.assertEqual(out[0]['global_roots'],[3])
            self.assertTrue(out[0]['provisional'])


    def test_consecutive_late_and_mixed_on_different_threads(self):
        # Start-to-start deltas cancel a repeated equal delay. A completed
        # local predecessor is usable as a reference across threads.
        for same in (False,True):
            one=list(fixture(7,4,None,100,previous=same))
            two=list(fixture(8,4,(1,2),100,previous=same))
            for e in two:
                for field in ['start_mono_ns','mono_ns']:
                    e[field]+=100000000
            decisions=analyze(base()+one+two,Config())
            self.assertEqual([(e['kind'],e['roots']) for e in decisions],
                             [('S1',[4]),('S3',[1,4])])

    def test_no_mixed_diagnosis_from_credit_wait(self):
        f=list(fixture(7,4,(1,2),100))
        for e in f:
            if e['rank']==1 and e['phase']=='plan_seen':
                for p in e['peer_progress']:
                    if p[0]==4:
                        p[4]=1000000
        result=analyze(base()+f,Config())
        self.assertEqual([(e['kind'],e['roots']) for e in result],[('S1',[4])])

    def test_counter_discontinuity_cannot_create_service_stall(self):
        f=list(fixture(7,None,(1,2),100))
        f[-1]['peer_progress'][1][4]=(1<<64)-1
        row,=analyze(base()+f,Config())
        self.assertFalse(row['roots'])
        self.assertEqual(row['peer_coverage'],'counter_discontinuity')

    def test_queue_propagation_stays_on_one_witness_path(self):
        events=base()+list(fixture(7,None,(1,2),100))
        for seq,active in [(8,[0,1]),(9,[1,2]),(10,[0,2])]:
            for e in fixture(seq,duration=90):
                if e['rank'] not in active:
                    e.pop('previous_exchange',None)
                events.append(e)
        out=analyze(events,Config())
        self.assertEqual([e['kind'] for e in out],['S2','propagation','propagation'])
        self.assertEqual(out[-1]['overlap_ranks'],[1])
        self.assertEqual(out[-1]['global_upstream_roots'],[3])
        self.assertEqual(out[-1]['chain'],[7,8,9])

    def test_nonzero_common_work_precedes_broad_arrival_skew(self):
        f=list(fixture(7,4,None,100))
        for e in f:
            for field in ('start_mono_ns','mono_ns'):
                e[field]+=1000000000
        self.assertEqual(analyze(base()+f,Config()),[])

    def test_lost_endpoint_is_not_an_absence_witness(self):
        out=[]
        a=LiveAnalysis(Config(hang_s=.5),out.append)
        for e in base(): a.add(e)
        decl=[e for e in fixture(7) if e['phase']=='declared']
        for r,e in enumerate(decl):
            if r!=1:a.add(e)
        for t in (0,800000000):
            for r in (1,2,3):
                k=0 if r==1 else 3
                a.add(dict(decl[r],phase='peer_snapshot',mask=1<<k,
                    peer_progress=[[k,1,1,0,t,0]],mono_ns=decl[r]['mono_ns']+t))
            a.evaluate()
        self.assertFalse(out)


    def test_one_unreliable_admission_cannot_establish_a_cold_root(self):
        # A cold excursion remains visible. The same arrival pattern with
        # a supported reference can identify a rank, even on a single event.
        for prior in range(2, 9):
            start = [e for seq in range(1,prior+1) for e in fixture(seq)]
            out = []
            replay(start+list(fixture(prior+1,4,None,100)),out.append)
            self.assertEqual(len(out),1)
            if prior-1 <= 4:
                self.assertEqual((out[0]['kind'],out[0]['roots']),('undetermined',[]))
                self.assertEqual(out[0]['global_candidate_ranks'],[1])
                self.assertEqual(out[0]['admission_reference_count'],prior-1)
            else:
                self.assertEqual((out[0]['kind'],out[0]['roots']),('S1',[4]))
        # Absolute stalls and service witnesses have independent support.
        for delay, edge, cfg, expected in [(700,None,Config(hang_s=.5),'H1'),
                                            (100,(1,2),Config(),'S2')]:
            rows = []
            replay(list(fixture(1))+list(fixture(2))+list(fixture(3,4,edge,delay)),
                   rows.append,cfg=cfg)
            self.assertEqual([r['kind'] for r in rows],[expected])

    def test_admission_fence_bounds_each_single_replacement(self):
        from statistics import quantiles
        from ccld.analyzer.exchange_progress import _admission_support
        for size in range(5,20):
            samples = [i*i for i in range(size)]
            limit = _admission_support(samples)
            self.assertLess(limit,float('inf'))
            for i in range(size):
                for z in (0,2,1000,10**15):
                    changed = samples[:i]+[z]+samples[i+1:]
                    q1,_,q3 = quantiles(changed,n=4,method='inclusive')
                    self.assertLessEqual(q3+3*(q3-q1),limit)

    def test_history_fence_covers_asymmetric_healthy_tail(self):
        from ccld.analyzer.exchange_progress import _history
        self.assertGreaterEqual(_history([0,0,0,0,0,6,7,8]), 6)
        self.assertEqual(_history([1,1,1,1,100]),1)

    def test_exchange_burst_drains_fifo_peers_before_eviction(self):
        from ccld.analyzer.live import _PullRound, RECORD_BYTES
        from ccld.analyzer.alltoall import ExchangeBook
        from collections import defaultdict
        # The old endpoint-at-a-time order needs 180 in-flight exchanges.
        # Fair dispatch must stay under the original bounded operation limit.
        events = defaultdict(list)
        for i in range(1,181):
            for e in fixture(i):
                events[e['rank']].append(e)
        out = []
        book = ExchangeBook(out.append, include_normal=True, max_ops=70)
        seen = defaultdict(int)
        class Receiver:
            def receive(self, ep, raw):
                for pos in range(0,len(raw),RECORD_BYTES):
                    idx = int.from_bytes(raw[pos:pos+4], 'little')
                    if seen[ep] != idx:
                        raise AssertionError('reordered source')
                    book.add(events[ep][idx])
                    seen[ep] += 1
        batch = _PullRound()
        for ep, rows in events.items():
            buf = bytearray(len(rows)*RECORD_BYTES)
            for i,e in enumerate(rows):
                pos = i*RECORD_BYTES
                buf[pos:pos+4] = i.to_bytes(4, 'little')
                buf[pos+8] = 15 if e['event']=='exchange' else 1
            batch.receive(ep,bytes(buf))
        batch.dispatch(Receiver())
        self.assertEqual(len(out),180)
        self.assertTrue(all(e.get('peer_coverage')=='complete' for e in out))
        self.assertEqual(book.cells,0)

    def test_unknown_lane_neither_erases_a_witness_nor_votes_on_time(self):
        # A worker switches threads with one completion not yet polled.
        # This does not erase a demonstrably late peer. Two unknowns can
        # make the same observation ambiguous. Neither is a new FIFO edge.
        for unknown, expected in [({0}, ['H1']), ({0, 1}, []), ({4}, [])]:
            events = base() + list(fixture(7, late=4, duration=900, previous=False))
            for e in events:
                if e['op_count']==6 and e['rank'] in unknown and e['phase']=='plan_seen':
                    e['mono_ns'] += 1000000000
            rows = analyze(events,Config(hang_s=.5))
            self.assertEqual([d['kind'] for d in rows],expected)
            if expected:
                self.assertEqual(rows[0]['roots'],[4])
                self.assertEqual(rows[0]['admission_unknown_ranks'],[0])
                self.assertTrue(rows[0]['entry_excess_is_lower_bound'])

    def test_unknown_gap_bound_covers_every_completion_order(self):
        from itertools import product
        from ccld.analyzer.exchange_progress import _admission_fence, _cut
        for n in (4, 5, 6, 7):
            for missing in range(0,n//2+1):
                observed = [3,7,1,1,46,2,9][:n-missing]
                bound = _admission_fence(observed,n)
                for filled in product((0,1,3,11,10**12),repeat=missing):
                    self.assertGreaterEqual(bound,_cut(observed+list(filled)))
                if not missing:
                    self.assertEqual(bound,_cut(observed))
