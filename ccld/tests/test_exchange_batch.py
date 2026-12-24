"""Check batch and ordinary exchange decoding on the same 2088-byte inputs."""
import struct
import unittest
from types import SimpleNamespace

from ccld.tests.test_exchange_proof import fixture
from ccld.analyzer.ccld_analyze import Config
from ccld.analyzer.exchange_batch import native
from ccld.analyzer.live import LiveAnalysis, WaitDecoder
from ccld.tools.decode_ccld_binary import Event


def wire(e):
    n = e['world_size']
    declared = e['phase']=='declared'
    record = Event(0x444c4343, 1, 15, 0x31413241, 171, e['op_count'], e['mono_ns'],
                   e['start_mono_ns'], e.get('previous_exchange', 0), e.get('mask', 0),
                   0, e['rank'], n, 0, n, 1 if declared else 6, 0, 2)
    raw = bytearray(bytes(record))
    if declared:
        for j,pair in enumerate(e['pairs']):
            struct.pack_into('<QQ', raw, 296+16*j, *pair)
    else:
        for idx,stage,count,done,wait,local in e['peer_progress']:
            offset = 296 + 56*(idx//2)
            direction = idx%2
            raw[offset+direction] = stage
            raw[offset+4+direction] = count
            for k,v in enumerate((done,wait,local)):
                struct.pack_into('<Q',raw,offset+8+16*k+8*direction,v)
    return bytes(raw)


def change(raw, offset, value, code='Q'):
    data = bytearray(raw)
    struct.pack_into('<'+code,data,offset,value)
    return bytes(data)


def run(frames, batch):
    rows = []
    live = LiveAnalysis(Config(baseline_scope='signature',single_operation_proof=True), rows.append)
    live.exchanges.include_normal = True
    ep = SimpleNamespace(decoder=WaitDecoder(defer_channels=True))
    for i in range(0,len(frames),7):
        buf = b''.join(frames[i:i+7])
        if batch:
            live.receive(ep,buf)
        else:
            live._ordinary(ep.decoder,buf)
    ep.decoder.finish()
    book = live.exchanges
    book.close()
    return (dict(live.events),dict(live.completed),rows,book.cells,len(book.pending)),book.packed_seals


class ExchangeBatchTests(unittest.TestCase):
    def setUp(self):
        self.frames = [wire(e) for i in range(1,7) for e in fixture(i) if e['event']=='exchange']

    def compare(self, frames):
        ordinary,_ = run(frames, False)
        result,seals = run(frames, True)
        self.assertEqual(ordinary,result)
        self.assertEqual(result[-2:],(0,0))
        return result[2],seals

    def test_faults_and_sparse_edges(self):
        for late,edge in [(None,None),(4,None),(None,(1,2)),(4,(1,2))]:
            with self.subTest(late=late,edge=edge):
                rows,seals = self.compare(self.frames+[wire(e) for e in fixture(7,late,edge,100)])
                self.assertTrue(rows)
                if native():
                    self.assertGreater(seals,0)

    def test_mismatch_incomplete_overlap_and_snapshots(self):
        a = self.frames
        # Row for rank 4, transfer from rank 0. The old terminal bytes
        # cannot repair a mismatch in the declared receive size.
        rows,_ = self.compare(a[:-2]+[change(a[-2],304,101)]+a[-1:])
        self.assertIn('H2',[r.get('kind') for r in rows])
        snap = change(a[-1],88,5,'I')
        for suffix in ([],[snap],[snap,snap,a[-1]], [a[-2],a[-1]],
                       [change(a[-1],304,13)]):
            with self.subTest(n=len(suffix)):
                self.compare(a[:-1]+suffix)


    def test_fixed_size_terminal_not_mistaken_for_empty_exchange(self):
        frames = []
        for event in fixture(1):
            if event['event'] != 'exchange':
                continue
            if event['phase'] == 'declared':
                event['pairs'] = [[256,256] for _ in event['pairs']]
            else:
                for entry in event['peer_progress']:
                    entry[3] = 256
            frames.append(change(wire(event),96,1,'I'))
        rows, seals = self.compare(frames)
        self.assertEqual(rows[0]['observed_directions'],40)
        self.assertEqual(rows[0]['peer_coverage'],'complete')
        self.assertEqual(rows[0]['plan_coverage'],'remote_plans_observed')

    def test_cache_collisions_across_sequences_and_communicators(self):
        # Same routing slot, three different operations. None may be
        # substituted for a different communicator or retired twice.
        one = self.frames[:10]
        two = [change(e,16,175) for e in one]
        three = [change(e,24,257) for e in one]
        rows, seals = self.compare([v for group in zip(one,two,three) for v in group])
        self.assertEqual(len(rows),3)

    def test_uneven_fifo_overflow_and_deferred_terminal(self):
        from ccld.analyzer import live
        def collect(native_path):
            rows = []
            machine = live.LiveAnalysis(Config(baseline_scope='signature'),rows.append)
            book = machine.exchanges
            book.include_normal = True
            book.max_cells = 140
            book.max_ops = 4
            ep = [live.Endpoint('local',i) for i in range(2)]
            parts = [[],[]]
            for seq in range(1,66):
                for e in fixture(seq):
                    if e['event'] == 'exchange':
                        parts[e['rank']%2].append(wire(e))
            batch = live._PullRound()
            for p,events in zip(ep,parts):
                batch.receive(p,b''.join(events))
            if native_path:
                batch.dispatch(machine)
            else:
                for endpoint,raw,begin,end in batch.ranges():
                    machine._ordinary(endpoint.decoder,raw[begin:end])
            book.close()
            self.assertEqual((book.cells,len(book.pending)),(0,0))
            if native_path and getattr(native(),'vector_ingest',False):
                self.assertGreater(book.router.accepted,0)
                self.assertFalse(any(book.router.owners))
            return dict(machine.events),dict(machine.completed),rows
        self.assertEqual(collect(True),collect(False))


    def test_invalid_self_mask_fails_closed(self):
        a = self.frames
        val = struct.unpack_from('<Q',a[-1],56)[0]
        for fast in (True,False):
            with self.assertRaises(ValueError):
                run(a[:-1]+[change(a[-1],56,val|256)],fast)


    def test_snapshot_active_queued_and_reordered_duplicate(self):
        # Repeated equal-byte snapshots must keep the earliest and latest
        # wait counters for each active direction. Other lanes are queued.
        a = self.frames
        obs = list(fixture(6))[-1]
        def snapshot(stamp, wait, active):
            samples = [[idx, int(active and idx==1), parts, 0,
                        wait if active and idx==1 else 0, 0]
                       for idx,stage,parts,done,delay,ticks in obs['peer_progress']]
            return change(wire(dict(obs,peer_progress=samples,
                               mono_ns=obs['start_mono_ns']+stamp)),88,5,'I')
        queued = snapshot(4,0,False)
        first = snapshot(10,20,True)
        last = snapshot(100,90,True)
        self.compare(a[:-1]+[last,queued,first,last,a[-1]])
        self.compare(a[:-2]+[first,queued,last]+a[-2:])
        self.compare(a[:-1]+[queued,first,last])

    def test_exit_before_receivers_can_publish_final_plans(self):
        from ccld.tests.test_exchange_boundaries import exchange, init
        from ccld.tools.decode_ccld_binary import decode_record
        for batch in (False, True):
            seen = []
            live = LiveAnalysis(Config(), seen.append)
            ep = SimpleNamespace(decoder=WaitDecoder(defer_channels=True))
            first = list(exchange('AllToAllv',1,10))
            comm = decode_record(wire(first[0]))['comm_hash']
            for e in init():
                live.exchanges.add(dict(e,comm_hash=comm))
            frames = [wire(e) for e in first]
            for e in exchange('AllToAllv',2,20,skip=True):
                if e['phase']!='declared':
                    continue
                frames.append(wire(e))
                if e['rank'] not in (0, 3):
                    continue
                arcs = [[2*j+1, 1, 2, 0, 25, 0] if j==2 else [2*j+1, 2, 2, b, 0, 0]
                        for j,(_,b) in enumerate(e['pairs']) if j!=e['rank']]
                snap = dict(e,phase='peer_snapshot',mono_ns=35*10**6,
                            peer_progress=arcs,mask=sum(1<<a[0] for a in arcs))
                snap.pop('previous_exchange',None)
                frames.append(change(wire(snap),88,5,'I'))
            for i in range(0,len(frames),4):
                buf = b''.join(frames[i:i+4])
                if batch:
                    live.receive(ep,buf)
                else:
                    live._ordinary(ep.decoder,buf)
            book = live.exchanges
            book.add(dict(event='rank_stream_lost', comm_hash=comm, mono_ns=70*10**6,
                          rank=2, world_size=6, op_count=1, host='a', process_exited=True))
            book.poll()
            book.close()
            self.assertEqual([(x['global_roots'],x['global_exit_witness_ranks']) for x in seen
                              if x.get('kind')=='H1'], [([14],[12,15])])

    def test_poll_after_hang_keeps_native_owner_until_close(self):
        if not native() or not native().vector_ingest:
            self.skipTest("vector extension unavailable")
        output = []
        live = LiveAnalysis(Config(hang_s=.01), output.append)
        ep = SimpleNamespace(decoder=WaitDecoder(defer_channels=True))
        book = live.exchanges
        live.receive(ep,b''.join(self.frames))
        wave = list(fixture(7, duration=100))
        live.receive(ep,b''.join(wire(e) for e in wave
                                 if e['phase']=='declared' and e['rank']!=4))
        key, = book.pending
        owner = book.pending[key]
        for tick in (1,15,25,45):
            for row in wave:
                if row['phase']=='declared' or row['rank']==4:
                    continue
                samples = [[i,int(i==9),parts,0,tick*100 if i==9 else 0,0]
                           for i,stage,parts,done,delay,ticks in row['peer_progress']]
                stamp = row['start_mono_ns']+tick*10**6
                live.receive(ep,change(wire(dict(row,mono_ns=stamp,peer_progress=samples)),
                                       88,5,'I'))
            book.poll()
            self.assertIs(book.pending[key],owner)
        self.assertEqual(book.packed_fallbacks,0)
        self.assertEqual([(r['kind'],r['roots']) for r in output if r.get('provisional')],
                         [('H1',[4])])
        live.receive(ep,b''.join(wire(e) for e in wave if e['phase']!='declared' or e['rank']==4))
        book.close()
        self.assertEqual(sum(r.get('earlier_provisional')==['H1'] for r in output),1)
        self.assertEqual(book.cells,0)

    def test_pure_python_fallback(self):
        from unittest.mock import patch
        with patch('ccld.analyzer.exchange_batch.native', return_value=None):
            self.assertEqual(self.compare(self.frames)[1],0)

class AdmissionBoundsTests(unittest.TestCase):
    def test_idle_certificate_bounds_all_release_instants(self):
        from itertools import product
        from ccld.analyzer.exchange_progress import _cut, _idle_bounds
        # Each host has its own arbitrary epoch. The envelope has to hold
        # even when a completion is published after the next submission.
        starts = {r:1000+r*10**13 for r in range(5)}
        prev = dict(starts={r:s-(r+1)*19 for r,s in starts.items()},
                    ends={r:s+11-r*13 for r,s in starts.items()})
        lower, center, spread = _idle_bounds(starts,prev)
        ranges = [range(lower[r],s-prev['starts'][r]+1,9) for r,s in starts.items()]
        for gaps in product(*ranges):
            self.assertLessEqual(_cut(list(gaps)),center+spread)
        prev['starts'].pop(0)
        self.assertIsNone(_idle_bounds(starts,prev))

    def test_same_stall_different_release_precision(self):
        from ccld.tests.test_exchange_proof import base
        from ccld.analyzer.alltoall import replay
        # Identical observed receiver wait. Vary just the last predecessor's
        # possible release interval, not the observed start of the successor.
        for width, kind in [(1,'S1'), (5,'undetermined')]:
            history = base()
            for e in history:
                if e['op_count'] == 6 and e['phase'] == 'plan_seen':
                    e['mono_ns'] = e['start_mono_ns'] + width*10**6
            rows = []
            for event in fixture(7,4,None,100):
                for name in ('start_mono_ns','mono_ns'):
                    event[name] += 10**9
                if event['phase']=='plan_seen' and event['rank']!=4:
                    for dt in (1,31):
                        rows.append(dict(event,phase='peer_snapshot',mask=1<<9,
                                         mono_ns=event['start_mono_ns']+dt*10**6,
                                         peer_progress=[[9,1,1,0,dt,0]]))
                rows.append(event)
            out = []
            replay(history+rows,out.append,cfg=Config())
            self.assertEqual([r['kind'] for r in out],[kind])
            if kind == 'undetermined':
                self.assertFalse(out[0]['roots'])
                self.assertEqual(out[0]['global_candidate_ranks'],[1])
                self.assertIn('uncertainty',out[0]['reason'])

    def test_shift_alone_or_no_progress_without_wait_cannot_accuse(self):
        from ccld.analyzer.ccld_analyze import analyze
        from ccld.tests.test_exchange_proof import base
        for waiting, confirmed in ((0,False),(1,False),(3,True)):
            rows = []
            for event in fixture(7,4,None,100):
                for name in ('start_mono_ns','mono_ns'):
                    event[name] += 10**9
                if event['phase']=='plan_seen' and event['rank']!=4:
                    for dt in (1,31):
                        # Receiver r is waiting on the sender's stage.
                        sample = dict(event,phase='peer_snapshot',mask=1<<9,
                                      mono_ns=event['start_mono_ns']+dt*10**6,
                                      peer_progress=[[9,1,1,0,dt if event['rank']<waiting else 1,0]])
                        rows.append(sample)
                rows.append(event)
            got = analyze(base()+rows,Config())
            self.assertEqual([(d['kind'],d['roots']) for d in got],
                             [('S1',[4])] if confirmed else [])
            if confirmed:
                self.assertTrue(got[0]['entry_excess_is_lower_bound'])
                self.assertEqual(got[0]['admission_bounds']['4']['held_peers'],3)


class LocalServiceChecks(unittest.TestCase):
    def test_require_independent_send_and_receive(self):
        from ccld.analyzer.exchange_progress import _paired_outlier
        obs = SimpleNamespace(terminal={})
        for src in range(9):
            for dst in range(9):
                if src != dst:
                    obs.terminal[src, 2*dst] = (4096, 0, 100, 1)
                    obs.terminal[dst, 2*src+1] = (4096, 100, 10, 1)
        tx, rx = (5, 6), (3, 11)
        obs.terminal[tx] = (4096, 0, 1500, 1)
        obs.terminal[rx] = (4096, 1500, 10, 1)
        def result(edits, late=(2,)):
            data = {**obs.terminal, **edits}
            data = {k: v for k, v in data.items() if v is not None}
            return set(_paired_outlier(SimpleNamespace(terminal=data), set(late), 4))
        self.assertEqual(result({}), {(5, 3)})
        self.assertFalse(result({}, (2, 3)))
        self.assertFalse(result({}, (5,)))
        for control in (
            {rx: None}, {rx: (4096, 100, 10, 1)}, {rx: (4096, 1500, 10, 2)},
            {tx: (4096, 1, 1500, 1)}, {rx: (2048, 1500, 10, 1)},
            {tx: (8192, 0, 1500, 1), rx: (8192, 1500, 10, 1)},
            {(5, 8): (4096, 0, 1500, 1)},
            {(6, 8): (4096, 0, 1500, 1), (4, 13): (4096, 1500, 10, 1)},
            {(3, 2*p+1): (4096, 900, 10, 1) for p in [0, 1, 4, 6, 7, 8]},
        ):
            with self.subTest(control=control):
                self.assertFalse(result(control))

    def test_positive_receivers_must_have_independent_support(self):
        from ccld.analyzer.exchange_progress import _matched_receivers
        data = {}
        for s in range(9):
            for r in range(9):
                if s != r:
                    data[s, 2*r] = (128, 0, 40, 1)
                    data[r, 2*s+1] = (128, 15, 40, 1)
        def check(signals, **kw):
            obs = SimpleNamespace(terminal=data.copy())
            for r in signals:
                obs.terminal[r, 1] = kw.get('signal', (128, 300, 40, 1))
            if kw.get('common'):
                for r in signals:
                    obs.terminal[r, 2*(r%8 + 1)+1] = (128, 200, 40, 1)
            return _matched_receivers(obs, 0, dict.fromkeys(range(9), kw.get('span', 100)), 40, 4)
        all_peers = range(1, 9)
        self.assertEqual(check(range(1, 6))['agreeing_receivers'], list(range(1, 6)))
        self.assertFalse(check(range(1, 5)))
        self.assertFalse(check(all_peers, common=True))
        self.assertFalse(check(all_peers, span=40))
        for size, ticks, parts in [(0, 300, 1), (100, 300, 1), (128, 60, 1), (128, 300, 2)]:
            self.assertFalse(check(all_peers, signal=(size, ticks, 40, parts)))


class ExchangePrefetch(unittest.IsolatedAsyncioTestCase):
    async def test_network_read_may_overlap_but_never_commit_ahead(self):
        from ccld.analyzer import live
        from ccld.tools.live_transport import Pull, RECORD_BYTES
        from unittest.mock import patch
        import asyncio
        for error in ('', 'restart', 'decoder', 'overflow'):
            ep = live.Endpoint('local', 1)
            stop, closed = asyncio.Event(), asyncio.Event()
            trace = []
            raw = bytearray(RECORD_BYTES)
            raw[8] = 15

            async def read(host, port, token, cursor, timeout, connection):
                trace.append(('read', cursor))
                if cursor:
                    try:
                        if error == 'decoder':
                            await asyncio.Future()
                        stop.set()
                    finally:
                        closed.set()
                epoch = b'2' if error == 'restart' and cursor else b'1'
                over = 2 if error == 'overflow' and cursor else 0
                return Pull(epoch, over, 2, 0, 0, bytes(raw))

            analysis = live.LiveAnalysis(Config(), lambda row: None)

            def receive(endpoint, records):
                trace.append(('apply', endpoint.cursor))
                if error == 'decoder':
                    raise ValueError('decoder failed')

            async def process(allow_partial_hang):
                trace.append(('cut', ep.cursor))

            async def finish(endpoints):
                trace.append(('finish', ep.cursor))

            analysis.receive, analysis.process, analysis.finish = receive, process, finish
            with patch.object(live, 'pull', read):
                call = live.monitor_streams([ep], None, analysis, .01, 1., stop, [None])
                if error:
                    with self.assertRaisesRegex(ValueError, 'decoder failed|restarted|outside'):
                        await asyncio.wait_for(call, 2)
                else:
                    await asyncio.wait_for(call, 2)
            expected = [('read', 0), ('read', 1), ('apply', 1)]
            if error != 'decoder':
                expected.append(('cut', 1))
            if not error:
                expected += [('apply', 2), ('cut', 2), ('finish', 2)]
            self.assertEqual(trace, expected)
            self.assertTrue(closed.is_set())

class BalancedDecode(unittest.IsolatedAsyncioTestCase):
    async def test_asymmetric_senders_never_skip_or_repeat_a_record(self):
        import asyncio
        from unittest.mock import patch
        from ccld.analyzer import live
        from ccld.tools.live_transport import Pull, RECORD_BYTES
        # One source produces three parts per transfer, one just a single part.
        # Fixed-size reads alone would leave ~2000 operations open here.
        stop = asyncio.Event()
        stop.set()
        calls = [0, 0]
        counts = (4096, 12288)
        endpoints = [live.Endpoint(str(i), i) for i in range(2)]
        raw = []
        for i, n in enumerate(counts):
            b = bytearray(n*RECORD_BYTES)
            for index in range(n):
                struct.pack_into('<QB', b, index*RECORD_BYTES, index, 15)
            raw.append(bytes(b))
        async def read(host, port, token, cursor, timeout, connection):
            self.assertEqual(cursor, calls[port])
            end = min(cursor+4096, counts[port])
            calls[port] = end
            return Pull(b'a', 0, counts[port], 0, 0,
                        raw[port][cursor*RECORD_BYTES:end*RECORD_BYTES])
        forwarded = [0, 0]
        cuts = []
        analysis = live.LiveAnalysis(Config(), lambda r: None)
        def receive(endpoint, data):
            index = endpoint.port
            start = forwarded[index]
            size = len(data)//RECORD_BYTES
            self.assertEqual(data, raw[index][start*RECORD_BYTES:(start+size)*RECORD_BYTES])
            forwarded[index] += size
        async def process(allow_partial_hang):
            cuts.append((allow_partial_hang, *forwarded))
        async def finish(e):
            self.assertEqual(forwarded, list(counts))
        analysis.receive, analysis.process, analysis.finish = receive, process, finish
        with patch.object(live, 'pull', read):
            await asyncio.wait_for(live.monitor_streams(endpoints, None, analysis, 0, 1, stop,
                                                       [None, None]), 3)
        self.assertEqual(calls, list(counts))
        self.assertEqual(cuts[-1], (True, *counts))
        self.assertTrue(all(not ok and abs(3*a-b)<=3 for ok,a,b in cuts[:-1]))
        self.assertGreater(len(cuts), 1)

    def test_memory_bound_and_no_deferral_on_gap(self):
        from ccld.analyzer import live
        from ccld.tools.live_transport import RECORD_BYTES
        a, b = live.Endpoint('a', 1), live.Endpoint('b', 1)
        q = live._IngressBalance(512)
        q.ends = {id(a): 40000, id(b): 600000}
        page = (b'X'*8+b'\x0f'+bytes(RECORD_BYTES-9))*512
        expected = [bytearray(), bytearray()]
        delivered = [bytearray(), bytearray()]
        seen_holds = 0
        for i in range(14):
            cut = live._PullRound()
            for idx, ep in enumerate((a,b)):
                if not q.hold(ep):
                    data = bytes([i]) + page[1:]
                    ep.cursor += 512
                    expected[idx].extend(data)
                    cut.receive(ep, data)
                else:
                    seen_holds += 1
            q.schedule(cut, [a, b], False, False)
            self.assertLess(q.size(), 2*512)
            for ep,data in cut.inputs:
                delivered[int(ep is b)].extend(data)
        self.assertGreater(seen_holds,0)
        cut = live._PullRound()
        q.schedule(cut, [a,b], False, ['b'])
        for ep,data in cut.inputs:
            delivered[int(ep is b)].extend(data)
        self.assertEqual(expected, delivered)
        self.assertEqual(q.size(), 0)


class ExchangeGapReason(unittest.TestCase):
    def test_fence_source_is_not_a_fault_root(self):
        from ccld.tests.test_alltoall import row, review
        from ccld.analyzer.results import compact
        init = [dict(event='comm_init', comm_hash='a', world_size=3, rank=r,
                     global_world_size=6, global_rank=r+3) for r in range(3)]
        for why in ('p2p_plan_capacity', 'p2p_event_query_failed', ''):
            fence = row(2)
            del fence['pairs']
            fence.update(phase='unobserved', reason=why, mask=1)
            found, = review(init+[row(i) for i in range(3)]+[fence])
            self.assertEqual(found['roots'], [])
            self.assertEqual(found['plan_coverage'], 'incomplete')
            self.assertEqual(found['reason'], 'missing peer observation')
            self.assertEqual(compact(found)['first_unobserved'], dict(
                rank=2, global_rank=5, peer_base=0, direction_mask=1,
                reason=why or 'unspecified'))
