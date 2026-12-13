"""Exercise the two independent clocks, the native record and the real coordinator."""
import unittest
from unittest.mock import patch

from ccld.analyzer.ccld_analyze import Config
from ccld.analyzer.hierarchy import HierarchicalAnalysis
from ccld.analyzer.live import Endpoint, LiveAnalysis
from ccld.analyzer.wait_history import WaitHistory
from ccld.tools.decode_async_wait import WaitDecoder
from ccld.tools.decode_ccld_binary import Event, RECORD_BYTES
from ccld.tools.live_transport import NodeBuffer
from ccld.tools.pathvector.pp_attribution import PipelineLive
from ccld.tools.pathvector.evidence import Board, Registry
from ccld.tools.pathvector.pp_evidence import Evidence
from ccld.tools.wait_observation import evidence_record, observe_native_edge
from ccld.tests.test_live_pull import event
from ccld.tests.test_native_pipeline import LAYOUT, record, endpoint, MS

BASE = 10_000 * MS
HI = 1 << 63
C, P = f'{11:016x}', f'{10:016x}'


def delivery(pp=False, host=False, workers=0, compact=False, scenario='normal', order='same'):
    items = []
    layout = dict(LAYOUT, dense_batch_v1=compact)
    cfg = Config(hang_s=.50)
    a = (HierarchicalAnalysis(cfg, items.append, workers, layout)
         if workers else LiveAnalysis(cfg, items.append, layout))
    transport = Endpoint('test', 1)
    def push(e):
        raw = bytes(e)
        assert len(raw) == RECORD_BYTES
        a.receive(transport, raw)
    def cut(ms, complete=True):
        if workers:
            a.tick(BASE+ms*MS, complete)
        else:
            a.evaluate(complete, observer_ns=BASE+ms*MS)
    try:
        with patch('time.monotonic_ns', return_value=BASE):
            for c in (10, 11):
                for r in range(2):
                    push(record(1,c,0,r,BASE))
            if pp:
                push(endpoint(2,0,1,b'Send',1,BASE))
            cut(0)
            if not pp:
                push(event(3,0,1,BASE+525*MS,525*MS,comm=10))
            push(event(3,1,1,BASE+525*MS,(20 if scenario=='healthy' else 525)*MS,comm=11))
            cut(525)
            if scenario in ('ended', 'before_end'):
                if pp:
                    e = endpoint(4,0,1,b'Send',1,BASE+540*MS)
                    e.startNs = BASE
                    push(e)
                else:
                    push(event(4,0,1,BASE+540*MS,540*MS,comm=10))
                cut(540)
            if scenario == 'gap':
                push(record(7,10,1,0,BASE+540*MS))
            op = (HI if pp else 0) + (2 if scenario == 'wrong_op' else 1)
            src = (10, op, int(scenario=='wrong_rank'))
            dst = (11, 2 if scenario=='wrong_consumer' else 1, 0)
            began = BASE + {'ended':545,'after_entry':550}.get(scenario, 10)*MS
            b = NodeBuffer(20)
            b.native_wait_enabled = True
            b.native_edge(dst, src, 2, began, BASE+550*MS, host)
            def send_wait():
                for part in b.records[:b.end]:
                    e = Event.from_buffer_copy(part)
                    if scenario == 'legacy':
                        e.frameBytes = e.frameChannels = e.frameGroups = 0
                    push(e)
            def enter():
                e = Event.from_buffer_copy(event(2,0,1,BASE+550*MS,comm=11))
                if scenario == 'conflict':
                    e.count *= 2
                push(e)
            if order in ('wait_first', 'same'):
                send_wait()
            if order != 'wait_first':
                enter()
            if order == 'reverse':
                send_wait()
            cut(550, scenario!='partial')
            if scenario=='restart':
                replica = a.pool.owners[a.owner(C)]
                replica.child.terminate()
                replica.child.join()
            if order=='wait_first':
                enter()
            if order=='entry_first':
                send_wait()
            cut(3600 if scenario=='expired' else 575)
            send_wait()
            cut(3650 if scenario=='expired' else 600)
            cut(7100)
        return items
    finally:
        if workers:
            a.pool.close()


class TestDelivery(unittest.TestCase):
    def test_all_serial_orders(self):
        for pp in (False, True):
            for host in (False, True):
                for order in ('same', 'reverse', 'wait_first', 'entry_first'):
                    with self.subTest(pp=pp, host=host, order=order):
                        out = delivery(pp, host, order=order)
                        self.assertFalse([r for r in out if r['kind']=='witnessed_wait'])
                        revision, = [r for r in out if r['kind']=='wait_history']
                        self.assertEqual((revision['roots'], revision['waiter_global_rank']), ([],0))
                        self.assertEqual(revision.get('pp_source_ranks'), [1] if pp else None)
                        self.assertEqual(revision['wait_began_ns'], BASE+10*MS)

    def test_only_exact_datapoints_can_upgrade(self):
        for pp in (True,False):
            for scenario in ('healthy','wrong_consumer','wrong_rank','wrong_op','after_entry',
                             'legacy','ended','gap','conflict','expired'):
                with self.subTest(pp=pp, scenario=scenario):
                    out = delivery(pp, scenario=scenario, order='entry_first')
                    self.assertFalse([r for r in out if r['kind'] in ('witnessed_wait','wait_history')])
                    if scenario=='legacy':
                        self.assertTrue(any(r.get('reason')=='wait_start_unavailable' for r in out))

    def test_wait_replayed_after_completion(self):
        for pp in (False,True):
            for compact in (False,True):
                for name in ('before_end','partial','ended'):
                    with self.subTest(pp=pp,compact=compact,name=name):
                        out = delivery(pp, True, 1, compact, name, 'entry_first')
                        updates = [r for r in out if r['kind']=='wait_history']
                        self.assertEqual(len(updates), int(name!='ended'))
                        if name=='before_end':
                            self.assertEqual(updates[0]['producer_end_ns'], BASE+540*MS)

    def test_restart_while_waiting_for_record(self):
        out = delivery(True, True, 2, True, 'restart', 'entry_first')
        self.assertEqual(sum(r['kind']=='wait_history' for r in out), 1)
        self.assertEqual(sum(r['kind']=='owner_recovered' for r in out), 1)

    def test_old_and_bad_wire(self):
        raw = evidence_record((11,1,0), (10,1,0), 2, 1, 1, source=b'transparent_host')
        self.assertNotIn('wait_began_ns', WaitDecoder().consume(raw))
        raw = evidence_record((11,1,0), (10,1,0), 2, 1, 1, source=b'transparent_device',
                              began=BASE, observed=BASE+MS)
        e = Event.from_buffer_copy(raw)
        self.assertEqual(WaitDecoder().consume(raw)['wait_began_ns'],BASE)
        e.nowNs = BASE-1
        with self.assertRaises(ValueError):
            WaitDecoder().consume(bytes(e))

    def test_node_and_coordinator_distinguish_transparent_and_explicit(self):
        self.assertEqual(Event.reason.offset, 232)
        board = Board(Registry(LAYOUT), 'a')
        for c in (10,11):
            board.record(bytes(record(1,c,0,0,BASE)))
        args = ((11,1,0), (10,1,0), 2, 1)
        board.record(evidence_record(*args, 1, source=b'transparent_device',
                                     began=BASE+MS, observed=BASE+2*MS))
        self.assertFalse(board.local_waits)
        board.record(evidence_record(*args, 1))
        self.assertEqual(len(board.local_waits), 1)
        board.record(evidence_record(*args, 2))
        self.assertFalse(board.local_waits)

    def test_prior_process_incarnation(self):
        node = NodeBuffer(8)
        node.native_wait_enabled = True
        with patch('time.monotonic_ns', return_value=BASE):
            for c in (10,11):
                node.bind_rank((1,'new'),(c,0,2))
        request = dict(command='native_edge',producer=[P,1,0],consumer=[C,1,0],
                       began=BASE-1,observed=BASE,host=True)
        with self.assertRaises(ValueError):
            observe_native_edge(node,(1,'new'),request)
        self.assertEqual(node.end, 0)


class TestLifetime(unittest.TestCase):
    def test_alive_until_release_or_capacity(self):
        log = []
        e = Evidence(1,log.append)
        s = (P,HI+1,0)
        row = dict(witness=list(s), observed_ns=1, peer=0, source_rank=1)
        e.root(row,live=True)
        e.begin((C,1),0,1,live=True)
        now = 30_000*MS
        e.poll(now)
        self.assertIn(s,e.roots)
        e.wait(dict(comm_hash=C, op_count=1, producer_comm=P, producer_op=HI+1, producer_rank=0,
                    active=True),0,now)
        self.assertEqual(e.live_sources((C,1)),{s})
        e.release([s],now)
        self.assertFalse(e.live_sources((C,1)))
        e.sync({},now)
        e.poll(now+3001*MS)
        self.assertFalse(e.roots or e.pending or e.retired)
        e.root(row,live=True)
        e.root(dict(row, witness=[P,HI+2,0]),live=True)
        self.assertIn(P,e.gapped)
        self.assertEqual(log[-1]['reason'],'pipeline_root_capacity')

    def test_budget_and_retry(self):
        h = WaitHistory(capacity=8)
        h.budget = 2
        log = []
        pipeline = PipelineLive(LAYOUT,log.append)
        ready = [((C,n,0),(P,n,0),(1,3,'transparent_host'),3,1) for n in range(1,7)]
        sets = [h.request(ready if i==0 else [],i,pipeline,log.append) for i in range(4)]
        self.assertEqual(list(map(len,sets)),[2,2,2,0])
        self.assertEqual(len(set.union(*sets)),6)
        self.assertFalse(h.request([],4000*MS,pipeline,log.append))
        self.assertFalse(h.pending or h.retries)
        self.assertEqual(log[-1]['count'],6)
