"""Owner sizing, local admission evidence and optional native PP checks."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ccld.analyzer.admission_order import OrderCheck, Schedule
from ccld.analyzer.calibrate import Capture, calibrate, read_sample
from ccld.analyzer.capacity import assess, choose, select_profile, PressureWatch
from ccld.analyzer.ccld_analyze import Config
from ccld.analyzer.live import Endpoint, make_analysis
from ccld.tests.test_hierarchy import binary_arrival
from ccld.tests.test_native_pipeline import LAYOUT, MS, endpoint, record


def trial(k, ms, **extras):
    return dict(workers=k,correct=True,service_ms=[ms]*32,**extras)


class Selection(unittest.TestCase):
    def test_global_review_budget(self):
        from ccld.analyzer.capacity import apportion
        from itertools import product
        for counts in product(range(6),repeat=4):
            for total in (4,5,8,10,24):
                seats=apportion(total,counts)
                self.assertEqual(sum(seats),min(total,sum(counts)))
                self.assertTrue(all(int(n>0)<=k<=n for k,n in zip(seats,counts)))
        self.assertEqual(apportion(128,[750,750,0,0]),[64,64,0,0])
        with self.assertRaises(ValueError):
            apportion(3,[0,1,2,4])

    def test_fifo_keeps_burst_order(self):
        a=assess([40,40,1,1],25)
        b=assess([40,1,40,1],25)
        self.assertGreater(a['max_lag_ms'],b['max_lag_ms'])
        self.assertFalse(a['meets'])
        for seq in [[], [-1], [float('nan')]]:
            with self.assertRaises(ValueError):
                assess(seq,25)

    def test_min_cost_and_worst_trial(self):
        rows=[trial(1,20),trial(2,5),trial(3,4),trial(6,1)]
        self.assertEqual(choose(rows,25,7)['workers'],2)
        self.assertEqual(choose(rows+[trial(2,29)],25,7)['workers'],3)
        self.assertEqual(choose(rows+[trial(2,4,gaps=1)],25,7)['workers'],3)
        self.assertEqual(choose(rows,25,2)['reason'],'overload_best_effort')
        self.assertEqual(choose(rows+[trial(1,8)],25,7)['workers'],2)
        self.assertEqual(choose(rows[1:]+[trial(1,15)],25,7)['workers'],1)
        with self.assertRaises(ValueError):
            choose([trial(1,1,gaps=1),trial(4,4)],25,3)

    def test_hysteresis(self):
        seen=[]
        watch=PressureWatch(25,seen.append,window=4)
        for i in range(8):
            watch.add(26,True)
        for i in range(8):
            watch.add(1,True)
        self.assertEqual([x['kind'] for x in seen],['recalibrate'])
        for i in range(4):
            watch.add(1,True)
        self.assertEqual(seen[-1]['kind'],'pressure_cleared')

    def test_private_prefix_and_config(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'prefix'
            cap=Capture(path,LAYOUT,25)
            with self.assertRaises(FileExistsError):
                Capture(path,LAYOUT,25)
            cap.record([SimpleNamespace(records=binary_arrival())],True)
            for _ in range(18):
                cap.record([],True)
            cap.close()
            self.assertEqual(path.stat().st_mode&0o077,0)
            cfg=Config(hang_s=.5)
            doc=calibrate(path,LAYOUT,[1,2],3,cfg)
            self.assertEqual(len(doc['trials']),4)
            self.assertTrue(all(t['correct'] for t in doc['trials']))
            plan=select_profile(json.loads(json.dumps(doc)),LAYOUT,25,3,cfg)
            self.assertEqual(plan['workers'],1)
            with self.assertRaises(ValueError):
                select_profile(doc,LAYOUT,25,3,Config())
            with self.assertRaises(ValueError):
                select_profile(doc,LAYOUT,50,3,cfg)
            with self.assertRaises(ValueError):
                select_profile(doc,{},25,3,cfg)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                read_sample(path,LAYOUT)

    def test_partial_capture_fails_closed(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'prefix'
            cap=Capture(path,LAYOUT,25)
            cap.record([SimpleNamespace(records=binary_arrival())],False)
            for _ in range(18):
                cap.record([],True)
            cap.close()
            with self.assertRaisesRegex(ValueError,'partial pull'):
                read_sample(path,LAYOUT)


class Prefix(unittest.TestCase):
    def test_exact_and_retract(self):
        cursor=Schedule(5)
        tp=('tp','b')
        pp=('pp','a','recv',3)
        for i in range(1,4):
            cursor.enter(10*i,10*i,'tp',tp,i,('allreduce',2))
            cursor.enter(10*i+1,10*i+1,'pp',pp,i,('recv',2))
            self.assertIsNone(cursor.prediction())
            cursor.enter(10*i+2,10*i+2,'dp',('dp','d'),i,('reduce',4))
        self.assertIsNone(cursor.poll(150*MS))
        msg=cursor.poll(170*MS)
        check=OrderCheck()
        check.update(msg)
        row=dict(kind='same_rank_late',ranks=[5],candidates=[
            dict(axis='pp',key=['a','recv',3,4]),dict(axis='tp',key=['b',4])])
        self.assertTrue(check.resolve(row,set())['tentative'])
        self.assertEqual(check.resolve(row,set())['domain'],'tp')
        self.assertIs(check.resolve(row,{'b'}),row)
        row['candidates'][0]['key'][2]=9
        self.assertIs(check.resolve(row,set()),row)
        cursor.enter(41,180*MS,'tp',tp,6,('allreduce',2))
        check.update(cursor.poll(180*MS))
        self.assertNotIn(5,check.cursors)
        self.assertIsNone(cursor.prediction())

    def test_unsafe_review_limit(self):
        from ccld.analyzer.hierarchy import HierarchicalAnalysis
        with self.assertRaises(ValueError):
            HierarchicalAnalysis(Config(),None,1,dict(LAYOUT,pp_review_limit=1))


@unittest.skipUnless((Path(__file__).parents[1]/'analyzer'/'_dense_batch.so').exists(),'optional local C++ backend')
class NativeLedger(unittest.TestCase):
    def build(self,workers=1,layout=LAYOUT):
        self.rows=[]
        a=make_analysis(Config(),self.rows.append,workers,pipeline_layout=dict(layout,
                        dense_batch_v1=True,aggregate_concurrent_pp=True,pp_review_limit=1))
        self.addCleanup(a.pool.close)
        return a

    def test_checkpoint_restores_compact_pair(self):
        a=self.build(2)
        a.receive(Endpoint('local',1),binary_arrival())
        for i in range(18):
            a.tick(i*10*MS)
        victim=a.pool.owners[0].child
        victim.terminate()
        victim.join()
        a.tick(510*MS,False)
        self.assertFalse(any(row['roots'] for row in self.rows))
        a.tick(540*MS)
        a.tick(600*MS)
        self.assertEqual([r['roots'] for r in self.rows if r['roots']],[[1]])
        self.assertEqual(a.hierarchy_stats()['review_expanded'],1)
        self.assertEqual(a.events['entered'],1)

    def test_same_rank_concurrency_and_quiet(self):
        layout=dict(hosts={str(i):str(i) for i in range(3)},
                    communicators={'000000000000000a':dict(ranks=[0,1,2],axis='pp',period=1)})
        a=self.build(layout=layout)
        def send(*events):
            for e in events:
                e.nranks=3
                a.receive(Endpoint('local',1),bytes(e))
        send(*(record(1,10,0,i,0) for i in range(3)))
        send(endpoint(2,0,1,b'Send',1,MS),endpoint(2,1,2,b'Send',1,MS),
             endpoint(2,2,1,b'Recv',1,MS))
        a.tick(0)
        a.tick(510*MS)
        self.assertEqual(a.stats['review_busy'],1)
        send(endpoint(4,1,2,b'Send',1,550*MS),endpoint(4,2,1,b'Recv',1,550*MS))
        a.tick(550*MS)
        a.tick(624*MS)
        self.assertFalse(any(r['roots'] for r in self.rows))
        a.tick(625*MS)
        self.assertEqual([r['roots'] for r in self.rows if r['roots']],[[1]])

    def test_corrupt_batch(self):
        from ccld.analyzer.dense_batch import ROW
        a=self.build()
        with self.assertRaises(ValueError):
            a.receive_local_batch(b'x')
        a.receive_local_batch(ROW.pack(10,1,1,0,0,0,0,2,1,12))
        with self.assertRaises(ValueError):
            a.tick(0)
        self.assertFalse(self.rows)


class ElasticTests(unittest.TestCase):
    def test_hysteresis_and_exclusions(self):
        from ccld.analyzer.elastic import Controller
        c=Controller([1,2,4],1,25,4,{1:25,2:26,4:15})
        def window(value,pending=False):
            return [c.sample(value,True,pending) for _ in range(4)][-1]
        self.assertIsNone(window(28))
        self.assertEqual(c.warm,4)
        self.assertIsNone(c.sample(1,False))
        self.assertIsNone(c.warm)
        self.assertIsNone(window(28))
        self.assertEqual(window(28)['target'],4)
        c.acknowledge(4,25)
        for i in range(7):
            self.assertIsNone(window(1,True))
        for i in range(3):
            self.assertIsNone(window(1))
        self.assertEqual(window(1)['target'],1)
        c.acknowledge(1,40)
        for i in range(3):
            self.assertIsNone(window(30))
        self.assertEqual(window(30)['target'],4)

    def test_no_advantage_no_growth(self):
        from ccld.analyzer.elastic import Controller
        c=Controller([1,2],1,25,4,{1:25,2:26})
        out=[c.sample(30,True) for _ in range(12)]
        self.assertEqual([r['reason'] for r in out if r],['capacity_exhausted'])

    def test_restore_and_rejection_on_a_live_pair(self):
        from ccld.analyzer.elastic import TransferRejected
        items=[]
        a=make_analysis(Config(),items.append,1,pipeline_layout=dict(LAYOUT,elastic_v1=dict(shards=2)))
        self.addCleanup(a.pool.close)
        a.receive(Endpoint('t',0),binary_arrival())
        a.tick(0)
        a.pool.max_bytes=1
        with self.assertRaises(TransferRejected):
            a.pool.resize(2)
        self.assertEqual(a.pool.count,1)
        a.pool.max_bytes=2**26
        a.pool.prepare(2)
        a.pool.resize(2)
        a.tick(530*MS)
        a.pool.resize(1)
        a.tick(560*MS)
        self.assertEqual([r['roots'] for r in items if r['roots']],[[1]])
        self.assertEqual(a.hierarchy_stats()['migrations'],2)
