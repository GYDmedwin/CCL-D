"""Native record routing, mixed dependency graph and owner recovery regressions."""
import asyncio
import json
import os
from pathlib import Path
import secrets
import signal
import sys
import tempfile
import unittest

from ccld.analyzer.ccld_analyze import Config
from ccld.analyzer.cross_domain import CrossDomainWaits, trace_frontier
from ccld.analyzer.live import make_analysis, Endpoint
from ccld.analyzer.rank_evidence import RankEvidence
from ccld.tools.live_transport import NodeBuffer, serve_pull
from ccld.tests.test_native_pipeline import LAYOUT, endpoint, record, MS


def binary_arrival():
    return (bytes(record(1, 10, 0, 0, 10)) + bytes(record(1, 10, 0, 1, 11)) +
            bytes(endpoint(2, 0, 1, b'Send', 1, 12)))


class TestHierarchicalCut(unittest.TestCase):
    def build(self):
        self.items = []
        a = make_analysis(Config(), self.items.append, 2, pipeline_layout=LAYOUT)
        self.addCleanup(a.pool.close)
        return a

    def test_restored_owner_does_not_emit_during_missing_cut_or_twice(self):
        a = self.build()
        a.receive(Endpoint('local', 1), binary_arrival())
        for i in range(18):
            a.tick(i * 10 * MS)
        self.assertTrue(a.pool.owners[0].checkpoint)
        victim = a.pool.owners[0].child
        victim.terminate()
        victim.join()
        a.tick(510 * MS, False)
        self.assertEqual([i['kind'] for i in self.items],['owner_recovering','owner_recovered'])
        self.assertFalse(any(i['roots'] for i in self.items))
        self.items.clear()
        a.tick(550 * MS)
        a.tick(630 * MS)
        self.assertEqual(len(self.items), 1)
        self.assertEqual(self.items[0]['roots'], [1])
        self.assertEqual(self.items[0]['kind'], 'pp_peer_late')
        self.assertEqual(a.pool.stats['restarts'], 1)
        self.assertEqual(a.events['comm_init'], 2)

    def test_bad_checkpoint_stops_without_a_partial_diagnosis(self):
        a = self.build()
        a.receive(Endpoint('local', 1), binary_arrival())
        for i in range(16):
            a.tick(i * MS)
        victim = a.pool.owners[0]
        victim.child.terminate()
        victim.child.join()
        (victim.directory / str(victim.checkpoint[0])).write_bytes(b'incomplete')
        with self.assertRaisesRegex(ValueError, 'integrity check'):
            a.tick(600 * MS)
        self.assertEqual([i['kind'] for i in self.items],['owner_recovering'])
        self.assertFalse(self.items[0]['roots'])

    def test_corrupt_and_duplicate_replies(self):
        a = self.build()
        a.tick(10 * MS)
        with self.assertRaises(ValueError):
            a.tick(9 * MS)
        with self.assertRaises(ValueError):
            a.receive(Endpoint('local', 1), b'partial')
        owner = a.pool.owners[0]
        sequence, data = owner.suffix[-1]
        owner.pipe.send_bytes(data)
        self.assertEqual(owner.read(sequence)[2]['active'], 0)
        owner.pipe.send_bytes(owner.suffix[0][1])
        with self.assertRaisesRegex(ValueError, 'out-of-order'):
            owner.read(sequence)

    def test_mixed_cycle_has_no_single_source(self):
        log = []
        edges = {('a',1): {(0,'b',1,1)}, ('b',1): {(0,'a',1,1), (0,'exit',1,1)}}
        cross = CrossDomainWaits()
        cross.resolve(edges, {k:(0,) for k in edges}, log.append, None)
        self.assertEqual(len(log), 2)
        for event in log:
            self.assertEqual(event['reason'], 'cyclic_wait_graph')
            self.assertFalse(event['upstream_candidates'])
        self.assertEqual(trace_frontier(0,{0:{1,2},1:{3},2:{3}}),([3],False))

    def test_gap_or_tie_does_not_choose_a_domain(self):
        for gap in (False,True):
            items = []
            rank = RankEvidence(items.append)
            rank.notice(dict(event='pp_root',scope='host_pre_enqueue_late',axis='pp',
                             source_rank=9,comm='a',direction='recv',peer=3,ordinal=2),0)
            rank.notice(dict(event='classification',scope='host_pre_enqueue_late',axis='tp',
                             ranks=[9],comm='b',op=3),0)
            rank.entry(dict(comm_hash='a',op='Recv',rank=1,native_p2p=True,peer=0,
                            mono_ns=40,peer_ordinal=2),[3,9])
            rank.entry(dict(comm_hash='b',rank=0,op_count=3,mono_ns=40),[9,8])
            rank.poll(100,{'b'} if gap else set())
            self.assertEqual(items[0]['kind'],'domain_ambiguous')
            self.assertEqual(items[-1]['kind'],'incomplete_domain' if gap else 'rank_local_order')
            self.assertIsNone(items[-1].get('first_observed_axis'))


class TestLiveHierarchy(unittest.IsolatedAsyncioTestCase):
    async def test_two_agent_cli_with_native_pp(self):
        await self.run_agents(False)

    @unittest.skipUnless((Path(__file__).parents[1]/'analyzer'/'_dense_batch.so').exists(),
                         'optional local C++ backend')
    async def test_two_agent_auto_capture_and_reuse(self):
        await self.run_agents(True)

    async def run_agents(self,adaptive):
        nodes, servers, flags = [], [], []
        token = secrets.token_bytes(32)
        for _ in range(2):
            node = NodeBuffer(32)
            nodes.append(node)
            server = await asyncio.start_server(
                lambda r,w,buf=node: serve_pull(r,w,buf,token), '127.0.0.1', 0)
            servers.append(server)
            flags.extend(['--node', '127.0.0.1:%s'%server.sockets[0].getsockname()[1]])
        with tempfile.TemporaryDirectory() as d:
            layout = Path(d) / 'layout.json'
            config = dict(LAYOUT)
            options = ['--decode-workers','2']
            if adaptive:
                config.update(dense_batch_v1=True,aggregate_concurrent_pp=True,pp_review_total=8)
                options = ['--decode-workers','auto','--record-owner-cuts',str(Path(d)/'capture')]
            layout.write_text(json.dumps(config))
            proc = await asyncio.create_subprocess_exec(
                sys.executable, '-m', 'ccld.analyzer.live', *flags, '--poll-s', '.02', '--baseline-ms', '1',
                '--pipeline-layout', str(layout), *options,
                cwd=Path(__file__).resolve().parents[2],
                env=dict(os.environ, CCLD_PULL_TOKEN=token.hex()),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                ready = await asyncio.wait_for(proc.stderr.readline(), 8)
                self.assertEqual(ready,b'CCLD_ANALYZER_READY\n')
                if adaptive:
                    plan = json.loads(await asyncio.wait_for(proc.stdout.readline(),6))
                    self.assertEqual(plan['reason'],'uncalibrated_inline')
                for i,node in enumerate(nodes):
                    node.append(bytes(record(1,10,0,i,0)))
                nodes[0].append(bytes(endpoint(2,0,1,b'Send',1,MS)))
                item = json.loads(await asyncio.wait_for(proc.stdout.readline(),6))
                self.assertEqual((item['kind'],item['roots']), ('pp_peer_late',[1]))
                nodes[1].append(bytes(endpoint(2,1,0,b'Recv',1,600*MS)))
                for i,node in enumerate(nodes):
                    node.append(bytes(endpoint(4,i,1-i,(b'Send',b'Recv')[i],1,620*MS)))
                    node.append(bytes(record(8,10,0,i,630*MS)))
                proc.send_signal(signal.SIGTERM)
                out, err = await asyncio.wait_for(proc.communicate(),8)
                self.assertEqual(proc.returncode,0,err)
                reports = [json.loads(s) for s in out.splitlines()]
                self.assertEqual(reports[-2]['native_bytes'],2088*8)
                self.assertEqual(reports[-1]['communicators_with_gaps'],0)
                self.assertEqual(reports[-1]['completed_operations'],dict(Send=1,Recv=1))
                if adaptive:
                    from ccld.analyzer.calibrate import calibrate
                    from ccld.analyzer.capacity import select_profile
                    doc=await asyncio.to_thread(calibrate,Path(d)/'capture',config,[1,2],3,Config())
                    self.assertTrue(all(r['correct'] for r in doc['trials']))
                    self.assertEqual(select_profile(doc,config,20,3,Config())['workers'],1)
            finally:
                for server in servers:
                    server.close()
                    await server.wait_closed()
                if proc.returncode is None:
                    proc.terminate()
                    await proc.wait()


class TestOperatorView(unittest.TestCase):
    def test_competing_dp_arrival_withdraws_without_merging(self):
        from ccld.analyzer.rank_evidence import RankView
        items = []
        board = RankView(items.append, aligned_dp=True)
        first = {'a':1, 'b':5}
        a = dict(event='classification', axis='dp', comm='a', op=2,
                 scope='compute_input_pending', ranks=[2])
        b = dict(a, comm='b', op=6, ranks=[9])
        board.accept(a,first,0)
        board.poll(90*MS,set())
        self.assertFalse(items)
        board.poll(130*MS,set())
        board.accept(b,first,140*MS)
        board.poll(250*MS,set(),True)
        self.assertEqual([r['kind'] for r in items], ['isolated_dp','dp_withdrawn','dp_unresolved'])
        self.assertEqual({v['comm'] for v in items[-1]['candidates']},{'a','b'})

    def test_no_alignment_contract_no_cohort(self):
        from ccld.analyzer.rank_evidence import RankView
        items = []
        board = RankView(items.append)
        board.accept(dict(event='classification',axis='dp',comm='a',scope='host_pre_enqueue_late',
                          ranks=[10],op=9),{},0)
        board.poll(500*MS,set(),True)
        self.assertFalse(items)

    def test_stale_close_and_conflicting_open(self):
        cross = CrossDomainWaits()
        row = dict(comm_hash='a',op_count=7,rank=2,wait_id=9,
                   producer_comm='b',producer_op=5,producer_rank=1,active=True)
        cross.add(row)
        cross.add(dict(row,active=False,producer_op=4))
        self.assertEqual(len(cross.active),1)
        with self.assertRaisesRegex(ValueError,'conflicting'):
            cross.add(dict(row,producer_op=3))
        cross.add(dict(row,active=False))
        self.assertFalse(cross.active)
