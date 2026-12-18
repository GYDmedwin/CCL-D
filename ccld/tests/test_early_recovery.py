"""Recovery publication, call identity and delayed DP input controls."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ccld.analyzer.call_boundary import BoundaryJoin, LocalBoundary, MS
from ccld.analyzer.ccld_analyze import Config
from ccld.analyzer.hierarchy import HierarchicalAnalysis
from ccld.tests.test_native_pipeline import LAYOUT


class EarlyBoundary(unittest.TestCase):
    def test_deferred_native_record_requires_bucket_count_and_freshness(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'calls'
            for number, (bucket, count, delay, age, gap, expected) in enumerate((
                    (1, 2, 1, 10, False, 1), (1, 2, 6, 10, False, 0),
                    (1, 4, 1, 10, False, 0), (2, 2, 1, 10, False, 0),
                    (1, 2, 1, 260, False, 0), (1, 2, 1, 10, True, 0))):
                probe = LocalBoundary(path, 0)
                row = dict(comm_hash='a', event='entered', rank=1, op='AllReduce',
                           op_count=2, count=2_000_000, mono_ns=(20+delay)*MS)
                probe.observe(row, {'a': ('dp', (1, 5))})
                if gap:
                    probe.observe(dict(comm_hash='a', event='dropped'), {})
                path.write_text(json.dumps(dict(global_rank=5, serial=number, pre_ready=True,
                                               ready_ns=30*MS, bucket=bucket, count=count*10**6,
                                               started_ns=15*MS, returned_ns=20*MS))+'\n')
                self.assertEqual(len(list(probe.poll((30+age)*MS))), expected)
                self.assertEqual(list(probe.poll(300*MS)), [])
                self.assertEqual(probe.stats['dp_inputs_seen'], 1)
                self.assertEqual(probe.stats['dp_inputs_late_match'], int(age == 260))
                self.assertEqual(probe.stats['dp_inputs_expired_unbound'], int(not expected and age != 260))

    def test_startup_allowance_expires_after_the_first_bucket(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'calls'
            for initial_lag, expected in ((12, [2]), (26, [])):
                group = {'a': ('dp', (1, 5))}
                probe = LocalBoundary(path, 0)
                base = dict(comm_hash='a', event='entered', rank=1, op='AllReduce')
                probe.observe(dict(base, op_count=1, count=61449, mono_ns=MS), group)
                calls = []
                for i, lag in enumerate([initial_lag, 12], 1):
                    probe.observe(dict(base, op_count=i+1, count=2_000_000,
                                       mono_ns=(50*i+lag)*MS), group)
                    calls.append(dict(global_rank=5, serial=i, pre_ready=True, bucket=i,
                                      count=2_000_000, started_ns=(50*i-1)*MS,
                                      returned_ns=50*i*MS, ready_ns=(50*i+30)*MS))
                path.write_text(''.join(json.dumps(x)+'\n' for x in calls))
                self.assertEqual([x['op_count'] for x in probe.poll(140*MS)], expected)

    def test_feed_reopen_cannot_repeat_same_call(self):
        b = BoundaryJoin()
        e = SimpleNamespace(pending={('a', 9): SimpleNamespace(rank=2, count=100)},
                            pending_deadlines={}, live_sources=lambda key: set())
        p = SimpleNamespace(roots={}, evidence=e, gapped=set())
        key = (2, 7, 'tp', 'a', 'allreduce', -1, 9, 100)
        items = []
        for ts in (230, 260, 600, 660, 710, 780):
            b.update(dict(key=key, active=ts!=660, sampled_ns=ts*MS, started_ns=MS), ts*MS)
            b.resolve(p, ts*MS, items.append)
        self.assertEqual([(r['rank'], r['op_count'], r['roots']) for r in items], [(2, 9, [])])


class SpareRecovery(unittest.TestCase):
    def build(self):
        self.items = []
        h = HierarchicalAnalysis(Config(), self.items.append, 2, dict(LAYOUT, recovery_spare=True))
        self.addCleanup(h.pool.close)
        return h

    def test_pre_checkpoint_then_replenish(self):
        h = self.build()
        h.tick(MS)
        for i in range(2):
            child = h.pool.owners[i].child
            child.terminate()
            child.join()
            h.tick((i+2)*MS)
            if h.pool.spare.creator:
                h.pool.spare.creator.join()
            self.assertTrue(h.pool.spare.check(10))
        self.assertEqual(h.pool.stats['spare_hits'], 2)
        self.assertFalse(any(r['roots'] for r in self.items))

    def test_unavailable_spare_falls_back(self):
        h = self.build()
        h.tick(MS)
        for child in (h.pool.spare.slot[1], h.pool.owners[0].child):
            child.terminate()
            child.join()
        h.tick(2*MS)
        self.assertEqual(h.pool.stats['spare_misses'], 1)
        self.assertEqual(h.pool.stats['restarts'], 1)
        self.assertFalse(any(r['roots'] for r in self.items))

    def test_integrity_before_publication(self):
        h = self.build()
        for t in range(16):
            h.tick(t*MS)
        owner = h.pool.owners[0]
        owner.child.terminate()
        owner.child.join()
        (owner.directory / str(owner.checkpoint[0])).write_bytes(b'incomplete')
        with self.assertRaisesRegex(ValueError, 'integrity check'):
            h.tick(20*MS)
        self.assertEqual([r['kind'] for r in self.items], ['owner_recovering'])

    def test_spare_rejects_elastic(self):
        with self.assertRaises(ValueError):
            HierarchicalAnalysis(Config(), list().append, 2, dict(LAYOUT, recovery_spare=True,
                                                                   elastic_v1={'shards': 4}))

class CoalescedInputs(unittest.TestCase):
    """Boundary and ambiguity tests independent of GPU hardware."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "rows"
        self.p = LocalBoundary(self.file, 0)
        self.groups = {"dp": ("dp", (0, 4))}
        self.native = dict(event="entered", rank=0, comm_hash="dp", op="AllReduce",
                           count=2_000_000, datatype="ncclFloat32")
        self.p.observe(dict(self.native, op_count=1, mono_ns=9 * MS, count=17), self.groups)
        self.row = dict(coalesced=True, axis="dp", global_rank=0, batch_gen=2, batch_index=0,
                        batch_size=1, count=2_000_000, dtype_name="torch.float32", serial=3,
                        pre_ready=True, bucket=1, started_ns=10 * MS, returned_ns=56 * MS,
                        ready_ns=57 * MS)

    def add(self, n=2, ts=55 * MS, **kw):
        self.p.observe(dict(self.native, op_count=n, mono_ns=ts, **kw), self.groups)

    def poll(self, *rows, now=90 * MS):
        with self.file.open("a") as f:
            for r in rows:
                print(json.dumps(r), file=f)
        return list(self.p.poll(now))

    def pair(self):
        return (dict(self.row, batch_size=2), dict(self.row, batch_size=2, serial=4,
                                                 bucket=2, batch_index=1))

    def test_cold_start_45ms_inside_submit(self):
        self.add()
        self.assertEqual(self.poll(self.row)[0]["entry_ns"], 55 * MS)
        self.assertEqual(self.p.stats["coalesced_dp_inputs_bound"], 1)
        self.assertFalse(self.poll(self.row))

    def test_cold_at_25ms(self):
        self.add(ts=81 * MS)
        self.assertEqual(len(self.poll(self.row)), 1)

    def test_cold_over_one_ns(self):
        self.add(ts=81 * MS + 1)
        self.assertFalse(self.poll(self.row))

    def test_missing_duplicate_abstains(self):
        self.add()
        self.assertFalse(self.poll(*self.pair()))
        self.assertFalse(self.poll(now=310 * MS))
        self.assertEqual(self.p.stats["dp_inputs_expired_unbound"], 2)

    def test_duplicate_reordered_arrival(self):
        a, b = self.pair()
        self.add()
        self.add(3, 56 * MS)
        self.assertFalse(self.poll(b))
        self.assertEqual([x["op_count"] for x in self.poll(a)], [2, 3])

    def test_regular_over_five_ms(self):
        self.add()
        self.add(3, 61 * MS + 1)
        self.assertFalse(self.poll(*self.pair()))

    def test_extra_submission(self):
        self.add()
        self.add(3, 56 * MS)
        self.assertFalse(self.poll(self.row))

    def test_skipped_native_op(self):
        self.add()
        self.add(4, 56 * MS)
        self.assertFalse(self.poll(*self.pair()))

    def test_closed_communicator(self):
        self.add()
        self.p.observe(dict(comm_hash="dp", event="comm_end"), self.groups)
        self.assertFalse(self.poll(self.row))

    def test_expired_by_one_ns(self):
        self.add()
        self.assertFalse(self.poll(self.row, now=307 * MS + 1))

    def test_key_waits_for_late_native_without_reopening(self):
        self.assertFalse(self.poll(dict(self.row, dp_native=["dp",2,0,2,99])))
        self.assertFalse(self.poll(now=310 * MS))
        self.assertEqual(self.p.stats["dp_receipts_before_journal"], 1)
        self.add()
        self.assertFalse(self.poll(now=460 * MS))
        self.assertEqual(self.p.stats["dp_receipts_verified"], 1)
        self.assertEqual(self.p.stats["dp_inputs_late_match"], 1)
        self.assertEqual(self.p.stats["dp_inputs_expired_unbound"], 0)
        self.assertFalse(self.p.fences)

    def test_legacy_join_after_journal_delay(self):
        self.assertFalse(self.poll(self.row))
        self.assertFalse(self.poll(now=321 * MS))
        self.add()
        self.assertFalse(self.poll(now=450 * MS))
        self.assertEqual(self.p.stats["dp_inputs_late_match"], 1)
        self.assertFalse(self.p.fences)

    def test_native_never_arrives(self):
        self.assertFalse(self.poll(self.row))
        self.assertFalse(self.poll(now=3057 * MS + 1))
        self.assertEqual(self.p.stats["dp_inputs_expired_unbound"], 1)
        self.assertFalse(self.p.fences)

    def test_key_cannot_override_gap(self):
        self.assertFalse(self.poll(dict(self.row, dp_native=["dp",2,0,2,99])))
        self.p.observe(dict(comm_hash="dp", event="coverage_gap"), self.groups)
        self.add()
        self.assertFalse(self.poll(now=450 * MS))
        self.assertEqual(self.p.stats["dp_inputs_expired_unbound"], 1)
        self.assertFalse(self.p.stats["dp_receipts_verified"])

    def test_key_must_match_journal(self):
        self.add()
        self.assertFalse(self.poll(dict(self.row, dp_native=["dp",3,0,2,99])))
        self.assertFalse(self.poll(now=320 * MS))
        self.assertEqual(self.p.stats["dp_inputs_expired_unbound"], 1)
        self.assertFalse(self.p.stats["dp_receipts_verified"])

    def test_native_member_must_match(self):
        self.add()
        self.assertFalse(self.poll(dict(self.row, dp_native=["dp",2,1,2,99])))

    def test_keyed_live_deadline_inclusive(self):
        self.add()
        out = self.poll(dict(self.row, dp_native=["dp",2,0,2,99]), now=307 * MS)
        self.assertEqual([item["op_count"] for item in out], [2])
        self.assertEqual(self.p.stats["dp_receipts_verified"], 1)

    def test_wrong_dtype(self):
        self.add()
        self.assertFalse(self.poll(dict(self.row, dtype_name="torch.float16")))

    def test_repeated_index(self):
        self.add()
        self.add(3, 56 * MS)
        a, b = self.pair()
        self.assertFalse(self.poll(a, dict(b, batch_index=0)))

    def test_two_generations_cannot_fill_one_batch(self):
        self.add()
        self.add(3, 56 * MS)
        a, b = self.pair()
        self.assertFalse(self.poll(a, dict(b, batch_gen=3)))

    def test_repeated_serial(self):
        self.add()
        self.assertFalse(self.poll(self.row, self.row))


class CoalescingScope(unittest.TestCase):
    def setUp(self):
        import sys
        import os
        import time
        from unittest.mock import patch
        from contextlib import contextmanager
        from importlib.util import spec_from_file_location, module_from_spec
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.path = root / "calls.jsonl"
        file = Path(__file__).resolve().parents[2] / 'experiments/dense-hierarchy/call_scope.py'
        if not file.exists():
            import call_scope as mod
        else:
            spec = spec_from_file_location('call_scope_under_test', file)
            mod = module_from_spec(spec)
            spec.loader.exec_module(mod)
        self.pg = object()
        self.tensor = SimpleNamespace(dtype='torch.float32', numel=lambda: 2_000_000)
        queues = self.queues = {}
        self.fail = False
        self.during = []
        self.events = []
        @contextmanager
        def manager(group, **kw):
            queues.setdefault(group, [])
            yield 73
            self.during.extend(self.w.pending.values())
            queues.pop(group, None)
            if self.fail:
                raise RuntimeError("submit failed")
            time.sleep(.002)
        def op(t, *args, group=None, **kw):
            if group in queues:
                queues[group].append(SimpleNamespace(op=op, tensor=t, redop=0))
            return 17
        self.c10 = SimpleNamespace(_world=SimpleNamespace(pg_coalesce_state=queues),
                                   all_reduce=op, _coalescing_manager=manager)
        self.dist = SimpleNamespace(distributed_c10d=self.c10, all_reduce=op,
                                    _coalescing_manager=manager, batch_isend_irecv=lambda *_: None)
        self.early = SimpleNamespace(_coalescing_manager=manager)
        fake = SimpleNamespace(cuda=SimpleNamespace(Event=lambda **kw: SimpleNamespace(
            record=lambda s: self.events.append(s), query=lambda: True), current_stream=lambda: 1))
        for p in (patch.dict(os.environ, DENSE_CALL_SCOPE='1', DENSE_DP_PRE_EVENT='1',
                             NCCL_CCLD_NODE_SOCKET=str(root / 'sock')),
                  patch.dict(sys.modules, {'torch': fake, 'megatron.core.distributed.param_and_grad_buffer': self.early})):
            p.start()
            self.addCleanup(p.stop)
        self.w = mod.install(self.dist, {'dp': self.pg}, 0)
        self.addCleanup(self.w.close)

    def enqueue(self):
        return self.dist.all_reduce(self.tensor, group=self.pg)

    def test_preimported_alias_and_single_probe(self):
        import time
        self.assertIs(self.early._coalescing_manager, self.c10._coalescing_manager)
        self.assertIs(self.dist._coalescing_manager, self.c10._coalescing_manager)
        with self.early._coalescing_manager(self.pg, async_ops=True) as cm:
            self.assertEqual(cm, 73)
            self.assertEqual(self.enqueue(), 17)
            self.assertFalse(self.w.events)
            self.assertFalse(self.path.stat().st_size)
        until = time.monotonic() + .5
        while not self.path.stat().st_size and time.monotonic() < until:
            time.sleep(.002)
        row = json.loads(self.path.read_text())
        self.assertEqual(self.events, [1])
        self.assertTrue(row['coalesced'])
        self.assertEqual(row['batch_size'], 1)
        self.assertLessEqual(row['enqueue_returned_ns'], row['started_ns'])
        self.assertGreater(row['returned_ns'], row['started_ns'])
        self.assertEqual(self.during[0][1], row['started_ns'])
        self.assertFalse(self.w.pending)

    def queue_receipt(self, before, after):
        import time
        values = iter((before, after))
        def read(buf):
            buf[:] = next(values)
            return 1
        self.w.queue = read
        with self.dist._coalescing_manager(self.pg):
            self.enqueue()
        until = time.monotonic() + .5
        while not self.path.stat().st_size and time.monotonic() < until:
            time.sleep(.002)
        return json.loads(self.path.read_text()).get('dp_native')

    def test_queue_changed_at_dispatch(self):
        self.assertEqual(self.queue_receipt((41,2,0,1,19), (41,3,0,1,19)),
                         ['0000000000000029',3,0,1,19])

    def test_stale_queue_is_not_a_receipt(self):
        self.assertIsNone(self.queue_receipt((41,2,0,1,19), (41,2,0,1,19)))

    def test_missing_epoch_abstains(self):
        self.assertIsNone(self.queue_receipt((41,2,0,1,19), (41,3,0,1,0)))

    def test_nested(self):
        with self.dist._coalescing_manager(self.pg):
            with self.dist._coalescing_manager(self.pg):
                self.enqueue()
        self.assertFalse(self.w.events or self.path.stat().st_size)

    def test_cross_thread(self):
        from threading import Thread
        with self.dist._coalescing_manager(self.pg):
            t = Thread(target=self.enqueue)
            t.start()
            t.join()
        self.assertFalse(self.w.events or self.path.stat().st_size)

    def test_unseen_op(self):
        with self.dist._coalescing_manager(self.pg):
            self.enqueue()
            self.queues[self.pg].append(object())
        self.assertFalse(self.w.events or self.path.stat().st_size)

    def test_failure_propagates(self):
        self.fail = True
        with self.assertRaisesRegex(RuntimeError, "submit failed"):
            with self.dist._coalescing_manager(self.pg):
                self.enqueue()
        self.assertFalse(self.w.events or self.path.stat().st_size or self.w.pending or self.w.batch)


class ExactLifetime(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'f'
        self.p = LocalBoundary(self.path,0)
        self.p.lifecycle = self.p.early = True
        self.groups = {"dp": ("dp", (0,4))}
        self.entry = dict(event="entered", comm_hash="dp", rank=0, op="AllReduce",
                          count=2_000_000, datatype="ncclFloat32", op_count=2, mono_ns=30*MS)
        self.p.observe(dict(self.entry,op_count=1,count=17,mono_ns=MS),self.groups)
        self.row=dict(global_rank=0,serial=1,axis="dp",bucket=1,coalesced=True,pre_ready=True,
                      count=2_000_000,batch_gen=1,batch_index=0,batch_size=1,
                      dtype_name="torch.float32",started_ns=20*MS,returned_ns=35*MS,
                      ready_ns=40*MS,dp_native=["dp",2,0,2,8],dp_ticket=[123,456,7])
        self.state="live"

    def poll(self, dt, *rows):
        from json import dumps
        with self.path.open('a') as f:
            for r in rows:
                print(dumps(r),file=f)
        self.p._state=lambda r: (self.state,dt*MS)
        return list(self.p.poll(dt*MS))

    def test_no_age_cliff(self):
        self.assertFalse(self.poll(100,self.row))
        self.assertEqual(self.p.stats["dp_prebound"],1)
        self.assertFalse(self.poll(4200))
        self.p.observe(self.entry,self.groups)
        result,=self.poll(6400)
        self.assertEqual((result["op_count"],result["live_checked_ns"]),(2,6400*MS))
        self.assertFalse(self.poll(6500,self.row))
        self.assertEqual(self.p.stats["dp_prebind_verified"],1)

    def test_completed_while_journal_delayed(self):
        self.assertFalse(self.poll(60,self.row))
        self.state="terminal"
        self.p.observe(self.entry,self.groups)
        self.assertFalse(self.poll(710))
        self.assertEqual(self.p.stats["late_after_terminal"],1)
        self.assertEqual(self.p.stats["dp_prebound_then_terminal"],1)

    def test_terminal_wins_inside_legacy_window(self):
        self.p.observe(self.entry,self.groups)
        self.p.observe(dict(self.entry,event="complete"),self.groups)
        self.assertFalse(self.poll(55,self.row))
        self.assertEqual(self.p.stats["late_after_terminal"],1)

    def test_missing_proof_never_uses_old_window(self):
        self.p.observe(self.entry,self.groups)
        self.state="unknown"
        self.assertFalse(self.poll(51,self.row))
        self.assertEqual(self.p.stats["dp_lifecycle_unknown"],1)

    def test_invalid_generation_and_gap_cannot_bind(self):
        self.assertFalse(self.poll(50,dict(self.row,dp_ticket=[1,1,0])))
        self.p.gaps.add('dp')
        self.assertFalse(self.poll(60,self.row))
        self.assertFalse(self.p.stats['dp_prebound'])

    def test_bad_bucket_and_signature(self):
        self.assertFalse(self.poll(50,dict(self.row,dp_native=['dp',3,0,2,8])))
        self.p.observe(dict(self.entry,count=3_000_000),self.groups)
        self.assertFalse(self.poll(90,self.row))
        self.assertEqual(self.p.stats["dp_gap_or_eviction"],1)

    def test_gc_cannot_create_an_alert(self):
        self.assertFalse(self.poll(50,self.row))
        self.assertFalse(self.poll(32_000))
        self.assertFalse(self.p.fences)
        self.assertEqual(self.p.stats["dp_prebind_unverified"],1)

    def test_wire_reply_fragmentation_and_broken_peer(self):
        import time
        from unittest.mock import patch
        self.p.directory="/tmp"
        c="0123456789abcdef"
        for mode, expected in ((1,"live"),(2,"terminal"),(3,"unknown"),(-1,"unknown")):
            with patch("socket.socket") as mock:
                io=mock.return_value.__enter__.return_value
                io.recv.side_effect=[b"DP_ST",f"ATE {mode} 7 ".encode(),b"1005\n"] if mode!=-1 else [b"short",b""]
                self.p.deadline=0
                with patch.object(time,"monotonic_ns",side_effect=[1000]+[1010]*24):
                    state, _=self.p._state(dict(self.row,dp_native=[c,2,0,2,8]))
                self.assertEqual(state,expected)

    def test_row_appended_during_poll(self):
        self.p.observe(self.entry,self.groups)
        self.assertFalse(self.poll(39,self.row))
        self.assertEqual(len(self.poll(41)),1)
