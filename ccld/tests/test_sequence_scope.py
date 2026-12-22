"""Invariants for opt-in SP attribution, including backpressure during final drain."""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import os
import struct

from ccld.tools.decode_ccld_binary import Event, decode_record
from ccld.tools.decode_async_wait import WaitDecoder
from ccld.tools.megatron_sp import _wrap_alias
from ccld.analyzer.live import _FinalDrain
from ccld.analyzer.results import RankMaps


def marked(rank=0, op=b'AllGather', kind=1, seq=8):
    e = Event(magic=0x444c4343, version=1, type=2, hash=12, seq=seq,
              rank=rank, nranks=8, nowNs=1050, count=32, op=op, datatype=b'ncclFloat32')
    return (bytes(e)[:232] + struct.pack('<8s7Q', b'seqSPv1', seq, 12, 1050,
                                        rank, 8, 32, kind) + bytes(e)[296:])


class SequenceScopeTests(TestCase):
    def test_exact_record_only(self):
        decoder = WaitDecoder(defer_channels=True)
        for op, kind in [(b'AllGather', 1), (b'ReduceScatter', 2)]:
            raw = marked(1, op, kind)
            self.assertEqual(decoder.consume(raw)['_sequence_scope'], 'SP')
            plain = raw[:232] + bytes(64) + raw[296:]
            self.assertNotIn('_sequence_scope', decoder.consume(plain))
            for off in range(240, 296, 8):
                bad = bytearray(raw)
                bad[off] ^= 1
                self.assertNotIn('_sequence_scope', decode_record(bytes(bad)))
        self.assertNotIn('_sequence_scope', decode_record(marked(0, b'AllReduce')))

    @patch.dict(os.environ, {'CCLD_DOMAIN_MAP': ''})
    def test_consensus_missing_and_conflicting_members(self):
        maps = RankMaps()
        c = '000000000000000c'
        item = dict(kind='S1', roots=[5], comm_hash=c, op_count=8,
                    operation_profile=dict(op='allgather'))
        for r in range(8):
            maps.observe(dict(event='comm_init', rank=r, world_size=8, comm_hash=c,
                              global_rank=r+16, global_world_size=32))
            if r != 5:
                maps.observe_sequence(decode_record(marked(r)))
        self.assertNotIn('parallel_operation', maps.enrich(item))
        hang = maps.enrich(dict(item, kind='H1'))
        self.assertEqual(hang['sequence_members'], 7)
        self.assertEqual(hang['sequence_status'], 'partial')
        self.assertNotIn('parallel_operation', hang)
        maps.observe_sequence(decode_record(marked(5)))
        full = maps.enrich(item)
        self.assertEqual(full['global_roots'], [21])
        self.assertEqual((full['parallel_domain'], full['parallel_operation']), ('TP', 'SP'))
        self.assertNotIn('parallel_operation', maps.enrich(dict(item, op_count=9)))
        self.assertNotIn('parallel_operation', maps.enrich(dict(item, axis='DP')))
        self.assertNotIn('parallel_operation', maps.enrich(dict(item, operation_profile=dict(op='ReduceScatter'))))
        maps.observe_sequence(decode_record(marked(5)))
        self.assertNotIn('parallel_operation', maps.enrich(item))
        maps.observe_sequence(decode_record(marked(0, seq=12)), limit=1)
        self.assertEqual(list(maps.sequence), [(c, 12)])

    def test_sp_callsite_and_tls_restoration(self):
        class Group:
            def size(self): return 8
            def rank(self): return 1
        tp, clone, other = Group(), Group(), Group()
        mp = NS(get_tensor_model_parallel_group=lambda: tp)
        dist = NS(get_process_group_ranks=lambda x: list(range(8)) if x != other else list(reversed(range(8))))
        tags = [0]
        def setter(v):
            prev = tags[-1]
            tags.append(v)
            return prev
        def alias(group, fail=False):
            if fail:
                raise RuntimeError('expected test error')
            return tags[-1]
        def bridge(group, fail=False):
            return wrapped(group=group, fail=fail)
        def owner(group, fail=False):
            return bridge(group, fail)
        mod = NS(_GatherFromSequenceParallelRegion=NS(forward=owner),
                 _gather_along_first_dim=bridge)
        wrapped = _wrap_alias(alias, mod, mp, setter, 1, dist)
        self.assertEqual(bridge(tp), 0)
        self.assertEqual(owner(other), 0)
        self.assertEqual(owner(tp), (1 << 62) | (8 << 31) | 1)
        self.assertEqual(owner(clone), owner(tp))
        with self.assertRaises(RuntimeError):
            owner(tp, True)
        self.assertEqual(tags[-1], 0)
        self.assertEqual(wrapped(group=tp), 0)

    def test_draining_uses_initial_watermark(self):
        drain = _FinalDrain(0, idle=3, maximum=9)
        def expired(now, pos, end=7):
            return drain.observe(now, [NS(cursor=pos)], [NS(end=end)], True)
        self.assertFalse(expired(0, 0))
        self.assertFalse(expired(2, 4))
        self.assertFalse(expired(4, 6))
        self.assertTrue(expired(7.1, 6, 10000))
        drain = _FinalDrain(0, idle=3, maximum=4)
        self.assertFalse(expired(0, 0))
        self.assertFalse(expired(2, 1))
        self.assertTrue(expired(4, 2))

    @patch.dict(os.environ, {'CCLD_DOMAIN_MAP': ''})
    def test_same_scope_live_and_batch(self):
        from ccld.analyzer.live import Communicator
        from ccld.analyzer.ccld_analyze import Config, analyze
        from ccld.analyzer.results import compact
        cfg, emitted = Config(), []
        maps = RankMaps()
        c = '000000000000000c'
        comm = Communicator(c, 8, cfg, emitted.append)
        records = []
        for rank in range(8):
            records.append(dict(event='comm_init', rank=rank,
                                global_rank=16+rank, global_world_size=32, comm_hash=c,
                                mono_ns=1, world_size=8, op_count=0, host='one'))
            records.append(decode_record(marked(rank, seq=1)))
        for row in records:
            comm.add(row)
        analyze(records, cfg, rank_maps=maps)
        proposal = dict(category='slow', kind='S2', roots=[5], comm_hash=c,
                        op_count=1, operation_profile=dict(op='allgather'))
        comm.emit(proposal)
        self.assertEqual(compact(emitted[-1]), compact(maps.enrich(proposal)))
        self.assertEqual(compact(emitted[-1])['parallel_operation'], 'SP')

    def test_coalescing_never_drops_semantic_entry(self):
        from ccld.analyzer import parallel
        entered = decode_record(marked())
        done = dict(entered, event='complete', duration_ns=500, mono_ns=1550)
        del done['_sequence_scope']
        with patch.object(parallel, '_decode_events', return_value=[(0, entered), (1, done)]):
            events, _ = parallel._decode_coalesced(None, None)
        self.assertEqual([e['event'] for _, e in events], ['entered', 'complete'])


    def test_staggered_departure_is_not_submission_delay(self):
        from ccld.analyzer.ring_wait import local_service_split, confirm_local_split
        from ccld.analyzer.ccld_analyze import Config
        from ccld.analyzer.admission import AdmissionEvidence
        cfg = Config()
        states, before, samples, hosts = {}, {}, {}, {}
        for r in range(4):
            # Rank 3 leaves the previous call last. Only rank 0 incurs
            # an additional local gap. Rank 2 waits on sender 1.
            t = 1_000_000 * (50 if r == 3 else 20)
            start = t + (24_000_000 if r == 0 else 6_000_000)
            before[r] = t - 1_000_000, t
            hosts[r] = 'one'
            channel = dict(id=0, ring_prev=(r-1)%4, ring_next=(r+1)%4,
                           wait_data_spins=1000 if r == 2 else 10, wait_credit_spins=10)
            states[r] = dict(op_count=5, comm_hash='x', rank=r, wait_probe=True, channels=[channel],
                             start_mono_ns=start, mono_ns=100_000_000, duration_ns=100_000_000-start,
                             _stream_span=(0, start, 0, start + 500), _stream_prefix=True)
            samples[r] = [dict(states[r], mono_ns=60_000_000,
                               channels=[dict(channel, wait_data_spins=5, wait_credit_spins=5)])]
        adm = AdmissionEvidence(18_000_000, 0, 0, 18_000_000)
        def run(hist=before, windows=samples, where=hosts, entry=adm):
            return local_service_split(states, windows, where, hist, entry, 1., cfg)
        proof = run()
        self.assertEqual(proof[:2], (0, 1))
        s2 = dict(kind='S2', roots=[1], communication_roots=[1])
        self.assertEqual(confirm_local_split(s2, proof)['roots'], [0, 1])
        self.assertEqual(confirm_local_split(s2, (0, 2, 30.)), s2)
        # No extra local gap, no common clock, no post-ready witness,
        # changed service direction and stale data must all veto an upgrade.
        self.assertIsNone(run(hist={**before, 0: (0, 38_000_000)}))
        self.assertIsNone(run(where={**hosts, 2: 'two'}))
        self.assertIsNone(run(windows={**samples, 2: []}))
        self.assertIsNone(run(windows={**samples, 2: [dict(samples[2][0], op_count=3)]}))
        self.assertIsNone(run(windows={**samples, 2: [dict(samples[2][0], mono_ns=50_000_000)]}))
        self.assertIsNone(run(entry=adm._replace(confirmed_rank=None)))
        samples[2][0]['channels'][0]['wait_data_spins'] = 1000
        self.assertIsNone(run())
