import unittest

from ccld.analyzer.ccld_analyze import Config, analyze
from ccld.analyzer.live import LiveAnalysis
from ccld.tools.decode_async_wait import Event, WaitDecoder
from ccld.tools.decode_ccld_binary import BUILTIN_REDUCTION
from ccld.tools.pipeline_trace import attribute


def event(rank, operation, kind, **kwargs):
    start = operation * 3_000_000_000
    return dict(dict(event=kind, rank=rank, comm_hash='group', world_size=2,
                     host='host', op_count=operation, mono_ns=start + 1000,
                     start_mono_ns=start, duration_ns=1000, op='AllReduce',
                     count=512, bytes=2048, datatype='float32', algorithm='Ring',
                     protocol='Simple', reduction_op='Sum'), **kwargs)


def records_for_fence(operation, op, coverage, root=None, fenced_ranks=(0, 1)):
    records = []
    for rank in range(2):
        start = operation * 3_000_000_000
        entered = event(rank, operation, 'entered', op=op, mono_ns=start)
        complete = event(rank, operation, 'complete', op=op)
        if root is not None:
            entered.update(coverage='completion_only', root=root)
            complete['root'] = root
        if rank in fenced_ranks:
            complete['coverage'] = coverage
        records.extend((entered, complete))
    return records


class DenseFenceTests(unittest.TestCase):
    def reports(self, operations):
        records = [event(rank, 0, 'comm_init') for rank in range(2)] + operations
        config = Config(hang_s=1)
        reports = []
        live = LiveAnalysis(config, reports.append)
        for record in records:
            live.add(record)
        live.evaluate()
        return (analyze(records, config), reports)

    def test_wire_round_trip_for_reduce_and_the_mixed_plan(self):
        decoder = WaitDecoder()
        raw = Event()
        raw.magic, raw.version, raw.type = 0x444c4343, 1, 4
        raw.hash, raw.rank, raw.nranks, raw.seq = 42, 0, 2, 3
        raw.startNs, raw.nowNs, raw.count, raw.bytes = 100, 800, 512, 2048
        raw.datatype, raw.mode, raw.frameGroups = b'float32', BUILTIN_REDUCTION, 1
        for op, tag, root, coverage in ((b'Reduce', b'completion_only', 1, 'completion_only'),
                                        (b'AllReduce', b'plan_completion', 0xffffffff, 'plan_completion_only')):
            raw.op, raw.reason, raw.reserved = op, tag, root
            decoded = decoder.consume(bytes(raw))
            self.assertEqual((decoded['op'], decoded['coverage'], decoded['duration_ns']),
                             (op.decode(), coverage, 700))
            self.assertEqual(decoded.get('root'), None if root == 0xffffffff else root)
            self.assertIn('reduction_op', decoded)
            self.assertNotIn('channels', decoded)
        raw.op = b'AllToAllPivot'
        with self.assertRaises(ValueError):
            decoder.consume(bytes(raw))

    def test_reduce_and_mixed_plan_preserve_a_later_hang(self):
        reduce = records_for_fence(1, 'Reduce', 'completion_only', root=1)
        mixed = records_for_fence(2, 'AllReduce', 'plan_completion_only', fenced_ranks=(0,))
        hang = [event(0, 3, 'snapshot', mono_ns=11_000_000_000, duration_ns=2_000_000_000)]
        for findings in self.reports(reduce + list(reversed(mixed)) + hang):
            self.assertEqual([(r['op_count'], r['roots']) for r in findings if r['kind'] == 'H1'], [(3, [1])])
        for incomplete in (reduce[:-1], [dict(e, root=0) if e['event'] == 'complete' and e['rank'] == 1 else e
                                         for e in reduce]):
            for findings in self.reports(incomplete + mixed + hang):
                self.assertFalse(any(r['roots'] for r in findings))

    def test_excluded_pivot_needs_same_communicator_checkpoint(self):
        skipped = []
        for rank in range(2):
            entered = event(rank, 1, 'entered', op='AllToAllPivot')
            skipped.extend((entered, dict(entered, event='dropped', reason='unsupported_collective')))
        checkpoint = [event(rank, 2, 'complete') for rank in range(2)]
        hang = [event(0, 3, 'snapshot', mono_ns=11_000_000_000, duration_ns=2_000_000_000)]
        for findings in self.reports(skipped + hang):
            self.assertFalse(any(r['roots'] for r in findings))
        for findings in self.reports(skipped + checkpoint + hang):
            self.assertEqual([(r['op_count'], r['roots']) for r in findings if r['kind'] == 'H1'], [(3, [1])])


class DensePipelineTests(unittest.TestCase):
    def test_late_peer_requires_matching_endpoints_and_one_native_dense_consumer(self):
        edge = (2, 1, 'forward', 5, 2)
        recv = dict(kind='submit', edge=edge, rank=2, host='host', mono_ns=1000, payload_bytes=512)
        send = dict(recv, rank=5, mono_ns=400_000_000)
        use = dict(kind='consumer', edge=edge, rank=2, host='host', domain='tp', op='AllReduce',
                   count=512, start_ns=1100, end_ns=1500, pending=True)
        ready = dict(send, kind='ready', mono_ns=1050)
        entry = event(0, 7, 'entered', mono_ns=1400)
        calls = (ready, send, recv, use)
        use_dp = dict(use, domain='dp', count=1024, start_ns=2000, end_ns=2200)
        entry_dp = event(0, 3, 'entered', count=1024, mono_ns=2100, comm_hash='data')
        finding, = attribute(calls + (use_dp,), {2: [entry, entry_dp]}, 200)
        self.assertEqual([finding[k] for k in ('step', 'microbatch', 'source_rank', 'destination_rank')],
                         [2, 1, 5, 2])
        self.assertEqual([(row['domain'], row['comm_hash'], row['op_count']) for row in finding['consumers']],
                         [('dp', 'data', 3), ('tp', 'group', 7)])
        self.assertEqual(attribute(calls, {2: [entry, dict(entry, comm_hash='other')]}, 200), [])
        self.assertEqual(attribute(calls, {6: [entry]}, 200), [])
        self.assertEqual(attribute(calls + (send,), {2: [entry]}, 200), [])
        self.assertEqual(attribute(calls + (ready,), {2: [entry]}, 200), [])
        for changes in (dict(host='another'), dict(payload_bytes=1024), dict(mono_ns=1200)):
            self.assertEqual(attribute((ready, dict(send, **changes), recv, use), {2: [entry]}, 200), [])
        self.assertEqual(attribute((ready, send, recv, dict(use, pending=False)), {2: [entry]}, 200), [])
        self.assertEqual(attribute((ready, send, recv, dict(use, op='AllToAllPivot')),
                                   {2: [dict(entry, op='AllToAllPivot')]}, 200), [])

    def test_slow_producer_or_following_microbatch_remains_wait_evidence(self):
        edge = (2, 2, 'forward', 5, 2)
        recv = dict(kind='submit', edge=edge, rank=2, host='host', mono_ns=1000, payload_bytes=512)
        send = dict(recv, rank=5, mono_ns=900_000_000)
        ready = dict(send, kind='ready', mono_ns=899_000_000)
        use = dict(kind='consumer', edge=edge, rank=2, host='host', domain='tp', op='AllReduce',
                   count=512, start_ns=1100, end_ns=1500, pending=True)
        native = {2: [event(0, 7, 'entered', mono_ns=1400)]}
        for rows in ((send, recv, use), (ready, send, recv, use)):
            self.assertEqual(attribute(rows, native, 200), [])
            wait, = attribute(rows, native, 200, include_waits=True)
            self.assertEqual(wait['kind'], 'pp_receive_wait')
