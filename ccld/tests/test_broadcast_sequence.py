import unittest

from ccld.analyzer.ccld_analyze import Config, analyze
from ccld.analyzer.live import LiveAnalysis
from ccld.tools.decode_async_wait import Event, WaitDecoder


WORLD = 8
RANKS = range(WORLD)


def event(rank, op_count, kind, **values):
    start = op_count * 10_000_000_000
    duration = values.pop('duration_ns', 100_000)
    row = dict(event=kind, rank=rank, comm_hash='world', world_size=WORLD, host='training-host',
               op_count=op_count, mono_ns=start + duration, start_mono_ns=start, duration_ns=duration,
               op='AllReduce', count=262144, bytes=1048576, datatype='float32',
               algorithm='Ring', protocol='Simple')
    return dict(row, **values)


def old_broadcast(op):
    rows = []
    for rank in RANKS:
        entered = event(rank, op, 'entered', op='Broadcast')
        rows.extend((entered, dict(entered, event='dropped', mono_ns=entered['mono_ns'] + 1,
                                  reason='unsupported_collective')))
    return rows


def completed_broadcast(op, missing_rank=None, bad_root_rank=None, bad_entry_rank=None):
    rows = []
    for rank in RANKS:
        entry = event(rank, op, 'entered', mono_ns=op * 10_000_000_000,
                      op='Broadcast', coverage='completion_only',
                      root=7 if rank == bad_root_rank else 5)
        rows.append(dict(entry, root=3) if rank == bad_entry_rank else entry)
        if rank != missing_rank:
            rows.append(dict(entry, event='complete', mono_ns=entry['mono_ns'] + entry['duration_ns']))
    return rows


def completed_collective(op):
    return [event(rank, op, 'complete') for rank in RANKS]


class BroadcastSequenceTests(unittest.TestCase):
    cfg = Config(hang_s=1)

    def test_broadcast_wire_records_preserve_root_without_channel_counters(self):
        event = Event()
        event.magic, event.version, event.type = 0x444c4343, 1, 2
        event.hash, event.rank, event.nranks, event.seq = 99, 1, WORLD, 21
        event.nowNs, event.count, event.bytes = 100, 262144, 1048576
        event.op, event.datatype, event.reason = b'Broadcast', b'float32', b'completion_only'
        decoder = WaitDecoder()
        self.assertEqual(len(bytes(event)), 2088)
        for root in (0, 5):
            event.reserved = root
            entered = decoder.consume(bytes(event))
            self.assertEqual((entered['event'], entered['coverage'], entered['root']),
                             ('entered', 'completion_only', root))
        event.type, event.startNs, event.nowNs = 4, 100, 200
        complete = decoder.consume(bytes(event))
        self.assertEqual((complete['event'], complete['root'], complete['duration_ns']), ('complete', 5, 100))
        self.assertNotIn('channels', complete)
        event.reserved = WORLD
        with self.assertRaises(ValueError):
            decoder.consume(bytes(event))

    def reports(self, rows, *, online):
        records = [event(rank, 0, 'comm_init') for rank in RANKS] + rows
        if not online:
            return analyze(records, self.cfg)
        result = []
        monitor = LiveAnalysis(self.cfg, result.append)
        for row in records:
            monitor.add(row)
        monitor.evaluate(allow_partial_hang=False)
        monitor.evaluate()
        monitor.evaluate()
        return result

    def test_same_world_broadcast_preserves_h2_candidate_and_completion_restores_h2(self):
        prefix = [row for op in range(1, 21) for row in completed_collective(op)]
        prefix_tail = [row for op in range(22, 58) for row in completed_collective(op)]
        snapshots = [event(rank, 58, 'snapshot', count=65536 if rank == 1 else 262144,
                           duration_ns=2_000_000_000) for rank in RANKS]
        result = self.reports(prefix + old_broadcast(21) + snapshots, online=False)
        candidate, = [row for row in result if row.get('candidate_kind') == 'H2']
        self.assertEqual((candidate['op_count'], candidate['blocked_by_op_count'],
                          candidate['candidate_ranks'], candidate['roots']), (58, 21, [1], []))
        for online in (False, True):
            result = self.reports(prefix + completed_broadcast(21) + prefix_tail + snapshots, online=online)
            h2, = [row for row in result if row['kind'] == 'H2']
            self.assertEqual((h2['op_count'], h2['roots']), (58, [1]))

    def test_legacy_broadcast_needs_contiguous_same_world_completion(self):
        for online in (False, True):
            h1 = [event(rank, 3, 'snapshot', duration_ns=2_000_000_000) for rank in RANKS if rank != 5]
            advisory = [event(rank, 2, 'snapshot', count=65536 if rank == 1 else 262144,
                              duration_ns=2_000_000_000) for rank in RANKS]
            results = self.reports(old_broadcast(1) + advisory, online=online)
            candidate, = [row for row in results if row.get('candidate_kind') == 'H2']
            self.assertEqual((candidate['blocked_by_op_count'], candidate['roots'], candidate['candidate_ranks']),
                             (1, [], [1]))
            with_checkpoint = self.reports(old_broadcast(1) + completed_collective(2) + h1, online=online)
            self.assertEqual([row['roots'] for row in with_checkpoint if row['kind'] == 'H1'], [[5]])
            for unproven in (
                [],
                [dict(row, duration_ns=2_000_000_000) for row in completed_collective(2)],
                [dict(row, count=65536) if row['rank'] == 1 else row for row in completed_collective(2)],
                [event(1, 2, 'complete', count=65536)] + completed_collective(2),
                [dict(row, start_mono_ns=row['mono_ns'] + 1, duration_ns=0)
                 for row in completed_collective(2)],
                [dict(row, event='dropped', reason='frame_segment_allocation_failed')
                 for row in completed_collective(2)],
            ):
                result = self.reports(old_broadcast(1) + unproven + h1, online=online)
                self.assertFalse(any(row['roots'] for row in result))
            other_comm = [dict(event(rank, 0, 'comm_init'), comm_hash='other') for rank in RANKS]
            other_comm.extend(dict(row, comm_hash='other') for row in completed_collective(1))
            result = self.reports(old_broadcast(1) + other_comm + h1, online=online)
            self.assertFalse(any(row['roots'] for row in result))

    def test_broadcast_requires_every_rank_and_matching_root(self):
        snapshots = [event(rank, 2, 'snapshot', duration_ns=2_000_000_000) for rank in RANKS if rank != 1]
        for online in (False, True):
            for incomplete in (completed_broadcast(1, missing_rank=1), completed_broadcast(1, bad_root_rank=1),
                               completed_broadcast(1, bad_entry_rank=1)):
                result = self.reports(incomplete + snapshots, online=online)
                self.assertFalse(any(row['roots'] for row in result))
            result = self.reports(completed_broadcast(1) + snapshots, online=online)
            h1, = [row for row in result if row['kind'] == 'H1']
            self.assertEqual((h1['op_count'], h1['roots']), (2, [1]))

    def test_live_broadcast_waits_for_entries_delivered_after_completion(self):
        findings = []
        monitor = LiveAnalysis(self.cfg, findings.append)
        for rank in RANKS:
            monitor.add(event(rank, 0, 'comm_init'))
        broadcast = completed_broadcast(1)
        for row in broadcast:
            if row['event'] == 'complete':
                monitor.add(row)
        for rank in RANKS:
            if rank != 1:
                monitor.add(event(rank, 2, 'snapshot', duration_ns=2_000_000_000))
        monitor.evaluate()
        self.assertEqual(findings, [])
        for row in broadcast:
            if row['event'] == 'entered':
                monitor.add(row)
        monitor.evaluate()
        h1, = findings
        self.assertEqual((h1['op_count'], h1['kind'], h1['roots']), (2, 'H1', [1]))

    def test_live_broadcast_accepts_out_of_order_legacy_exclusion(self):
        rows = old_broadcast(1)
        snapshots = [event(rank, 3, 'snapshot', duration_ns=2_000_000_000)
                     for rank in RANKS if rank != 1]
        findings = self.reports(list(reversed(rows)) + completed_collective(2) + snapshots, online=True)
        self.assertEqual([item['roots'] for item in findings if item['kind'] == 'H1'], [[1]])

    def test_late_entry_evidence_is_not_filtered_by_slow_repeats(self):
        slow = [event(rank, 2, 'complete', mono_ns=22_000_100_000,
                      start_mono_ns=22_000_000_000 if rank == 1 else 20_000_000_000,
                      duration_ns=100_000 if rank == 1 else 2_000_100_000) for rank in RANKS]
        for online in (False, True):
            result = self.reports(completed_broadcast(1) + slow, online=online)
            resolved, = [row for row in result if row['kind'] == 'resolved']
            self.assertEqual((resolved['op_count'], resolved['roots'], resolved['late_entry_ranks'],
                              resolved['entry_gap_ms']), (2, [], [1], 2000))
