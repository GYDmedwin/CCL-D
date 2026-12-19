"""Recovered hangs require observed, aligned and comparable counter plateaus."""
import unittest

from ccld.analyzer.ccld_analyze import Config, analyze
from ccld.analyzer.live import LiveAnalysis, make_analysis
from ccld.tools.decode_async_wait import Event


MS = 10**6
CFG = Config(hang_s=1, baseline_scope='signature', flush_last_window=True)


def fixture(*, world=4, lag=(1,), tree=False):
    def event(rank, kind, op, start, end=None, count=None):
        shift = 10**14 * (rank // 2)
        row = dict(comm_hash='test', world_size=world, rank=rank, global_rank=8 + rank,
                   host=f'node-{rank // 2}', event=kind, op_count=op,
                   mono_ns=shift + (start if end is None else end) * MS,
                   op='AllReduce', bytes=1024, count=256, datatype='float32',
                   algorithm='Tree' if tree else 'Ring', protocol='Simple', reduction_op='sum')
        if end is not None:
            row.update(start_mono_ns=shift + start * MS, duration_ns=(end - start) * MS,
                       n_channels=1, channels=[dict(id=0, tree_parent=(rank - 1) // 2,
                                                   send_count=count, recv_count=count)])
        return row

    ranks = range(world)
    prefix = [event(r, 'comm_init', 0, 0) for r in ranks]
    prefix.extend(event(r, 'complete', 1, 10, 11, 40) for r in ranks)
    progress = [event(r, 'snapshot', 2, 100, stamp, 0 if r in lag else 30)
                for stamp in (200, 800, 1300) for r in ranks]
    end = [event(r, 'complete', 2, 100, 1800, 40) for r in ranks]
    return prefix, progress, end


def collected(prefix, progress, end, timely=False):
    out = []
    engine = LiveAnalysis(CFG, out.append)
    for row in prefix + progress:
        engine.add(row)
    engine.evaluate(timely)
    for row in end:
        engine.add(row)
    engine.evaluate(False)
    engine.evaluate()
    comm = engine.comms['test']
    assert not comm.gap and not comm.progress_history
    return out


def result(rows):
    return [(item['kind'], item['roots']) for item in rows]


class HistoryTests(unittest.TestCase):
    def test_timing_and_order_do_not_change_a_proven_stall(self):
        for tree, lag in ((False, (1,)), (False, (0, 3)), (True, (3,))):
            with self.subTest(tree=tree, lag=lag):
                prefix, progress, end = fixture(tree=tree, lag=lag)
                expected = [('H3', list(lag)), ('resolved', [])]
                timely = collected(prefix, progress, end, True)
                self.assertEqual(result(timely), expected)
                self.assertNotIn('observed_after_completion', timely[0])
                delayed = collected(prefix, progress, end)
                self.assertEqual(delayed[0]['global_roots'], [8 + r for r in lag])
                replay = analyze(list(reversed(prefix + progress + end)), CFG)
                for rows in (replay, delayed):
                    self.assertEqual(result(rows), expected)
                    self.assertTrue(rows[0]['observed_after_completion'])
                    self.assertEqual(rows[0]['min_local_stall_ms'], 1100)
                    if tree:
                        self.assertEqual(rows[0]['reference_op_count'], 1)

    def test_resumed_progress_after_the_plateau_does_not_erase_it(self):
        prefix, progress, end = fixture()
        for row in end:
            progress.append(dict(row, event='snapshot', mono_ns=row['mono_ns'] - MS,
                                 duration_ns=row['duration_ns'] - MS))
        self.assertEqual(result(collected(prefix, progress, end)), [('H3', [1]), ('resolved', [])])

    def test_one_sample_lost_layout_and_changing_counters_are_not_stalls(self):
        for case in ('none', 'one', 'missing', 'layout', 'moving', 'decreasing', 'signature',
                     'short_overlap', 'predecessor', 'entry', 'terminal_reset', 'clock', 'invalid'):
            with self.subTest(case=case):
                prefix, progress, end = fixture()
                if case == 'none':
                    progress.clear()
                elif case == 'one':
                    progress = progress[-4:]
                elif case == 'missing':
                    progress.pop(1)
                elif case == 'layout':
                    progress[1]['channels'][0]['id'] = 1
                elif case == 'moving':
                    progress[0]['channels'][0]['recv_count'] -= 1
                elif case == 'decreasing':
                    progress[0]['channels'][0]['send_count'] += 1
                elif case == 'signature':
                    progress[1]['count'] += 1
                elif case == 'short_overlap':
                    progress[1]['mono_ns'] += 150 * MS
                    progress[1]['duration_ns'] += 150 * MS
                    progress[9]['mono_ns'] += 150 * MS
                    progress[9]['duration_ns'] += 150 * MS
                elif case == 'predecessor':
                    prefix[4].update(mono_ns=500 * MS, duration_ns=490 * MS, start_mono_ns=10 * MS)
                elif case == 'entry':
                    for row in progress + end:
                        if row['rank'] == 1:
                            row['start_mono_ns'] += 1100 * MS
                            row['mono_ns'] += 1100 * MS
                elif case == 'terminal_reset':
                    end[0]['channels'][0]['send_count'] = 0
                elif case == 'clock':
                    prefix[0]['host'] = None
                else:
                    progress[1]['duration_ns'] += 1
                for rows in (collected(prefix, progress, end), analyze(prefix + progress + end, CFG)):
                    self.assertEqual(result(rows), [('resolved', [])])

    def test_ambiguous_or_unsupported_comparisons_are_not_single_roots(self):
        for case in ('pair', 'all_equal', 'no_tree_reference', 'tree_tie'):
            with self.subTest(case=case):
                prefix, progress, end = fixture(world=2 if case == 'pair' else 4,
                                                lag=() if case == 'all_equal' else (
                                                    (0, 1) if case == 'tree_tie' else (1,)),
                                                tree='tree' in case)
                if case == 'no_tree_reference':
                    for row in prefix[4:]:
                        row['protocol'] = 'LL'
                for rows in (collected(prefix, progress, end), analyze(prefix + progress + end, CFG)):
                    self.assertEqual(result(rows), [('undetermined', []), ('resolved', [])])

    def test_partial_completion_is_not_a_signature_mismatch(self):
        prefix, progress, end = fixture()
        end[0].update(mono_ns=200 * MS, duration_ns=100 * MS)
        rows = prefix + [e for e in progress if e['rank']] + end[:1]
        self.assertEqual(result(analyze(rows, CFG)), [('undetermined', [])])
        end[0]['count'] += 1
        self.assertEqual(result(analyze(rows, CFG)), [('H2', [0])])


class AdmissionHistoryTests(unittest.TestCase):
    @staticmethod
    def scenario(late):
        prefix, progress, end = fixture()
        # Keep only one pre-entry snapshot per early rank. Unlike per-rank
        # counter stagnation, an absence has a later entry as its second bound.
        progress = [row for row in progress[-4:] if row['rank'] not in late]
        for rank in late:
            end[rank]['start_mono_ns'] += 1300 * MS
            end[rank]['duration_ns'] -= 1300 * MS
        return prefix, progress, end

    def test_recovered_absences_keep_the_full_candidate_set(self):
        for late in ([1], [1, 3]):
            prefix, progress, end = self.scenario(late)
            single = len(late) == 1
            for rows in (analyze(list(reversed(prefix + progress + end)), CFG),
                         collected(prefix, progress, end), collected(prefix, progress, end, True)):
                self.assertEqual(result(rows), [('H1', late) if single else ('undetermined', []),
                                                ('resolved', [])])
                self.assertEqual(rows[-1]['late_entry_ranks'], late)
                self.assertEqual(rows[-1]['verified_condition'], 'late_entry_timeout')
                self.assertEqual(rows[-1].get('confirmed_kind'), 'H1' if single else None)
                if not single:
                    self.assertEqual(rows[0]['candidate_kind'], 'H1')
                    self.assertEqual(rows[0]['candidate_ranks'], late)
                if rows[0].get('observed_after_completion'):
                    self.assertEqual(rows[0]['evidence_scope'], 'pre_entry_timeout')
                    self.assertEqual(sorted(rows[0]['admission_witnesses']), late)

    def test_terminal_skew_or_only_partial_admission_support_is_not_a_root(self):
        for case in ('no_witness', 'queue', 'post_entry', 'missing_peer', 'inconsistent_snapshot'):
            with self.subTest(case=case):
                prefix, progress, end = self.scenario([1, 3])
                if case == 'no_witness':
                    progress.clear()
                elif case == 'queue':
                    prefix[4].update(mono_ns=500 * MS, duration_ns=490 * MS)
                elif case == 'post_entry':
                    progress[0]['mono_ns'] += 150 * MS
                    progress[0]['duration_ns'] += 150 * MS
                elif case == 'missing_peer':
                    progress.pop(0)
                else:
                    progress[0]['count'] += 1
                for rows in (collected(prefix, progress, end), analyze(prefix + progress + end, CFG)):
                    self.assertEqual(result(rows), [('resolved', [])])
                    self.assertEqual(rows[0]['late_entry_ranks'], [1, 3])

    def test_closed_streams_with_partial_operations_cannot_prove_absence(self):
        prefix, progress, end = self.scenario([1])
        closed = [dict(row, event='comm_end', op_count=1 if row['rank'] == 1 else 2)
                  for row in end]
        rows = prefix + progress + closed
        live = []
        engine = LiveAnalysis(CFG, live.append)
        for row in rows:
            engine.add(row)
        engine.evaluate()
        self.assertEqual(engine.gaps, 1)
        for results in (live, analyze(rows, CFG)):
            self.assertEqual(result(results), [('undetermined', [])])
            self.assertEqual(results[0]['category'], 'coverage_gap')
            self.assertEqual(results[0]['missing_trace_ranks'], [1])


class BatchHistoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_short_operations_are_folded_even_when_plateau_crosses_batch(self):
        def batch(kind, op, start, stamp):
            binary = bytearray()
            for rank in range(4):
                e = Event()
                e.magic, e.version, e.type = 0x444C4343, 1, kind
                e.hash, e.rank, e.nranks, e.host = 22, rank, 4, b'node'
                e.seq, e.nowNs, e.windowNs = op, stamp * MS, 20 * MS
                if kind in (3, 4):
                    e.startNs = start * MS
                e.op, e.datatype, e.algorithm, e.protocol = b'AllReduce', b'float32', b'RING', b'SIMPLE'
                e.count, e.bytes, e.nChannels = 4096, 16384, 1
                e.channels[0].send = e.channels[0].recv = 2 if kind == 3 and rank == 3 else 40
                binary += bytes(e)
            return bytes(binary)

        first = (batch(1, 0, 0, 0) + batch(2, 1, 10, 10) + batch(3, 1, 10, 20)
                 + batch(4, 1, 10, 35) + batch(3, 2, 100, 160))
        last = batch(3, 2, 100, 285) + batch(4, 2, 100, 300)
        for chunks in ([first + last], [first, last]):
            out = []
            live = make_analysis(Config(hang_s=.125), out.append, 2, coalesce_completed=True)
            try:
                for chunk in chunks:
                    live.receive(None, chunk)
                    await live.process(False)
                await live.finish([])
                self.assertEqual(result(out), [('H3', [3]), ('resolved', [])])
                self.assertEqual(out[0]['min_local_stall_ms'], 125)
                self.assertEqual(dict(live.coalesced), {'entered': 4, 'snapshot': 4})
            finally:
                await live.close()


if __name__ == '__main__':
    unittest.main()
