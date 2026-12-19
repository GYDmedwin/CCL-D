"""Regression tests for communicator identities, report formats and Ring S1."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest

from ccld.analyzer.ccld_analyze import Config, analyze
from ccld.analyzer.live import Communicator
from ccld.analyzer.results import RankMaps, add_output_arguments, format_rows
from ccld.tools.decode_ccld_binary import Event, decode_record

MEMBERS = [8, 12, 5, 0, 1, 2, 21, 17]


def registration(rank):
    return dict(event='comm_init', comm_hash='a', rank=rank, world_size=8, mono_ns=1,
                global_rank=MEMBERS[rank], global_world_size=32, op_count=0, host='local')


def fixture(groups, hosts=True, skew=False):
    rows = [registration(r) for r in range(8)]
    for r, row in enumerate(rows):
        if not hosts:
            del row['host']
        if skew:
            row['host'] = str(r // 4)
    for op, late in enumerate([[]] + groups, 1):
        for r in range(8):
            t = op * 100_000_000 + (70_000_000_000 if skew and r >= 4 else 0)
            if late and r not in late:
                start = t
            elif late:
                start = t + 15_000_000 + 2000 * late.index(r)
            else:
                start = t + 15_000_000
            end = t + 15_400_000
            rows.append(dict(event='complete', comm_hash='a', rank=r, world_size=8, mono_ns=end,
                             op_count=op, duration_ns=end - start, start_mono_ns=start,
                             op='AllReduce', algorithm='Ring', protocol='LL', datatype='float32',
                             count=128, bytes=512, n_channels=1, reduction_op='sum',
                             channels=[dict(id=0, send_rate=1., recv_rate=1.)]))
    return rows


def run(rows, repeats=1):
    return analyze(rows, Config(baseline_scope='signature', baseline_rounds=1, repeats=repeats,
                                window_s=.05, flush_last_window=True))


class LateEntry(unittest.TestCase):
    @staticmethod
    def mixed_queue(overlap=False):
        # Same signature, two hosts with unrelated monotonic origins. Every
        # burst has an idle first operation, then long queued operations.
        rows = fixture([[] for _ in range(47)], skew=True)
        for e in rows[8:]:
            cycle, pos = divmod(e['op_count'] - 1, 4)
            clock = cycle * 100_000_000 + (70_000_000_000 if e['rank'] >= 4 else 0)
            if pos:
                start, end = pos * 400_000, (21 + pos) * 1_000_000
            elif cycle >= 10:
                start = 15_000_000 if e['rank'] == 3 else 0
                end = 17_000_000
                if overlap:
                    start -= 80_000_000
                    end -= 80_000_000
            else:
                start, end = 0, 2_000_000
            e.update(start_mono_ns=clock + start, mono_ns=clock + end, duration_ns=end - start)
        return rows

    def test_queued_latency_cannot_mask_proven_idle_entry(self):
        def check(rows, adaptive):
            return analyze(rows, Config(baseline_scope='signature', baseline_rounds=8,
                           rolling_baseline=adaptive, repeats=2, window_s=.05, flush_last_window=True))
        rows = self.mixed_queue()
        self.assertEqual(check(rows, False), [])
        first, second = check(rows, True)
        self.assertEqual((first['kind'], first['roots'], first['compute_candidates']),
                         ('detected', [], [3]))
        self.assertEqual((second['kind'], second['roots']), ('S1', [3]))
        self.assertEqual(second['entry_check'], 'verified_collective_bounds')
        self.assertEqual(second['baseline_scope'], 'signature_without_pending_predecessor')
        self.assertEqual(second['t_base_ms'], 2.)
        self.assertFalse(check(self.mixed_queue(overlap=True), True))

    def test_unverified_group_does_not_vote_for_its_fastest_member(self):
        rows = fixture([[0, 1], [1], [1]])
        # 1 has the shortest elapsed time, but entered together with
        # the waiting peers. The next two operations really have a late 1.
        for key in ('mono_ns', 'start_mono_ns'):
            rows[17][key] -= 15_000_000
        a, b, c = run(rows, 2)
        self.assertEqual((a['roots'], b['roots'], b['detections']), ([], [], 1))
        self.assertEqual((c['kind'], c['roots']), ('S1', [1]))

    def test_one_late_completion_cannot_incriminate_fastest_peer(self):
        rows = fixture([[]])
        # Only one completion crosses the envelope. Durations around
        # the proposed split differ by less than the required margin.
        for i, e in enumerate(rows[-8:]):
            e['duration_ns'] = 1_700_000 if i == 0 else 700_000 + i * 2_000
            e['mono_ns'] = e['start_mono_ns'] + e['duration_ns']
        r = run(rows)[0]
        self.assertEqual((r['kind'], r['roots']), ('undetermined', []))
        self.assertEqual(r['entry_check'], 'ambiguous_duration_split')

    def test_minimum_switches_but_set_repeats(self):
        rows = fixture([[2, 6], [6, 2]])
        a, b = run(rows, 2)
        self.assertEqual((a['kind'], b['kind'], b['roots']), ('detected', 'S1', [2, 6]))
        self.assertEqual(b['compute_roots'], b['roots'])
        self.assertEqual(b['evidence_scope'], 'collective_admission')

    def test_changed_membership_resets_repeats(self):
        records = run(fixture([[2, 6], [6, 3], [3, 6]]), 2)
        self.assertEqual([r['roots'] for r in records], [[], [], [3, 6]])

    def test_alternating_late_ranks_are_not_merged(self):
        records = run(fixture([[0], [7], [0], [], [7]]))
        self.assertEqual([r['roots'] for r in records], [[0], [7], [0], [7]])

    def test_cross_host_uses_only_host_local_witnesses(self):
        self.assertEqual(run(fixture([[2, 6]], skew=True))[0]['roots'], [2, 6])
        r = run(fixture([[0, 1, 2, 3]], skew=True))[0]
        self.assertEqual(r['entry_check'], 'no_local_observer')
        self.assertNotEqual(r['roots'], [0, 1, 2, 3])

    def test_cross_host_all_local_members_late(self):
        rows = fixture([[], [], [], [0, 1, 2, 3], [3, 2, 1, 0]], skew=True)
        a, b = run(rows, 2)
        self.assertEqual(a['kind'], 'detected')
        self.assertEqual(b['roots'], [0, 1, 2, 3])
        self.assertEqual(b['entry_check'], 'verified_collective_bounds')
        self.assertTrue(b['entry_gap_is_lower_bound'])
        self.assertGreater(b['entry_gap_ms'], 10)
        self.assertLessEqual(b['entry_gap_ms'], 15)
        self.assertTrue(all(n < b['op_count'] for n in b['anchor_ops']))

    def test_early_completion_lacks_an_admission_gap(self):
        # Identical duration split to a late host, but it started with the peers.
        rows = fixture([[], [], [], [0, 1, 2, 3]], skew=True)
        for e in rows[-8:-4]:
            e['start_mono_ns'] -= 15_000_000
            e['mono_ns'] -= 15_000_000
        r = run(rows)[0]
        self.assertEqual((r['kind'], r['roots']), ('undetermined', []))
        self.assertEqual(r['compute_candidates'], [0, 1, 2, 3])

    def test_no_reuse_across_signatures_or_too_few_anchors(self):
        rows = fixture([[], [], [], [0, 1, 2, 3]], skew=True)
        for e in rows:
            if e['op_count'] in (2, 3):
                e['count'] = 256
        r = run(rows)[0]
        self.assertFalse(r['roots'])
        self.assertEqual(r['entry_check'], 'no_local_observer')

    def test_elapsed_bounds_expand_with_age(self):
        rows = fixture([[], [], [], [0, 1, 2, 3]], skew=True)
        for e in rows[-8:]:
            e['start_mono_ns'] += 30_000_000_000
            e['mono_ns'] += 30_000_000_000
        r = run(rows)[0]
        self.assertFalse(r['roots'])
        self.assertEqual(r['candidate_kind'], 'S1')

    def test_late_completion_does_not_hide_positive_release_witness(self):
        rows = fixture([[2, 6]])
        rows[-1]['mono_ns'] += 50_000_000
        rows[-1]['duration_ns'] += 50_000_000
        self.assertEqual(run(rows)[0]['roots'], [2, 6])

    def test_absent_or_contradictory_evidence(self):
        r = run(fixture([[2, 6]], hosts=False))[0]
        self.assertEqual((r['roots'], r['compute_candidates']), ([6], [2]))
        rows = fixture([[2, 6]])
        for key in ('mono_ns', 'start_mono_ns'):
            rows[-2][key] -= 15_000_000
        r = run(rows)[0]
        self.assertEqual((r['kind'], r['roots'], r['compute_candidates']), ('undetermined', [], [2, 6]))

    def test_more_than_two_and_no_rank_specific_constants(self):
        self.assertEqual(run(fixture([[0, 3, 4]]))[0]['roots'], [0, 3, 4])
        self.assertEqual(run(fixture([[], []])), [])


class Mapping(unittest.TestCase):
    def setUp(self):
        self.maps = RankMaps()
        self.item = run(fixture([[2, 6]]))[0]
        self.parser = argparse.ArgumentParser()
        add_output_arguments(self.parser)

    def output(self, rows, *args):
        return list(format_rows(rows, self.maps, self.parser.parse_args(args)))

    def test_registration_and_conflicts(self):
        for r in range(7):
            self.maps.observe(registration(r))
        self.assertIsNone(self.maps.enrich(self.item)['global_roots'])
        self.maps.observe(registration(7))
        row = self.maps.enrich(self.item)
        self.assertEqual((row['global_roots'], row['roots']), ([5, 21], [2, 6]))
        self.assertEqual(row['global_compute_roots'], [5, 21])
        self.assertEqual(RankMaps().enrich(row), row)
        self.maps.observe(dict(registration(2), global_rank=23))
        row = self.maps.enrich(self.item)
        self.assertEqual((row['rank_mapping_status'], row['global_roots']), ('conflict', None))

    def test_invalid_manual_maps_and_runtime_conflicts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'map.json'
            for bad in ('{"a":[2,2]}', '{"a":[true]}', '{"a":[-1]}', '{"a":[0],"a":[1]}'):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    RankMaps(path)
            path.write_text(json.dumps({'a': MEMBERS}))
            m = RankMaps(path)
            self.assertEqual(m.enrich(self.item)['global_roots'], [5, 21])
            self.assertIsNone(m.enrich(dict(self.item, comm_hash='b'))['global_roots'])
            m.observe(dict(registration(4), world_size=7))
            self.assertEqual(m.enrich(self.item)['rank_mapping_status'], 'conflict')

    def test_group_summary_never_combines_provisional_and_confirmed(self):
        rows = [dict(self.item, kind='H1', provisional=v) for v in (True, False)]
        groups = list(map(json.loads, self.output(rows, '--group-summary')))
        self.assertEqual([(r.get('provisional', False), r['records']) for r in groups],
                         [(True, 1), (False, 1)])
        line, = self.output([dict(self.item, confirmed_at_op=7)], '--summary-only')
        self.assertEqual(json.loads(line)['confirmed_at_op'], 7)

    def test_formats_and_no_union(self):
        rows = run(fixture([[2], [6], [2]]))
        rows.insert(0, dict(rows[0], roots=[], kind='detected'))
        self.assertEqual(len(self.output(rows)), 4)
        self.assertEqual(len(self.output(rows, '--summary-only')), 3)
        line, = self.output(rows, '--group-summary')
        self.assertEqual([(s['roots'], s['records']) for s in json.loads(line)['root_sets']],
                         [([2], 2), ([6], 1)])
        first, *detail = self.output([self.item], '--report')
        self.assertIn('roots=[2,6]', first)
        self.assertNotIn('  compute_roots=[2,6]', detail)
        self.assertTrue(any('rate_scores=' in s for s in detail))

    def test_live_communicator_output(self):
        out = []
        c = Communicator('a', 8, Config(), out.append)
        for rank in range(8):
            c.add(registration(rank))
        c.emit(self.item)
        self.assertEqual(out[0]['global_roots'], [5, 21])

    def test_old_and_new_init_layout(self):
        e = Event()
        e.magic, e.version, e.type, e.nranks = 0x444c4343, 1, 1, 8
        self.assertEqual(len(bytes(e)), 2088)
        self.assertNotIn('global_rank', decode_record(bytes(e)))
        e.algorithm, e.protocol, e.datatype = b'rank_v1', b'0', b'32'
        self.assertEqual(decode_record(bytes(e))['global_rank'], 0)
        e.protocol = b'32'
        with self.assertRaises(ValueError):
            decode_record(bytes(e))


if __name__ == '__main__':
    unittest.main()
