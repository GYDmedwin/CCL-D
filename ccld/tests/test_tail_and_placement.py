"""Stress common waiting, immutable progress, and scheduler-owned CPU masks."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ccld.analyzer.hang_evidence import ProgressHistory
from ccld.analyzer.phase_reference import _last_host_service
from ccld.analyzer.live import _carry_snapshot
from ccld.tests.test_incremental_progress import sample
from ccld.tests.test_split_adversarial import episode, mixed
from ccld.tools import affinity
from ccld.tools import decode_async_wait as wire
from ccld.tests.test_live_pairs import pair


def common(op, states, samples):
    for e in states.values():
        for c in e['channels']:
            for key in ('wait_cut_data', 'wait_cut_credit', 'wait_data_spins', 'wait_credit_spins'):
                c[key] += 1000


class TailTest(unittest.TestCase):
    def test_fastest_history_cannot_be_hidden_by_a_noisy_maximum(self):
        from ccld.tests.test_mixed_episode import MS
        def noisy(op, states):
            states[3]['duration_ns'] = MS
            states[3]['mono_ns'] = states[3]['start_mono_ns'] + MS

        def run(delay=7, service=7, **kwargs):
            return episode(warm_change=noisy, delay=delay, service=service, **kwargs)

        for delay in (6, 7, 8):
            rows = [r for r in mixed(run(delay, 8)) if r['kind'] == 'S3']
            self.assertEqual([r['op_count'] for r in rows], [9, 10, 11, 12])
            for row in rows:
                self.assertEqual(row['phase_screen'], 'fastest_and_spread')
                self.assertGreater(row['fastest_observed_ms'], 4 * row['fastest_baseline_ms'])
                self.assertLessEqual(row['longest_observed_ms'], row['longest_screen_ms'])
                self.assertEqual((row['compute_roots'], row['communication_roots']), ([1], [6]))

        def loss(op, states, samples):
            states[4]['_phase_capacity_lost'] = True

        # Neither pure role, missing calibration, a common background
        # without reciprocal pressure nor a coverage hole can cast a vote.
        for data in (run(7, 1), run(0, 12), run(1, 7), run(unavailable=True),
                     run(change=loss), run(sender=None), run(ops=(7, 9, 11, 13))):
            self.assertFalse(any(r.get('kind') == 'S3' for r in data))

    def test_review_explains_an_unresolved_call_without_an_extra_vote(self):
        from ccld.tests.test_entry_proof import run, MS
        def delay(op, states, samples):
            for e in states.values():
                e['mono_ns'] += 7 * MS
                e['duration_ns'] += 7 * MS
        rows = run(delay, rounds=7)
        self.assertEqual([q['op_count'] for q in rows], list(range(7, 14)))
        for row in rows:
            self.assertEqual(row['kind'], 'undetermined')
            self.assertFalse(row['roots'])
            self.assertFalse(row.get('communication_candidates'))
            self.assertFalse(row.get('confirmed_prior_ops'))
            note = row['service_review']
            self.assertEqual(note['incomplete_at'], 'service_screen')
            self.assertFalse(note['clock_available'])
            self.assertGreater(note['longest_ms'], note['screen_ms'])
            self.assertTrue(all(type(v) in (str, float, int, bool) for v in note.values()))
        self.assertTrue(all('service_review' not in q for q in run()))

    @staticmethod
    def directed_episode(error, alter=lambda packet: packet):
        from ccld.analyzer.entry_proof import direct_admission
        from ccld.analyzer.phase_reference import split_review
        from ccld.tests.test_mixed_episode import MS

        def jitter(op, states):
            # A different host has a long launch spread. Neither endpoint
            # of the actual admission edge participates in this jitter.
            states[7]['start_mono_ns'] += 2 * MS
            states[7]['duration_ns'] -= 2 * MS

        def check(votes, op, states, hosts, previous, anchors, snapshots, clocks, cfg, history):
            evidence = direct_admission(states, previous, hosts, anchors,
                                        snapshots, clocks, cfg, 4 * MS)
            return split_review(votes, op, states, hosts, previous, anchors, snapshots,
                                clocks, cfg, history, admission=alter(evidence))

        with patch('ccld.tests.test_split_adversarial.split_review', check):
            return mixed(episode(warm_change=jitter, delay=9, service=9,
                                 error=error, dynamic=False))

    def test_direct_edge_survives_agreeing_local_nomination(self):
        # The collective bound crosses 4 * 2 ms. The direct witness is
        # unchanged and must still justify the same pair on both sides.
        for err in (0, -1, -2):
            rows = self.directed_episode(err)
            self.assertEqual([r['op_count'] for r in rows], [9, 10, 11, 12])
            for r in rows:
                self.assertEqual((r['compute_roots'], r['communication_roots']), ([1], [6]))
                self.assertEqual(r['entry_gap_lower_ms'], 9 + err)
                self.assertEqual(r['admission_reference'], 'direct_data_wait')
                self.assertEqual(r['admission_limit_ms'], 4)
                self.assertGreater(r['min_entry_margin_ms'], 0)

    def test_unsupported_direct_edge_cannot_rescue_a_weak_group_bound(self):
        for alter in (lambda p: None, lambda p: (p[0], ((3,), p[1][1]), p[2]),
                      lambda p: (*p[:2], dict(p[2], min_entry_margin_ms=0)),
                      lambda p: (*p[:2], dict(p[2], service_in_envelope=True)),
                      lambda p: (*p[:2], dict(p[2], entry_gap_lower_ms=p[0]))):
            self.assertEqual(self.directed_episode(-2, alter), [])
        self.assertEqual(self.directed_episode(-3), [])

    def test_identical_background_is_not_a_competing_source(self):
        rows = mixed(episode(common, dynamic=False))
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(row['pressure_support'], 'complete_tail_and_raw_peak')
            self.assertGreater(row['raw_owner_floor'], row['raw_competitor_peak'])
            self.assertEqual((row['compute_roots'],row['communication_roots']), ([1], [6]))

    def test_missing_observer_or_tied_peak_cannot_reinstate_a_source(self):
        for name in ('missing', 'tie', 'competing', 'lost', 'zero'):
            def change(op, states, samples):
                common(op, states, samples)
                if name == 'missing':
                    states[0]['channels'][0]['wait_cut_recv_pending'] = False
                if name in ('tie', 'competing'):
                    for r, key, side in ((2, 'credit', 'credit'), (4, 'data', 'data')):
                        delta = 100 if name == 'tie' else 10000
                        states[r]['channels'][0]['wait_'+key+'_spins'] += delta
                        states[r]['channels'][0]['wait_cut_'+side] += delta
                if name == 'lost':
                    states[0]['_phase_capacity_lost'] = True
                if name == 'zero':
                    for v in states.values():
                        v['channels'][0].update(wait_data_spins=1003, wait_credit_spins=1003)
            with self.subTest(name=name):
                self.assertEqual(mixed(episode(change, dynamic=False)), [])


class LastHostTest(unittest.TestCase):
    def test_last_host_uses_the_local_release_and_first_local_completion(self):
        hosts = {0: 'a', 1: 'a', 2: 'b', 3: 'b'}
        for delta in (0, 10**12):
            now = {r: dict(start_mono_ns=x, mono_ns=y) for r, (x,y) in enumerate(
                [(30, 55), (40, 57), (delta+30, delta+37), (delta+32, delta+36)])}
            ref = [(1, {0: (1,14,'a'), 1: (2,17,'a'), 2: (delta+1,delta+11,'b'), 3: (delta+1,delta+10,'b')})]
            self.assertEqual(_last_host_service(now, hosts, [1], ref), (15, 12))
            self.assertIsNone(_last_host_service(now, hosts, [1, 2], ref))
            self.assertIsNone(_last_host_service(now, hosts, [], ref))
            self.assertIsNone(_last_host_service(now, hosts, [1], [(1, {2: (5, 7, 'b')})]))
            now[0]['mono_ns'] = 52
            self.assertIsNone(_last_host_service(now, hosts, [1], ref))

    def test_history_must_be_cleared_on_every_possible_host(self):
        h = {0:'a',1:'a',2:'b',3:'b'}
        ref = [(1,{r:(2,9,h[r]) for r in h}),(2,{r:(15,25,h[r]) for r in h})]
        now = {r:dict(start_mono_ns=50, mono_ns=61) for r in h}
        self.assertEqual(_last_host_service(now,h,[0,3],ref), (11,10))
        now[1]['mono_ns'] = 59
        self.assertIsNone(_last_host_service(now,h,[0,3],ref))
        self.assertIsNone(_last_host_service(now,h,[0],ref))
        self.assertEqual(_last_host_service(now,h,[3],ref), (11,10))


class RepeatTest(unittest.TestCase):
    def test_cut_preserved_at_timeout_and_after_changes(self):
        for count in (0, 2):
            h = ProgressHistory()
            a, b = sample(2, count), sample(8, count)
            h.add(a, 10)
            out = h.extend_snapshot(b, a, 10)
            self.assertEqual(out, _carry_snapshot(b, a))
            self.assertEqual(h.last, 8)
            for bad in (sample(7, count), sample(11, count), sample(9, count+1),
                        dict(sample(9, count), op_count=5), dict(sample(9, count), n_channels=1)):
                self.assertIsNone(h.extend_snapshot(bad, out, 10))
                self.assertEqual(h.last, 8)
            h.add(sample(11, count), 10)
            h.add(sample(12, count), 10)
            self.assertEqual((h.first_timeout, h.plateau[:2]), (11, (2,12)))

    @unittest.skipUnless(wire._scan, 'optional native scanner')
    def test_wait_changes_while_progress_is_flat(self):
        pairs = [pair(stamp=110) for _ in range(4)]
        for at, rows in enumerate(pairs):
            for row in rows:
                row.nowNs += at * 10
        pairs[2][0].channels[0].send += 1
        data = b''.join(bytes(row) for p in pairs for row in p)
        block = wire.batch_index(wire.WaitDecoder(True), data, False)
        items = block[-1]
        self.assertIs(items[1][6], items[2][6])
        self.assertNotEqual(items[1][7], items[2][7])
        self.assertEqual(items[1][7], items[3][7])
        self.assertNotEqual(items[1][2], items[3][2])


class PlacementTest(unittest.TestCase):
    def test_scattered_smt(self):
        with tempfile.TemporaryDirectory() as root:
            for cpu in (1,2,4,7):
                p = Path(root) / ('cpu%d' % cpu)
                (p/'node3').mkdir(parents=True)
                (p/'topology').mkdir()
                (p/'topology/thread_siblings_list').write_text('1-2' if cpu<3 else '4,7')
            self.assertEqual(affinity.physical({1,2,7},Path(root)),{3:[1,7]})

    def test_local_first_and_no_overlap(self):
        cores = {6:[5,7,9,13], 2:[1,3,10,20,22]}
        a = affinity.plan(cores,[9,6,6,2])
        self.assertEqual([x[0] for x in a],[2,6,6,2])
        self.assertEqual(len(set(i for _, cpus in a for i in cpus)),8)
        self.assertEqual(a, affinity.plan(dict(reversed(list(cores.items()))),[9,6,6,2]))
        with self.assertRaises(ValueError):
            affinity.plan({1:[4,9]},[1,1])
        with self.assertRaises(ValueError):
            affinity.plan({1:[4,9],2:[4,7]},[1,2])

    def test_no_implicit_widening(self):
        with patch.dict(os.environ, LOCAL_RANK='0', LOCAL_WORLD_SIZE='4'), \
             patch.object(os,'sched_getaffinity',create=True,return_value={4,5}), \
             patch.object(os,'sched_setaffinity',create=True) as apply, \
             patch.object(affinity,'physical',return_value={0:[4,5]}), \
             patch.object(affinity,'visible_nodes',return_value=[0]*4):
            self.assertFalse(affinity.bind_worker()['applied'])
            apply.assert_not_called()
