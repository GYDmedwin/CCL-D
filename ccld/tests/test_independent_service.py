"""Separate persistent service, current admission and a shared wait."""
import unittest
from dataclasses import replace
from ccld.tests.test_mixed_episode import group, HOSTS, CFG, MS
from ccld.tests.test_bounded_joint_admission import run
from ccld.tests.test_incremental_progress import sample
from ccld.analyzer.ccld_analyze import SlowWindows
from ccld.analyzer.ring_roles import _drained_cut
from ccld.analyzer.results import compact, RankMaps
from ccld.analyzer.live import LiveAnalysis


class Aligned:
    def offset(self, host, start, end):
        delta = 0 if host == 'a' else -1_000_000 * MS
        return delta, delta


def series(stalls=(), *, clocks=True, interrupt=None, step=50, delay=10, shift=0):
    rows = []
    tracker = SlowWindows('a', CFG, rows.append)
    for op in range(1, 16):
        start = op * step
        opts = dict(stagger=12, sample=start + 22) if op >= 7 else {}
        if op in stalls:
            opts.update(delay=delay, shift=shift)
        states, samples = group(op, start, start + (30 if op >= 7 else 1), **opts)
        if op == interrupt:
            samples.clear()
        tracker.add(op, states, len(HOSTS), HOSTS, samples, Aligned() if clocks else None)
    tracker.flush()
    return {r['op_count']: r for r in rows if r.get('group') == 'ring-service'}


def queued(cause=None):
    rows = []
    tracker = SlowWindows('a', CFG, rows.append)
    for op in range(1, 8):
        if op < 7:
            states, samples = group(op, op * 10, op * 10 + 2)
        elif op == 7:
            states, samples = group(op, 61, 91, stagger=12, sample=81,
                                    shift=5 if cause == 'late' else 0)
            if cause == 'gap':
                states[4]['_phase_capacity_lost'] = True
            if cause == 'missing':
                samples.clear()
            if cause == 'wait':
                for r in samples:
                    s = samples[r][0]['channels'][0]
                    for k in ('wait_data_spins','wait_credit_spins'):
                        s[k] = states[r]['channels'][0][k]
        tracker.add(op, states, len(HOSTS), HOSTS, samples, None if cause == 'time' else Aligned())
    tracker.flush()
    return {r['op_count']:r for r in rows if r.get('group')=='ring-service'}

class IndependentService(unittest.TestCase):
    def test_queued_release_is_one_vote_only_with_independent_service(self):
        r = queued()[7]
        self.assertEqual((r['kind'], r['roots'], r['communication_candidates']), ('detected', [], [6]))
        self.assertEqual((r['detections'], r['max_overlap_ms']), (1, 1.0))
        self.assertLessEqual(r['readiness_upper_ms'], r['readiness_limit_ms'])
        self.assertGreater(r['min_post_admission_service_ms'], r['t_base_ms'])
        for c in ('late', 'gap', 'missing', 'wait', 'time'):
            with self.subTest(cause=c):
                other = queued(c).get(7, {})
                self.assertNotIn('readiness_upper_ms', other)
                self.assertNotEqual(other.get('kind'), 'S2')
                self.assertFalse(other.get('detections'))

    def test_new_single_entry_does_not_replace_established_service(self):
        rows = series([10])
        r = rows[10]
        self.assertEqual((r['kind'], r['compute_candidates'], r['roots']), ('detected', [], []))
        self.assertEqual((r['communication_roots'], r['late_entry_ranks']), ([6], [1]))
        rm = RankMaps()
        rm.members['a'] = {i: 100 + i for i in HOSTS}
        rm.size['a'] = len(HOSTS)
        summary = compact(rm.enrich(r))
        self.assertEqual(summary['global_late_entry_ranks'], [101])
        self.assertEqual(summary['global_communication_roots'], [106])
        self.assertEqual(summary['admission_status'], 'observed_once')
        current = rows[11]
        self.assertEqual(current['roots'], [6])
        self.assertEqual(current['admission_proof'], 'fresh_drained_cut')
        self.assertEqual(current['detection_scope'], 'post_admission_service')
        self.assertEqual(current['admission_supporting_ops'], [11])
        self.assertGreaterEqual(current['detections'], 3)
        self.assertTrue(all(10 not in r.get('confirmed_prior_ops', ()) for r in rows.values()))

    def test_gap_inside_normal_envelope_preserves_measurement_only(self):
        r = series([10], delay=2, shift=1)[10]
        self.assertEqual(r['admission_status'], 'unproved_excess')
        self.assertEqual(r['communication_roots'], [6])
        self.assertEqual(r['late_entry_ranks'], [1])
        self.assertFalse(r['compute_candidates'] or r['roots'])
        self.assertLessEqual(r['entry_gap_lower_ms'], r['admission_limit_ms'])

    def test_unresolved_direct_wait_is_reviewed_below_duration_screen(self):
        from ccld.tests.test_split_adversarial import episode
        rows = episode(delay=6, service=9)
        proof = [r for r in rows if r.get('kind') == 'S3']
        self.assertTrue(proof)
        for r in proof:
            self.assertEqual(r['phase_screen'], 'direct_data_wait')
            self.assertLess(r['longest_observed_ms'], r['longest_screen_ms'])
            self.assertEqual((r['compute_roots'], r['communication_roots']), ([1], [6]))
        for change in (dict(sender=None), dict(unavailable=True), dict(service=1),
                       dict(ops=(7, 9, 11))):
            options = dict(delay=6, service=9)
            options.update(change)
            self.assertFalse(any(x['kind'] == 'S3' for x in episode(**options)))

    def test_repeated_independent_admission_survives(self):
        rows = series([10, 11, 12, 13])
        self.assertEqual(rows[11]['compute_candidates'], [1])
        self.assertEqual(rows[12]['kind'], 'S3')
        self.assertEqual(rows[12]['roots'], [1, 6])
        self.assertEqual(rows[12]['confirmed_prior_ops'], [11])

    def test_no_continuity_from_missing_pressure_or_clock(self):
        for rows in (series([10], clocks=False), series([10], interrupt=10),
                     series([10], step=42)):
            self.assertNotEqual(rows[11]['kind'], 'S2')
            self.assertNotIn('admission_proof', rows[11])

    def test_confirmed_service_requires_individual_admissions(self):
        rows = run()
        self.assertEqual(rows[2]['confirmed_prior_ops'], [7, 8])
        self.assertEqual([r['confirmed_prior_ops'] for r in run(repeats=5)
                          if r.get('confirmed_prior_ops')], [[7, 8, 9, 10]])
        for change in ('loss', 'rotate', 'missing_tail', 'shift', 'missing_edge', 'hole'):
            self.assertFalse(any(r['kind'] == 'S2' or r.get('confirmed_prior_ops') for r in run(change)))

    def test_synchronized_cut_requires_all_peers_and_strict_order(self):
        now = {r: {'start_mono_ns': 8} for r in HOSTS}
        prior = {r: (1, 6) for r in HOSTS}
        class Bounds:
            def offset(self, host, first, last):
                return (0, 0) if host == 'a' else (0, self.margin)
        clocks = Bounds()
        for clocks.margin, expected in ((1, True), (2, False), (-1, False)):
            self.assertEqual(_drained_cut(now, HOSTS, prior, clocks), expected)
        clocks.margin = 0
        del prior[1]
        self.assertFalse(_drained_cut(now, HOSTS, prior, clocks))


class ReplayPlateau(unittest.TestCase):
    def collect(self, own, scenario):
        live = LiveAnalysis(replace(CFG, hang_s=10 / 1e9), lambda r: None)
        add = live.add_decoded if own else live.add
        add(dict(event='comm_init', comm_hash='a', rank=0, world_size=2, op_count=0, mono_ns=0))
        comm = live.comms['a']
        for i in range(2, 47):
            e = sample(i, 0 if i < 8 else 4)
            e.update(wait_probe=True)
            if scenario == 'dimension' and i == 5:
                e.update(n_channels=1)
            if scenario == 'reorder' and i == 6:
                e.update(mono_ns=3, duration_ns=2)
            if scenario == 'decoded':
                list(e['channels'])
            if scenario == 'late' and i == 6:
                comm.ended.add(0)
            if scenario == 'capacity':
                comm.PHASE_SAMPLES_PER_MEMBER = 2
            if scenario == 'probe' and i == 4:
                e.update(first_progress_observed_mono_ns=3)
            add(e)
        h = comm.progress_history.get(3, {}).get(0)
        phase = comm.phase_samples.get(3, {}).get(0, [])
        return (live.events, comm.gap, comm.phase_lost, comm.phase_size,
                [(x['mono_ns'], x.get('_last_zero_ns'), x.get('_progress_seen')) for x in phase],
                (h.last, h.start, h.vector, h.plateau, h.first_timeout, h.invalid) if h else None)

    def test_every_sample_and_transition_matches_standard_ingestion(self):
        for scenario in ('normal', 'reorder', 'dimension', 'decoded', 'late', 'capacity', 'probe'):
            with self.subTest(scenario=scenario):
                self.assertEqual(self.collect(True, scenario), self.collect(False, scenario))
