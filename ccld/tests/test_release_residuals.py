"""Regression coverage for release-relative S1/S2/S3 arbitration."""
from dataclasses import replace
import unittest

from ccld.analyzer.ccld_analyze import SlowWindows
from ccld.analyzer.ring_roles import release_cohort
from ccld.analyzer.ring_wait import service_ceiling, unresolved_service_span
from ccld.tests.test_mixed_episode import CFG, MS, HOSTS, group


def trace(*, spread=False, mixed=False, snapshots=False, controllers=False,
          late=None, cut=True, pending=True, prefix=True, live=True, tamper=None):
    """A large exit skew is carried to the next entry by synchronous callers."""
    result = []
    cfg = replace(CFG, single_operation_proof=True)
    engine = SlowWindows('a', cfg, result.append)
    hosts = HOSTS if controllers else {r: 'a' for r in HOSTS}
    last = [0] * len(hosts)
    for op in range(1, 15):
        active = op > 7
        producer = 1 if mixed else late
        idle = 10 + (2 if spread and op % 2 else 0)
        begin = [t + idle + (12 if active and producer == i else 0)
                 for i, t in enumerate(last)]
        stop = max(begin) + (30 if active else 1)
        states, _ = group(op, 1, 2, sender=1 if active else -1)
        samples = {}
        for rank, e in states.items():
            off = (1000000 if hosts[rank] == 'b' else 0)
            last[rank] = stop + (3 if active and rank in (1, 4, 5) else 0)
            start = (off + begin[rank]) * MS
            finish = (off + last[rank]) * MS
            e.update(start_mono_ns=start, mono_ns=finish, duration_ns=finish-start)
            if not active:
                continue
            ch = e['channels'][0]
            if mixed and live and rank == 2:
                ch['first_data_wait_observed_mono_ns'] = start + MS
            if prefix:
                e['_stream_span'] = (0, start, 0, start + 50000)
            if snapshots:
                t = (off + stop - 10) * MS
                c = dict(ch, send_count=2, recv_count=2, wait_data_spins=1, wait_credit_spins=1)
                samples[rank] = [dict(e, event='snapshot', mono_ns=t, duration_ns=t-start,
                                      channels=[c])]
            elif cut:
                age = (off + stop - 10) * MS - start
                ch.update(wait_cut_age_ns=age, wait_cut_data=1, wait_cut_credit=1,
                          wait_cut_recv_pending=pending, wait_cut_send_pending=pending)
        if active and tamper:
            tamper(op, states)
        engine.add(op, states, len(hosts), hosts, samples or None)
    engine.flush()
    return result


class ReleaseResiduals(unittest.TestCase):
    def test_cached_reference_has_the_same_boundaries_as_its_anchors(self):
        anchors = [(i, {r: ((i*10-1)*MS, i*10*MS, h) for r, h in HOSTS.items()})
                   for i in (4, 5, 6)]
        previous = {r: (59*MS, 60*MS) for r in HOSTS}
        states = {r: dict(start_mono_ns=69*MS) for r in HOSTS}
        args = states, previous, HOSTS, anchors, 1
        expected = release_cohort(*args)
        self.assertIsNotNone(expected)
        self.assertEqual(expected[1]['release_reference_ms'], [9, 9])
        for low, high in ((2, 9), (6, 6), (15, 15)):
            cached = ((4, low*MS, high*MS), (5, 9*MS, 9*MS), (6, 9*MS, 9*MS))
            self.assertEqual(release_cohort(*args, cached), expected)
        # A bad interval inside the window must still invalidate it.
        for index in (1, 2):
            bad = list(cached)
            bad[index] = (bad[index][0], 2*MS, 9*MS)
            self.assertIsNone(release_cohort(*args, bad))
        # An earlier, faster prior cannot license a short current gap.
        states[0]['start_mono_ns'] = 66*MS
        self.assertIsNone(release_cohort(*args, ((4, 6*MS, 6*MS),) + cached[1:]))

    def test_admission_reference_needs_coherent_history(self):
        anchors = [(i, {r: ((i*10-1)*MS, i*10*MS, h) for r, h in HOSTS.items()})
                   for i in (7, 8, 9)]
        prev = {r: (89*MS, 90*MS) for r in HOSTS}
        s = {r: dict(start_mono_ns=99*MS) for r in HOSTS}
        def vote(history):
            return release_cohort(s, prev, HOSTS, anchors, 1, history)
        good = [(i, 9*MS, 9*MS) for i in range(4, 9)]
        noisy = (9, 7*MS, 10*MS)
        self.assertEqual(vote(good+[noisy])[1]['release_reference_ms'], [9, 9])
        self.assertIsNone(vote(good[-3:]+[noisy]))
        self.assertIsNone(vote(good[:1]+good[2:]+[noisy]))
        self.assertIsNone(vote(good+[(9, -MS, 7*MS)]))
        self.assertIsNone(vote(good[:-1]+[(8, 6*MS, 9*MS), noisy]))
        self.assertIsNone(vote(good[:2]+[(6, 4*MS, 4*MS)]+good[3:]+[noisy]))
        s[0]['start_mono_ns'] = 104*MS
        self.assertEqual(vote(good+[noisy])[0], (0,))

    def test_ready_poll_cannot_distinguish_service_from_queue(self):
        e = dict(start_mono_ns=MS, mono_ns=100*MS)
        for q, h, p in ((0, 2, 75), (75, 80, 0)):
            e['_stream_span'] = (q*MS, h*MS, p*MS, 99*MS)
            self.assertIsNone(service_ceiling(e, 2., 3.))
            note = unresolved_service_span(e, 2., 3.)
            self.assertEqual(note['observed_after_ready_ms'], 1.)
            self.assertEqual(note['service_upper_ms'], 25.)
            e['_stream_span'] = (q*MS, h*MS, p*MS, 81*MS)
            self.assertIsNone(unresolved_service_span(e, 2., 3.))
        e['_stream_span'] = (0, MS, 0, 99*MS)
        self.assertIsNone(unresolved_service_span(e, 2., 3.))
        e['_stream_span'] = (0, MS, 98*MS, 99*MS)
        self.assertIsNone(unresolved_service_span(e, 2., 3.))
        self.assertEqual(service_ceiling(e, 2., 3.), 2.)

    def test_cohort_pace_is_not_a_continuous_range(self):
        anchors = [(i, {r: ((i*10-1)*MS, i*10*MS, h) for r, h in HOSTS.items()})
                   for i in (7, 8, 9)]
        prev = {r: (89*MS, 90*MS) for r in HOSTS}
        for lo, hi in ((4, 9), (20, 34)):
            history = [(i, x*MS, x*MS) for i, x in
                       enumerate((hi, lo, hi, lo, hi), 3)]
            history += [(8, lo*MS, hi*MS), (9, hi*MS, hi*MS)]
            for value in (lo, hi, (lo+hi)//2):
                s = {r: dict(start_mono_ns=(90+value)*MS) for r in HOSTS}
                reference = release_cohort(s, prev, HOSTS, anchors, 1, history)
                if value in (lo, hi):
                    self.assertEqual(reference[1]['release_reference_ms'], [value, value])
                else:
                    self.assertIsNone(reference)

    def test_local_clock_and_remote_clock(self):
        for remote in (True, False):
            for samples in (True, False):
                rows = trace(spread=True, controllers=remote, snapshots=samples)
                roots = [e for e in rows if e.get('roots')]
                self.assertTrue(any(e.get('evidence_scope') == 'release_relative' for e in roots))
                self.assertTrue(all(e['kind'] == 'S2' and e['roots'] == [1] for e in roots))

    def test_no_new_service_vote_without_a_live_prefix(self):
        for args in (dict(cut=False), dict(pending=False)):
            self.assertFalse(any(e.get('admission_reference') == 'previous_completion'
                                 and e.get('roots') for e in trace(**args)))

    def test_same_rank_needs_independent_intervals(self):
        for remote in (False, True):
            rows = trace(mixed=True, controllers=remote)
            self.assertTrue(any(e.get('evidence_scope') == 'disjoint_same_rank_phases'
                                for e in rows))
            self.assertTrue(all(e['kind'] == 'S3' and e['compute_roots'] == [1]
                                and e['communication_roots'] == [1] and e['roots'] == [1]
                                for e in rows if e.get('roots')))
        for args in (dict(live=False), dict(cut=False), dict(prefix=False), dict(pending=False)):
            self.assertFalse(any(e.get('roots') for e in trace(mixed=True, **args)))

    def test_overwriting_pending_or_stale_counter_evidence(self):
        def not_ready(op, states):
            e = states[1]
            e['_stream_span'] = (0, e['start_mono_ns'], e['mono_ns']-3*MS, e['mono_ns']-MS)

        def stale(op, states):
            for r, e in states.items():
                e['channels'][0]['wait_cut_age_ns'] = 2*MS

        def corrupt(op, states):
            states[3]['channels'][0]['wait_cut_data'] = 10**8

        for change in (not_ready, stale, corrupt):
            self.assertFalse(any(e.get('evidence_scope') == 'disjoint_same_rank_phases'
                                 for e in trace(mixed=True, tamper=change)))

    def test_a_fresh_gap_on_a_different_rank_vetoes_pure_s2(self):
        self.assertFalse(any(e['kind'] == 'S2' for e in trace(late=3)))
