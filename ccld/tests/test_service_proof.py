"""A service vote needs new work after the latest release, on every call."""
from dataclasses import replace
import unittest

from ccld.analyzer.ccld_analyze import SlowWindows
from ccld.tests.test_mixed_episode import CFG, HOSTS, MS, group


def episode(remote=False, edit=None, transient=7, duration=7, repeats=2, single=False):
    rows = []
    hosts = HOSTS if remote else dict.fromkeys(HOSTS, 'a')
    engine = SlowWindows('bc', replace(CFG, repeats=repeats, single_operation_proof=single), rows.append)
    for op in range(1, 9 + transient):
        hot = op > 8
        now = op * 20 + max(op-9, 0) * (duration-1)
        states, _ = group(op, now, now + (duration if hot else 1),
                          sender=6 if hot else None)
        for r, e in states.items():
            start = (now + (1000000 if hosts[r] == 'b' else 0)) * MS
            stop = start + (duration if hot else (2 if r == 0 else 1)) * MS
            e.update(start_mono_ns=start, mono_ns=stop, duration_ns=stop-start,
                     comm_hash='bc', _stream_span=(0, start, 0, start+MS//10))
            if hot:
                e['channels'][0].update(wait_cut_age_ns=2*MS, wait_cut_data=1, wait_cut_credit=1,
                                        wait_cut_send_pending=True, wait_cut_recv_pending=True)
        if edit and edit(op, states):
            continue
        engine.add(op, states, len(states), hosts)
    engine.flush()
    return rows


def claims(rows):
    return [x for x in rows if x.get('method') == 'sustained_ring_service']


class SustainedServiceTests(unittest.TestCase):
    def test_disjoint_service_under_the_whole_call_gate(self):
        for remote in (True, False):
            alerts = claims(episode(remote))
            self.assertTrue(alerts)
            first = alerts[0]
            self.assertEqual(first['op_count'], 11)
            self.assertEqual(first['confirmed_prior_ops'], [9, 10])
            for item in alerts:
                self.assertEqual((item['kind'], item['roots']), ('S2', [6]))
                self.assertEqual(item['compute_roots'], [])
                self.assertLessEqual(item['t_max_ms'], 4*item['t_base_ms'])
                self.assertGreater(item['min_post_ready_service_ms'], 4*item['fresh_reference_ms'])

    def test_existing_multiplier_and_repeat_policy_still_apply(self):
        self.assertFalse(claims(episode(transient=2)))
        self.assertFalse(claims(episode(duration=4)))
        self.assertFalse(claims(episode(transient=3, repeats=4)))

    def test_overlap_no_frontier_or_missing_input_cannot_vote(self):
        for mode in ('queue', 'supply', 'wide', 'missing', 'partial', 'conflict'):
            def contaminate(op, states):
                e = states[6]
                if op <= 8:
                    return
                t = e['start_mono_ns']
                if mode == 'queue':
                    e['_stream_span'] = (t+MS, t+4*MS, 0, t+5*MS)
                elif mode == 'supply':
                    e['_stream_span'] = (0, t, t+MS, t+5*MS)
                elif mode == 'wide':
                    e['_stream_span'] = (0, t, 0, e['mono_ns']-1)
                elif mode == 'missing':
                    e.pop('_stream_span')
                elif mode == 'partial':
                    e['_phase_capacity_lost'] = True
                else:
                    e['_terminal_conflict'] = True
            self.assertFalse(claims(episode(edit=contaminate)), mode)

    def test_partial_work_and_inherited_wait_are_not_evidence(self):
        for mode in ('missing', 'completed', 'stale', 'prefix_only', 'counts'):
            def corrupt(op, states):
                if op <= 8:
                    return
                c = states[5]['channels'][0]
                if mode == 'missing':
                    del c['wait_cut_age_ns']
                elif mode == 'completed':
                    c['wait_cut_send_pending'] = False
                elif mode == 'stale':
                    c['wait_cut_age_ns'] = 1
                elif mode == 'prefix_only':
                    c['wait_cut_credit'] = c['wait_credit_spins']
                else:
                    c['send_count'] += 1
            self.assertFalse(claims(episode(edit=corrupt)), mode)

    def test_each_gap_breaks_the_supporting_run(self):
        for mode in ('gap', 'bad_cut', 'different_work', 'other_sender'):
            def interrupt(op, states):
                if op != 11:
                    return
                if mode == 'gap':
                    return True
                if mode == 'bad_cut':
                    states[5]['channels'][0]['wait_cut_send_pending'] = False
                if mode == 'different_work':
                    for e in states.values():
                        e['channels'][0].update(send_count=7, recv_count=7)
                if mode == 'other_sender':
                    for r, e in states.items():
                        e['channels'][0].update(wait_data_spins=3+100*(r == 3),
                                                wait_credit_spins=3+100*(r == 1))
            for x in claims(episode(edit=interrupt)):
                self.assertTrue(all(i > 11 for i in x['supporting_ops']), mode)

    def test_queued_or_incomplete_controls_cannot_calibrate(self):
        def queued(op, states):
            if op <= 8:
                e = states[1]
                t = e['start_mono_ns']
                e['_stream_span'] = (0, t, t+1, t+2)
        self.assertFalse(claims(episode(edit=queued)))

    def test_competing_entry_gap_prevents_service_only_confirmation(self):
        def shift(op, states):
            if op > 8:
                e = states[2]
                e['start_mono_ns'] += 3*MS
                e['duration_ns'] -= 3*MS
                e['_stream_span'] = (0, e['start_mono_ns'], 0, e['start_mono_ns']+MS//10)
        self.assertFalse(claims(episode(edit=shift)))

    def test_repeated_device_backlog_does_not_vote_as_transport(self):
        def queue(op, states):
            if op <= 8:
                return
            e = states[6]
            t = e['start_mono_ns']
            e.update(_stream_prefix=True, _stream_span=(0, t, t+14*MS, t+15*MS))
            states[7]['channels'][0]['first_data_wait_observed_mono_ns'] = t+MS
        for remote in (False, True):
            for single in (False, True):
                rows = episode(remote, queue, duration=16, single=single)
                self.assertFalse(any(r.get('roots') or r.get('communication_roots') for r in rows))
                if single and not remote:
                    self.assertTrue(any(r.get('input_origin') == 'stream_backlog'
                                        and r['confirmed_input_ranks'] == [6] for r in rows))
                else:
                    self.assertTrue(any(r.get('common_service_upper_ms') == 2 for r in rows))

    def test_queued_call_cannot_seed_next_confirmation(self):
        def queue(op, states):
            if op == 10:
                e = states[6]
                t = e['start_mono_ns']
                e['_stream_span'] = (t+14*MS, t+15*MS, 0, t+15*MS)
        for remote in (False, True):
            rows = episode(remote, queue, duration=16)
            valid = [r for r in rows if r.get('communication_roots')]
            self.assertTrue(valid)
            self.assertGreaterEqual(valid[0]['op_count'], 13)
            self.assertTrue(all(min(r['supporting_ops']) > 10 for r in valid))

    def test_healthy_common_interval_removes_entry_skew(self):
        def skew(op, states):
            if op <= 8:
                e = states[0]
                t = e["start_mono_ns"] + MS//4
                e.update(start_mono_ns=t, duration_ns=e["mono_ns"]-t,
                         _stream_span=(0, t, 0, t+MS//10))
        for remote in (False, True):
            first = claims(episode(remote, skew))[0]
            self.assertEqual(first['fresh_reference_ms'], .75)
            self.assertEqual(first['service_threshold_ms'], 3)

    def test_paired_increment_cannot_train_away_its_own_alarm(self):
        # No duration crosses the configured 4x multiplier. Only new
        # reciprocal waiting on unfinished work exceeds both spin bounds.
        positive = claims(episode(duration=3, single=True))
        self.assertEqual([r['op_count'] for r in positive], list(range(11, 16)))
        for row in positive:
            self.assertEqual(row['roots'], [6])
            self.assertEqual(row['service_reference'], 'paired_wait')
            self.assertGreater(row['paired_tail_spins'], 4 * max(
                row['historical_paired_peak'], row['competing_spins_bound']))

        def prefix_only(op, states):
            if op > 8:
                for e in states.values():
                    c = e['channels'][0]
                    c.update(wait_cut_data=c['wait_data_spins'],
                             wait_cut_credit=c['wait_credit_spins'])
        self.assertFalse(claims(episode(edit=prefix_only, duration=3, single=True)))
        self.assertFalse(claims(episode(transient=2, duration=3, single=True)))

    def test_counter_proof_survives_alternating_whole_call_gate(self):
        # Healthy peak = 2 ms. The fastest participant stays at 8 ms,
        # while one last completion crosses the 4x gate on alternate calls.
        def alternate(op, states):
            if op >= 9 and op % 2 == 0:
                states[0]['mono_ns'] += MS//5
                states[0]['duration_ns'] += MS//5

        for repeats in (2, 4):
            rows = episode(edit=alternate, duration=8, repeats=repeats, single=True)
            n = max(3, repeats)
            actual = claims(rows)
            self.assertEqual([r['op_count'] for r in actual], list(range(8+n, 16)))
            self.assertEqual(actual[0]['confirmed_prior_ops'], list(range(9, 8+n)))
            self.assertTrue(all(r['service_reference'] == 'paired_wait'
                                and r['communication_roots'] == [6] for r in actual))
            self.assertEqual(len(actual), sum(bool(r.get('roots')) for r in rows))

        def queued(op, states):
            alternate(op, states)
            if op == 10:
                e = states[6]
                t = e['start_mono_ns']
                e['_stream_span'] = (0, t, t+7*MS, t+8*MS)
        rows = episode(edit=queued, duration=8, single=True)
        self.assertFalse(any(r.get('roots') and r['op_count'] <= 12 for r in rows))
        self.assertEqual(claims(rows)[0]['supporting_ops'], [11, 12, 13])
