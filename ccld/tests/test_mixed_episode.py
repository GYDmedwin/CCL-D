"""A later service observation cannot manufacture the first admission order."""
from dataclasses import replace
import unittest

from ccld.analyzer.ccld_analyze import Config, SlowWindows


MS = 1_000_000
HOSTS = {r: ('a' if r < 4 else 'b') for r in range(8)}
CFG = Config(baseline_scope='signature', baseline_rounds=3, baseline_skip=1,
             window_s=.07, hang_s=5, repeats=2, ring_wait_phases=True)


def group(op, begin, end, *, delay=0, late=1, sender=6, shift=0, stagger=0, sample=0):
    """Start and end are local offsets on host A. Host B has a distinct clock."""
    states, samples = {}, {}
    for rank, host in HOSTS.items():
        origin = (1_000_000 if host == 'b' else 0)
        t = origin + begin + (shift if host == 'b' else 0) + (delay if rank == late else 0)
        finish = origin + end + (stagger if host == 'b' else 0)
        left, right = (rank - 1) % 8, (rank + 1) % 8
        channel = dict(id=0, ring_prev=left, ring_next=right, send_count=12, recv_count=12,
                       send_rate=.5, recv_rate=.5, wait_data_spins=3 + 100 * (sender == left),
                       wait_credit_spins=3 + 100 * (sender == right))
        event = dict(event='complete', rank=rank, world_size=8, op_count=op,
                     comm_hash='a', op='AllReduce', count=4096, datatype='float32',
                     algorithm='Ring', protocol='Simple', reduction_op='sum', n_channels=1,
                     wait_probe=True, channels=[channel], start_mono_ns=t * MS, mono_ns=finish * MS,
                     duration_ns=(finish - t) * MS)
        states[rank] = event
        if sample:
            prior = dict(channel, send_count=1, recv_count=1, wait_data_spins=1,
                         wait_credit_spins=1)
            samples[rank] = [dict(event, event='snapshot', channels=[prior],
                                  mono_ns=(origin + sample) * MS,
                                  duration_ns=(origin + sample - t) * MS)]
    return states, samples


def episode(change=None, *, repeats=2, rounds=3, ordered=True, bounds=True):
    rows = []
    tracker = SlowWindows('a', replace(CFG, repeats=repeats), rows.append)
    for op in range(1, 7):
        warm, _ = group(op, op * 5, op * 5 + 1)
        # Without certified host identities the healthy calls can give a
        # duration baseline but cannot establish cross-machine clock bounds.
        tracker.add(op, warm, len(HOSTS), HOSTS if bounds else None)
    for i in range(rounds):
        op = 7 + i
        start = 40 + 30 * i
        # Only the first call has a globally last producer. In subsequent
        # calls host B enters even later, inherited from a delayed completion.
        end, offset = start + 30, 12 if i or not ordered else 0
        states, samples = group(op, start, end, shift=offset, stagger=12, delay=10,
                                sample=start + 20)
        effect = change(op, states, samples) if change else None
        if effect == 'omit':
            continue
        hosts = {r: h + '-new' if h == 'b' else h for r, h in HOSTS.items()} if effect == 'epoch' else HOSTS
        tracker.add(op, states, len(HOSTS), hosts, samples)
    tracker.flush()
    return [row for row in rows if row.get('group') == 'ring-service']


class TestMixedEpisode(unittest.TestCase):
    def test_service_candidate_does_not_vote_or_inherit_wait(self):
        from ccld.analyzer.ring_roles import ServiceSignal
        def run(change=None):
            sampler = ServiceSignal()
            reports = []
            for op in range(1, 11):
                begin = op * 20
                end = begin + (1 if op <= 4 else 6)
                states, _ = group(op, begin, end, sender=6 if change != 'rotate' or op % 2 else 4)
                prev = {r:(e['start_mono_ns'] - MS, e['start_mono_ns']) for r, e in states.items()}
                if change == 'overlap' and op > 4:
                    prev[5] = prev[5][0], states[5]['mono_ns'] - MS
                if change == 'broken_ring' and op > 4:
                    states[5]['channels'][0]['ring_next'] = 2
                    states[7]['channels'][0]['ring_prev'] = 2
                if change == 'missing' and op % 2:
                    states[5]['wait_probe'] = False
                row = sampler.observe(states, HOSTS, prev, 2, op, CFG)
                if row:
                    reports.append(row)
            return reports
        rows = run()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row['kind'], row['roots'], row['communication_candidates']),
                         ('detected', [], [6]))
        self.assertEqual(row['supporting_ops'], [5, 6])
        for change in ('overlap', 'missing', 'rotate', 'broken_ring'):
            self.assertEqual(run(change), [])

    def test_entry_candidate_with_default_calibration_and_bounded_history(self):
        from ccld.analyzer.admission import EntrySkew
        cfg = replace(CFG, baseline_rounds=Config().baseline_rounds)
        sampler = EntrySkew()
        def feed(op, delay, warm):
            t = op * 20
            states, _ = group(op, t, t + delay + 1, delay=delay)
            prev = {r: (e['start_mono_ns'] - 6 * MS, e['start_mono_ns'] - 5 * MS)
                    for r, e in states.items()}
            return sampler.observe(states, prev, HOSTS, 2., cfg, op, warm)
        n = cfg.baseline_rounds
        for op in range(1, n + 1):
            self.assertIsNone(feed(op, 0, False))
        self.assertLess(len(sampler.reference), n)
        self.assertIsNone(feed(n + 1, 3, True))
        row = feed(n + 2, 3, True)
        self.assertEqual((row['kind'], row['compute_candidates'], row['roots']),
                         ('detected', [1], []))

    def test_early_producer_can_still_block_a_real_edge(self):
        def trace(op, states, samples):
            t = states[2]['start_mono_ns'] + MS
            states[2]['channels'][0]['first_data_wait_observed_mono_ns'] = t
            samples[2][0]['channels'][0]['first_data_wait_observed_mono_ns'] = t
        rows = episode(trace, ordered=False, rounds=6)
        confirmed = [row for row in rows if row['roots']]
        self.assertTrue(confirmed)
        for row in confirmed:
            self.assertEqual(row['kind'], 'S3')
            self.assertEqual(row['compute_roots'], [1])
            self.assertEqual(row['communication_roots'], [6])
            self.assertEqual(row['data_wait_observers'], [2])
            self.assertEqual(row['evidence_scope'], 'direct_ring_dependency')
            self.assertEqual(row['service_scope'], 'after_admission')
            self.assertLess(row['entry_gap_lower_ms'], 0)
            self.assertGreater(row['min_observed_lead_ms'], 1)
            self.assertGreaterEqual(len(set(row['supporting_ops'])), 3)

    def test_dependency_uses_the_same_direction_before_accepting_service_only(self):
        from ccld.analyzer.ring_roles import RoleRun
        def trial(offset_rank, *, mark=True, depth=3, conflict=False):
            history = []
            for i in range(depth):
                prior, _ = group(i + 1, i * 12, i * 12 + 9, late=offset_rank, delay=7 if not i else 0)
                history.append((i+1, {r:(e['start_mono_ns'], e['mono_ns'], HOSTS[r])
                                      for r,e in prior.items()}))
            tracker = RoleRun()
            rows = []
            for op in range(7, 11):
                begin = op * 40
                states, samples = group(op, begin, begin+35, delay=6, sample=begin+20)
                prev = {r:((begin-19) * MS + (0 if r < 4 else 1_000_000 * MS),
                           (begin-1) * MS + (0 if r < 4 else 1_000_000 * MS)) for r in states}
                if mark:
                    for e in (states[2], samples[2][0]):
                        e['channels'][0]['first_data_wait_observed_mono_ns'] = (begin+1)*MS
                row = dict(kind='S2', roots=[6], compute_roots=[], communication_roots=[6],
                           evidence_scope='whole_call', min_fresh_service_ms=29,
                           op_count=op, t_base_ms=2., launch_envelope_ms=28.,
                           detections=8, supporting_ops=list(range(1, 9)))
                if conflict:
                    row['communication_roots'] = row['roots'] = [5]
                tracker.check_edges(row, states, HOSTS, prev, history, samples, None, CFG)
                rows.append(row)
            return rows
        for rank in (0, 2, 7):
            # A delayed receiver or an unrelated straggler on either host
            # cannot explain a late producer on 1 -> 2.
            rows = trial(rank)
            self.assertEqual([r['kind'] for r in rows],
                             ['undetermined', 'undetermined', 'S3', 'S3'])
            self.assertEqual(rows[0]['roots'], [])
            self.assertNotIn('communication_roots', rows[0])
            self.assertEqual(rows[2]['supporting_ops'], [7,8,9])
            self.assertEqual(rows[2]['roots'], [1,6])
            self.assertEqual(rows[2]['min_edge_excess_ms'], 3.)
        # Same-direction skew, missing marked waits and contradictory
        # senders must never manufacture a second root.
        for rows in (trial(1), trial(0, mark=False), trial(0, depth=1), trial(0, conflict=True)):
            self.assertTrue(all(r['kind'] == 'S2' for r in rows))

    def test_cold_service_mean_cannot_erase_a_recent_direct_wait(self):
        from ccld.analyzer.ring_roles import RoleRun, _recent_service
        def simulate(ages, seq=(1,2,3), missing=False, same_edge=False):
            anchors = []
            for i,duration in zip(seq, ages):
                prior, _ = group(i, 20*i, 20*i+duration, delay=2 if same_edge else 0)
                anchors.append((i,{r:(e['start_mono_ns'],e['mono_ns'],HOSTS[r])
                                   for r,e in prior.items()}))
            tracker, out = RoleRun(), []
            for op in range(7, 11):
                start = op * 45
                states, samples = group(op,start,start+37,delay=6,sample=start+22)
                prev = {r:(e['start_mono_ns']-(20 if r == 1 else 14)*MS,
                           e['start_mono_ns']-(7 if r == 1 else 1)*MS)
                        for r,e in states.items()}
                if not missing:
                    for e in (states[2], samples[2][0]):
                        e['channels'][0]['first_data_wait_observed_mono_ns'] = (start+1)*MS
                row = dict(kind='S2', roots=[6], compute_roots=[], communication_roots=[6],
                           evidence_scope='whole_call', min_fresh_service_ms=31,
                           op_count=op, t_base_ms=7., detections=6,
                           supporting_ops=list(range(1,7)))
                tracker.check_edges(row, states, HOSTS, prev, anchors, samples,None,CFG)
                out.append(row)
            return out, _recent_service(anchors,states,10)
        rows, span = simulate([11,3,4])
        self.assertEqual(span,4.)
        self.assertEqual(rows[-1]['kind'],'S3')
        self.assertEqual(rows[-1]['entry_nomination'],'independent_idle_recent')
        self.assertEqual(rows[-1]['roots'],[1,6])
        self.assertEqual(rows[-1]['t_base_ms'],7.)
        for trial in (simulate([3,4]), simulate([3,4,3],seq=(1,2,4)),
                      simulate([11,9,4]), simulate([11,3,4],missing=True),
                      simulate([11,3,4],same_edge=True)):
            self.assertTrue(all(row['kind']=='S2' for row in trial[0]))

    def test_direct_edge_requires_both_live_phases(self):
        for fault in ('after', 'alien', 'other-edge', 'counter', 'missing',
                      'double', 'rank-only', 'epoch', 'truncated', 'masked', 'no-post',
                      'conflict', 'lost-mark', 'past-receive', 'reduction', 'zero', 'sender-edge'):
            def trace(op, states, samples):
                peer = 3 if fault == 'other-edge' else 2
                q = states[peer]
                edge = q['channels'][0]
                t = q['start_mono_ns'] + MS
                if fault == 'rank-only':
                    q['first_progress_observed_mono_ns'] = t
                    return
                if fault == 'missing' and op % 2:
                    return
                if fault == 'after':
                    t = states[1]['start_mono_ns'] + MS
                if fault == 'alien':
                    t = q['start_mono_ns'] - 1
                if fault == 'counter':
                    edge['recv_count'] += 1
                if fault == 'truncated':
                    q['_phase_capacity_lost'] = True
                if fault == 'double':
                    edge['wait_data_spins'] = 0
                if fault == 'no-post':
                    samples.clear()
                if fault == 'masked':
                    t = states[1]['start_mono_ns'] - 1
                edge['first_data_wait_observed_mono_ns'] = t
                if samples and fault != 'lost-mark':
                    old = samples[peer][0]['channels'][0]
                    old['first_data_wait_observed_mono_ns'] = t
                    if fault == 'conflict':
                        old['first_data_wait_observed_mono_ns'] += 1
                    if fault == 'past-receive':
                        old_time = t + MS
                        samples[peer].insert(0,dict(samples[peer][0], mono_ns=old_time,
                                                   duration_ns=old_time-q['start_mono_ns']))
                    if fault == 'reduction':
                        samples[7][0]['reduction_op'] = 'max'
                    if fault == 'sender-edge':
                        states[7]['channels'][0]['recv_count'] -= 1
                    if fault == 'zero':
                        for participant in (states[6], samples[6][0]):
                            participant['channels'][0].update(send_count=0, recv_count=0)
                if fault == 'epoch':
                    return 'epoch'
            with self.subTest(fault=fault):
                rows = episode(trace, ordered=False, rounds=7)
                self.assertFalse([r for r in rows if r.get('evidence_scope') == 'direct_ring_dependency'])

    def test_short_call_prefix_requires_live_work_after_admission(self):
        def run(change=None):
            def mark(op, states, samples):
                for r, state in states.items():
                    cut = samples[r][0]
                    ch = state['channels'][0]
                    ch.update(wait_cut_age_ns=cut['mono_ns']-state['start_mono_ns'],
                              wait_cut_data=1, wait_cut_credit=1,
                              wait_cut_recv_pending=True, wait_cut_send_pending=True)
                # The first observable wait on the edge precedes submission.
                states[2]['channels'][0]['first_data_wait_observed_mono_ns'] = states[2]['start_mono_ns']+MS
                left = states[5]['channels'][0]
                right = states[7]['channels'][0]
                if change == 'no_credit_work':
                    left['wait_cut_send_pending'] = False
                if change == 'no_data_work':
                    right['wait_cut_recv_pending'] = False
                if change == 'regression':
                    left['wait_cut_credit'] = 999
                if change == 'premature':
                    left['wait_cut_age_ns'] = MS
                if change == 'partial':
                    right.pop('wait_cut_age_ns')
                receiver = states[2]['channels'][0]
                if change == 'reset':
                    receiver['wait_cut_data'] = 0
                if change == 'future':
                    receiver['wait_cut_age_ns'] = 10**13
                if change == 'bad_flag':
                    receiver['wait_cut_send_pending'] = 7
                if change == 'other_regression':
                    states[3]['channels'][0]['wait_cut_credit'] = 999
                if change == 'cut_and_snapshot':
                    snapshots = samples[3]
                    samples.clear()
                    samples[3] = snapshots
                    return
                if change == 'no-mark':
                    states[2]['channels'][0].pop('first_data_wait_observed_mono_ns')
                samples.clear()
            return [r for r in episode(mark, ordered=False, rounds=6)
                    if r.get('evidence_scope') == 'direct_ring_dependency']
        rows = run()
        self.assertTrue(rows)
        self.assertTrue(all(r['roots'] == [1, 6] for r in rows))
        for fault in ('no_credit_work', 'no_data_work', 'regression', 'premature', 'partial', 'no-mark',
                      'reset', 'future', 'bad_flag', 'other_regression', 'cut_and_snapshot'):
            with self.subTest(fault=fault):
                self.assertEqual(run(fault), [])

    def test_rendezvous_does_not_imply_an_independent_producer(self):
        from ccld.analyzer.ring_roles import independent_idle, _local_frontier
        states, _ = group(9, 100, 140, delay=6)
        # Previous completion times differ by much more than the
        # subsequent admission gap. Global idle times overlap.
        idle = [20, 21, 22, 23, 24, 25, 26, 27]
        previous = {r: (e['start_mono_ns'] - 40*MS, e['start_mono_ns'] - idle[r]*MS)
                    for r, e in states.items()}
        self.assertEqual(independent_idle(states, previous, 3), ())
        self.assertEqual(_local_frontier(states, HOSTS, previous, 3), (1,))
        previous[1] = (70*MS, 104*MS)
        self.assertEqual(_local_frontier(states, HOSTS, previous, 3), ())
        aligned, _ = group(9, 100, 140)
        self.assertEqual(_local_frontier(aligned, HOSTS, previous, 3), ())

    def test_rendezvous_requires_a_live_reciprocal_wait(self):
        def trace(op, states, samples):
            for r, state in states.items():
                extra = (op - 6) * 20 * MS
                for e in [state] + samples[r]:
                    e['start_mono_ns'] += extra
                    e['mono_ns'] += extra
                # A spread of completion times on each host hides the idle
                # outlier without changing the next round's submit order.
                state['mono_ns'] += (10 if r == 1 else 0) * MS
                state['duration_ns'] = state['mono_ns'] - state['start_mono_ns']
            if positive:
                q = states[2]
                for e in [q]+samples[2]:
                    e['channels'][0]['first_data_wait_observed_mono_ns'] = q['start_mono_ns'] + MS
        for positive in (False, True):
            rows = episode(trace, rounds=7, ordered=False)
            hits = [r for r in rows if r.get('evidence_scope') == 'direct_ring_dependency'
                    and r.get('entry_nomination') == 'local_submission_gap']
            self.assertEqual(bool(hits), positive)
            self.assertTrue(all(r['compute_roots'] == [1] and r['communication_roots'] == [6]
                                for r in hits))


    def test_joint_order_never_erases_or_substitutes_direct_evidence(self):
        """Drive the arbitration boundary while retaining the real per-edge checks."""
        from unittest.mock import patch
        from ccld.analyzer.ring_roles import RoleRun
        original = RoleRun.check_edges

        def trial(missing=False, conflict=False):
            def arbitrate(owner, row, *args):
                if row['op_count'] == 9:
                    row.update(kind='S3', roots=[1, 6], compute_roots=[1],
                               communication_roots=[6], evidence_scope='after_admission')
                    row.pop('compute_candidates', None)
                    row.pop('communication_candidates', None)
                elif row['op_count'] > 9:
                    row.update(kind='detected', compute_candidates=[3] if conflict else [1],
                               communication_candidates=[6], roots=[], evidence_scope='after_admission')
                original(owner, row, *args)

            def trace(op, states, samples):
                for r, state in states.items():
                    for e in [state] + samples[r]:
                        e['start_mono_ns'] += (op - 6) * 20 * MS
                        e['mono_ns'] += (op - 6) * 20 * MS
                    state['mono_ns'] += (10 if r == 1 else 0) * MS
                    state['duration_ns'] = state['mono_ns'] - state['start_mono_ns']
                if op < 9 or (op == 9 and missing):
                    return
                for e in [states[2]] + samples[2]:
                    e['channels'][0]['first_data_wait_observed_mono_ns'] = states[2]['start_mono_ns'] + MS

            with patch.object(RoleRun, 'check_edges', arbitrate):
                return episode(trace, rounds=5, ordered=False)

        for missing, conflict in ((False, False), (True, False), (False, True)):
            rows = trial(missing, conflict)
            original_row, = [r for r in rows if r['op_count'] == 9]
            self.assertEqual(original_row['evidence_scope'], 'after_admission')
            last, = [r for r in rows if r['op_count'] == 11]
            if missing or conflict:
                self.assertEqual(last['kind'], 'detected')
            else:
                self.assertEqual(last['kind'], 'S3')
                self.assertEqual(last['supporting_ops'], [9, 10, 11])
                self.assertEqual(last['roots'], [1, 6])

    def test_terminal_flush_does_not_establish_service(self):
        def flush(op, states, samples):
            t = states[2]['start_mono_ns'] + MS
            for s in (states[2], samples[2][0]):
                s['channels'][0]['first_data_wait_observed_mono_ns'] = t
            for r in (5,7):
                samples[r][0]['channels'][0].update(send_count=12, recv_count=12)
        rows = episode(flush, ordered=False, rounds=7)
        self.assertFalse([r for r in rows if r.get('evidence_scope') == 'direct_ring_dependency'])

    def test_coincident_starts_do_not_disprove_a_fresh_idle_gap(self):
        def shifted(op, states, samples):
            begin = 40 + 30 * (op - 7)
            s, q = group(op, begin, begin + 30, delay=3 if op == 7 else 0, sample=begin + 20)
            # The late rank finishes earlier by the same amount it then
            # waits. All subsequent starts coincide, but service and idle
            # remain distinct. Only the first call has global entry order.
            s[1]['mono_ns'] -= 3 * MS
            s[1]['duration_ns'] -= 3 * MS
            states.update(s)
            samples.update(q)
        rows = episode(shifted, rounds=7)
        self.assertEqual([(r['kind'], r['op_count']) for r in rows if r['roots']], [('S3', 7)])
        self.assertTrue(all(r['local_entry_outliers'] == [1] for r in rows if r['op_count'] > 7))

    def test_common_idle_does_not_veto_pure_service(self):
        from ccld.analyzer.ring_roles import independent_idle
        current, _ = group(2, 60, 90)
        previous = {r: (0, row['start_mono_ns'] - 8 * MS) for r, row in current.items()}
        self.assertFalse(independent_idle(current, previous, 1))
        for r in (0, 5):
            previous[r] = (0, previous[r][1] - 4 * MS)
        self.assertEqual(independent_idle(current, previous, 1), (0, 5))

    def test_only_ordered_operation_receives_later_confirmation(self):
        rows = episode()
        self.assertEqual([r['kind'] for r in rows],
                         ['detected', 'undetermined', 'S3', 'undetermined'])
        first, second, confirmed, third = rows
        self.assertEqual([first['op_count'], second['op_count'], third['op_count']], [7, 8, 9])
        self.assertTrue(all(r['roots'] == [] for r in (first, second, third)))
        self.assertEqual((second['corroborates_op'], third['corroborates_op']), (7, 7))
        self.assertGreater(first['entry_gap_lower_ms'], first['admission_limit_ms'])
        self.assertLess(second['entry_gap_lower_ms'], 0)
        self.assertEqual((confirmed['op_count'], confirmed['confirmed_at_op']), (7, 9))
        self.assertEqual(confirmed['supporting_ops'], [7, 8, 9])
        self.assertEqual((confirmed['compute_roots'], confirmed['communication_roots']), ([1], [6]))
        self.assertEqual(first['compute_candidates'], [1])

    def test_intermediate_ordered_observation_retains_the_first_anchor(self):
        def ordered(op, states, samples):
            if op in (7, 8):
                start = 40 + (op-7)*30
                s, q = group(op, start, start + 30, delay=10,
                             stagger=12 if op == 8 else 0, sample=start + 20)
                states.update(s)
                samples.update(q)
        claims = [r for r in episode(ordered) if r['roots']]
        self.assertEqual([(r['op_count'], r['confirmed_at_op']) for r in claims], [(7, 9)])

    def test_repeat_override_and_no_duplicate_confirmation(self):
        self.assertFalse(any(r['roots'] for r in episode(repeats=4)))
        claims = [r for r in episode(repeats=4, rounds=6) if r['roots']]
        self.assertEqual([(r['op_count'], r['confirmed_at_op']) for r in claims], [(7, 10)])

    def test_local_gap_can_belong_to_an_early_sender(self):
        # Host B has a small launch outlier who actually sends slowly.
        # It overlaps the latest early arrival on A. Only the delayed
        # producer on A clears the group boundary.
        def early_sender(op, states, samples):
            start = 40 + (op-7)*30
            ss, qq = group(op, start, start+30, delay=14, shift=-5, stagger=-8,
                           sample=start+20)
            states.update(ss)
            samples.update(qq)
            for e in (states[6], samples[6][0]):
                e['start_mono_ns'] += 3 * MS
                e['duration_ns'] -= 3 * MS
        rows = episode(early_sender, rounds=4)
        self.assertTrue(rows)
        self.assertTrue(all(not row['roots'] for row in rows))
        self.assertTrue(any(row.get('local_entry_outliers') == [6] and
                            row['compute_candidates'] == [1] and
                            row['communication_candidates'] == [6] for row in rows))

    def test_unordered_or_unbounded_origin_never_promotes(self):
        for option in ({'ordered': False}, {'bounds': False}):
            with self.subTest(option=option):
                rows = episode(**option)
                self.assertTrue(rows)
                self.assertFalse(any(r['roots'] or 'corroborates_op' in r for r in rows))

    def test_missing_or_out_of_sequence_call_breaks_support(self):
        rows = episode(lambda op, a, b: 'omit' if op == 8 else None, rounds=5)
        self.assertFalse(any(r['roots'] for r in rows))

    def test_predecessor_that_explains_late_admission_cannot_corroborate(self):
        def inherited(op, states, samples):
            if op == 7:
                states[1]['mono_ns'] += 10 * MS
                states[1]['duration_ns'] += 10 * MS
        rows = episode(inherited)
        self.assertEqual(rows[0]['kind'], 'detected')
        self.assertFalse(any(r['roots'] or 'corroborates_op' in r for r in rows))

    def test_clock_identity_must_survive_each_corroborating_operation(self):
        for target in (8, 9):
            with self.subTest(target=target):
                rows = episode(lambda op, a, b: 'epoch' if op == target else None)
                self.assertTrue(rows)
                self.assertFalse(any(r['roots'] for r in rows))
                self.assertFalse(any('corroborates_op' in r for r in rows if r['op_count'] == target))

    def test_unsupported_origin_cannot_be_reconstructed_by_later_calls(self):
        def no_initial_phase(op, states, samples):
            if op == 7:
                samples.clear()
        rows = episode(no_initial_phase)
        self.assertTrue(rows)
        self.assertFalse(any(r['roots'] or 'corroborates_op' in r for r in rows))

    def test_every_later_call_requires_its_own_role_and_progress(self):
        def mutate(mode, target):
            def change(op, states, samples):
                if op != target:
                    return
                if mode == 'late':
                    for rank, direction in ((1, -1), (2, 1)):
                        states[rank]['start_mono_ns'] += direction * 10 * MS
                        states[rank]['duration_ns'] -= direction * 10 * MS
                        samples[rank][0]['start_mono_ns'] += direction * 10 * MS
                        samples[rank][0]['duration_ns'] -= direction * 10 * MS
                if mode == 'sender':
                    for rank, event in states.items():
                        c = event['channels'][0]
                        c['wait_data_spins'] = 3 + 100 * (c['ring_prev'] == 5)
                        c['wait_credit_spins'] = 3 + 100 * (c['ring_next'] == 5)
                if mode == 'missing':
                    samples.clear()
                if mode == 'rollback':
                    samples[7][0]['channels'][0]['wait_data_spins'] = 200
                if mode == 'before':
                    for rank in (5, 7):
                        q = samples[rank][0]
                        # A valid local sample, beyond the local start but
                        # still within the uncertainty of the group frontier.
                        q['mono_ns'] -= 7_750_000
                        q['duration_ns'] -= 7_750_000
                        self.assertGreater(q['mono_ns'], q['start_mono_ns'])
                if mode == 'no_growth':
                    for rank in states:
                        samples[rank][0]['channels'] = [dict(states[rank]['channels'][0])]
                if mode == 'different_period':
                    states[4]['mono_ns'] += 5 * MS
                    states[4]['duration_ns'] += 5 * MS
            return change
        for mode in ('late', 'sender', 'missing', 'rollback', 'before', 'no_growth', 'different_period'):
            for target in (8, 9):
                with self.subTest(mode=mode, target=target):
                    rows = episode(mutate(mode, target))
                    self.assertTrue(rows)
                    self.assertFalse(any(r['roots'] for r in rows))


if __name__ == '__main__':
    unittest.main()
