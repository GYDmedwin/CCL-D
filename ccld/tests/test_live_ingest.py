"""Live snapshot ingestion must preserve state, timing and loss semantics."""
import unittest

from ccld.analyzer.ccld_analyze import Config, carry_progress_sample
from ccld.analyzer.live import Communicator, _carry_snapshot
from ccld.tools.decode_ccld_binary import CHANNEL_FIELDS, ChannelMetrics


def sample(stamp, send=0, recv=0, op=1):
    payload = CHANNEL_FIELDS.pack(0, -1, send, recv, 0, 0, 0, 0)
    return dict(comm_hash='c', rank=0, world_size=2, op_count=op, event='snapshot',
                start_mono_ns=1, mono_ns=stamp, duration_ns=stamp - 1,
                channels=ChannelMetrics(payload, 1), n_channels=1, wait_probe=True)


def state(rows):
    cfg = Config(hang_s=1, baseline_scope='signature', ring_wait_phases=True)
    stream = Communicator('c', 2, cfg, rows.append)
    stream.add(dict(event='comm_init', comm_hash='c', mono_ns=0, rank=0, world_size=2, op_count=0, host='a'))
    return stream


class SnapshotIngest(unittest.TestCase):
    def test_no_hidden_zero_or_mutation(self):
        for case in ('zero', 'send', 'recv', 'first', 'seen', 'wrong_size', 'mutable',
                     'exposed', 'plain', 'empty', 'restart', 'already_newer'):
            with self.subTest(case=case):
                prior = sample(5, int(case == 'send'), int(case == 'recv'))
                event = sample(8)
                if case == 'first':
                    prior['first_progress_observed_mono_ns'] = 3
                elif case == 'seen':
                    prior['_progress_seen'] = True
                elif case == 'wrong_size':
                    prior['n_channels'] = 2
                elif case == 'mutable':
                    prior['channels'].payload = bytearray(prior['channels'].payload)
                elif case == 'exposed':
                    prior['channels'][0]['send_count'] = 1
                elif case == 'plain':
                    prior['channels'] = list(prior['channels'])
                elif case == 'empty':
                    prior.update(channels=ChannelMetrics(b'', 1), n_channels=0)
                elif case == 'restart':
                    event.update(start_mono_ns=6, duration_ns=2)
                elif case == 'already_newer':
                    event['_last_zero_ns'] = 6
                before = event.copy()
                out = _carry_snapshot(event, prior)
                self.assertEqual(out, carry_progress_sample(event, prior))
                self.assertEqual(event, before)
                self.assertIs(out['channels'], event['channels'])
                if case == 'zero':
                    self.assertIsNone(prior['channels']._decoded)
                    self.assertEqual(out['_last_zero_ns'], 5)

    def test_dynamic_wait_records_remain_distinct_and_timed(self):
        stream = state([])
        for stamp in range(2, 42):
            e = sample(stamp)
            e['channels'].wait_payload = CHANNEL_FIELDS.pack(0, 1, stamp, 0, 1, 0, 0, 0)
            stream.add(e)
            self.assertNotIn('_last_zero_ns', e)
        frames = stream.phase_samples[1][0]
        self.assertEqual([e['mono_ns'] for e in frames], list(range(2, 10)) + list(range(18, 42)))
        self.assertEqual([e['channels'][0]['wait_data_spins'] for e in frames],
                         [e['mono_ns'] for e in frames])
        stream.add(sample(1_000_000_002))
        self.assertEqual(stream.progress_history[1][0].plateau[:2], (2, 1_000_000_002))
        self.assertEqual(stream.pending[1][0]['_last_zero_ns'], 41)
        stream.add(sample(1_000_000_003, send=1))
        stream.add(sample(1_000_000_004, send=1))
        self.assertTrue(stream.pending[1][0]['_progress_seen'])
        self.assertIsNone(stream.progress_history[1][0].current_plateau(stream.pending[1][0]))

    def test_late_data_and_phase_limit_keep_their_original_meaning(self):
        rows = []
        stream = state(rows)
        stream.PHASE_SAMPLES_PER_MEMBER = 1
        stream.add(sample(10))
        stream.add(sample(11))
        stream.add(sample(9))
        self.assertTrue(stream.progress_history[1][0].invalid)
        self.assertEqual(stream.pending[1][0]['mono_ns'], 11)
        self.assertEqual(stream.phase_lost, {1})
        self.assertEqual((stream.phase_samples, stream.phase_size), ({}, 0))
        stream.add(sample(12))
        self.assertFalse(stream.phase_samples)
        stream.add(dict(sample(13), event='coverage_gap', reason='missing'))
        self.assertEqual([r['category'] for r in rows], ['coverage_gap'])
        self.assertTrue(stream.gap)
        self.assertFalse(stream.progress_history or stream.pending or stream.phase_lost)

    def test_launch_fence_on_either_record_is_checked(self):
        for tagged in ('entered', 'snapshot'):
            with self.subTest(tagged=tagged):
                rows = []
                stream = state(rows)
                for kind in ('entered', 'snapshot'):
                    e = dict(sample(2), event=kind)
                    if tagged == kind:
                        e['coverage'] = 'completion_only'
                    stream.add(e)
                self.assertTrue(stream.gap)
                self.assertEqual(rows[0]['reason'], 'launch fence completion does not match its entry')
