"""Separation of queue, attribution and later corroboration."""
import struct
import unittest
from ccld.analyzer.ring_roles import RoleRun
from ccld.analyzer.ring_wait import service_ceiling, RingWaitAttribution
from ccld.tests.test_mixed_episode import HOSTS, CFG, MS
from ccld.tests.test_release_origin import run
from ccld.tools.decode_ccld_binary import Event, decode_record
from ccld.tools.decode_async_wait import WaitDecoder
from ccld.tools.live_transport import NodeBuffer


def record(op, key, alg=b'Ring', flags=b'hipWv1', span=(53, 65, 95, 120)):
    e = Event(magic=0x444c4343, version=1, type=4, hash=12, seq=8,
              rank=1, nranks=8, nowNs=170, startNs=50, windowNs=120,
              nChannels=1, op=op, algorithm=alg, reason=b'ring_wait_v1')
    raw = bytes(e)
    return raw[:248] + struct.pack('<8s5Q', flags, key, *span) + raw[296:]


class ReleaseSeed(unittest.TestCase):
    def test_two_roles_of_one_observation_are_not_two_votes(self):
        rows = [r for r in run() if r.get('roots')]
        self.assertEqual(rows[0]['op_count'], 9)
        self.assertEqual(rows[0]['confirmed_prior_ops'], [7,8])
        self.assertEqual(rows[0]['supporting_ops'], [7,8,9])
        self.assertFalse(any(r.get('confirmed_prior_ops') for r in rows[1:]))
        self.assertFalse(any(r.get('confirmed_prior_ops') for r in run(hole=True)))
        self.assertFalse(any(r.get('confirmed_prior_ops') for r in run(competing=True)))

    def test_no_history_without_independent_agreement(self):
        for change in ('none', 'owner', 'epoch', 'op', 'producer', 'provisional', 'unbounded', 'conflict'):
            v = RoleRun()
            v.release_seed = ('c', 9, (6,), {'min_post_admission_service_ms':10})
            row = dict(op_count=9, comm_hash='c', kind='undetermined', roots=[],
                       compute_candidates=[], communication_candidates=[6],
                       evidence_scope='whole_call', service_scope='after_admission',
                       method='paired_ring_roles', admission_status='bounded',
                       service_detections=1, service_supporting_ops=[9],
                       operation_profile={'op':'allreduce'})
            if change == 'none':
                v.release_seed = None
            elif change == 'owner':
                row['communication_candidates'] = [3]
            elif change == 'epoch':
                row['comm_hash'] = 'different'
            elif change == 'op':
                row.update(op_count=10, service_supporting_ops=[10])
            elif change == 'producer':
                row['compute_candidates'] = [3]
            elif change == 'provisional':
                row['provisional'] = True
            elif change == 'unbounded':
                row.pop('admission_status')
            elif change == 'conflict':
                row['entry_separation_observed'] = True
            v.confirmed_history(row, HOSTS, CFG)
            self.assertNotIn('release_witness',row)
            self.assertNotIn('release_relative',v.pending_roles)


class ServiceEvidence(unittest.TestCase):
    def test_bound_to_current_call(self):
        key = 12 ^ 8 ^ 50
        for op in (b'AllReduce', b'AllGather', b'ReduceScatter'):
            raw = record(op, key)
            self.assertEqual(decode_record(raw)['_stream_span'],(53,65,95,120))
            node = NodeBuffer(2)
            node.observe_stream(raw)
            self.assertEqual(node.stream_input['ready'],1)
            self.assertNotIn('_stream_span',decode_record(record(op, key+1)))
            self.assertNotIn('_stream_span',decode_record(record(op, key, alg=b'Tree')))
            dec=WaitDecoder()
            e=Event.from_buffer_copy(raw)
            self.assertIn('_stream_span',dec._record(e,raw))
            e.seq += 1
            self.assertNotIn('_stream_span',dec._record(e,bytes(e)))
        self.assertNotIn('_stream_span',decode_record(record(b'Broadcast', key)))

    def test_queue_but_no_pending_wait(self):
        e = dict(start_mono_ns=MS, mono_ns=50*MS)
        for span,expected in [((48,49,0,50),2),((5,6,49,50),1),
                              ((5,6,0,50),None),((0,48,0,49),None),((49,48,0,50),None)]:
            e['_stream_span']=tuple(x*MS for x in span)
            self.assertEqual(service_ceiling(e,1,3),expected)



class DirectionalMajority(unittest.TestCase):
    def test_each_vote_requires_its_own_service_evidence(self):
        def evaluate(sequence):
            voter = RingWaitAttribution(gap=0.5, slow_threshold=2)
            for seq, (delay, base) in enumerate(sequence, 10):
                states = {rank: {'wait_probe': True, 'channels': [
                    {'id': 0, 'ring_prev': (rank - 1) % 8, 'ring_next': (rank + 1) % 8,
                     'wait_data_spins': 1, 'wait_credit_spins': 100 if rank == 0 else 1,
                     'send_count': 10, 'recv_count': 10, 'send_rate': 0.5, 'recv_rate': 0.5}]}
                    for rank in range(8)}
                for event in states.values():
                    event.update(start_mono_ns=1000000, mono_ns=11000000, duration_ns=10000000)
                if delay:
                    states[1]['_stream_span'] = (delay, delay, 0, delay + 100000)
                out = voter.refine(dict(kind='S2', roots=[], compute_roots=[],
                                        t_min_ms=10, t_base_ms=base), states, seq, seq)
            return out

        # The first two calls have strong pressure but at most 2 ms of
        # service. The third call's baseline must not reclassify old votes.
        queued, stalled = (9000000, 1), (0, .4)
        out = evaluate([queued, queued, stalled])
        self.assertEqual(out['roots'], [])
        self.assertEqual(out['input_excluded_ops'], [10, 11])
        # An uncertainty interval crossing the service gate cannot vote.
        self.assertEqual(evaluate([(7950000, 1), queued, stalled])['roots'], [])
        # A single abstention does not erase two independent witnesses.
        out = evaluate([stalled, queued, stalled])
        self.assertEqual(out['communication_roots'], [1])
        self.assertEqual(out['directional_support_ops'], [10, 12])
        # Even a valid earlier majority cannot assign a bounded current call.
        self.assertEqual(evaluate([stalled, stalled, queued])['roots'], [])
        self.assertEqual(evaluate([stalled, queued, queued, stalled])['roots'], [])

    def setUp(self):
        self.channels = [dict(id=i, ring_prev=4 if i >= 12 else 1,
                              ring_next=3 if 8 <= i < 12 else 2) for i in range(16)]
        self.bg = {i: (1, 1) for i in range(16)}
        self.raw = {r: {i: (10 if r == 1 else 1, 10 if r == 2 else 1)
                        for i in range(16)} for r in range(5)}

    def flanks(self, direct=(3, 4), inactive=()):
        from ccld.analyzer.ring_roles import _independent_flanks
        return _independent_flanks(0, self.channels, self.raw, self.bg, set(inactive), set(direct))

    def test_independent_masking_on_different_channels(self):
        self.assertEqual(self.flanks(), dict(paired=8, credit_only=4, data_only=4, channels=16))
        for direct in ((3,), (4,), (), (0, 3, 4)):
            self.assertIsNone(self.flanks(direct))
        self.assertIsNone(self.flanks(inactive=[(1, i, 'send') for i in range(8, 12)]))
        self.assertIsNone(self.flanks(inactive=[(2, i, 'recv') for i in range(12, 16)]))
        self.raw[4] = None
        self.assertIsNone(self.flanks())

    def test_valid_and_unique_channels_and_unmasked_anchor(self):
        a = self.channels[:]
        self.channels = a[:-1]
        self.assertIsNone(self.flanks())
        self.channels = a[:-1] + [a[0]]
        self.assertIsNone(self.flanks())
        self.channels = a
        for c in self.channels[:8]:
            c['ring_prev'] = c['ring_next']
        self.assertIsNone(self.flanks())

    def test_witnesses_follow_verified_global_mapping_only(self):
        from ccld.analyzer.results import RankMaps
        maps = RankMaps()
        item = dict(comm_hash='c', roots=[1], channel_witnesses=[dict(rank=1, global_rank=99)])
        for r in range(2):
            maps.observe(dict(comm_hash='c', world_size=2, global_world_size=16,
                              event='comm_init', global_rank=7-r, rank=r))
            self.assertEqual(maps.enrich(item)['channel_witnesses'][0]['global_rank'],
                             None if r == 0 else 6)
        self.assertEqual(item['channel_witnesses'][0]['global_rank'], 99)


class PendingReadiness(unittest.TestCase):
    def test_same_rank_needs_two_post_ready_anchors(self):
        from ccld.analyzer.ring_wait import common_rank_vote

        def sample(r, t, v):
            c = dict(id=0, ring_next=(r+1)%8, ring_prev=(r-1)%8,
                     wait_data_spins=1, wait_credit_spins=v if r == 0 else 1)
            return dict(wait_probe=True, start_mono_ns=(30 if r == 1 else 1)*MS,
                        mono_ns=t*MS, channels=[c])
        states = {r: sample(r, 75, 200) for r in range(8)}
        hosts = {r: 'a' for r in states}
        snapshots = {r: [sample(r, 32, 10), sample(r, 35, 20)] for r in states}

        def vote():
            return common_rank_vote(states, snapshots, hosts, None, 1, .2)
        self.assertEqual(vote(), 1)
        for times in [(2, 3, 39, 40), (31, 38, 0, 40), (0, 60, 10, 40)]:
            states[4]['_stream_span'] = tuple(t * MS for t in times)
            self.assertIsNone(vote())
        states[4]['_stream_span'] = (2*MS, 3*MS, 6*MS, 29*MS)
        self.assertEqual(vote(), 1)


    def test_queue_veto_is_final_for_same_owner(self):
        from ccld.analyzer.ring_wait import CommonRankWait
        reviewer = CommonRankWait()
        row = dict(kind='undetermined', roots=[], communication_candidates=[3],
                   detections=4, service_status='bounded_by_input_wait')
        for i in range(1, 5):
            self.assertEqual(reviewer.refine(row, 3, i, i, 2), row)
        self.assertFalse(reviewer.history)
        normal = dict(kind='undetermined', roots=[], detections=4)
        for i in (5, 6):
            self.assertEqual(reviewer.refine(normal, 3, i, i, 2), normal)
        self.assertEqual(reviewer.refine(normal, 3, 7, 7, 2)['kind'], 'S3')
