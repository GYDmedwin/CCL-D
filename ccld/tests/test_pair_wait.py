"""Two-member Ring waits must not inherit multi-neighbor scoring."""
from copy import deepcopy
import unittest
from ccld.analyzer.ccld_analyze import Config, SlowProfile
from ccld.analyzer.ring_wait import PairCadence, PairVotes, pair_vote


def row(rank, start, end, data=0, credit=0, send=1):
    return dict(
        event='snapshot', rank=rank, world_size=2, n_channels=4, wait_probe=True,
        op='AllReduce', protocol='Simple', algorithm='Ring', datatype='ncclFloat32',
        reduction_op='sum', op_count=7, count=4096, comm_hash='0011',
        mono_ns=end*10**6, start_mono_ns=start*10**6, duration_ns=(end-start)*10**6,
        channels=[dict(id=i, ring_next=1-rank, ring_prev=1-rank, send_count=send,
                       recv_count=0, wait_data_spins=data, wait_credit_spins=credit)
                  for i in range(4)])


class PairEvidence(unittest.TestCase):
    def setUp(self):
        self.hosts = {0:'node', 1:'node'}
        self.build(0, 1)

    def build(self, sender, delayed=None):
        self.final, self.samples = {}, {}
        for r in (0, 1):
            start = 23 if r == delayed else 1
            self.samples[r] = [row(r, start, t, 0 if r==sender else t*10)
                               for t in (24, 26, 32, 39, 45)]
            self.final[r] = dict(row(r, start, 50, 0 if r==sender else 500), event='complete')

    def vote(self):
        return pair_vote(self.final, self.samples, self.hosts, .25, 3)

    def test_direction_and_components(self):
        for sender in (0, 1):
            for delayed in (None, 0, 1):
                self.build(sender, delayed)
                self.assertEqual(self.vote(), (delayed, sender, 'pair_post_entry_wait'))

    def test_hidden_send_requires_progress_then_wait_before_arrival(self):
        self.final = {0:row(0, 1, 24, 50), 1:row(1, 23, 24)}
        self.samples = {0:[row(0, 1, 4), row(0, 1, 6), row(0, 1, 8, 25)]}
        self.assertEqual(self.vote(), (1, 0, 'pair_send_before_peer'))
        saved = deepcopy(self.samples)
        self.samples[0].pop()
        self.assertIsNone(self.vote())
        self.samples = saved
        self.samples[0][0] = row(0, 1, 4, send=0)
        self.assertIsNone(self.vote())
        self.samples[0] = [row(0, 1, 4), row(0, 1, 12), row(0, 1, 15, 25)]
        self.assertIsNone(self.vote())

    def test_unknown_or_different_hosts(self):
        for hosts in ({}, {0:'node'}, {0:'n', 1:'m'}, {0:5, 1:5}, {0:'', 1:''}):
            self.hosts = hosts
            self.assertIsNone(self.vote())

    def test_partial_or_mismatched_channels(self):
        for modify in (lambda c: c.pop(), lambda c: c[0].update(id=1),
                       lambda c: c[0].update(ring_prev=0),
                       lambda c: c[0].update(wait_data_spins=-1),
                       lambda c: c[0].update(wait_credit_spins=1),
                       lambda c: c[0].pop('recv_count')):
            self.build(0, 1)
            modify(self.samples[0][2]['channels'])
            self.assertIsNone(self.vote())

    def test_operation_identity(self):
        for key,value in [('n_channels', 1), ('op_count', 2), ('comm_hash','xxx'),
                          ('algorithm','Tree'), ('datatype','ncclInt8'), ('wait_probe', False),
                          ('count', 0), ('mono_ns', 100), ('start_mono_ns', 100)]:
            self.build(0, 1)
            self.samples[0][2][key] = value
            self.assertIsNone(self.vote())

    def test_lack_of_sender_progress_and_backpressure(self):
        for name in ('queue', 'credit', 'symmetric', 'one_channel'):
            self.build(0, 1)
            for x in self.samples[0] + [self.final[0]]:
                for ch in x['channels']:
                    if name == 'queue':
                        ch.update(send_count=0)
                    elif name == 'credit':
                        ch.update(wait_credit_spins=x['mono_ns']//100000)
                    elif name == 'symmetric' or ch['id'] != 0:
                        ch.update(wait_data_spins=x['mono_ns']//100000)
            self.assertIsNone(self.vote(), name)

    def test_no_sample_no_guess(self):
        self.samples[0].clear()
        self.assertIsNone(self.vote())

    def test_repetition(self):
        v = PairVotes()
        vote = self.vote()
        initial = dict(kind='S2', roots=[0], detections=2)
        def step(n, w, x=vote):
            return v.refine(initial, x, n, w, 2)
        self.assertEqual(step(2,1)['roots'], [])
        self.assertEqual(step(2,2)['roots'], [])
        self.assertEqual(step(3,2)['roots'], [])
        self.assertEqual(step(4,6)['roots'], [])
        self.assertEqual(step(5,7,None)['roots'], [])
        self.assertEqual(step(6,8,(0,1,vote[2]))['roots'], [])
        self.assertEqual(step(7,9)['roots'], [])
        mixed = step(8,10)
        self.assertEqual((mixed['kind'], mixed['compute_roots'], mixed['communication_roots']),
                         ('S3', [1], [0]))
        self.assertEqual(initial, dict(kind='S2', roots=[0], detections=2))

    def test_warmup_has_one_chance(self):
        for mode in ('fast','slow','anomaly','gap','key'):
            cfg = Config(baseline_rounds=4)
            prof = SlowProfile(cfg)
            clock = PairCadence()
            for i in range(35):
                events = {r:row(r, 1, 2) for r in (0,1)}
                t = i * (10 if mode=='slow' else 1) * 10**6
                if mode=='anomaly' and i==12:
                    events[1]['duration_ns'] *= 5
                sig = ('other',) if mode=='key' and i==6 else ('allreduce',)
                clock.observe(i+int(mode=='gap' and i>=10), events, self.hosts, prof, sig, t, cfg)
                prof.observe(t,events,cfg)
            self.assertEqual(clock.enabled,mode=='fast',mode)
            self.assertIsNone(clock.pending)
            self.assertEqual(prof.count,31 if clock.enabled else 4)


class ComponentThresholds(unittest.TestCase):
    def test_cold_start_skew_does_not_hide_mixed_waits(self):
        from ccld.analyzer.ring_wait import PairScale
        scale = PairScale()
        for gap in (283, 1, 2, 1):
            scale.add({0:row(0,1,32+gap),1:row(1,1+gap,32+gap)}, {0:'h',1:'h'})
        self.assertEqual(scale.thresholds(407000000,3), (124000000,124000000))

    def test_repeated_skew_and_sparse_baseline(self):
        from ccld.analyzer.ring_wait import PairScale
        scale = PairScale()
        split = {0:row(0,1,130),1:row(1,101,130)}
        scale.add(split,{0:'a',1:'b'})
        for i in range(2):
            scale.add(split,{0:'a',1:'a'})
        self.assertEqual(scale.thresholds(456,3), (456,456))
        scale.add(split,{0:'a',1:'a'})
        self.assertEqual(scale.thresholds(456,3), (400000000,116000000))
