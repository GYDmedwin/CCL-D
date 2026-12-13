"""Check the unfinished stream without final frames or injected labels."""
import unittest
from ccld.analyzer.dp_prefix import DpPrefix, MS
from ccld.analyzer.joint import JointDecision
from ccld.tests.test_pair_wait import row


class PrefixTest(unittest.TestCase):
    def setUp(self):
        self.out = []
        self.group = {'0011': ('dp', [81, 85])}
        self.policy = JointDecision('test', self.group)
        self.hosts = {'0011': {0:'n', 1:'n'}}
        self.p = DpPrefix(self.policy, self.hosts, self.out.append, lambda:self.now)
        for i in (4, 5, 6):
            for r in (0, 1):
                self.p.observe(dict(row(r, i*10, i*10+3), op_count=i, event='complete'), (i*10+4)*MS)

    def tick(self, t, full=True, gaps=()):
        self.now = t*MS
        self.p.poll(self.now, full, gaps)

    def call(self, t, active=True, **kw):
        k = (85, 9, 'dp', '0011', 'allreduce', -1, 7, 4096)
        item = dict(event='call_boundary', key=k, active=active, started_ns=100*MS, sampled_ns=t*MS)
        item.update(kw)
        self.p.call(item, t*MS)

    def admission(self, full=True):
        self.p.observe(row(0,100,210,8000),210*MS)
        for t in (225,255):
            self.call(t)
            self.tick(t, full)

    def steps(self, skew=0, sender=0, stalled=False, credit=0, reverse=False):
        for j in (1, 2, 3):
            for r in (0, 1):
                t = 450+j*100
                winner = 1-sender if reverse and j==3 else sender
                data = 8000 if winner == r else 8000+j*30000
                self.p.observe(row(r,100+r*skew,t,data,credit*j,1 if stalled else 10*j),t*MS)
            self.tick(t)

    def test_two_ranks(self):
        self.admission()
        self.assertEqual(self.out[0]['compute_roots'],[85])
        self.assertEqual(self.out[0]['communication_roots'],[])
        self.call(402,False)
        self.steps(300)
        self.assertEqual([x['kind'] for x in self.out],['S1_component','S3'])
        self.assertEqual(self.out[-1]['communication_roots'],[81])
        self.assertEqual(self.out[-1]['roots'],[81,85])

    def test_one_rank(self):
        self.admission()
        self.call(402,False)
        self.steps(300,1)
        self.assertEqual(self.out[-1]['kind'],'S3')
        self.assertEqual(self.out[-1]['roots'],[85])

    def test_s2_only(self):
        self.steps()
        self.assertEqual([x['kind'] for x in self.out],['S2'])

    def test_unexplained_skew(self):
        self.steps(300)
        self.assertFalse(self.out)

    def test_retransmit(self):
        self.p.observe(row(0,100,210,8000),210*MS)
        for t in range(225,290):
            self.call(225)
            self.tick(t)
        self.assertFalse(self.out)

    def test_returned(self):
        self.admission(False)
        self.call(260,False)
        self.tick(260)
        self.assertFalse(self.out)

    def test_entry_same_cut(self):
        self.admission(False)
        self.p.observe(dict(row(1,250,260),event='entered'),260*MS)
        self.tick(260)
        self.assertFalse(self.out)

    def test_stale(self):
        self.admission(False)
        self.tick(500)
        self.assertFalse(self.out)

    def test_snapshot_after_first_complete(self):
        self.p.observe(dict(row(0,100,400),event='complete'),400*MS)
        self.steps()
        self.assertFalse(self.out)

    def test_credit(self):
        self.steps(credit=100000)
        self.assertFalse(self.out)

    def test_no_progress(self):
        self.steps(stalled=True)
        self.assertFalse(self.out)

    def test_inconsistent(self):
        self.steps(reverse=True)
        self.assertFalse(self.out)

    def test_cross_host(self):
        self.hosts['0011'][1]='other'
        self.admission()
        self.steps()
        self.assertFalse(self.out)

    def test_cold(self):
        self.p.scale.clear()
        self.admission()
        self.assertFalse(self.out)

    def test_inherited_skew_does_not_hide_direct_open_call(self):
        scale = next(iter(self.p.scale.values()))
        scale.samples.extend([(260*MS, 3*MS)] * 10)
        self.assertGreater(scale.thresholds(0, 3)[0], 900*MS)
        self.admission()
        self.call(402,False)
        self.steps(300)
        self.assertEqual([x['kind'] for x in self.out], ['S1_component', 'S3'])

    def test_slow_service_alone_does_not_lower_floor(self):
        scale = next(iter(self.p.scale.values()))
        scale.samples.extend([(260*MS, 120*MS)] * 10)
        self.admission()
        self.assertFalse(self.out)

    def test_domain_link(self):
        self.policy.edges['0011',7] = (0,{('tp',):(('tp','0011'),{})})
        self.admission()
        self.assertFalse(self.out)

    def test_later_gap(self):
        self.admission()
        self.tick(266, gaps={'0011'})
        self.tick(268, gaps={'0011'})
        self.assertEqual([x['event'] for x in self.out],['dp_live_decision','dp_live_withdrawn'])

    def test_close_seals(self):
        self.steps()
        self.p.seal('0011',set())
        self.policy.invalid.add('0011')
        self.tick(801)
        self.assertEqual([x['event'] for x in self.out],['dp_live_decision'])
        self.assertFalse(self.p.live)


class CrossNodePrefix(unittest.TestCase):
    """Two nodes with different local monotonic origins and nonzero skew."""
    def setUp(self):
        self.out = []
        self.policy = JointDecision('remote', {'0011': ('dp', [19, 83])})
        self.hosts = {'0011': {0: 'a', 1: 'b'}}
        self.p = DpPrefix(self.policy, self.hosts, self.out.append, lambda: self.now)
        self.delta = [0, 1000000]

    def register(self, r, node=None, pad=50000):
        shifted = -self.delta[r] * MS
        self.p.register(dict(comm_hash='0011', rank=r), (2, 10)[r] if node is None else node,
                        (shifted - pad, shifted + pad))

    def observe(self, r, start, end, data, send=1, op=7):
        rec = row(r, start+self.delta[r], end+self.delta[r], data, send=send)
        if op < 7:
            rec.update(event='complete', op_count=op)
        self.p.observe(rec, end*MS)

    def poll(self, ms):
        self.now = ms * MS
        self.p.poll(self.now, True, ())

    def warmup(self, duration=185):
        for op in (4, 5, 6):
            for r in (0, 1):
                self.observe(r, 500*op, 500*op+duration, 0, op=op)

    def open_call(self, origin=10):
        self.observe(0, 4000, 4100, 8192)
        for t in (4150, 4175):
            self.p.call(dict(key=(83, 22, 'dp', '0011', 'allreduce', -1, 7, 4096),
                             active=True, started_ns=(self.delta[1]+4020)*MS,
                             sampled_ns=(self.delta[1]+t)*MS, _origin=origin), t*MS)
            self.poll(t)

    def shared(self, delay):
        for j in (1, 2, 3):
            end = 4000+delay+j*100
            for r in (0, 1):
                self.observe(r, 4000+r*delay, end, 8192+j*20000*r, 40*j)
            self.poll(end)

    def test_slow_remote_service_does_not_hide_late_framework_call(self):
        self.register(0)
        self.register(1)
        self.warmup()
        self.open_call()
        self.shared(280)
        self.assertEqual([x['kind'] for x in self.out], ['S1_component','S3'])
        self.assertEqual(self.out[-1]['communication_roots'], [19])
        self.assertEqual(self.out[-1]['compute_roots'], [83])
        self.assertEqual(self.out[-1]['clock_error_ns'], 20100000)
        self.assertEqual(self.out[-1]['evidence_ns'][1], (self.delta[1]+4580)*MS)

    def test_direction_without_admission(self):
        self.register(0)
        self.register(1)
        self.warmup()
        self.shared(0)
        self.assertEqual([x['kind'] for x in self.out], ['S2'])

    def test_missing_clock(self):
        self.register(0)
        self.warmup()
        self.open_call()
        self.assertFalse(self.out)

    def test_uncertain_clock(self):
        self.register(0)
        self.register(1, pad=MS)
        self.warmup()
        self.open_call()
        self.assertFalse(self.out)

    def test_registration_from_another_node(self):
        self.register(0)
        self.register(1, node=2)
        self.warmup()
        self.open_call()
        self.assertFalse(self.out)

    def test_stale_origin_cannot_promote(self):
        self.register(0)
        self.register(1)
        self.warmup()
        self.open_call(origin=2)
        self.assertFalse(self.out)

    def test_inconsistent_clock_revision(self):
        self.register(0)
        self.register(1)
        self.warmup()
        self.open_call()
        self.register(1, pad=150000)
        self.poll(4200)
        self.assertEqual([x['event'] for x in self.out], ['dp_live_decision', 'dp_live_withdrawn'])

    def test_unexplained_remote_skew(self):
        self.register(0)
        self.register(1)
        self.warmup()
        self.shared(80)
        self.assertFalse(self.out)
