"""Immutable four-counter rows may avoid dictionaries, never identity or monotonicity checks."""
import unittest
from ccld.tools.decode_ccld_binary import ChannelMetrics, CHANNEL_FIELDS, WAIT_CHANNEL_FIELDS
from ccld.analyzer.service_evidence import _series


def row(stamp, values, *, order=(0,1), wait_order=(0,1), nxt=1):
    s,r,d,c = values
    data = b''.join(CHANNEL_FIELDS.pack(i, -1, s, r, 0, 0, 0, 0) for i in order)
    wait = b''.join(WAIT_CHANNEL_FIELDS.pack(i, 2, d, c, nxt) for i in wait_order)
    return dict(event='complete' if stamp==40 else 'snapshot', comm_hash='ff', world_size=3,
                rank=0, op_count=22, start_mono_ns=8, mono_ns=stamp, duration_ns=stamp-8, op='AllReduce',
                algorithm='Ring',protocol='Simple',datatype='float',count=2,n_channels=2,
                reduction_op='sum',wait_probe=True,channels=ChannelMetrics(data,stamp-8,wait))


class BinarySeries(unittest.TestCase):
    def test_raw_versus_decoded(self):
        samples = [row(10,[1]*4), row(20,[2]*4), row(30,[3]*4)]
        final = row(40, [2**64-1]*4)
        compact = _series(final,samples)
        self.assertTrue(compact)
        self.assertTrue(all(s['channels']._decoded is None for s in samples))
        eager = [dict(s,channels=list(s['channels'])) for s in samples]
        self.assertEqual(_series(final,eager),compact)
        samples[1]['channels'][0]['wait_data_spins']=0
        self.assertIsNone(_series(final,samples))

    def test_counter_regression_in_each_column(self):
        for i in range(4):
            vals=[6]*4
            vals[i]=1
            self.assertIsNone(_series(row(40,[8]*4),[row(10,[5]*4),row(20,vals)]))
        self.assertIsNone(_series(row(40,[8]*4),[row(10,[2**64-1]*4)]))

    def test_ordering_and_layout(self):
        final=row(40,[10]*4)
        for kw in [dict(order=(1,0)),dict(wait_order=(1,0)),dict(nxt=2),dict(order=(1,1))]:
            s=row(20,[5]*4,**kw)
            a=_series(final,[s])
            self.assertEqual(a,_series(final,[dict(s,channels=list(s['channels']))]))
        for fields in [dict(duration_ns=0),dict(op_count=23),dict(wait_probe=False),dict(n_channels=1)]:
            self.assertIsNone(_series(final,[dict(row(20,[1]*4),**fields)]))
