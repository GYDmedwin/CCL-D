"""The optional reference must never turn a missing timestamp into a point estimate."""
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import rolling
import rolling_clock as c
from test_follow import event


class Sensor:
    def __init__(self):
        self.rows = []

    def take_verified(self):
        rows, self.rows = self.rows, []
        return rows


class TestBounded(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = rolling.Window(Path(self.tmp.name)/"recent.sqlite", dict(mib=16, seconds=1, ops=0))
        self.db = self.store.db
        self.addCleanup(self.db.close)
        self.sensor = Sensor()
        with patch('socket.gethostname', return_value='h'):
            self.log = self.store.clock_log = c.Log(self.store, 0, dict(session='c'*32), self.sensor)
        self.b = c.binding(self.db)
        self.assertEqual(self.b, (0, 'h', self.store.epoch, 'c'*32, 21))

    def put(self, part, s, a, b, r, cut):
        self.sensor.rows = [(s,a,b,r,cut)]
        rows = self.log.collect(part)
        with self.db:
            self.log.write(self.db, rows)
            self.db.execute('UPDATE pulse SET head=?',(part,))

    def test_prefix_uses_only_earlier_publications(self):
        self.put(1, 100, 240, 270, 200, 210)
        self.put(2, 300, 402, 403, 304, 420)
        h = c.load_history([self.db])
        self.assertIsNone(h.offset('h', 210, 240))
        self.assertEqual(h.offset('h', 410, 460), (69,141))
        self.assertEqual(h.offset('h', 421, 460), (98,103))
        self.assertIsNone(h.offset('z', 421, 460))
        self.assertIsNone(h.offset('h', 421, 2_000_000_400))

    def test_conflicting_samples(self):
        self.put(1, 100, 120, 121, 104, 120)
        self.put(2, 200, 400, 401, 204, 220)
        h = c.load_history([self.db])
        self.assertIsNone(h.offset('h', 300, 500))
        self.assertEqual(h.conflicts, 1)

    def test_retention_and_delta_agree(self):
        h = c.History([self.b])
        for p in range(1,100):
            s=p*1000
            self.put(p,s,s+42,s+43,s+6,s+12)
            h.extend([c.read_delta(self.db,p-1,p)])
        self.assertEqual(len(h.samples['h']),21)
        self.assertEqual(h.samples,c.load_history([self.db]).samples)
        self.assertIsNone(h.offset('h',3000,4000))
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM clock_samples').fetchone()[0],21)

    def test_session_and_binding(self):
        for peer in [(1,'h','e'*32,'c'*32,21),(1,'z','e'*32,'a'*32,21),(3,'z','e'*32,'c'*32,21)]:
            self.assertTrue(c.History([self.b,peer]).invalid)
        self.db.execute("UPDATE pulse SET epoch='bad'")
        self.assertIsNone(c.binding(self.db))
        self.assertIsNone(c.load_history([self.db]))

    def test_bad_and_reordered(self):
        for row in [(1,1,2,11,3,5),(1,5,8,8,4,7),(1,4,5,5,8,6),None]:
            h=c.History([self.b])
            h.extend([(row,)])
            self.assertTrue(h.invalid)
        self.put(1,100,200,210,120,140)
        h = c.load_history([self.db])
        h.extend([c.read_delta(self.db,0,1)])
        self.assertTrue(h.invalid)

    def test_comm_identity_conflict(self):
        self.put(1,100,200,210,120,140)
        h = c.load_history([self.db])
        raw = bytearray(event(1,0,0,10))
        raw[104:168] = b'h'.ljust(64,b'\0')
        self.log.observe_init(raw)
        self.assertFalse(self.log.mismatch)
        raw[104:168] = b'other'.ljust(64,b'\0')
        self.log.observe_init(raw)
        self.put(2, 200,300,310,220,240)
        h.extend([c.read_delta(self.db,1,2)])
        self.assertTrue(h.invalid)
        self.assertIsNone(c.load_history([self.db]))

    def test_idle_interval_does_not_require_an_extra_disk_commit(self):
        self.sensor.rows = [(4_400_000_000, 4_400_000_123, 4_400_000_125,
                             4_400_000_010, 4_400_000_020)]
        # Operation begins before the next writer flush.
        rows = self.log.collect(1)
        self.log.write(self.db,rows)
        self.db.execute("UPDATE pulse SET head=1")
        self.assertIsNotNone(c.load_history([self.db]).offset('h',4_600_000_000,4_700_000_000))

    def test_repeated_or_missing_host_binding(self):
        h=c.History([self.b,(1,'h','e'*32,'c'*32,21)])
        self.assertNotEqual(h.local_host(0,'h'),h.local_host(1,'h'))
        h=c.History([self.b,None])
        self.assertEqual(h.local_host(0,'h'),'h')
        self.assertNotEqual(h.local_host(0,'h'),h.local_host(1,'h'))
        self.assertIsNone(h.local_host(1,None))

    def test_bad_endpoint_isolated(self):
        h=c.History([self.b,(1,'z','e'*32,'c'*32,21)])
        h.extend([[(1,0,0,0,0,0)],[(1,100,240,270,200,210)]])
        self.assertIsNone(h.offset('h',410,460))
        self.assertEqual(h.offset('z',410,460),(69,141))
        self.assertEqual(h.status()['quarantined'],1)

    def test_uninstrumented_store(self):
        self.db.execute("DROP TABLE clock_meta")
        self.assertIsNone(c.load_history([self.db]))


if __name__=='__main__':
    unittest.main()
