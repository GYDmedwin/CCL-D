"""Prefetch is speculative until the next ordered barrier."""
from types import SimpleNamespace
import threading
import sqlite3
import unittest
import follow


class Replica:
    def __init__(self, fail=False):
        self.pos = self.read_pos = self.evaluated = 6
        self.unfinished = {}
        self.unsafe = self.sealed = 0
        self.clock_delta = ()
        self.calls = []
        self.queried = threading.Event()
        self.fail = fail

    def batch(self, limit, span):
        self.calls.append((self.pos, limit, span))
        self.read_pos = self.pos + 6 if limit is None else limit
        if self.read_pos > self.pos:
            self.unsafe, self.sealed = 2, -1
            self.unfinished['0000000000000001'] = 'lost'
            self.clock_delta = (self.read_pos,)
        self.queried.set()
        if self.fail:
            raise follow.Overrun('evicted')
        return self.read_pos, 50, (), (), self.sealed, 0


@unittest.skipUnless(sqlite3.threadsafety, "single threaded SQLite")
class ReadAhead(unittest.TestCase):
    def pair(self, fail=False):
        a, b = Replica(), Replica(fail)
        c = follow.ReadCut([a, b])
        self.addCleanup(c.close)
        return c, a, b

    def test_isolate_clock_gap_and_cursors(self):
        c, a, b = self.pair()
        c.stage([50, 50], 10)
        for r in a, b:
            self.assertTrue(r.queried.wait(2))
            self.assertEqual((r.unfinished, r.sealed, r.clock_delta, r.read_pos), ({},0,(),6))
        step = c.batch(set(), [None,None], 10)
        self.assertEqual(c.stats["prefetched"],2)
        self.assertEqual([s[0] for s in step], [12,12])
        for r in a,b:
            self.assertEqual((r.pos,r.evaluated,r.read_pos,r.clock_delta),(6,6,12,(12,)))
            self.assertEqual((len(r.unfinished), r.sealed, r.unsafe, len(r.calls)),(1,-1,2,1))

    def test_pause_or_restart_overrides_ahead(self):
        c,a,b = self.pair()
        c.stage([20, 20], 10)
        step = c.batch({0}, [None,7], 10)
        self.assertEqual([s[0] for s in step], [6,7])
        self.assertEqual((a.sealed,a.unfinished,a.clock_delta,b.clock_delta),(0,{},(),(7,)))
        self.assertEqual(c.stats['discarded'], 2)

    def test_failed_barrier_and_retry(self):
        c,a,b = self.pair(True)
        c.stage([50, 50], 10)
        with self.assertRaises(follow.Overrun):
            c.batch(set(), [None,None],10)
        self.assertEqual((a.read_pos,b.read_pos,a.unfinished,b.unfinished),(6,6,{},{}))
        b.fail = False
        c.batch(set(), [None,None],10)
        self.assertEqual(len(b.calls),2)

    def test_no_prefetch_near_live_head_or_after_drain(self):
        c,a,b = self.pair()
        c.stage([a.pos+follow.READ_PARTS,b.pos], 10)
        self.assertFalse(c.next_read)
        self.assertFalse(a.calls or b.calls)

    def test_metadata_jump_to_open_head_cannot_authorize_partial_hang(self):
        class Sparse(Replica):
            def batch(self, limit, span):
                self.calls.append(self.pos)
                # First query traverses a heartbeat-only gap. The next
                # batch closing the operation arrives during evaluation.
                head = self.pos + follow.READ_PARTS + len(self.calls)
                self.read_pos, self.clock_delta = head, (head,)
                return head, head, (), (), False, 0
        a,b = Sparse(), Replica()
        c = follow.ReadCut([a,b])
        self.addCleanup(c.close)
        c.stage([a.pos+follow.READ_PARTS+1, 13], 10)
        step = c.batch(set(),[None,None],10)
        self.assertEqual(step[0][:2],(14,14))
        self.assertEqual((a.read_pos,a.clock_delta,a.evaluated),(14,(14,),6))
        self.assertEqual((c.stats['discarded'],c.stats['prefetched']),(1,1))
