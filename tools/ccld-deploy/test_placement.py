"""Scheduling tests use generated inputs only. No device or cluster needed."""
import os
import threading
import sys
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import follow
import rolling
import watch_workers as ww
from test_follow import event
sys.path.insert(0, os.environ["CCLD_HOME"])
from ccld.analyzer.ccld_analyze import Config
from ccld.analyzer.live import Endpoint
from ccld.tests.test_decode_async_wait import fragments


def batch(sizes):
    rows = [(f"{c:016x}/0", 1, bytes(size)) for c, size in sizes.items()]
    return 1, 1, (), rows, False, 0


def reply(live, cost=0):
    return (None, (), 0, {}, {}, {}, (set(), set()), False, None,
            (cost, 0, [f"{c:016x}" for c in live]))


class PlacementTests(unittest.TestCase):
    def test_low_bits_cannot_collapse_all_communicators(self):
        s = ww.Placement(4)
        s.route([batch({i * 64: 1000 for i in range(4)})], {})
        self.assertEqual(set(s.owner.values()), set(range(4)))
        first = s.owner.copy()
        s.route([batch({0: 9000, 64: 1})], {})
        self.assertEqual(s.owner, first)

    def test_choose_light_owner_without_moving_live_ones(self):
        s = ww.Placement(2)
        s.route([batch({0: 4, 2: 4})], {})
        hot = s.owner[0]
        s.observe([reply([0], 90), reply([2], 5)], SimpleNamespace())
        s.route([batch({4: 50})], {})
        self.assertNotEqual(s.owner[4], hot)
        self.assertEqual(s.owner[0], hot)
        s.observe([reply([0]), reply([4])], SimpleNamespace())
        self.assertNotIn(2, s.owner)

    def test_preserve_quarantine(self):
        s = ww.Placement(2)
        s.route([batch({0:1, 2:1})], {"0000000000000002":"lost"})
        owner = s.owner[2]
        s.observe([reply([]), reply([])], SimpleNamespace())
        self.assertEqual(s.owner, {2:owner})
        s.route([batch({2:100, 4:500})], {})
        self.assertEqual(s.owner[2], owner)

    def test_half_pair_and_half_fragment_keep_the_owner(self):
        wait, first, *_ = fragments(64, True)
        for records in ([wait], [wait, first]):
            out = []
            body = zlib.compress(b"".join(rolling.compact(bytes(e)) for e in records))
            key = rolling.tag_for(wait.hash, wait.rank)
            packets = iter([([([], [(key, wait.seq, body)])], (), False, set(), False, ()), None])
            ww._owner(SimpleNamespace(recv=lambda: next(packets), send=out.append, close=lambda:None),
                      Config(), 1, {}, {})
            self.assertIsNone(out[0][0])
            self.assertIn(key.partition('/')[0], out[0][9][2])

    def test_ordered_decoder_does_not_mutate_attribution_state(self):
        ident = threading.get_ident()
        def check(result):
            def add(e):
                self.assertEqual(ident, threading.get_ident())
                result.append((e['op_count'],e['event']))
            return SimpleNamespace(add=add)
        parts = [(rolling.tag_for(42, 0), op, zlib.compress(rolling.compact(
            event(2,0,op,op*100)) + rolling.compact(event(4,0,op,op*100+2,2))))
                 for op in range(1, 10)]
        a, b = [], []
        direct = follow.consume(check(a), Endpoint('rolling',0).decoder, (), parts, {}, {})
        with ThreadPoolExecutor(max_workers=1) as executor:
            dec = Endpoint('rolling',0).decoder
            n = follow.consume_ordered(check(b), [dec], [((),parts)], {}, {}, set(), executor)
        self.assertEqual((n,b),(direct,a))
        self.assertEqual(len(a),18)

    def test_bad_prefetch_cannot_commit_a_batch(self):
        key = rolling.tag_for(42,0)
        valid = zlib.compress(rolling.compact(event(2,0,1,200)))
        parts = [(key,1,valid)]*3 + [(key,1,b'bad stream')]
        packets = iter([([([],parts)], (), False, set(), False, ()), None])
        out = []
        ww._owner(SimpleNamespace(recv=lambda: next(packets), send=out.append, close=lambda:None),
                  Config(), 1, {}, {})
        self.assertEqual(len(out),1)
        self.assertIsInstance(out[0][0],str)
        self.assertEqual(len(out[0]),1)

class BacklogTests(unittest.TestCase):
    def test_evaluate_every_cut_but_never_advance_a_writer_on_failure(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            d=Path(temp)
            with (d/'watch.jsonl').open('a+b') as stream:
                journal=follow.Journal(d,stream,{})
                reader=SimpleNamespace(epoch=1, evaluated=3, read_pos=4, pos=3)
                engine=SimpleNamespace(events={},completed={})
                journal.save('watching',[reader],[12],engine,0,force=True)
                self.assertEqual(journal.old['cursor'], [3])
                reader.evaluated=reader.read_pos=reader.pos=9
                journal.save('watching',[reader],[9],engine,0,force=True)
                b=journal.old['backlog_this_process']
                self.assertEqual((b['samples'],b['peak_batches'],b['last_batches'],b['caught_up']), (2,9,0,1))
                reader.evaluated=10
                journal.save('error',[reader],[12],engine,0,force=True,error='failed')
                self.assertEqual(journal.old['cursor'],[9])
                self.assertEqual(journal.old['backlog_this_process'],b)
