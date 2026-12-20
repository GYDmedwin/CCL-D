"""Check that owner-local layout reuse never suppresses observations."""
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import follow
import rolling
from test_snapshot_views import pair, Sink
from ccld.tools.decode_async_wait import WaitDecoder


def block(records, key=42):
    return (rolling.tag_for(key, 0), 200, zlib.compress(b''.join(map(rolling.compact, records)), level=0))


class CutTemplates(unittest.TestCase):
    def test_independent_mutable_events_and_progress(self):
        for tree in (True, False):
            d, cache = WaitDecoder(True), {}
            first = follow._expand(d, (), [block(pair(1, tree=tree))], {}, (), cache)[1][0]
            first['channels'][0]['send_count'] = 123456
            first['rank'] = 5
            second = follow._expand(d, (), [block(pair(2, tree=tree, data=9, send=4))],
                                    {}, (), cache)[1][0]
            reference = follow._expand(WaitDecoder(True), (), [block(pair(2, tree=tree, data=9, send=4))],
                                       {}, ())[1][0]
            for item in (second, reference):
                item['channels'] = list(item['channels'])
            self.assertEqual(second, reference)
            self.assertEqual(len(cache), 1)
            with self.assertRaises(ValueError):
                follow._expand(d, (), [block(pair(3, tree=tree, window=0))], {}, (), cache)

    def test_split_never_uses_cached_layout(self):
        d, cache = WaitDecoder(True), {}
        follow._expand(d, (), [block(pair(1))], {}, (), cache)
        w, p = pair(2)
        self.assertEqual(follow._expand(d, (), [block([w])], {}, (), cache), (1, []))
        self.assertTrue(d.pending)
        self.assertEqual(follow._expand(d, (), [block([p])], {}, (), cache)[1][0]['op_count'], 2)
        d.finish()

    def test_source_and_cut_scope(self):
        ds = [WaitDecoder(True), WaitDecoder(True)]
        parts = [block([*pair(k), *pair(k, stamp=4)]) for k in range(1, 7)]
        sink, used = Sink(), []
        original = follow._expand

        def observe(*args):
            used.append(args[-1])
            return original(*args)
        with patch.object(follow, '_expand', observe), ThreadPoolExecutor(1) as pool:
            for _ in range(2):
                n = follow.consume_ordered(sink, ds, [((), parts)]*2, {}, {}, (), pool)
                self.assertEqual(n, 48)
        self.assertEqual(len(sink.events), 48)
        self.assertEqual(len(used), 12)
        self.assertEqual(len({id(c) for c in used}), 4)
        self.assertTrue(all(c is used[3*(i//3)] for i,c in enumerate(used)))

    def test_budget(self):
        from test_follow import Event
        d, cache = WaitDecoder(True), {}
        for comm in range(65):
            records = [Event.from_buffer_copy(r) for r in pair(1)]
            for record in records:
                record.hash = comm + 1
            seen = follow._expand(d, (), [block(list(map(bytes, records)), comm+1)], {}, (), cache)[1]
            self.assertEqual(int(seen[0]['comm_hash'],16), comm+1)
            self.assertLessEqual(len(cache), 32)
        self.assertEqual(len(cache), 32)
