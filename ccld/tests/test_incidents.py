"""The compact view cannot suppress confirmed faults or mutate source rows."""
import copy
import io
import json
import tempfile
from pathlib import Path
import unittest
from ccld.analyzer.incidents import IncidentFeed,open_new


class TestFeed(unittest.TestCase):
    def setUp(self):
        self.out=io.StringIO()
        self.feed=IncidentFeed(self.out,2)
        self.uncertain=dict(category='hang',kind='undetermined',roots=[],comm_hash='d',op_count=5,
                            candidate_kind='H3',candidate_ranks=[7])
    def rows(self):
        return list(map(json.loads,self.out.getvalue().splitlines()))

    def test_rank_changes_and_recovery(self):
        before=copy.deepcopy(self.uncertain)
        self.feed(self.uncertain)
        self.assertEqual(self.uncertain,before)
        self.feed(dict(before,candidate_ranks=[1]))
        self.feed(dict(before,kind='resolved'))
        self.assertEqual(len(self.rows()),2)
        self.assertNotIn('candidate_ranks',self.rows()[0])
        self.assertEqual(self.rows()[-1]['pending_updates'],2)
        self.assertFalse(self.feed.live)

    def test_confirmations_visible_immediately(self):
        for kind in ('H1','H2','H3','S1','S2','S3','rank_exit'):
            self.feed(self.uncertain)
            row=dict(self.uncertain,kind=kind,roots=[7])
            self.feed(row)
            self.assertEqual(self.rows()[-1],row)
        for more in (dict(verified_condition='truth'),dict(confirmed_kind='H3'),dict(global_roots=[7])):
            self.feed(self.uncertain)
            row=dict(self.uncertain,**more)
            self.feed(row)
            self.assertEqual(self.rows()[-1],row)

    def test_scope_memory_and_gap(self):
        for c in 'abcd':
            self.feed(dict(self.uncertain,comm_hash=c))
        self.assertEqual(len(self.feed.live),2)
        self.assertEqual(self.feed.stats['evictions'],2)
        self.feed(dict(category='coverage_gap'))
        self.assertFalse(self.feed.live)
        self.feed(self.uncertain)
        self.feed(dict(category='summary'))
        self.assertEqual(self.rows()[-1]['open_count'],1)

    def test_existing_file_is_protected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'events.jsonl'
            with open_new(path) as h:
                h.write('kept')
            with self.assertRaises(FileExistsError):
                open_new(path)
            self.assertEqual(path.read_text(),'kept')
