import argparse
import json
import os
from pathlib import Path
import tempfile
from unittest import TestCase, mock
from group_layout import describe
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ccld.analyzer.results import RankMaps, add_output_arguments, format_rows


class Layout(TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p = Path(d.name)/'groups.json'
        env = mock.patch.dict(os.environ, {'CCLD_DOMAIN_MAP': str(self.p)})
        env.start()
        self.addCleanup(env.stop)
        self.job = describe(32,'tp-cp-ep-dp-pp',tp=2,pp=2,cp=2,ep=4)
        self.p.write_text(json.dumps(self.job))

    def result(self, ranks, *, world=32, c='abc', op=11, mode='AllGather', flags=()):
        maps = RankMaps()
        for r, g in enumerate(ranks):
            maps.observe(dict(event='comm_init', global_rank=g, rank=r, world_size=len(ranks),
                              global_world_size=world, comm_hash=c))
        p=argparse.ArgumentParser()
        add_output_arguments(p)
        item=dict(category='slow', kind='S2', comm_hash=c, op_count=op, roots=[1],
                  operation_profile=dict(op=mode))
        return json.loads(next(format_rows([item], maps, p.parse_args(flags))))

    def test_different_grids(self):
        for group in self.job['groups']:
            result = self.result(group['ranks'])
            self.assertEqual(result['global_roots'],[group['ranks'][1]])
            self.assertEqual(result['parallel_domain'],group['axis'])
            self.assertEqual(result['domain_source'],'member_layout')
            self.assertNotIn('parallel_operation', result)
        self.assertEqual(self.result(list(range(32)))['parallel_domain'],'unknown')
        with self.assertRaises(ValueError):
            describe(32,'tp-cp-ep-dp-pp',tp=3,pp=2)

    def test_no_sp_inference_and_explicit_scope(self):
        self.job['groups'].append(dict(axis='TP',ranks=[0,1],comm_hash='abc',sp_ops=[11]))
        self.p.write_text(json.dumps(self.job))
        for flags in ([],['--summary-only'],['--group-summary']):
            r=self.result([0,1],flags=flags)
            self.assertEqual((r['parallel_domain'],r['parallel_operation']),('TP','SP'))
        self.assertNotIn('parallel_operation',self.result([0,1],mode='AllReduce'))
        self.assertNotIn('parallel_operation',self.result([0,1],op=12))
        self.assertEqual(self.result([1,0])['domain_source'],'conflict')
        self.assertEqual(self.result([0,1],world=64)['domain_source'],'conflict')

    def test_same_members_ambiguous(self):
        self.job['groups'].append(dict(axis='PP',ranks=[1,0]))
        self.p.write_text(json.dumps(self.job))
        result = self.result([0,1])
        self.assertEqual(result['parallel_domain'],'unknown')
        self.assertEqual(result['domain_candidates'],['PP','TP'])
        self.assertEqual(result['roots'],[1])

    def test_bad_map_is_never_a_cause(self):
        self.p.write_text('{')
        result = self.result([5,8])
        self.assertEqual((result['global_roots'],result['domain_source']),([8],'invalid_map'))
