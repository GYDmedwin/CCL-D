"""A fresh offline analysis must leave all writer acknowledgments unchanged."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import rolling
from test_follow import event


class TestReplay(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.job = Path(temp.name) / 'job'
        self.out = Path(temp.name) / 'results'
        self.node = self.job / 'rolling/node-0'
        self.node.mkdir(parents=True)
        self.job.chmod(0o700)
        cfg = dict(ops=0, seconds=600, mib=16)
        rolling.post(self.job / 'job.json', dict(mode='offline', nodes=1))
        rolling.post(self.job / 'auto.json', dict(rolling=cfg, analyzer_args=['--hang-s=7']))
        w = rolling.Window(self.node / 'recent.sqlite', cfg)
        for kind in (1, 2, 4, 8):
            for rank in range(2):
                w.ingest(event(kind, rank, int(kind != 1), kind*100, 200 if kind == 4 else 0))
        rolling.post(self.node / 'status.json', w.finish())
        for filename in ('watch.ack', 'watch-status.json', 'watch.jsonl'):
            (self.job / filename).write_bytes(b'preserve')
        self.before = self.contents()

    def contents(self):
        return {p: p.read_bytes() for p in self.job.rglob('*') if p.is_file()}

    def invoke(self, target, expected):
        cmd = [sys.executable, '-B', str(Path(__file__).with_name('follow.py')),
               str(self.job), '--replay-to', str(target)]
        result = subprocess.run(cmd, capture_output=True, timeout=20,
                                env=dict(os.environ, CCLD_WATCH_WORKERS='2'))
        self.assertEqual(result.returncode, expected, result.stderr)

    def test_isolated_replay(self):
        self.invoke(self.out, 0)
        state = json.loads((self.out / 'watch-status.json').read_text())
        self.assertEqual(state['state'], 'finished')
        self.assertTrue(state['coverage_ok'])
        self.assertEqual(state['committed'], state['cursor'])
        self.assertEqual(state['events_since_rebuild']['complete'], 2)
        self.assertEqual(state['config']['hang_s'], 7)
        self.invoke(self.out, 2)
        self.invoke(self.job / 'bad', 2)
        self.assertEqual(self.before, self.contents())

    def test_refuse_live_source(self):
        db = sqlite3.connect(self.node / 'recent.sqlite')
        with db:
            db.execute('UPDATE pulse SET sealed=0')
        db.close()
        self.invoke(self.out, 2)
        self.assertFalse(self.out.exists())

    def test_slide_preserves_all_rows_and_refuses_late_damage(self):
        from test_domain_coverage import sample
        job = self.out.parent / 'multicut'
        job.mkdir(mode=0o700)
        self.job = job
        cfg = dict(ops=0, seconds=600, mib=32)
        rolling.post(job / 'job.json', dict(mode='offline', nodes=2))
        rolling.post(job / 'auto.json', dict(rolling=cfg, analyzer_args=[]))
        for i in range(2):
            node = job / 'rolling' / f'node-{i}'
            node.mkdir(parents=True)
            w = rolling.Window(node / 'recent.sqlite', cfg)
            for r in range(i*4, i*4+4):
                w.ingest(sample(1, r, 0))
            for op in range(1, 177):
                for k in (2, 4):
                    for r in range(i*4, i*4+4):
                        w.ingest(sample(k, r, op))
                w.flush()
            for r in range(i*4, i*4+4):
                w.ingest(sample(8, r, 176))
            rolling.post(node / 'status.json', w.finish())
        self.invoke(self.out, 0)
        state = json.loads((self.out / 'watch-status.json').read_text())
        self.assertGreater(state['analysis_load']['sealed_slides'], 0)
        self.assertEqual(state['records_this_process'], 8*(2 + 176*2))
        self.assertEqual(state['cursor'], state['committed'])
        rows = [json.loads(line) for line in (self.out / 'watch.jsonl').read_text().splitlines()]
        self.assertEqual([(r['kind'], r['global_roots'], r['op_count']) for r in rows],
                         [('H2', [1], 9)])
        self.assertFalse((job / 'watch.ack').exists())
        # Late corruption must not publish the early H2 or advance the
        # durable cursor for any staged result within this wave.
        db = sqlite3.connect(node / 'recent.sqlite')
        with db:
            self.assertTrue(db.execute(
                "UPDATE parts SET body=zeroblob(length(body)) WHERE part=122").rowcount)
        db.close()
        broken = self.out.with_name('broken')
        self.invoke(broken, 2)
        state = json.loads((broken / 'watch-status.json').read_text())
        self.assertEqual(state['state'], 'error')
        self.assertFalse(state['coverage_ok'])
        self.assertLessEqual(max(state['cursor']), 6)
        self.assertNotIn('"H2"', (broken / 'watch.jsonl').read_text())
