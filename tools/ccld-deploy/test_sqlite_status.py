"""Recover a lost external manifest only when SQLite proves the retained cut."""
import contextlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import rolling
from test_domain_coverage import sample


class MissingStatus(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / 'source'
        self.base.mkdir(mode=0o700)
        cfg = dict(ops=0, seconds=600, mib=16)
        rolling.post(self.base / 'job.json', dict(mode='offline', nodes=2))
        rolling.post(self.base / 'auto.json', dict(rolling=cfg))
        for i in range(2):
            folder = self.base / 'rolling' / f'node-{i}'
            folder.mkdir(parents=True)
            w = rolling.Window(folder / 'recent.sqlite', cfg)
            for rank in range(i*4, i*4+4):
                w.ingest(sample(1, rank, 0))
            for op in range(1, 11):
                for kind in (2, 4):
                    for rank in range(i*4, i*4+4):
                        w.ingest(sample(kind, rank, op))
            for rank in range(i*4, i*4+4):
                w.ingest(sample(8, rank, op))
            report = w.finish()
            if i:
                rolling.post(folder / 'status.json', report)
        self.node = self.base / 'rolling/node-0'

    def replay(self, mode, *extra):
        out = self.base.parent / mode
        cli = ['rolling.py', 'replay'] if mode == 'standard' else [
            'follow.py', str(self.base), '--replay-to', str(out)]
        cmd = [sys.executable, '-B', str(Path(__file__).with_name(cli[0])), *cli[1:], *extra]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20,
                           env=dict(os.environ, CCLD_RUN=str(self.base), CCLD_WATCH_WORKERS='1',
                                    CCLD_REPLAY_SCRATCH=str(self.base.parent) if mode=='stage' else 'off'))
        self.assertEqual(r.returncode, 2, r.stderr)
        if mode == 'standard':
            lines = r.stdout
            report = json.loads((self.base / 'retention.json').read_text())
            self.assertEqual(report['missing_status_nodes'], [0])
        else:
            lines = (out / 'watch.jsonl').read_text()
            report = json.loads((out / 'watch-status.json').read_text())
            self.assertIn('missing_status', report['coverage_issues'])
            self.assertEqual(report['cursor'], report['committed'])
            self.assertEqual(report['replay_io']['missing_status_nodes'], [0])
        self.assertFalse(report['coverage_ok'])
        rows = list(map(json.loads, lines.splitlines()))
        self.assertEqual([x['missing_status_nodes'] for x in rows if x.get('missing_status_nodes')], [[0]])
        self.assertEqual([(x['kind'], x['global_roots']) for x in rows if x.get('roots')], [('H2', [1])])

    def test_both_paths_retain_diagnosis_and_flag_missing_manifest(self):
        files = {p:p.read_bytes() for p in (self.base / 'rolling').rglob('*') if p.is_file()}
        for mode in ('standard', 'direct', 'stage'):
            with self.subTest(mode=mode):
                self.replay(mode)
        self.assertEqual(files, {p:p.read_bytes() for p in (self.base / 'rolling').rglob('*') if p.is_file()})

    def test_never_override_live_unsafe_or_truncated_store(self):
        with contextlib.closing(sqlite3.connect(self.node/'recent.sqlite')) as db:
            head, = db.execute("SELECT head FROM pulse").fetchone()
        for change in ['UPDATE pulse SET sealed=0', 'UPDATE pulse SET sealed=-1',
                       'UPDATE pulse SET unsafe=1', 'UPDATE pulse SET drops=1',
                       'UPDATE pulse SET head=0', 'DELETE FROM meta WHERE kind=8']:
            with self.subTest(sql=change), contextlib.closing(sqlite3.connect(self.node/'recent.sqlite')) as db:
                db.execute(change)
                db.commit()
                with contextlib.ExitStack() as stack, self.assertRaises(ValueError):
                    rolling.readers(self.base, 2, stack)
                db.execute('UPDATE pulse SET sealed=1, drops=0, unsafe=0, head=?', (head,))
                db.commit()

    def test_unsealed_replay_requires_stopped_source_and_marks_prefix(self):
        with contextlib.closing(sqlite3.connect(self.node/'recent.sqlite')) as db, db:
            db.execute('UPDATE pulse SET sealed=0')
            db.execute('DELETE FROM meta WHERE kind=8')
        with contextlib.ExitStack() as stack, self.assertRaises(ValueError):
            rolling.readers(self.base, 2, stack)
        (self.base/'finished.json').write_text('{')
        self.replay('standard', '--recover-stopped')
        rolling.post(self.base/'finished.json', dict(training_exit_codes=[77,77]))
        self.replay('standard')
        report = json.loads((self.base/'retention.json').read_text())
        self.assertEqual(report['unsealed_nodes'], [0])
        self.assertFalse((self.node/'status.json').exists())

    def test_conflicting_or_unreadable_status_does_not_trigger_fallback(self):
        status = self.node/'status.json'
        for bad in ('{}', '{', 'null'):
            status.write_text(bad)
            with contextlib.ExitStack() as stack, self.assertRaises((KeyError, ValueError)):
                rolling.readers(self.base, 2, stack)
        status.unlink()
        (self.base/'collector-failed-0').touch()
        with contextlib.ExitStack() as stack, self.assertRaises(ValueError):
            rolling.readers(self.base, 2, stack)
