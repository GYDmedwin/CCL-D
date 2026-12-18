"""Offline audit of whole files and the common retained suffix, without GPUs."""
import runpy
from pathlib import Path
import tempfile
import unittest
import test_follow

audit = runpy.run_path(str(Path(__file__).with_name('check-capture.py')))['audit']

class TestCapture(unittest.TestCase):
    def test_subgroup(self):
        e = test_follow.event
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            raw = b"".join(e(1,r,0,1)+e(2,r,1,100)+e(4,r,1,120,20)+e(8,r,1,200) for r in (0,1))
            p = d/'sample.ccldbin'
            p.write_bytes(raw)
            result = audit(d)
            self.assertEqual(result['global_ranks'], [1, 5])
            self.assertEqual(result['metrics']['with_progress'], 2)
            p.write_bytes(raw[:-1])
            with self.assertRaisesRegex(ValueError, 'Truncated'):
                audit(d)

    def test_suffix(self):
        fixture = test_follow.Tests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        for i in range(1,11):
            fixture.pair(i)
        fixture.seal(10)
        result = audit(fixture.run_dir)
        self.assertEqual(result['global_ranks'], [1,5])
        self.assertEqual(result['events']['complete'], 8)
        self.assertEqual(result['metrics']['with_progress'], 8)
        self.assertEqual(result['metrics']['source_drops'], 0)
