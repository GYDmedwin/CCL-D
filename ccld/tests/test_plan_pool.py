"""Exercise the native plan pool without requiring an accelerator."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class PlanPool(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "requires a C++17 compiler")
    def test_budget_pins_shrink_and_growth(self):
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "plan_pool_test"
            subprocess.run(["c++", "-std=c++17", "-pthread", "-O2",
                            "-I", str(here.parents[1] / "src/include"),
                            str(here / "plan_pool_test.cc"), "-o", str(exe)],
                           check=True, timeout=60)
            subprocess.run([str(exe)], check=True, timeout=30)


class DeviceProgress(unittest.TestCase):
    def test_device_ring_primitives_receive_current_work(self):
        from pathlib import Path
        import re
        directory = Path(__file__).resolve().parents[2] / 'src/device'
        for name in ('all_gather.h', 'reduce_scatter.h'):
            text = (directory / name).read_text()
            ring = re.search(r'prims\s*\([^;]*?&ring->prev[^;]*?\);', text)
            self.assertIsNotNone(ring, name)
            self.assertRegex(ring[0], r'work->connIndex,\s*work->connIndex,\s*work\s*[,)]')
