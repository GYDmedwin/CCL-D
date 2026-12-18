import subprocess
from pathlib import Path
import sys
import tempfile
import unittest


class TestEntry(unittest.TestCase):
    def launch(self, body):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "hello.py"
            path.write_text("""
import sys
from pathlib import Path
from types import SimpleNamespace
assert __name__ == '__main__'
assert sys.argv == [__file__, 'A', '--B']
assert Path(sys.path[0]) == Path(__file__).parent
dist = SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True,
                       destroy_process_group=lambda: print('destroyed'))
sys.modules['torch.distributed'] = dist
""" + body)
            return subprocess.run([sys.executable, str(Path(__file__).with_name("torch_entry.py")),
                                   str(path), 'A', '--B'], text=True, capture_output=True)

    def test_success(self):
        for tail in ("", "sys.exit(0)", "sys.exit()"):
            result = self.launch(tail)
            self.assertEqual((result.returncode, result.stdout), (0, 'destroyed\n'), result.stderr)

    def test_closed_or_unavailable(self):
        for tail in ("dist.is_initialized = lambda: False", "del sys.modules['torch.distributed']",
                     "dist.is_available = lambda: False"):
            result = self.launch(tail)
            self.assertEqual((result.returncode, result.stdout), (0, ''), result.stderr)

    def test_propagates_failures(self):
        for tail, rc in (("raise RuntimeError('failure')", 1), ("sys.exit(13)", 13),
                         ("dist.destroy_process_group = lambda: 1 / 0", 1)):
            result = self.launch(tail)
            self.assertEqual(result.returncode, rc)
            self.assertEqual(result.stdout, '')
