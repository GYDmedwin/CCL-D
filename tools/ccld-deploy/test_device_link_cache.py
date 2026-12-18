import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


cache = runpy.run_path(str(Path(__file__).with_name('device-link-cache.py')))
key = cache['fingerprint']
class CacheTest(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.base = Path(t.name)
        self.one = self.base / 'a-abcdef.o'
        self.two = self.base / 'b-123456.o'
        self.one.write_bytes(b'1')
        self.two.write_bytes(b'2')
        self.args = ['-flavor','gnu','-m','elf64_amdgpu','-plugin-opt=mcpu=gfx936',
                     '--lto-CGO1','-o',str(self.base/'new.out'),str(self.one),str(self.two)]
        stub = patch.dict(key.__globals__, linker_inputs=lambda path: [('linker', 'hash')])
        stub.start()
        self.addCleanup(stub.stop)
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_content_and_order(self):
        cached = key('',self.args)[0]
        other = self.base/'a-777777.o'
        other.write_bytes(self.one.read_bytes())
        self.args[-2] = str(other)
        self.assertEqual(cached,key('',self.args)[0])
        self.assertNotEqual(cached,key('',self.args[:-2]+self.args[-2:][::-1])[0])
        other.write_bytes(b'3')
        self.assertNotEqual(cached,key('',self.args)[0])

    def test_options_toolchain_and_environment(self):
        cached = key('',self.args)[0]
        self.assertNotEqual(cached,key('',self.args+['--lto-O2'])[0])
        with patch.dict(key.__globals__,linker_inputs=lambda path: [('linker','other')]):
            self.assertNotEqual(cached,key('',self.args)[0])
        os.environ['LLVM_OPT_LEVEL']='other'
        self.assertNotEqual(cached,key('',self.args)[0])

    def test_bypass(self):
        for args in (self.args+['@cmd.rsp'],self.args+['-Tscript'], self.args[1:],
                     self.args[:-2], self.args+['-o','/tmp/also.out'],
                     self.args[:4]+['-plugin-opt=mcpu=gfx938']+self.args[5:]):
            with self.assertRaises(cache['Uncacheable']):
                key('',args)
