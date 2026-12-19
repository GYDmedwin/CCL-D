"""Compile just the host routing logic. Test real sockets, SQLite and replay, without GPUs."""
from pathlib import Path
import json
import os
import shutil
import shlex
import time
import sqlite3
import subprocess
import sys
import tempfile
import unittest

KIT = Path(__file__).resolve().parent
ROOT = KIT.parents[1]
SOURCE = r"""
#include <cstdlib>
const char* ncclGetEnv(const char* key) { return std::getenv(key); }
#include "ccld_retention.h"
extern "C" const char* route() {
    const char* out = ncclGetEnv("NCCL_CCLD_OUT_DIR");
    const char* sock = ncclGetEnv("NCCL_CCLD_NODE_SOCKET");
    if (!CcldRetention::select(out, sock)) return "disabled";
    return out && *out ? "raw" : sock ? sock : "none";
}
"""
CLIENT = """
import ctypes, os, socket, sys
lib = ctypes.CDLL(None if sys.platform.startswith("linux") else sys.argv[1])
lib.route.restype = ctypes.c_char_p
addr = lib.route()
assert addr == lib.route()
print(os.fsdecode(addr), flush=True)
if addr.startswith(b"/tmp/ccld-"):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(addr)
        s.sendall(b"CCLDMS01")
        with open(sys.argv[2], "rb") as f:
            s.sendall(f.read())
        print("sent", flush=True)
        sys.stdin.readline()
"""


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = tempfile.TemporaryDirectory()
        cls.build = Path(cls.stage.name)
        cls.lib = cls.build / "libroute.so"
        flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-ldl"]
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        subprocess.run([*compiler, "-std=c++14", "-fPIC", "-Wall", "-Wextra", "-Werror",
                        "-I", str(ROOT / "src/include"), "-x", "c++", "-", "-o", str(cls.lib),
                        *flags], input=SOURCE, text=True, check=True, timeout=30)
        for f in ("collector.py", "rolling.py", "ccld/tools/decode_ccld_binary.py",
                  "ccld/tools/wait_memory.py", "ccld/tools/wait_observation.py",
                  "ccld/tools/live_transport.py"):
            dest = cls.build / "ccld-offline" / f
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy((ROOT if f.startswith("ccld/") else KIT) / f, dest)

    @classmethod
    def tearDownClass(cls):
        cls.stage.cleanup()

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.out = Path(d.name)
        self.run_dir = self.out / "ccld-recent"
        self.env = {k: v for k, v in os.environ.items() if "CCLD" not in k and
                    k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")}
        self.env.update(NCCL_CCLD_OUT_DIR=str(self.out),
                        PATH=str(Path(sys.executable).parent) + ":" + self.env["PATH"])
        if sys.platform.startswith("linux"):
            self.env["LD_PRELOAD"] = str(self.lib)

    def launch(self, **kwargs):
        env = dict(self.env, **kwargs)
        process = subprocess.Popen([sys.executable, "-c", CLIENT, str(self.lib),
                                    str(self.out / env.get("RANK", "0"))],
                                   env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   stdin=subprocess.PIPE, text=True)
        def cleanup():
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=10)
        self.addCleanup(cleanup)
        return process

    def test_defaults_and_bad_config(self):
        self.assertEqual(self.launch().communicate(timeout=10)[0].strip(), "raw")
        self.assertEqual(self.launch(NCCL_CCLD_OUT_DIR="", NCCL_CCLD_NODE_SOCKET="existing",
                                     NCCL_CCLD_OFFLINE_MAX_MIB="8").communicate(timeout=10)[0].strip(),
                         "existing")
        for invalid in ("", "bad", "1"):
            out, err = self.launch(NCCL_CCLD_OFFLINE_MAX_MIB=invalid).communicate(timeout=10)
            self.assertEqual(out.strip(), "disabled")
            self.assertIn("no full trace fallback", err)
        self.assertFalse(list(self.out.rglob("*.ccldbin")))

    def exercise(self, nodes, local, mib="256", count=4, noisy=False):
        from test_follow import event
        world = nodes * local
        processes = []
        for i in range(world):
            def frame(kind, op):
                e = bytearray(event(kind, i, op, (op + 1) * 1000000 + kind * 5000, 1000))
                e[76:80] = world.to_bytes(4, "little")
                if noisy and kind in (2, 4):
                    e[-512:] = os.urandom(512)
                return e
            with (self.out / str(i)).open("wb") as f:
                f.write(frame(1, 0))
                for op in range(1, count + 1):
                    f.write(frame(2, op))
                    f.write(frame(4, op))
                f.write(frame(8, count + 1))
        for i in reversed(range(world)):
            processes.append(self.launch(RANK=str(i), WORLD_SIZE=str(world),
                                         LOCAL_RANK=str(i % local), LOCAL_WORLD_SIZE=str(local),
                                         NCCL_CCLD_OFFLINE_KEEP_SECONDS="600",
                                         NCCL_CCLD_OFFLINE_MAX_MIB=mib))
        routes = [p.stdout.readline().strip() for p in processes]
        for p in processes:
            p.stdin.write("\n")
            p.stdin.flush()
        results = [p.communicate(timeout=15) for p in processes]
        self.assertTrue(all(p.returncode == 0 for p in processes), results)
        self.assertTrue(all(x.startswith("/tmp/ccld-") for x in routes), results)
        self.assertEqual(len(set(routes)), nodes)
        self.assertEqual(sum("rolling active" in err for _, err in results), nodes)
        self.assertFalse(any(Path(x).exists() for x in routes))
        self.assertFalse(list(self.out.rglob("*.ccldbin")))
        for i in range(nodes):
            folder = self.run_dir / "rolling" / f"node-{i}"
            report = json.loads((folder / "status.json").read_text())
            self.assertEqual(report["cfg"], {"seconds": 600, "ops": 0, "mib": int(mib)})
            self.assertEqual(report["streams"], local)
            self.assertEqual(report["received"], local * (2 * count + 2))
            self.assertEqual(report["unfinished_streams"] + report["source_drops"], 0)
            self.assertLess(report["db_bytes"], int(mib) << 20)
            if noisy:
                self.assertGreater(report["pressure_evictions"], 0)
            db = sqlite3.connect(folder / "recent.sqlite")
            self.assertEqual(db.execute("select sealed from pulse").fetchone()[0], 1)
            db.close()

    def test_shared_node_budget(self):
        self.exercise(1, 8)

    def test_publication_follows_listen(self):
        # Only in the staged test collector, deliberately widen the
        # bind/listen gap. No production delays or client retries.
        source = self.build / "ccld-offline" / "rolling.py"
        saved = source.read_text()
        self.addCleanup(source.write_text, saved)
        self.assertEqual(saved.count("srv.listen(256)"), 1)
        source.write_text(saved.replace("srv.listen(256)", "time.sleep(0.2); srv.listen(256)"))
        self.exercise(1, 8)

    def test_two_nodes(self):
        self.exercise(2, 8)

    def test_pressure(self):
        self.exercise(1, 2, "8", 6000, True)

    def test_active_then_abrupt_rank_exit(self):
        from test_follow import event
        # The interrupted rank has an open operation, its peer closes normally.
        for i in (0, 1):
            (self.out / str(i)).write_bytes(event(1, i, 0, 0) + event(2, i, 1, 10000)
                + (b"" if i else event(4, i, 1, 12000, 2000) + event(8, i, 2, 14000)))
        procs = []
        for i in (0, 1):
            proc = self.launch(RANK=str(i), WORLD_SIZE="2", LOCAL_RANK=str(i),
                               LOCAL_WORLD_SIZE="2", NCCL_CCLD_OFFLINE_KEEP_SECONDS="600",
                               NCCL_CCLD_OFFLINE_MAX_MIB="256")
            procs.append(proc)
            self.assertTrue(proc.stdout.readline().startswith("/tmp/ccld-"))
            self.assertEqual(proc.stdout.readline().strip(), "sent")
        folder = self.run_dir / "rolling/node-0"
        db = sqlite3.connect(folder / "recent.sqlite")
        end = time.monotonic() + 4
        while not db.execute("SELECT count(*) FROM parts").fetchone()[0]:
            self.assertLess(time.monotonic(), end)
            time.sleep(0.05)
        self.assertEqual(db.execute("SELECT sealed FROM pulse").fetchone()[0], 0)
        db.close()
        procs[1].kill()
        procs[1].communicate(timeout=10)
        procs[0].communicate(timeout=10)
        report = json.loads((folder / "status.json").read_text())
        self.assertEqual(report["rank_stream_losses"], 1)
        self.assertEqual(report["unfinished_streams"], 0)
        # Relaunching against an existing directory must preserve evidence.
        old = (folder / "recent.sqlite").read_bytes()
        out, err = self.launch(NCCL_CCLD_OFFLINE_MAX_MIB="256").communicate(timeout=10)
        self.assertEqual(out.strip(), "disabled", err)
        self.assertEqual(old, (folder / "recent.sqlite").read_bytes())

    def test_replay(self):
        self.exercise(1, 2)
        env = dict(self.env, CCLD_HOME=str(ROOT), CCLD_RUN=str(self.run_dir))
        env.pop("LD_PRELOAD", None)
        p = subprocess.run([sys.executable, str(KIT / "deploy.py"), "replay"], env=env,
                           capture_output=True, text=True, timeout=15)
        self.assertEqual(p.returncode, 0, p.stderr + (self.run_dir / "replay.log").read_text())


if __name__ == "__main__":
    unittest.main()
