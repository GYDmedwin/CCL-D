"""Local clock launch checks. The fake launcher never starts a training process."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import ccld_run as launch
import clock_probe


class TrainingReached(BaseException):
    """Stop the dry run where the launcher would start training."""


class LaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.errors = io.StringIO()
        for ctx in (contextlib.redirect_stderr(self.errors),
                    patch.object(launch, "address", return_value="127.0.0.1"),
                    patch.dict(os.environ, {"CCLD_CLOCK_CONFIG": "stale"}, clear=True)):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def test_private_config(self):
        server = launch.start_clock(self.root, 2, None)
        self.addCleanup(server.close)
        session = server.config["session"]
        path = self.root / "clock.private"
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        env = launch.collector_env(self.root, session)
        self.assertEqual(json.loads(env["CCLD_CLOCK_CONFIG"]), server.config)
        self.assertEqual(os.environ["CCLD_CLOCK_CONFIG"], "stale")
        for wrong in (None, session + "x"):
            self.assertNotIn("CCLD_CLOCK_CONFIG", launch.collector_env(self.root, wrong))
        path.chmod(0o644)
        self.assertNotIn("CCLD_CLOCK_CONFIG", launch.collector_env(self.root, session))
        path.chmod(0o600)
        target = self.root / "other"
        path.rename(target)
        path.symlink_to(target)
        self.assertNotIn("CCLD_CLOCK_CONFIG", launch.collector_env(self.root, session))
        launch.forget_clock_key(self.root)
        launch.forget_clock_key(self.root)
        self.assertTrue(target.is_file())
        self.assertNotIn("CCLD_CLOCK_CONFIG", launch.collector_env(self.root, session))
        self.assertNotIn(server.config["token"], self.errors.getvalue())

    def test_clock_requires_rolling_multinode(self):
        for args in (["offline"], ["online", "--nodes", "2"],
                     ["offline", "--nodes", "2", "--full-trace"]):
            argv = ["ccld_run.py", *args, "--clock-bounds", "--", "true"]
            with patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as exc:
                launch.main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("requires multi-node rolling offline", self.errors.getvalue())

    def dry_run(self, args, available):
        run = self.root / "run"
        key = run / "clock.private"
        live = self.root / "ccld/analyzer/live.py"
        live.parent.mkdir(parents=True)
        live.touch()
        os.environ.update(CCLD_HOME=str(self.root), CCLD_LIB=str(live))
        argv = ["ccld_run.py", "offline", "--run", str(run), "--nodes", "2",
                "--wait-s", "1", *args, "--", "true"]
        active = "--clock-bounds" in args and available
        seen, servers = [], []
        create = clock_probe.make_server

        def make(bind):
            if not available:
                raise OSError("private data")
            servers.append(create(bind))
            return servers[-1]

        def initialize(*_, **kwargs):
            run.mkdir(mode=0o700)
            (run / "traces").mkdir()
            (run / "node-ready-1.json").touch()

        def spawn(cmd, **kwargs):
            self.assertNotIn("CCLD_CLOCK_CONFIG", os.environ)
            if "serve" in cmd:
                seen.append("writer")
                config = launch.load(run / "auto.json")
                self.assertEqual(config["clock_bounds"], "--clock-bounds" in args)
                self.assertEqual(key.exists(), active)
                if active:
                    data = json.loads(kwargs["env"]["CCLD_CLOCK_CONFIG"])
                    self.assertEqual(data, servers[0].config)
                    self.assertEqual(config["clock_session"], data["session"])
                    self.assertNotIn(data["token"], json.dumps(config))
                else:
                    self.assertNotIn("CCLD_CLOCK_CONFIG", kwargs["env"])
                    self.assertIsNone(config["clock_session"])
            else:
                self.assertFalse(key.exists())
                self.assertNotIn("CCLD_CLOCK_CONFIG", kwargs.get("env", {}))
                if "train" in cmd:
                    seen.append("train")
                    raise TrainingReached()
                seen.append("watch")
            return Mock(poll=Mock(return_value=None))

        with contextlib.ExitStack() as stack:
            for ctx in (patch.object(sys, "argv", argv),
                        patch.object(launch.signal, "signal"),
                        patch.object(launch.sp, "run", initialize),
                        patch.object(launch.sp, "Popen", spawn),
                        patch.object(launch, "recorded", return_value="ok"),
                        patch.object(launch, "stop"),
                        patch.object(clock_probe, "make_server", side_effect=make)):
                stack.enter_context(ctx)
            with self.assertRaises(TrainingReached, msg=self.errors.getvalue()):
                launch.main()
        self.assertEqual(seen, ["writer"] + (["watch"] if "--watch" in args else []) + ["train"])
        self.assertFalse(key.exists())
        self.assertEqual(len(servers), int(active))
        for server in servers:
            self.assertFalse(server.thread.is_alive())
            self.assertNotIn(server.config["token"], self.errors.getvalue())
        self.assertNotIn("private data", self.errors.getvalue())

    def test_with_watch(self):
        self.dry_run(["--watch", "--clock-bounds"], True)

    def test_without_watch(self):
        self.dry_run(["--clock-bounds"], True)

    def test_service_unavailable(self):
        self.dry_run(["--clock-bounds"], False)

    def test_opt_in(self):
        self.dry_run([], True)


if __name__ == "__main__":
    unittest.main()
