"""The paired release must reject a changed source, receiver or remote branch."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from hpdc import build, rccl_base as base


class SourceLock(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.hp = self.root / "hp"
        self.rc = self.root / "rc"
        for tree in (self.hp, self.rc):
            for name in (*base.COMMON, base.TRANSPORT):
                target = tree / name
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes((base.ROOT / name).read_bytes())
        for name in base.NATIVE:
            target = self.rc / name
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_text(name)
        self.lock = self.hp / "backends/versions.json"
        self.lock.parent.mkdir(parents=True, exist_ok=True)
        self.pin = "a" * 40
        self.versions = {
            "repository": "unused",
            "nccl": {"commit": "b" * 40},
            "rccl": {"branch": "rccl", "commit": self.pin,
                     "native_sha256": base.fingerprint(base.native_digests(self.rc))},
        }
        self.lock.write_text(json.dumps(self.versions))

    def test_install_uses_verified_rccl_bytes(self):
        proof = base.verify(self.hp, self.rc)
        target = self.hp / "ccld/analyzer/live.py"
        target.write_text("")
        base.install_common(self.rc, self.hp, proof)
        self.assertEqual(target.read_bytes(), (self.rc / "ccld/analyzer/live.py").read_bytes())
        (self.rc / "ccld/analyzer/live.py").write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed during packaging"):
            base.install_common(self.rc, self.hp, proof)

    def test_reject_changed_source_and_receiver(self):
        for name, message in [
            ("src/enqueue.cc", "host or CMake"),
            ("src/include/ccld_budget.h", "host or CMake"),
            ("src/include/ccld_witness.hpp", "host or CMake"),
            ("src/include/ccld_cadence.hpp", "host or CMake"),
            ("ccld/analyzer/dense_runtime/chain.py", "Dense source drift"),
            ("backends/handoff/tracker.hpp", "Dense source drift"),
            ("experiments/dense-online/run.sh", "Dense source drift"),
            ("ccld/analyzer/dp_proof.py", "Dense source drift"),
            ("ccld/analyzer/cp_admission.py", "Dense source drift"),
            ("ccld/analyzer/pipeline_tail.py", "Dense source drift"),
            ("experiments/dense-hierarchy/placement.py", "Dense source drift"),
            ("ccld/tests/test_dp_proof.py", "Dense source drift"),
            ("CMakeLists.txt", "host or CMake"),
            ("src/include/ccld_host_input.hpp", "host or CMake"),
            ("src/include/ccld_async_input.hpp", "host or CMake"),
            ("ccld/analyzer/async_input.py", "Dense source drift"),
            ("ccld/analyzer/incidents.py", "Dense source drift"),
            ("ccld/tools/decode_ccld_binary.py", "Dense source drift"),
            ("ccld/analyzer/live.py", "Dense source drift"),
            ("ccld/analyzer/entry_proof.py", "Dense source drift"),
            ("ccld/analyzer/phase_reference.py", "Dense source drift"),
            ("ccld/analyzer/ring_roles.py", "Dense source drift"),
            ("ccld/analyzer/service_evidence.py", "Dense source drift"),
            ("ccld/tools/decode_async_wait.py", "Dense source drift"),
            ("ccld/tests/test_binary_series.py", "Dense source drift"),
            ("ccld/tests/test_mixed_witnesses.py", "Dense source drift"),
            ("ccld/analyzer/joint.py", "Dense source drift"),
            ("ccld/analyzer/joint_live.py", "Dense source drift"),
            ("ccld/tests/test_joint.py", "Dense source drift"),
            ("ccld/tests/test_joint_live.py", "Dense source drift"),
            ("experiments/dense-hierarchy/call_scope.py", "Dense source drift"),
            (base.TRANSPORT, "receiver drift"),
        ]:
            with self.subTest(path=name):
                target = self.rc / name
                data = target.read_bytes()
                target.write_bytes(data.replace(b"class NodeBuffer:", b"class Changed:") + b"\n")
                with self.assertRaisesRegex(ValueError, message):
                    base.verify(self.hp, self.rc)
                target.write_bytes(data)
        (self.hp / "backends/rccl/transparent").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "second copy"):
            base.verify(self.hp, self.rc)

    def test_release_checks_remote_and_fails_closed(self):
        with patch.object(subprocess, "check_output") as command:
            command.return_value = self.pin + "\trefs/heads/rccl\n"
            self.assertEqual(base.require_current(self.versions), self.pin)
            command.return_value = "c" * 40 + "\trefs/heads/rccl\n"
            with self.assertRaisesRegex(ValueError, "version mismatch"):
                base.require_current(self.versions)
            command.return_value = self.pin + "\trefs/heads/main\n"
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                base.require_current(self.versions)
            command.side_effect = subprocess.CalledProcessError(1, "git")
            with self.assertRaises(subprocess.CalledProcessError):
                base.require_current(self.versions)

    def test_sync_rechecks_remote_before_writing(self):
        initial = self.lock.read_bytes()
        newer = "c" * 40

        def export(selection, output, checkout, archive):
            self.assertEqual(selection["commit"], newer)
            output.symlink_to(self.rc, target_is_directory=True)

        with patch.object(base, "ROOT", self.hp), patch.object(base, "LOCK", self.lock), \
                patch.object(build, "unpack_source", export), patch.object(base, "remote_head") as head:
            head.side_effect = [newer, "d" * 40]
            with self.assertRaisesRegex(ValueError, "version mismatch"):
                base.sync(self.rc)
            self.assertEqual(self.lock.read_bytes(), initial)
            head.side_effect = [newer, newer]
            self.assertEqual(base.sync(self.rc), newer)
            updated = json.loads(self.lock.read_text())
            self.assertEqual(updated["rccl"]["commit"], newer)
            self.assertEqual(updated["nccl"], self.versions["nccl"])
            (self.hp / "ccld/analyzer/live.py").write_text("")
            newer = "e" * 40
            head.side_effect = [newer]
            with self.assertRaisesRegex(ValueError, "Dense source drift"):
                base.sync(self.rc)
            self.assertEqual(updated, json.loads(self.lock.read_text()))
