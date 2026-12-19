"""Exercise the same 8-member healthy/partial pair as audit8, on CPU."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import rolling
from test_follow import Event, event
from ccld.tools.live_transport import rank_stream_lost_record


KIT = Path(__file__).absolute().parent
TARGET, OTHER = "000000000000002a", "000000000000004d"


def sample(kind, rank, op, comm=42):
    stamp = 1_000_000_000 + op * 1_000_000 + (50_000 if kind == 4 else 0)
    e = Event.from_buffer_copy(event(kind, rank, op, stamp, 50_000))
    e.hash, e.nranks = comm, 8
    if kind == 1:
        e.protocol = str(rank).encode()
    else:
        e.count = 130816 if comm == 42 and rank == 1 and op == 9 else 131072
        e.bytes = e.count * 4
    return bytes(e)


class DomainCoverage(unittest.TestCase):
    def make_archive(self, case):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "rolling/node-0"
        self.folder.mkdir(parents=True)
        cfg = dict(ops=0, seconds=600, mib=256)
        rolling.post(self.root / "job.json", dict(mode="offline", nodes=1))
        rolling.post(self.root / "auto.json", dict(rolling=cfg, watch=False, analyzer_args=[]))
        self.path = self.folder / "recent.sqlite"
        w = rolling.Window(self.path, cfg)
        self.addCleanup(w.db.close)
        for comm in (42, 77):
            for r in range(8):
                w.ingest(sample(1, r, 0, comm))
        for comm, stop in ((77, 4), (42, 9)):
            for op in range(1, stop + 1):
                for kind in (2, 4):
                    for r in range(8):
                        if case == "all_entered" and comm == 42 and op == stop and kind == 4:
                            continue
                        if case == "absent" and comm == 77 and op == stop and r == 7:
                            continue
                        w.ingest(sample(kind, r, op, comm))
            if comm == 77 and case == "ambiguous":
                w.ingest(sample(2, 0, 0, comm))
            for r in range(8):
                if comm == 77 and r == 7:
                    if case == "legacy":
                        continue
                    if case == "lost":
                        w.ingest(rank_stream_lost_record((77, 7, 8), stop, False, b"trainer"))
                        continue
                w.ingest(sample(8, r, stop, comm))
        rolling.post(self.folder / "status.json", w.finish())

    def invoke(self, *args, rc):
        proc = subprocess.run([sys.executable, "-B", str(KIT / args[0]), *args[1:]],
                              env=dict(os.environ, CCLD_RUN=str(self.root)),
                              capture_output=True, text=True, timeout=8)
        self.assertEqual(proc.returncode, rc, proc.stderr + proc.stdout)
        if args[0] == "follow.py":
            text = (self.root / "watch.jsonl").read_text()
        elif args[0] == "deploy.py":
            suffix = "-complete-domains" if "--complete-domains" in args else ""
            text = (self.root / ("analysis" + suffix + ".jsonl")).read_text()
        else:
            text = proc.stdout
        return [json.loads(line) for line in text.splitlines()]

    def assert_scoped(self):
        watched = self.invoke("follow.py", self.root, rc=2)
        status = json.loads((self.root / "watch-status.json").read_text())
        self.assertEqual(status["state"], "finished")
        self.assertFalse(status["coverage_ok"])
        self.assertEqual(status["gapped_domains"], [OTHER])
        for cursor in ("read_cursor", "evaluated_cursor", "cursor"):
            self.assertEqual(status[cursor], status["committed"])
        self.assertEqual(self.invoke("follow.py", self.root, rc=2), watched)
        recovered = self.invoke("deploy.py", "replay", "--", "--complete-domains", rc=2)
        report = json.loads((self.root / "retention-complete-domains.json").read_text())
        self.assertFalse(report["coverage_ok"])
        self.assertTrue(report["communicators"][OTHER]["incomplete"])
        for rows in (watched, recovered):
            self.assertEqual([(r["comm_hash"], r["kind"], r["global_roots"]) for r in rows
                              if r.get("roots")], [(TARGET, "H2", [1])])
            self.assertTrue(any(r["category"] == "coverage_gap" and r["comm_hash"] == OTHER
                                and not r.get("roots") for r in rows))

    def test_final_batch_conflicting_signatures_without_completion(self):
        # All members submitted the same collective, with one outlying count.
        # Missing completions affect coverage, not this independent API proof.
        self.make_archive("all_entered")
        for rows in (self.invoke("follow.py", self.root, rc=2),
                     self.invoke("rolling.py", "replay", rc=2)):
            self.assertEqual([(r["kind"], r["global_roots"]) for r in rows if r.get("roots")],
                             [("H2", [1])])
            self.assertTrue(any(r["category"] == "coverage_gap" and not r.get("roots") for r in rows))
        report = json.loads((self.root / "retention.json").read_text())
        self.assertFalse(report["coverage_ok"])
        self.assertEqual(report["communicators"][TARGET]["first_incomplete"], 9)

    def test_unmatched_wait_in_another_domain_preserves_verified_exit(self):
        from unittest.mock import patch
        from test_snapshot_views import pair

        def raw(kind, rank, op, stamp, comm=42):
            e = Event.from_buffer_copy(event(kind, rank, op, stamp, stamp - 100 if kind == 3 else 0))
            e.hash, e.host = comm, b"hostA"
            return bytes(e)

        for workers in ("1", "2"):
            with self.subTest(workers=workers), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                folder = self.root / "rolling/node-0"
                folder.mkdir(parents=True)
                cfg = dict(ops=0, seconds=600, mib=64)
                rolling.post(self.root / "job.json", dict(mode="offline", nodes=1))
                rolling.post(self.root / "auto.json", dict(rolling=cfg, watch=False, analyzer_args=[]))
                w = rolling.Window(folder / "recent.sqlite", cfg)
                self.addCleanup(w.db.close)
                for comm in (42, 77):
                    for r in (0, 1):
                        w.ingest(raw(1, r, 0, 100, comm))
                for r in (0, 1):
                    w.ingest(raw(2, r, 1, 1000))
                lost = rank_stream_lost_record((42, 1, 2), 1, True, b"hostA")
                stamp = Event.from_buffer_copy(lost).nowNs
                w.ingest(lost)
                w.ingest(raw(3, 0, 1, stamp + 1000))
                w.ingest(raw(8, 0, 1, stamp + 1001))
                # The other domain closes in the middle of a directional pair.
                w.ingest(raw(2, 0, 1, 1000, 77))
                half = Event.from_buffer_copy(pair(1)[0])
                half.hash = 77
                w.ingest(bytes(half))
                w.ingest(raw(8, 1, 1, stamp + 1001, 77))
                rolling.post(folder / "status.json", w.finish())
                with patch.dict(os.environ, CCLD_WATCH_WORKERS=workers):
                    rows = self.invoke("follow.py", self.root, rc=2)
                state = json.loads((self.root / "watch-status.json").read_text())
                self.assertEqual(state["state"], "finished")
                self.assertFalse(state["coverage_ok"])
                self.assertEqual(state["cursor"], state["committed"])
                self.assertEqual([(r["kind"], r["global_roots"]) for r in rows if r.get("roots")],
                                 [("rank_exit", [5])])
                self.assertTrue(any(r["category"] == "coverage_gap" and r["comm_hash"] == OTHER
                                    for r in rows))

    def test_interrupted_legacy_stream(self):
        self.make_archive("legacy")
        rejected = self.invoke("deploy.py", "replay", rc=2)
        self.assertEqual([r["category"] for r in rejected], ["coverage_gap"])
        self.assert_scoped()

    def test_explicit_stream_loss(self):
        self.make_archive("lost")
        self.assert_scoped()

    def test_late_records_are_localized(self):
        self.make_archive("ambiguous")
        self.assert_scoped()

    def test_gap_inside_closed_domain(self):
        self.make_archive("absent")
        self.assert_scoped()

    def test_inconsistent_seal_cannot_justify_partial_recovery(self):
        self.make_archive("legacy")
        db = sqlite3.connect(str(self.path))
        self.addCleanup(db.close)
        with db:
            db.execute("UPDATE pulse SET sealed=1")
        for rows in (self.invoke("follow.py", self.root, rc=2),
                     self.invoke("rolling.py", "replay", "--complete-domains", rc=2)):
            self.assertFalse(any(r.get("roots") for r in rows))
            self.assertTrue(any(r["category"] == "coverage_gap" for r in rows))


if __name__ == "__main__":
    unittest.main()
