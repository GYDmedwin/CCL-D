"""Tree admission needs a shared operation, same-host witnesses & additional idle time."""

import unittest
from ccld.analyzer.ccld_analyze import Config
from ccld.analyzer.live import SlowWindow


class TestAdmission(unittest.TestCase):
    def replay(self, patterns, unknown=False, no_peer=False, change=False, queued=False):
        output = []
        w = SlowWindow(
            "c",
            Config(
                baseline_skip=0, baseline_rounds=3, baseline_scope="signature", window_s=0.002, repeats=2
            ),
            output.append,
        )
        hosts = {r: "ab"[r // 4] for r in range(8)}
        if no_peer:
            hosts[1] = "isolated"
        if unknown:
            hosts.pop(5)
        for n, late in enumerate([(), (), (), ()] + patterns, 1):
            states = {}
            for r in range(8):
                start = 10**9 + (n * 60 + (1000000 if r >= 4 else 0)) * 10**6
                if queued and n >= 5:
                    # Healthy calls are pipelined behind one delayed call.
                    # Each late member rejoins at the preceding completion.
                    base = 10**9 + (5 * 60 + (1000000 if r >= 4 else 0)) * 10**6
                    start = base + (n - 5) * 10**6
                delay = 18 if r in late else 0
                end = start + (19 if late else 1) * 10**6
                states[r] = dict(
                    event="complete",
                    comm_hash="c",
                    rank=r,
                    world_size=8,
                    op_count=n,
                    start_mono_ns=start + delay * 10**6,
                    mono_ns=end,
                    duration_ns=end - start - delay * 10**6,
                    op="AllReduce",
                    count=512 if change and r == 6 and late else 256,
                    datatype="float32",
                    algorithm="Tree",
                    protocol="LL",
                    reduction_op="sum",
                    channels=[
                        dict(
                            id=0,
                            tree_parent=(r - 1) // 2,
                            send_count=1,
                            recv_count=1,
                            send_rate=0.5,
                            recv_rate=0.5,
                        )
                    ],
                )
            w.add(n, states, 8, hosts)
        w.flush()
        return [x for x in output if x.get("method") == "tree_late_entry_set"]

    def test_same_clock_only(self):
        rows = self.replay([(1, 5), (), (1, 5)])
        self.assertEqual([(x["kind"], x["roots"]) for x in rows], [("detected", []), ("S1", [1, 5])])

    def test_backlog(self):
        # A second operation repeating the same admission offset is not independent.
        rows = self.replay([(1, 5), (1, 5), (1, 5)], queued=True)
        self.assertEqual([x["kind"] for x in rows], ["detected"])

    def test_missing_observer(self):
        for kw in ("unknown", "no_peer", "change"):
            self.assertFalse(self.replay([(1, 5), (), (1, 5)], **{kw: True}))

    def test_different_sources(self):
        rows = self.replay([(1, 5), (), (2, 6)])
        self.assertEqual([x["kind"] for x in rows], ["detected", "detected"])

    def test_healthy(self):
        self.assertFalse(self.replay([()] * 60))
