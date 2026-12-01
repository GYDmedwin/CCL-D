import asyncio
from contextlib import suppress
import secrets
import sys
from types import SimpleNamespace
import unittest

if sys.version_info < (3, 10):
    raise unittest.SkipTest("compact scope requires Python 3.10")

from ccld.analyzer.scope.fast_scope import FastScopeStream
from ccld.analyzer.scope.live_clocks import HeartbeatClocks, IndexedHeartbeatClocks
from ccld.analyzer.scope.native_scope import load_native, select_stream
from ccld.analyzer.scope.scope_stream import Layout
from ccld.analyzer.scope.thresholds import HIGH, MID
from ccld.tools.compact_codec import Encoder, decode
from ccld.tools.compact_transport import DETAIL, exchange
from ccld.tools.live_transport import NodeBuffer, PullConnection, pull, serve_pull
from ccld.tools.node_heartbeat import WakeupHeartbeat, sample_clock

from test_live_pull import event


class Clocks:
    def offset(self, host, start, end):
        return 0, 0

    def bracket(self, host, onset):
        return dict(jitter_ns=0, agent_cpu_ns=0)

    def report(self):
        return {}


def exercise(stream_type, local=False):
    effects = {7: (35, (0, 1)), 9: (35, (0, 1)), 10: (35, (0, 1)),
               11: (35, (0, 1)), 12: (35, (0, 1)), 14: (85, (0,)),
               16: (85, (0, 2))}
    stream = stream_type(Clocks(), 1, 21, lambda row: None)
    if local:
        effects = {step: (35, (0, 1, 2, 3)) for step in (7, 9, 10, 11)}
        layouts = {str(rank): Layout((rank, rank + 1), 2) for rank in range(0, 8, 2)}
        hosts = {rank: "a" if rank < 4 else "b" for rank in range(8)}
    else:
        layouts = {"a": Layout((0, 1, 2, 3), 2)}
        hosts = {0: "a", 1: "a", 2: "b", 3: "b"}
    stream.configure(layouts, hosts)
    for step in range(1, 23):
        base = step * 120_000_000
        # A collective-only duration increase has no identified host to persist.
        delay, late = effects.get(step, (35 if 18 <= step <= 20 else 0, ()))
        begin = base + 10_000_000
        for name, layout in layouts.items():
            initial = [(base, base + 2_000_000)] * len(layout.ranks)
            following = [(begin + (delay * 1_000_000 if rank in late else 0),
                          begin + (delay + 2) * 1_000_000) for rank in layout.ranks]
            if local and layout.ranks[0] >= 4:
                following = [(begin, begin + 2_000_000)] * 2
            stream.receive_spans(name, step * 2 - 1, initial, ("allgather",))
            stream.receive_spans(name, step * 2, following, ("allgather",))
        stream.advance()
    result = stream.report()
    for decision in result["decisions"]:
        for field in ("detected_mono_ns", "decided_mono_ns", "detection_since_crossing_ms",
                      "attribution_after_detection_ms", "decision_since_first_crossing_ms"):
            del decision[field]
    return result


class ScopePolicyTests(unittest.TestCase):
    def test_indexed_clocks_match_reference_at_interval_boundaries(self):
        reference, indexed = HeartbeatClocks(), IndexedHeartbeatClocks()
        origin = 1_000_000_000_000_000
        for i in range(50):
            sample = SimpleNamespace(host="host", epoch=b"e", agent_ns=origin + 100_000_000 * i,
                                     lower_ns=-8_000_000 + 20_003 * i, upper_ns=-5_000_000 + 17_000 * i)
            reference.add("endpoint", sample)
            indexed.add("endpoint", sample)
        for offset in range(-3_000_000_000, 8_000_000_000, 77_777_777):
            start = origin + offset
            for span in (-300_011_000, 0, 237_037_123, 4_100_000_000):
                self.assertEqual(indexed.offset("host", start, start + span),
                                 reference.offset("host", start, start + span))
        indexed.address_hosts["127.0.0.1"] = "host"
        self.assertEqual(indexed.offset("127.0.0.1", origin, origin),
                         reference.offset("host", origin, origin))

    def test_long_step_margin_keeps_substep_events_visible(self):
        self.assertEqual(HIGH.margin(2_900_000_000), 150_000_000)
        self.assertEqual(MID.margin(2_900_000_000), 75_000_000)
        self.assertEqual(HIGH.margin(360_000_000), 72_000_000)

    def test_two_tiers_and_affected_hosts(self):
        result = exercise(FastScopeStream)
        alerts = {row["step"]: row for row in result["decisions"]}
        self.assertEqual(set(alerts), {11, 14, 16})
        self.assertEqual(alerts[11]["trigger"], "sustained_degradation")
        self.assertEqual(alerts[11]["first_step"], 9)
        self.assertEqual(alerts[11]["affected_hosts"], ["a"])
        self.assertEqual(alerts[14]["trigger"], "immediate_spike")
        self.assertEqual(alerts[14]["unique_root"], 0)
        self.assertEqual(alerts[16]["affected_hosts"], ["a", "b"])
        self.assertEqual([r["rank"] for r in alerts[16]["affected_ranks_by_host"]["b"]], [2])
        self.assertIsNone(alerts[16]["unique_root"])
        self.assertTrue({18, 19, 20} <= {row["step"] for row in result["shadow"]})

    def test_native_matches_python(self):
        try:
            library = load_native()
        except OSError:
            self.skipTest("native scorer is not built")
        for local in (False, True):
            python = exercise(FastScopeStream, local=local)
            native = exercise(select_stream("native", library._name), local=local)
            for field in ("stages", "counts", "decisions", "shadow"):
                self.assertEqual(native[field], python[field], field)

    def test_disjoint_local_gaps_can_establish_host_scope(self):
        result = exercise(FastScopeStream, local=True)
        row, = result["decisions"]
        self.assertEqual((row["first_step"], row["step"]), (9, 11))
        self.assertEqual((row["tier"], row["affected_hosts"]), ("L1", ["a"]))
        self.assertEqual(row["roots"], (0, 1, 2, 3))
        self.assertIsNone(row["unique_root"])


class ScopeProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_compact_raw_and_authenticated_heartbeat_share_agent(self):
        try:
            encoder = Encoder()
        except OSError:
            self.skipTest("compact encoder is not built")
        token = secrets.token_bytes(32)
        buffer = NodeBuffer(8, compress=False)
        buffer.compact_encoder = encoder
        buffer.heartbeat = WakeupHeartbeat(100)
        raw = event(4, 0, 1, 10_000, 500)
        buffer.records[0], buffer.end = raw, 1
        host = "127.0.0.1"
        server = await asyncio.start_server(lambda r, w: serve_pull(r, w, buffer, token), host, 0)
        port = server.sockets[0].getsockname()[1]
        connection = PullConnection(host, port)
        try:
            with buffer.heartbeat:
                clock = await sample_clock(host, port, token, 1, connection=connection)
                self.assertEqual(clock.epoch, buffer.epoch)
                compact = await exchange(host, port, token, 0, connection=connection)
                counts, groups = decode(compact.body, compact.consumed)
                self.assertEqual(counts, {"complete": 1})
                self.assertEqual(groups[0][1], [(0, 9500, 10000, 0)])
                evidence = await exchange(host, port, token, 0, DETAIL, keys=[(42, 1)],
                                          connection=connection)
                self.assertEqual(evidence.body, raw)
                legacy = await pull(host, port, token, 0, 1, connection=connection)
                self.assertEqual(legacy.count, 1)
                for _ in range(12):
                    clock = await sample_clock(host, port, token, 1, connection=connection)
                    if clock.wakeups:
                        break
                    await asyncio.sleep(.025)
                self.assertGreaterEqual(len(clock.wakeups), 1)
                self.assertEqual(clock.wakeups[0].period_ns, 100_000_000)
                with self.assertRaises(asyncio.IncompleteReadError):
                    await sample_clock(host, port, secrets.token_bytes(32), 1)
        finally:
            with suppress(OSError):
                await connection.close()
            server.close()
            await server.wait_closed()
