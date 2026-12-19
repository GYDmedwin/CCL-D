"""Dense admission regression. Truth is kept outside of analyzer inputs."""

import unittest
from ccld.analyzer.ccld_analyze import Config, analyze
from ccld.analyzer.live import LiveAnalysis
from ccld.tools.pathvector.passive_decision import decide

RANKS = range(8)


def event(rank, name="entered", comm="world", op=1, small=()):
    e = dict(
        comm_hash=comm,
        op_count=op,
        event=name,
        world_size=8,
        rank=rank,
        host="same",
        op="AllReduce",
        datatype="float32",
        mono_ns=1_000_000_000 * op,
        count=65536 if rank in small else 262144,
        bytes=262144 if rank in small else 1048576,
    )
    if name in ("snapshot", "complete"):
        e.update(
            algorithm="Ring",
            protocol="Simple",
            start_mono_ns=e["mono_ns"],
            duration_ns=181_000_000_000,
            mono_ns=e["mono_ns"] + 181_000_000_000,
        )
    return e


def init(comm="world"):
    return [event(r, "comm_init", comm, 0) for r in RANKS]


def views(rows, cfg=Config()):
    yield analyze(rows, cfg)
    decisions = []
    observer = LiveAnalysis(cfg, decisions.append)
    for row in rows:
        observer.add(row)
    observer.evaluate()
    observer.evaluate()
    yield decisions


class DenseParity(unittest.TestCase):
    def test_complete_api_proof_does_not_wait_for_progress_or_watchdog(self):
        for mode in ("entered", "snapshot", "mixed"):
            rows = init() + [
                event(
                    r,
                    (
                        "snapshot"
                        if mode == "mixed" and r != 1
                        else "entered" if mode == "mixed" else mode
                    ),
                    small=(1,),
                )
                for r in RANKS
            ]
            for result in views(rows):
                self.assertEqual([(i["kind"], i["roots"]) for i in result], [("H2", [1])])
                self.assertEqual(result[0]["evidence_scope"], "api_signature")

    def test_wait_for_transport_and_emit_once(self):
        reports = []
        live = LiveAnalysis(Config(), reports.append)
        for e in init() + [event(r, small=(1,)) for r in RANKS]:
            live.add(e)
        live.evaluate(False)
        self.assertFalse(reports)
        live.evaluate()
        for r in RANKS:
            live.add(event(r, "complete", small=(1,)))
        live.evaluate()
        self.assertEqual([(i["kind"], i["roots"]) for i in reports], [("H2", [1])])

    def test_absence_in_second_group_is_not_proof_of_seven_failures(self):
        for skip in (1, 5):
            peers = [r for r in RANKS if r != skip]
            rows = init() + init("consumer") + [event(r, "snapshot") for r in peers]
            rows += [dict(event(skip, "snapshot", "consumer"), op="AllGather")]
            for result in views(rows, Config(hang_s=180)):
                self.assertEqual(
                    [(i["comm_hash"], i["roots"]) for i in result if i.get("roots")],
                    [("world", [skip])],
                )
                (other,) = [i for i in result if i["comm_hash"] == "consumer"]
                self.assertEqual((other["kind"], other["missing_ranks"]), ("undetermined", peers))

    def test_partial_snapshots_ambiguous_counts_and_healthy_are_not_roots(self):
        for rows in (
            [event(r, "snapshot", small=(1,)) for r in RANKS if r not in (0, 3)],
            [event(r, small=range(4)) for r in RANKS],
            [event(r) for r in RANKS],
        ):
            for result in views(init() + rows, Config(hang_s=180)):
                self.assertFalse([row for row in result if row["roots"]])

    def test_multiple_absences_keep_explicit_wait_edges(self):
        output = []
        live = LiveAnalysis(Config(hang_s=180), output.append)
        for row in (
            init()
            + init("child")
            + [event(r, "snapshot") for r in RANKS if r != 1]
            + [event(1, "snapshot", "child")]
        ):
            live.add(row)
        live.add(
            dict(
                event(2, "wait_observation", "child"),
                active=True,
                producer_comm="world",
                producer_op=1,
                producer_rank=2,
                wait_id=4,
            )
        )
        live.evaluate()
        (edge,) = [r for r in output if r["kind"] == "witnessed_wait"]
        self.assertEqual(edge["upstream_candidates"], [{"comm_hash": "world", "op_count": 1}])
        self.assertEqual(edge["unresolved_ranks"], [0, 3, 4, 5, 6, 7])


class PassiveParity(unittest.IsolatedAsyncioTestCase):
    async def test_same_evidence_no_group_root(self):
        async def lookup(comm, op, r):
            return ("active" if r == 1 else "not_entered", False)

        result = await decide(11, 1, RANKS, None, lookup)
        self.assertEqual(result["ranks"], [])
        self.assertEqual(result["evidence"]["missing_ranks"], [0, 2, 3, 4, 5, 6, 7])


class BatchedDecode(unittest.TestCase):
    def test_keep_required_entry_in_same_pull(self):
        from ccld.analyzer import parallel
        from ccld.tools.decode_async_wait import Event

        for i, op in enumerate((b"Broadcast", b"Reduce", b"AllReduce", b"Send", b"Recv")):
            pair = []
            for kind in (2, 4):
                e = Event()
                e.magic, e.version, e.type = 0x444C4343, 1, kind
                e.hash, e.seq, e.rank, e.nranks = 11, 9, 0, 8
                e.op, e.datatype, e.count, e.bytes = op, b"float32", 1024, 4096
                e.nowNs = 10 if kind == 2 else 20
                e.startNs = 10 if kind == 4 else 0
                if i <= 1:
                    e.reason, e.reserved = b"completion_only", 1
                elif i == 2 and kind == 4:
                    e.reason, e.reserved = b"plan_completion", 0xFFFFFFFF
                elif i >= 3:
                    e.mode, e.seq, e.frameBytes, e.frameChannels, e.startNs = (
                        1 << 29,
                        (1 << 63) + 1,
                        2,
                        1,
                        10,
                    )
                pair.append(bytes(e))
            parallel._start_decoder()
            rows, folded = parallel._decode_coalesced(b"".join(pair), [0, 1])
            self.assertEqual([(i, r["event"]) for i, r in rows], [(0, "entered"), (1, "complete")])
            self.assertFalse(folded)


class DeviceEvidence(unittest.TestCase):
    def test_zero_progress_is_distinct_from_proven_two_rank_stall(self):
        for counts, wanted in [((0, 0), []), ((0, 16), []), ((2, 16), [0]), ((0, 16, 8, 10), [0])]:
            records = [
                dict(
                    event(r, "snapshot"),
                    world_size=len(counts),
                    channels=[dict(id=0, send_count=value, recv_count=0)],
                )
                for r, value in enumerate(counts)
            ]
            registrations = [dict(event(r, "comm_init", op=0), world_size=len(counts)) for r in range(len(counts))]
            early = [dict(e, mono_ns=e['mono_ns'] - 10**9, duration_ns=e['duration_ns'] - 10**9)
                     for e in records]
            for output in views(registrations + early + records, Config(hang_s=1)):
                (row,) = output
                self.assertEqual(row["roots"], wanted)
                self.assertEqual(row["kind"], "H3" if wanted else "undetermined")

    def test_s2_complete_operations_must_agree_across_windows(self):
        from ccld.analyzer.ring_wait import UniformRingRun

        def states(sender):
            return {
                r: dict(duration_ns=10_000_000, wait_probe=True,
                        channels=[dict(id=0, ring_prev=(r-1) % 8, ring_next=(r+1) % 8,
                                       send_count=10, recv_count=10, wait_data_spins=1,
                                       wait_credit_spins=100 if (r+1) % 8 == sender else 1)])
                for r in RANKS
            }
        cfg = Config(repeats=2)
        pending = dict(kind='detected', roots=[], detections=2)
        for windows, ranks, expected in [
            ([0, 0, 1], [5, 5, 5], [5]),
            ([0, 0, 0], [5, 5, 5], []),
            ([0, 0, 2], [5, 5, 5], []),
            ([0, 0, 1], [5, 4, 5], []),
            ([0, 0, 1], [5, None, 5], []),
        ]:
            run = UniformRingRun()
            for op, (w, rank) in enumerate(zip(windows, ranks)):
                run.add(states(rank), op, w, 1., cfg)
            self.assertEqual(run.refine(pending, 2, w, 2)['roots'], expected)
            self.assertFalse(run.refine(pending, 2, w, 3)['roots'])
            self.assertFalse(run.refine(pending, 2, w + 1, 2)['roots'])
            self.assertFalse(run.refine(dict(pending, detections=1), 2, w, 2)['roots'])

    def test_report_only_confirms_supported_ring_components(self):
        from ccld.analyzer.ccld_analyze import finalize_ring_roots

        for kind, compute, communication in [
            ('S1', [2], []), ('S2', [], [5]), ('S3', [2], [5]),
            ('detected', [], []), ('undetermined', [], []),
        ]:
            item = dict(kind=kind, compute_roots=[2], communication_roots=[5])
            finalize_ring_roots(item)
            self.assertEqual((item['compute_roots'], item['communication_roots']), (compute, communication))
            if not compute:
                self.assertEqual(item['compute_candidates'], [2])
            if not communication:
                self.assertEqual(item['communication_candidates'], [5])

    def test_ring_recovery_needs_its_own_repeated_entrant(self):
        from collections import Counter
        from ccld.analyzer.ccld_analyze import slow_decision

        counts = Counter()
        def sample(op, late):
            states = {
                r: dict(event(r, 'complete', op=op), duration_ns=500_000 if r == late else 10_000_000,
                        channels=[dict(id=0, send_rate=.1 if r == 5 else 1., recv_rate=1.)])
                for r in RANKS
            }
            item = slow_decision('world', op, states, 'ring', op, list(RANKS), None,
                                 1, 'dynamic', counts, Config(repeats=2))
            return item['kind'], item['roots'], item['detections']

        self.assertEqual(sample(1, None), ('detected', [], 1))
        self.assertEqual(sample(2, None), ('S2', [5], 2))
        self.assertEqual(sample(3, 7), ('detected', [], 1))
        self.assertEqual(sample(4, 2), ('detected', [], 1))
        self.assertEqual(sample(5, 2), ('S1', [2], 2))
        self.assertEqual(sample(6, None), ('detected', [], 1))
        self.assertEqual(sample(7, 2), ('detected', [], 1))

    def test_short_tail_after_late_progress_is_insufficient_for_s2(self):
        from ccld.analyzer.ccld_analyze import slow_decision
        from collections import Counter

        for first, expected in [(1199, []), (10, [0])]:
            members = [0, 1]
            states = {
                r: dict(
                    event(r, "complete"),
                    world_size=2,
                    duration_ns=1200_000_000,
                    start_mono_ns=0,
                    mono_ns=1200_000_000,
                    channels=[dict(id=0, send_rate=0.5 if r == 0 else 1.0, recv_rate=1.0)],
                )
                for r in members
            }
            states[0]["first_progress_observed_mono_ns"] = first * 1_000_000
            result = slow_decision(
                "c", 1, states, "ring", 1, members, None, 60, "dynamic", Counter(), Config(repeats=1)
            )
            self.assertEqual(result["roots"], expected)
            self.assertEqual(result["kind"], "S2" if expected else "undetermined")


class OverlappingWait(unittest.TestCase):
    def records(self, control='', bursts=1):
        rows = [dict(event(r, 'comm_init', op=0), world_size=2) for r in range(2)]
        for op in range(1, 3 + 2 * bursts):
            slow = op > 2
            for rank in range(2):
                t = (op * 10 if not slow else (op - 1) // 2 * 300 + (op - 1) % 2) * 1000000
                duration = 100_000_000 if slow else 1_000_000
                def record(kind, elapsed, count):
                    return dict(event(rank, kind, op=op), world_size=2, start_mono_ns=t,
                                mono_ns=t + elapsed, duration_ns=elapsed, n_channels=1,
                                wait_probe=control == 'directional',
                                channels=[dict(id=0, send_count=count, recv_count=count,
                                               send_rate=.5, recv_rate=.5)])
                if slow and not (control == 'incomplete' and rank == 1):
                    rows.append(record('snapshot', 80_000_000, int(control == 'progress')))
                final = record('complete', duration, 2)
                if control == 'witness':
                    final['first_progress_observed_mono_ns'] = t + 100
                rows.append(final)
        return rows

    def test_quiet_overlap_keeps_evidence_and_separates_repetitions(self):
        cfg = Config(window_s=.1, baseline_scope='signature', baseline_rounds=2,
                     repeats=2, flush_last_window=True)
        for control in ('', 'progress', 'incomplete', 'directional', 'witness'):
            rows = self.records(control)
            for r in range(2):
                rows.append(dict(event(r, 'comm_end', op=4), world_size=2))
            for reports in views(rows, cfg):
                self.assertTrue(reports)
                observation = reports[0]
                self.assertEqual(observation['kind'], 'detected' if control else 'overlapping_wait')
                if not control:
                    self.assertEqual(observation['category'], 'observation')
                    self.assertGreater(observation['common_prefix_ms'], 50)
                    self.assertEqual(observation['roots'], [])
        result = analyze(self.records(bursts=2), cfg)
        self.assertEqual([r['category'] for r in result], ['observation', 'slow'])
        self.assertEqual(result[-1]['kind'], 'undetermined')
        self.assertEqual(result[-1]['roots'], [])

    def test_isolated_queued_sample_does_not_prime_a_later_s2(self):
        cfg = Config(window_s=.1, baseline_scope='signature', baseline_rounds=2,
                     repeats=2, flush_last_window=True)
        rows = self.records() + [r for r in self.records('progress', 2) if r['op_count'] > 4]
        self.assertEqual([(r['kind'], r['detections']) for r in analyze(rows, cfg)],
                         [('overlapping_wait', 1), ('detected', 1)])


class SameRankRing(unittest.TestCase):
    def test_post_entry_requires_both_cuts_and_multiple_windows(self):
        from ccld.analyzer.ring_wait import common_rank_vote, CommonRankWait
        from types import SimpleNamespace

        def sample(r, when, value):
            c = dict(id=0, ring_next=(r+1)%8, ring_prev=(r-1)%8,
                     wait_data_spins=1, wait_credit_spins=value if r == 0 else 1)
            return dict(wait_probe=True, start_mono_ns=30_000_000 if r == 1 else 0,
                        mono_ns=when*1000000, channels=[c])
        hosts = {r:'a' for r in RANKS}
        done = {r:sample(r, 75, 200) for r in RANKS}
        snaps = {r:[sample(r, 32, 10), sample(r, 35, 20)] for r in RANKS}

        def vote(clocks=None):
            return common_rank_vote(done, snaps, hosts, clocks, 1, .2)
        self.assertEqual(vote(), 1)
        hosts[4] = 'b'
        self.assertIsNone(vote())
        self.assertIsNone(vote(SimpleNamespace(offset=lambda *args:(-30000000,30000000))))
        self.assertEqual(vote(SimpleNamespace(offset=lambda *args:(-1000,1000))), 1)
        hosts[4] = 'a'
        snaps[0][1] = sample(0, 35, 200)
        self.assertIsNone(vote())
        snaps[0][1] = sample(0, 32, 10)
        self.assertIsNone(vote())
        item = dict(kind='undetermined', roots=[], detections=3)
        state = CommonRankWait()
        for n in (1, 2):
            self.assertIs(state.refine(item, 1, n, n, 2), item)
        result = state.refine(item, 1, 3, 3, 2)
        self.assertEqual((result['kind'], result['roots']), ('S3', [1]))
        self.assertEqual(result['compute_roots'], result['communication_roots'])
        self.assertIs(state.refine(item, 1, 10, 10, 2), item)
