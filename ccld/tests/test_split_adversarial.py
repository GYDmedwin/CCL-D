"""Split phase admission and service. Adversarial synthetic Ring episodes."""

from dataclasses import replace
import unittest
from copy import deepcopy

from ccld.tests.test_mixed_episode import CFG, MS, HOSTS, group
from ccld.analyzer.ccld_analyze import SlowWindows
from ccld.analyzer.phase_reference import paired_peak, split_review, reconcile
from ccld.analyzer.ring_roles import RoleRun
from ccld.analyzer.admission import release_anchor


class Bounds:
    def __init__(self, shift=0, error=0, unavailable=False):
        self.shift = shift
        self.error = error
        self.unavailable = unavailable

    def offset(self, host, start, end):
        if host == "a":
            return (0, 0)
        if self.unavailable:
            return None
        t = -(1_000_000 + self.shift + self.error) * MS
        return t, t


def senders(states, src=6):
    return (states[(src - 1) % len(states)]["channels"][0], states[(src + 1) % len(states)]["channels"][0])


def episode(
    change=None,
    *,
    shift=0,
    error=0,
    unavailable=False,
    delay=10,
    service=10,
    sender=6,
    repeats=2,
    ops=range(7, 13),
    dynamic=True,
    warm_sender=None,
    history_change=None,
    warm_change=None,
):
    cfg = replace(CFG, repeats=repeats)
    rows = []
    watch = SlowWindows("a", cfg, rows.append)
    votes = RoleRun()
    refs = []
    history = []
    clocks = Bounds(shift, error, unavailable)
    previous = None
    for op in [*range(1, 7), *ops]:
        start = op * 40
        warm = op < 7
        states, samples = group(
            op,
            start,
            start + (4 if warm else delay + service),
            delay=0 if warm else delay,
            sender=warm_sender if warm else sender,
            shift=shift,
            stagger=shift,
        )
        if warm:
            if warm_change:
                warm_change(op, states)
            refs.append(release_anchor(op, states, HOSTS))
            history.append((op, paired_peak(states)))
        else:
            # A host-local witness sees Data Wait before rank 1 enters.
            if delay:
                s = states[2]
                s["channels"][0]["first_data_wait_observed_mono_ns"] = s["start_mono_ns"] + MS
            for e in states.values():
                cut = e["mono_ns"] - min(2, service / 2) * MS
                e["channels"][0].update(
                    wait_cut_age_ns=int(cut) - e["start_mono_ns"],
                    wait_cut_data=1,
                    wait_cut_credit=1,
                    wait_cut_send_pending=True,
                    wait_cut_recv_pending=True,
                )
            if change:
                change(op, states, samples)
        if dynamic:
            watch.add(op, states, len(HOSTS), HOSTS, samples, clocks)
        elif not warm:
            bounds = tuple(history[-3:])
            if history_change:
                bounds = history_change(op, bounds)
            verdict = split_review(
                votes, op, states, HOSTS, previous, tuple(refs[-3:]), samples, clocks, cfg, bounds
            )
            if verdict:
                rows.append(verdict)
        previous = {r: (e["start_mono_ns"], e["mono_ns"]) for r, e in states.items()}
    if dynamic:
        watch.flush()
    return rows


def mixed(rows):
    return [r for r in rows if r.get("method") == "ring_split_phases"]


class TestSplitAdversarial(unittest.TestCase):
    def test_cross_host_translation_and_rank_iteration_order(self):
        def reorder(op, states, samples):
            pairs = list(states.items())
            states.clear()
            states.update(pairs[::-1])

        for shift in (0, 10**6, -900_000):
            with self.subTest(shift=shift):
                rows = mixed(episode(reorder, shift=shift))
                self.assertEqual([r["op_count"] for r in rows], [9, 10, 11, 12])
                for r in rows:
                    self.assertEqual(
                        (r["kind"], r["compute_roots"], r["communication_roots"]), ("S3", [1], [6])
                    )
                    self.assertGreater(r["service_lower_ms"], r["service_reference_upper_ms"])
                    self.assertGreater(r["entry_gap_lower_ms"], r["admission_limit_ms"])
                    self.assertGreater(r["paired_tail_spins"], 4 * r["competing_spins_bound"])
                self.assertEqual(
                    [r["op_count"] for r in mixed(episode(reorder, shift=shift, repeats=5))], [11, 12]
                )

    def test_distinct_operations_and_monotone_progress(self):
        self.assertFalse(mixed(episode(dynamic=False, ops=[7, 7, 8, 8, 10, 11, 13, 14])))
        self.assertFalse(mixed(episode(dynamic=False, ops=[7, 9, 8, 10, 12, 11, 13])))
        rows = mixed(episode(dynamic=False, ops=[7, 9, 10, 11]))
        self.assertEqual([r["op_count"] for r in rows], [11])
        self.assertEqual(rows[0]["supporting_ops"], [9, 10, 11])

    def test_pure_delay_service_and_deferred_wait_publication(self):
        for delay, service, sender in ((18, 4, None), (18, 4, 6), (18, 10, None), (0, 24, 6), (10, 10, 1)):
            with self.subTest(delay=delay, service=service, sender=sender):
                self.assertFalse(mixed(episode(delay=delay, service=service, sender=sender)))
                self.assertFalse(mixed(episode(dynamic=False, delay=delay, service=service, sender=sender)))

        def no_live_credit(op, states, samples):
            senders(states)[0]["wait_cut_send_pending"] = False

        def no_live_data(op, states, samples):
            senders(states)[1]["wait_cut_recv_pending"] = False

        def spent_before_cut(op, states, samples):
            p, q = senders(states)
            p["wait_cut_credit"] = p["wait_credit_spins"] - 1
            q["wait_cut_data"] = q["wait_data_spins"] - 1

        for mutate in (no_live_credit, no_live_data, spent_before_cut):
            self.assertFalse(mixed(episode(mutate, dynamic=False)), mutate.__name__)

    def test_fixed_transport_asymmetry_is_not_a_second_fault(self):
        # Health and delayed calls have exactly the same per-edge totals.
        # A modest change of the polling delay cannot create a second root.
        for dynamic in (True, False):
            with self.subTest(dynamic=dynamic):
                rows = episode(delay=18, service=5, sender=6, warm_sender=6, dynamic=dynamic)
                self.assertFalse([r for r in rows if r["kind"] == "S3"])
                self.assertTrue(
                    mixed(episode(delay=18, service=5, sender=6, warm_sender=None, dynamic=dynamic))
                )

    def test_discard_missing_or_misaligned_histories(self):
        for mutate in (
            lambda op, h: (),
            lambda op, h: h[1:],
            lambda op, h: tuple(reversed(h)),
            lambda op, h: h[:2] + ((op, h[-1][1]),),
        ):
            self.assertFalse(mixed(episode(dynamic=False, history_change=mutate)))

    def test_two_channels_with_disjoint_pressure(self):
        def unpaired(op, states, samples):
            for r, e in states.items():
                ch = e["channels"][0]
                other = dict(ch, id=1)
                e.update(n_channels=2, channels=[ch, other])
                if r == 5:
                    ch["wait_credit_spins"] = 3
                if r == 7:
                    other["wait_data_spins"] = 3

        self.assertFalse(mixed(episode(unpaired, dynamic=False)))

    def test_snapshot_order_and_replay(self):
        def mutate(op, states, snapshots, reversed_order=False):
            for r, e in states.items():
                ch = e["channels"][0]
                for k in tuple(ch):
                    if k.startswith("wait_cut_"):
                        ch.pop(k)
                snapshots[r] = []
                for i in (1, 2):
                    stamp = e["mono_ns"] - (3 - i) * MS
                    snap = dict(
                        e,
                        event="snapshot",
                        mono_ns=stamp,
                        duration_ns=stamp - e["start_mono_ns"],
                        channels=[
                            dict(ch, send_count=i, recv_count=i, wait_data_spins=i, wait_credit_spins=i)
                        ],
                    )
                    snapshots[r].append(snap)
                if reversed_order:
                    snapshots[r].reverse()

        self.assertTrue(mixed(episode(mutate, dynamic=False)))

        def reversed_batch(op, states, samples):
            mutate(op, states, samples, True)

        def duplicate(op, states, samples):
            mutate(op, states, samples)
            samples[7][1] = deepcopy(samples[7][0])

        self.assertFalse(mixed(episode(reversed_batch, dynamic=False)))
        self.assertFalse(mixed(episode(duplicate, dynamic=False)))

    def test_one_cycle_per_channel_on_both_sides(self):
        def disconnect(op, states, samples=None):
            # Reciprocal local pairs still hold on two disjoint four-rank cycles.
            for r, e in states.items():
                block = (r // 4) * 4
                e["channels"][0].update(ring_next=block + (r + 1) % 4, ring_prev=block + (r - 1) % 4)

        self.assertFalse(mixed(episode(disconnect, dynamic=False)))
        history, _ = group(3, 15, 19)
        disconnect(3, history)
        self.assertIsNone(paired_peak(history))
        self.assertFalse(mixed(episode(dynamic=True, warm_change=disconnect)))

    def test_different_historical_ring_or_work_is_incomparable(self):
        # The collective signature and channel number are unchanged. Every
        # send is still paired with a receive. This reference cannot support
        # an attribution about a different edge or a different amount of work.
        def reverse(op, states):
            for e in states.values():
                ch = e["channels"][0]
                ch["ring_prev"], ch["ring_next"] = ch["ring_next"], ch["ring_prev"]

        def more_work(op, states):
            for e in states.values():
                e["channels"][0].update(send_count=24, recv_count=24)

        def missing_work(op, states):
            states[5]["channels"][0]["send_count"] -= 1

        for mutate in (reverse, more_work, missing_work):
            for dynamic in (True, False):
                with self.subTest(history=mutate.__name__, dynamic=dynamic):
                    self.assertFalse(mixed(episode(dynamic=dynamic, warm_change=mutate)))

    def test_broken_confirmation_sequence(self):
        def discard_every_other(op, states, samples):
            if op % 2:
                states[2]["channels"][0].pop("first_data_wait_observed_mono_ns")

        self.assertFalse(mixed(episode(discard_every_other, dynamic=False)))
        self.assertFalse(mixed(episode(discard_every_other)))

    def test_clock_and_coverage_conflicts(self):
        self.assertFalse(mixed(episode(error=20)))
        self.assertFalse(mixed(episode(unavailable=True)))

        def poison(kind):
            def mutate(op, states, samples):
                p, q = senders(states)
                if kind == "topology":
                    p["ring_next"] = 2
                if kind == "work":
                    p["send_count"] -= 1
                if kind == "cut":
                    q.pop("wait_cut_age_ns")
                if kind == "future":
                    p["wait_cut_age_ns"] = states[5]["duration_ns"]
                if kind == "premature":
                    q["wait_cut_age_ns"] = states[1]["start_mono_ns"] - states[0]["start_mono_ns"] - 1
                if kind == "lost":
                    states[4]["_phase_capacity_lost"] = True
                if kind in ("completion_only", "plan_completion_only"):
                    states[7]["coverage"] = kind
                if kind == "truncated":
                    states[7]["channels"] = []
                if kind == "wrong_rank":
                    states[7]["rank"] = 6
                if kind == "wrong_op":
                    states[7]["op_count"] -= 1
                if kind == "conflict":
                    states[4]["_terminal_conflict"] = True
                if kind == "no_admission":
                    states[2]["channels"][0].pop("first_data_wait_observed_mono_ns")
                if kind == "competing_edge":
                    # A missing prefix cannot turn a large competitor into a zero.
                    a, b = senders(states, 4)
                    a["wait_credit_spins"] = 31
                    b["wait_data_spins"] = 31
                    for k in tuple(a):
                        if k.startswith("wait_cut_"):
                            a.pop(k)
                if kind == "same_input":
                    states[1]["start_mono_ns"] -= 9 * MS
                    states[1]["duration_ns"] += 9 * MS

            return mutate

        for kind in (
            "topology",
            "work",
            "cut",
            "future",
            "premature",
            "lost",
            "conflict",
            "no_admission",
            "competing_edge",
            "same_input",
            "completion_only",
            "plan_completion_only",
            "truncated",
            "wrong_rank",
            "wrong_op",
        ):
            with self.subTest(kind=kind):
                self.assertFalse(mixed(episode(poison(kind), dynamic=False)))

    def test_reconciliation_never_clobbers_an_existing_role(self):
        split = mixed(episode())[0]
        row = dict(
            comm_hash=split["comm_hash"],
            op_count=split["op_count"],
            kind="undetermined",
            compute_candidates=[1],
            communication_candidates=[6],
        )
        self.assertIs(reconcile(row, split), split)
        for extra in (
            dict(kind="S1"),
            dict(kind="S2"),
            dict(kind="S3"),
            dict(op_count=split["op_count"] - 1),
            dict(comm_hash="other"),
            dict(communication_roots=[7]),
            dict(compute_roots=[2]),
            dict(communication_candidates=[5]),
            dict(compute_candidates=[3]),
        ):
            x = dict(row, **extra)
            self.assertIs(reconcile(x, split), x)
