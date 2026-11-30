"""Private Ring slow-window policy for the fixed Qwen3 1F1B experiment."""

from collections import defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import socket
import time


WINDOW_CAP = 64
CALIBRATION_START = 7
CALIBRATION_STEPS = 8
MIN_CALIBRATION_SAMPLES = 6
ENTRY_RELATIVE_MARGIN = 0.25
ENTRY_ABSOLUTE_MARGIN_NS = 20_000_000


def significant_entry(gap_ns, baseline_ns):
    margin = max(ENTRY_ABSOLUTE_MARGIN_NS, baseline_ns * ENTRY_RELATIVE_MARGIN)
    return gap_ns > baseline_ns + margin


@dataclass(frozen=True)
class Candidate:
    op: int
    states: dict
    members: list
    base_ms: float
    source: str
    spread_ns: int
    peak_ns: int
    entry: dict

    @property
    def score(self):
        return self.spread_ns, self.peak_ns, -self.op


class SignatureWindow:
    def __init__(self):
        self.pending = {}
        self.overflow_peak = None
        self.overflow_count = 0
        self.positive_windows = 0
        self.calibration = defaultdict(list)

    def record(self, key, candidate):
        if key in self.pending:
            if candidate.score > self.pending[key].score:
                self.pending[key] = candidate
        elif len(self.pending) < WINDOW_CAP:
            self.pending[key] = candidate
        else:
            self.overflow_count += 1
            if self.overflow_peak is None or candidate.score > self.overflow_peak.score:
                self.overflow_peak = candidate

    def drain(self):
        rows = list(self.pending.values())
        if self.overflow_peak is not None:
            rows.append(self.overflow_peak)
        overflow = self.overflow_count
        self.pending.clear()
        self.overflow_peak = None
        self.overflow_count = 0
        if rows:
            self.positive_windows += 1
        return sorted(rows, key=lambda item: item.op), overflow


def publish_registry(directory, rank, stage, dp_period):
    """Read the agent's existing peer registration once, after warmup."""
    from ccld.tools.wait_observation import request

    path = os.environ["NCCL_CCLD_NODE_SOCKET"]
    with request({"command": "groups"}, path) as response:
        groups = response["groups"]
    if not groups:
        raise RuntimeError("no communicator registry entries after 3D warmup")
    row = dict(global_rank=rank, host=socket.gethostname().split(".")[0],
               tp_period=293 if stage == 0 else 301, dp_period=dp_period, groups=groups)
    target = directory / f"registry-{rank}.json"
    pending = target.with_suffix(".tmp")
    pending.write_text(json.dumps(row) + "\n")
    pending.replace(target)


class Registry:
    def __init__(self, path, world):
        self.path = path
        self.world = world
        self.members = {}
        self.periods = {}
        self.next_read = 0.0
        self.ready = False

    def refresh(self):
        if self.ready or time.monotonic() < self.next_read:
            return
        self.next_read = time.monotonic() + 0.5
        paths = sorted(self.path.glob("registry-*.json"))
        if len(paths) != self.world:
            return
        groups = defaultdict(dict)
        rows = [json.loads(path.read_text()) for path in paths]
        if {row["global_rank"] for row in rows} != set(range(self.world)):
            raise ValueError("invalid global rank registry")
        for row in rows:
            rank = row["global_rank"]
            for comm, local, size in row["groups"]:
                if local in groups[comm]:
                    raise ValueError(f"duplicate communicator rank in {comm}")
                groups[comm][local] = dict(global_rank=rank, host=row["host"],
                                           size=size, tp_period=row["tp_period"],
                                           dp_period=row["dp_period"])
        for comm, members in groups.items():
            sizes = {row["size"] for row in members.values()}
            if sizes != {len(members)} or set(members) != set(range(len(members))):
                continue
            self.members[comm] = members
            ranks = sorted(row["global_rank"] for row in members.values())
            same_host = len({row["host"] for row in members.values()}) == 1
            if len(ranks) == 2 and same_host and ranks[0] % 2 == 0 and ranks[1] == ranks[0] + 1:
                self.periods[comm] = members[0]["tp_period"]
            elif len(ranks) == self.world // 4 and all(rank % 4 == ranks[0] % 4 for rank in ranks):
                self.periods[comm] = members[0]["dp_period"]
        self.ready = True


class RingWindowTrial:
    def __init__(self, cfg, comm, registry):
        self.cfg = cfg
        self.comm = comm
        self.registry = registry

    def consider(self, profile, op, states, members, base_ms, source, hosts):
        self.registry.refresh()
        if not self.registry.ready:
            return
        period = self.registry.periods.get(self.comm)
        step, slot = divmod(op - 1, period) if period else (op - 1, 0)
        step += 1
        trial = getattr(profile, "retained_ring", None)
        if trial is None:
            trial = profile.retained_ring = SignatureWindow()

        starts = [states[rank].get("start_mono_ns") for rank in members]
        observed_hosts = {hosts.get(rank) for rank in members} if hosts else set()
        gap = None
        if period and len(observed_hosts) == 1 and None not in observed_hosts and all(
                type(start) is int for start in starts):
            gap = max(starts) - min(starts)

        durations = [states[rank]["duration_ns"] for rank in members]
        peak = max(durations)
        peak_ms = peak / 1e6
        excess_ms = peak_ms - base_ms
        spread = peak - min(durations)
        entry = {}
        if period:
            if step < CALIBRATION_START + CALIBRATION_STEPS:
                if step >= CALIBRATION_START:
                    trial.calibration[slot].append((peak, gap))
                return
            samples = trial.calibration.get(slot, ())
            if len(samples) < MIN_CALIBRATION_SAMPLES:
                return
            peak_baseline = max(steady_peak for steady_peak, _ in samples)
            if peak <= peak_baseline + max(1_000_000, 0.25 * peak_baseline):
                return
            entry["phase_peak_baseline_ms"] = peak_baseline / 1e6

        if excess_ms / base_ms <= self.cfg.slow_threshold:
            return
        if gap is not None and spread / (excess_ms * 1e6) > self.cfg.beta:
            gaps = [steady_gap for _, steady_gap in samples if steady_gap is not None]
            if len(gaps) < MIN_CALIBRATION_SAMPLES:
                return
            baseline = max(gaps)
            latest = max(starts)
            shortest = min(durations)
            if not significant_entry(gap, baseline) or not any(
                    start == latest and duration == shortest
                    for start, duration in zip(starts, durations)):
                return
            entry.update(entry_gap_ms=gap / 1e6, entry_baseline_ms=baseline / 1e6,
                         entry_check="same_host_signature_and_step_slot")

        entry["training_step"] = step if period else None
        trial.record(step, Candidate(op, states, members, base_ms, source, spread, peak, entry))

    def decisions(self, profiles, window, hosts):
        from ccld.analyzer.ccld_analyze import PROFILE_FIELDS, result_common, slow_decision

        self.registry.refresh()
        layout = self.registry.members.get(self.comm, {})
        for key, profile in sorted(profiles.items()):
            trial = getattr(profile, "retained_ring", None)
            if trial is None:
                continue
            retained, overflow = trial.drain()
            if overflow:
                item = result_common(self.comm, None, "slow_candidate_coverage")
                item.update(window=window, kind="candidate_limit", roots=[], overflow=overflow,
                            policy="retained_ring_trial",
                            operation_profile=dict(zip(PROFILE_FIELDS, key)))
                yield key, "ring", {}, item
            for candidate in retained:
                repeats = defaultdict(int, ring=trial.positive_windows - 1)
                item = slow_decision(self.comm, candidate.op, candidate.states, "ring", window,
                                     candidate.members, None, candidate.base_ms, candidate.source,
                                     repeats, self.cfg)
                if item is None:
                    raise ValueError("retained candidate failed the configured slowdown threshold")
                locations = [dict(comm_rank=rank, global_rank=layout.get(rank, {}).get("global_rank"),
                                  host=hosts.get(rank)) for rank in item["roots"]]
                item.update(candidate.entry, root_locations=locations, policy="retained_ring_trial",
                            operation_profile=dict(zip(PROFILE_FIELDS, key)))
                yield key, "ring", candidate.states, item


def install(directory, world=16):
    """Attach the experiment to a private analyzer copy with the Ring hook."""
    from ccld.analyzer import live

    registry = Registry(directory, world)
    original = live.SlowWindow

    class RetainedSlowWindow(original):
        def __init__(self, comm, cfg, emit):
            super().__init__(comm, cfg, emit)
            self.ring_trial = RingWindowTrial(cfg, comm, registry)

        def decisions(self):
            for key, label, states, item in super().decisions():
                yield key, label, states, dict(item, policy="release")
            yield from self.ring_trial.decisions(self.profiles, self.window, self.step_audit_hosts)

    live.SlowWindow = RetainedSlowWindow


if __name__ == "__main__":
    from observe_step_alerts import main

    install(Path(os.environ["CCLD_SLOW_TRIAL_REGISTRY_DIR"]))
    main()
