"""Translate existing node telemetry into conservative, operation-scoped views."""

from __future__ import annotations

from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from functools import lru_cache
from heapq import heapify, heappop, heappush
from ipaddress import ip_address
import math
from statistics import median
import struct

try:
    from .protocol import Site, State, UNKNOWN, View
except ImportError:
    from protocol import Site, State, UNKNOWN, View


MS = 1_000_000
HEADER = struct.Struct("<III4xQQQQ")
RANK = struct.Struct("<I")
MESSAGE_BYTES = struct.Struct("<Q")
MESSAGE_BYTES_AT = 56
OP_NAME_AT = 168
OP_NAME_BYTES = 16
REASON_AT = 232
CHANNEL_COUNT = struct.Struct("<I")
CHANNELS_AT = 296
RING = struct.Struct("<ii3Q24x")
CHANNEL = struct.Struct("<ii6Q")
COMPLETE_HISTORY = 8192
BASELINE_MIN = 10
DEFAULT_WARMUP_STEPS = 6
BASELINE_WINDOW = 24
DWELL_MISMATCH_SAMPLES = 8
# Cross-host pipeline skew can carry into the following queued gradient bucket.
PIPELINE_BOUNDARY_SLOTS = 2
PIPELINE_SKEW_PERCENT = 12
PIPELINE_SKEW_CAP_NS = 420 * MS
PRIMITIVE_DWELL_NS = 120 * MS
PRIMITIVE_FRESH_NS = 260 * MS


@dataclass
class ProgressSample:
    count: int
    since_ns: int
    sampled_ns: int
    arrived_ns: int

    @classmethod
    def update(cls, previous, count, sampled_ns, arrived_ns, freshness_ns=PRIMITIVE_FRESH_NS):
        if type(count) is not int or count < 0 or (previous and sampled_ns <= previous.sampled_ns):
            return previous
        since = sampled_ns
        if previous and previous.count == count and sampled_ns - previous.sampled_ns <= freshness_ns:
            since = previous.since_ns
        return cls(count, since, sampled_ns, arrived_ns)

    def stalled(self, now, dwell_ns=PRIMITIVE_DWELL_NS, freshness_ns=PRIMITIVE_FRESH_NS):
        return (self.count > 0 and self.sampled_ns - self.since_ns >= dwell_ns
                and 0 <= now - self.arrived_ns <= freshness_ns)


@lru_cache(maxsize=4096)
def baseline_limit_ns(history):
    ordered = sorted(history)
    typical = median(ordered)
    mad = median(abs(sample - typical) for sample in ordered)
    p90 = ordered[int(0.9 * (len(ordered) - 1))]
    central_margin = max(30 * MS, 6 * mad, min(typical / 2, 250 * MS))
    # Keep ordinary right-tail variation while a minority of stalled samples
    # cannot dominate the threshold for an otherwise steady operation.
    tail_margin = min(2 * (p90 - typical), 6 * central_margin)
    return math.ceil(typical + max(central_margin, tail_margin))


def host_identity(host):
    try:
        return str(ip_address(host))
    except ValueError:
        return str(host).rstrip(".").lower()


def short_host(host):
    identity = host_identity(host)
    try:
        ip_address(identity)
    except ValueError:
        return identity.split(".", 1)[0]
    return identity


@dataclass(frozen=True)
class Domain:
    ranks: tuple[int, ...]
    period: int
    first: int


class Registry:
    def __init__(self, layout):
        self.hosts = {int(rank): host_identity(host) for rank, host in layout["hosts"].items()}
        self.host_names = set(self.hosts.values())
        aliases = defaultdict(set)
        for host in self.host_names:
            aliases[short_host(host)].add(host)
        self.host_aliases = {short: next(iter(matches)) for short, matches in aliases.items()
                             if len(matches) == 1}
        self.domains = {}
        self.pipeline_boundary_slots = {}
        for name, row in layout["communicators"].items():
            ranks = tuple(row["ranks"])
            if not ranks or len(set(ranks)) != len(ranks) or set(ranks) - self.hosts.keys():
                raise ValueError("invalid path-vector membership")
            period, first = row["period"], row.get("first", 1)
            if period < 1 or first < 1:
                raise ValueError("invalid path-vector step layout")
            comm = int(name, 16)
            self.domains[comm] = Domain(ranks, period, first)
            phases = row.get("phases", ())[:min(period, PIPELINE_BOUNDARY_SLOTS)]
            if len({self.hosts[rank] for rank in ranks}) > 1:
                for slot, phase in enumerate(phases):
                    if tuple(phase[:2]) != ("after_pipeline", "gradient"):
                        break
                    self.pipeline_boundary_slots[comm] = slot + 1
        if not self.domains:
            raise ValueError("empty communication registry")

    def resolve_host(self, name):
        identity = host_identity(name)
        if identity in self.host_names:
            return identity
        alias = short_host(identity)
        match = self.host_aliases.get(alias)
        return match if identity == alias or match == alias else None

    def site(self, comm, op, rank):
        layout = self.domains.get(comm)
        if layout and 0 <= rank < len(layout.ranks) and op >= layout.first:
            return Site(comm, op, layout.ranks[rank])
        return None

    def identity(self, comm, rank):
        layout = self.domains.get(comm)
        if layout and 0 <= rank < len(layout.ranks):
            return comm, layout.ranks[rank]
        return None

    def permits(self, source, target):
        a, b = self.domains.get(source.comm), self.domains.get(target.comm)
        if not a or not b or source.rank not in a.ranks or target.rank not in b.ranks:
            return False
        if source.op < a.first or target.op < b.first:
            return False
        if source.comm == target.comm:
            return source.op == target.op and source != target
        return source.rank == target.rank

    def position(self, site):
        domain = self.domains[site.comm]
        step, slot = divmod(site.op - domain.first, domain.period)
        return step + 1, slot

    def peers(self, site):
        """Order possible inquiry targets without asserting a blocking edge."""
        ranks = self.domains[site.comm].ranks
        index = ranks.index(site.rank)
        return tuple(Site(site.comm, site.op, ranks[(index - distance) % len(ranks)])
                     for distance in range(1, len(ranks)))

    def predecessor(self, site):
        ranks = self.domains[site.comm].ranks
        if len(ranks) < 2:
            return None
        return Site(site.comm, site.op, ranks[ranks.index(site.rank) - 1])

    def phase(self, site):
        _, slot = self.position(site)
        return site.comm, site.rank, slot

    def pipeline_boundary(self, site):
        slots = self.pipeline_boundary_slots.get(site.comm, 0)
        return slots > 0 and self.position(site)[1] < slots


@dataclass
class Active:
    started: int
    progress: int
    probe_eligible: bool = True
    head_since: int | None = None
    edge: Site | None = None
    proof: int = 0
    last_snapshot: int = 0
    sole_peer: Site | None = None
    received: dict = field(default_factory=dict)
    waits: dict = field(default_factory=dict)
    primitive_seen: bool = False
    primitive_sample: ProgressSample | None = None
    primitive_parts: tuple[int, int, dict[int, int]] | None = None
    peak_idle_ns: int | None = None


@dataclass
class RankQueue:
    # An operation's sequence number orders the telemetry, which carries no GPU
    # stream IDs. The queue head is an eligibility hint, not a device timestamp.
    order: list[Site] = field(default_factory=list)
    live: set[Site] = field(default_factory=set)

    def add(self, site):
        self.live.add(site)
        heappush(self.order, site)

    def remove(self, site):
        self.live.remove(site)
        while self.order and self.order[0] not in self.live:
            heappop(self.order)
        if len(self.order) > max(32, 2 * len(self.live)):
            self.order = list(self.live)
            heapify(self.order)


class Board:
    def __init__(self, registry, host, *, probe_ms=30, freshness_ms=150, heartbeat_ms=200,
                 warmup_steps=DEFAULT_WARMUP_STEPS, cold_hang_ms=2000):
        if min(probe_ms, freshness_ms, heartbeat_ms, cold_hang_ms) < 1:
            raise ValueError("path-vector timing must be positive")
        if warmup_steps < 0:
            raise ValueError("path-vector warmup must be nonnegative")
        self.registry = registry
        self.host = host
        self.floor_ns = probe_ms * MS
        self.cold_hang_ns = cold_hang_ms * MS
        self.freshness_ns = freshness_ms * MS
        self.heartbeat_ns = heartbeat_ms * MS
        self.warmup_steps = warmup_steps
        self.enrolled = set()
        self.entered = {}
        self.completed = {}
        self.recent = OrderedDict()
        self.completion_watches = {}
        self.active = {}
        self.rank_queues = {}
        self.completed_heads = {}
        self.local_waits = {}
        self.baseline = defaultdict(lambda: deque(maxlen=BASELINE_WINDOW))
        self.step_anchor = {}
        self.step_periods = defaultdict(lambda: deque(maxlen=BASELINE_WINDOW))
        self.pipeline_skew = {}
        self.dwell_audit = dict(wire_start_matches=0, wire_start_mismatches=0,
                                completions_without_enter=0, mismatch_samples=[])
        self.last_heartbeat = None

    def threshold(self, site):
        step, slot = self.registry.position(site)
        if step <= self.warmup_steps:
            return None
        history = self.baseline.get((site.comm, site.rank, slot), ())
        if len(history) < BASELINE_MIN:
            return None
        skew = 0
        if slot < self.registry.pipeline_boundary_slots.get(site.comm, 0):
            skew = self.pipeline_skew.get((site.comm, site.rank), 0)
        return max(self.floor_ns, baseline_limit_ns(tuple(history)), skew)

    def record_cadence(self, key, step, now):
        previous_step, previous_ns = self.step_anchor.get(key, (0, 0))
        if step <= previous_step or now <= previous_ns:
            return
        self.step_anchor[key] = step, now
        if previous_step and step == previous_step + 1:
            periods = self.step_periods[key]
            periods.append(now - previous_ns)
            if len(periods) >= BASELINE_MIN - 1:
                self.pipeline_skew[key] = min(PIPELINE_SKEW_CAP_NS,
                                              int(median(periods) * PIPELINE_SKEW_PERCENT // 100))

    def probe_since(self, site, state):
        head_since = state.started if state.head_since is None else state.head_since
        return max(head_since, state.progress)

    def observed_edge(self, state, now):
        return state.edge is not None and 0 <= now - state.proof <= self.freshness_ns

    def is_probe_eligible(self, site, state, now):
        return state.probe_eligible and (
            state.head_since is not None or site in self.local_waits or self.observed_edge(state, now)
        )

    def ready_to_probe(self, site, state, now):
        if not self.is_probe_eligible(site, state, now):
            return False
        age = now - self.probe_since(site, state)
        if age < self.floor_ns:
            return False
        limit = self.threshold(site)
        return age >= (self.cold_hang_ns if limit is None else limit)

    def activate_head(self, key, site, preceding_stamp=0):
        state = self.active[site]
        state.head_since = max(state.started, state.head_since or 0, preceding_stamp)
        preceding = self.completed_heads.get(key)
        if preceding is not None and preceding[0] < site.op:
            state.head_since = max(state.head_since, preceding[1])

    def complete_head(self, key, site, now):
        preceding_op, preceding_stamp = self.completed_heads.get(key, (0, 0))
        self.completed_heads[key] = max(site.op, preceding_op), max(now, preceding_stamp)
        queue = self.rank_queues.get(key)
        if queue is not None:
            self.activate_head(key, queue.order[0], now)

    def enter(self, site, now, *, probe_eligible=True):
        key = site.comm, site.rank
        self.enrolled.add(key)
        self.entered[key] = max(self.entered.get(key, 0), site.op)
        if site in self.recent or site in self.active:
            return
        self.active[site] = Active(now, now, probe_eligible,
                                   peak_idle_ns=0 if self.registry.pipeline_boundary(site) else None)
        queue = self.rank_queues.get(key)
        if queue is None:
            queue = self.rank_queues[key] = RankQueue()
        previous = queue.order[0] if queue.order else None
        queue.add(site)
        if queue.order[0] == site:
            if previous is not None:
                # An earlier ENTER arrived after this tentative head.
                self.active[previous].head_since = None
                if self.active[previous].peak_idle_ns is not None:
                    self.active[previous].peak_idle_ns = 0
            self.activate_head(key, site)

    def complete(self, site, now, started):
        active = self.active.pop(site, None)
        self.local_waits.pop(site, None)
        if site in self.recent:
            return
        key = site.comm, site.rank
        self.completed[key] = max(self.completed.get(key, 0), site.op)
        self.recent[site] = now
        if self.completion_watches:
            publish = self.completion_watches.pop(site, None)
            if publish is not None:
                publish(now)
        while len(self.recent) > COMPLETE_HISTORY:
            self.recent.popitem(last=False)
        queue = self.rank_queues.get(key)
        if active is None:
            self.dwell_audit["completions_without_enter"] += 1
            if queue is None or site.op < queue.order[0].op:
                self.complete_head(key, site, now)
            return

        if active.started == started:
            self.dwell_audit["wire_start_matches"] += 1
        else:
            self.dwell_audit["wire_start_mismatches"] += 1
            samples = self.dwell_audit["mismatch_samples"]
            if len(samples) < DWELL_MISMATCH_SAMPLES:
                step, slot = self.registry.position(site)
                samples.append(dict(comm=site.comm, op=site.op, rank=site.rank,
                                    step=step, slot=slot, enter_ns=active.started,
                                    wire_start_ns=started, complete_ns=now))
        was_head = queue.order[0] == site
        queue.remove(site)
        if not queue.live:
            del self.rank_queues[key]
        if not was_head:
            # Overlapping streams and delivery reordering can produce a
            # terminal before this operation ever becomes a visible head.
            return
        self.complete_head(key, site, now)
        dwell = now - self.probe_since(site, active)
        if active.peak_idle_ns is not None:
            # An earlier receive can end the largest normal gap before this bucket completes.
            # Learn that gap as well as the final interval measured by the probe.
            dwell = max(dwell, active.peak_idle_ns)
        step, slot = self.registry.position(site)
        if dwell > 0 and step > self.warmup_steps:
            # The sliding median tolerates isolated outliers while allowing
            # persistent changes after warmup to replace the initial samples.
            self.baseline[site.comm, site.rank, slot].append(dwell)
            if slot == 0 and site.comm in self.registry.pipeline_boundary_slots:
                self.record_cadence(key, step, now)

    def link_local(self, consumer, producer, wait_id, live):
        if consumer is None or not self.registry.permits(consumer, producer) or consumer.comm == producer.comm:
            return
        if live:
            self.local_waits[consumer] = (producer, wait_id)
        elif self.local_waits.get(consumer) == (producer, wait_id):
            del self.local_waits[consumer]

    def view(self, site, now, *, as_peer=False):
        key = site.comm, site.rank
        if key not in self.enrolled:
            return UNKNOWN
        active = self.active.get(site)
        admitted = active is not None or site in self.recent
        if self.last_heartbeat is not None and now - self.last_heartbeat > self.heartbeat_ns:
            return View(State.L2_FREEZE, admitted)
        if site in self.recent:
            return View(State.SENT_HEALTHY, True)
        blocked = self.local_waits.get(site)
        if blocked is not None:
            return View(State.WAITING_ON, admitted, blocked[0])
        if active is not None:
            if self.observed_edge(active, now):
                return View(State.WAITING_ON, True, active.edge)
            # A passive peer supplies entry evidence. Only an origin needs
            # mature queue dwell to initiate an inquiry.
            can_infer = active.probe_eligible if as_peer else self.ready_to_probe(site, active, now)
            if can_infer:
                peer = self.registry.predecessor(site)
                if peer is not None:
                    return View(State.WAITING_ON, True, peer, inferred=True)
            return View(State.UNKNOWN, True)
        if self.completed.get(key, 0) < site.op and self.entered.get(key, 0) < site.op:
            return View(State.L1_LATE)
        return UNKNOWN

    def specific_operation(self, site):
        """Answer about this registered rank/op from the telemetry consumed on its own host."""
        key = site.comm, site.rank
        if key not in self.enrolled or self.registry.hosts.get(site.rank) != self.host:
            return "unknown", False
        if site in self.recent:
            return "completed", False
        active = self.active.get(site)
        if active is not None:
            return "active", active.primitive_seen or bool(active.proof)
        if max(self.entered.get(key, 0), self.completed.get(key, 0)) < site.op:
            return "not_entered", False
        return "unknown", False

    def primitive_plateau(self, site, now):
        state = self.active.get(site)
        return bool(state and state.primitive_parts is None and state.primitive_sample
                    and state.primitive_sample.stalled(now))

    def candidates(self, now):
        # One origin per host and operation. Choose the oldest still-stalled rank.
        groups = {}
        for site, state in self.active.items():
            if not self.ready_to_probe(site, state, now):
                continue
            key = site.comm, site.op
            best = groups.get(key)
            if best is None or (self.probe_since(site, state), site.rank) < (
                self.probe_since(*best), best[0].rank
            ):
                groups[key] = (site, state)
        return groups

    def hint(self, site, now):
        state = self.active.get(site)
        if state is not None and now - state.last_snapshot <= self.freshness_ns:
            return state.sole_peer
        return None

    def ring_wait(self, raw, site, now, count):
        state = self.active.get(site)
        if state is None:
            return
        peers = set()
        for channel, prev, data, _, _ in RING.iter_unpack(raw[CHANNELS_AT:CHANNELS_AT + count * RING.size]):
            before = state.waits.get(channel)
            state.waits[channel] = data
            if before is not None and data > before:
                upstream = self.registry.site(site.comm, site.op, prev)
                if upstream is not None and upstream != site:
                    peers.add(upstream)
        if len(peers) == 1:
            peer, = peers
            # Simultaneous fragments reporting different neighbors are ambiguous.
            if state.proof == now and state.edge != peer:
                state.edge = None
            else:
                state.edge = peer
            state.proof = now
        elif len(peers) > 1:
            state.edge, state.proof = None, now

    def record(self, raw):
        _, version, kind, comm, op, now, started = HEADER.unpack_from(raw)
        if kind in (2, 4, 6) and op >> 63 and raw[99] & 0x20:
            # PP endpoint ordinals have their own namespace and pairing.
            return
        rank, = RANK.unpack_from(raw, 72)
        key = self.registry.identity(comm, rank)
        if key is None:
            return False
        if self.registry.hosts[key[1]] != self.host:
            return
        if kind == 1:
            self.enrolled.add(key)
            return
        if kind in (8, 11):
            self.enrolled.discard(key)
            self.entered.pop(key, None)
            self.completed.pop(key, None)
            self.completed_heads.pop(key, None)
            self.step_anchor.pop(key, None)
            self.step_periods.pop(key, None)
            self.pipeline_skew.pop(key, None)
            queue = self.rank_queues.pop(key, None)
            if queue is not None:
                for site in queue.live:
                    del self.active[site]
                    if self.completion_watches:
                        self.completion_watches.pop(site, None)
            for consumer, (producer, _) in list(self.local_waits.items()):
                if key in ((consumer.comm, consumer.rank), (producer.comm, producer.rank)):
                    del self.local_waits[consumer]
            return
        site = self.registry.site(comm, op, rank)
        if site is None:
            return
        if kind == 2:
            message_bytes, = MESSAGE_BYTES.unpack_from(raw, MESSAGE_BYTES_AT)
            op_name = raw[OP_NAME_AT:OP_NAME_AT + OP_NAME_BYTES].split(b"\0", 1)[0].lower()
            barrier = message_bytes <= 4 and op_name == b"allreduce"
            self.enter(site, now, probe_eligible=not barrier)
        elif kind == 4:
            # Only the first physical fragment updates the per-operation state.
            reserved, = CHANNEL_COUNT.unpack_from(raw, 12)
            if version == 1 or (reserved >> 8) & 0xff == 0:
                self.complete(site, now, started)
        elif kind == 7:
            reserved, = CHANNEL_COUNT.unpack_from(raw, 12)
            if (reserved & 0xff) == 3:
                count, = CHANNEL_COUNT.unpack_from(raw, 100)
                self.ring_wait(raw, site, now, count)
        elif kind == 3:
            state = self.active.get(site)
            if state is None:
                return
            count, = CHANNEL_COUNT.unpack_from(raw, 100)
            state.last_snapshot = now
            domain = self.registry.domains[site.comm]
            message_bytes, = MESSAGE_BYTES.unpack_from(raw, MESSAGE_BYTES_AT)
            if (len(domain.ranks) == 2 and message_bytes > 4
                    and raw[184:200].split(b"\0", 1)[0].lower() == b"ring"):
                peer = domain.ranks[1] if site.rank == domain.ranks[0] else domain.ranks[0]
                state.sole_peer = Site(site.comm, site.op, peer)
            receive_advanced = False
            primitive_count = 0
            for cid, _, sent, received, *_ in CHANNEL.iter_unpack(raw[CHANNELS_AT:CHANNELS_AT + count * CHANNEL.size]):
                if sent or received:
                    state.primitive_seen = True
                primitive_count += sent + received
                if received > state.received.get(cid, 0):
                    receive_advanced = True
                state.received[cid] = received
            if version == 2:
                part, total = raw[13], raw[14]
                if not 2 <= total <= 4 or part >= total or not 1 <= count <= 32:
                    return
                pending = state.primitive_parts
                parts = pending[2] if pending and pending[:2] == (now, total) else {}
                parts[part] = primitive_count
                state.primitive_parts = (now, total, parts) if len(parts) < total else None
                primitive_count = sum(parts.values()) if len(parts) == total else None
            if primitive_count is not None:
                state.primitive_sample = ProgressSample.update(state.primitive_sample, primitive_count, now, now)
            if receive_advanced:
                if state.peak_idle_ns is not None and state.head_since is not None:
                    state.peak_idle_ns = max(state.peak_idle_ns, now - self.probe_since(site, state))
                state.progress = now
                state.edge = None
        elif kind == 9:
            # A transparent binding already knows the consumer. It is historical
            # metadata for the coordinator and cannot establish a live local wait.
            if raw[REASON_AT:REASON_AT+12] == b'transparent_':
                return
            reserved, = CHANNEL_COUNT.unpack_from(raw, 12)
            producer_op, producer_rank, wait_id = struct.unpack_from("<QQQ", raw, 48)
            producer = self.registry.site(started, producer_op, producer_rank)
            if producer is not None:
                self.link_local(site, producer, wait_id, reserved == 1)
