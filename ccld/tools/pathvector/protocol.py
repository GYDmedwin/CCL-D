"""Bounded, evidence-driven path tracing for the node-agent control plane."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import IntEnum
import struct
import zlib


WIRE = struct.Struct("!QQIIIBBH")
QUERY = 128
ENTERED = 1
INFERRED = 2
MAX_HOPS = 32
assert WIRE.size == 32


@dataclass(frozen=True, order=True)
class Site:
    comm: int
    op: int
    rank: int


class State(IntEnum):
    UNKNOWN = 0
    L1_LATE = 1
    L2_FREEZE = 2
    WAITING_ON = 3
    SENT_HEALTHY = 4


@dataclass(frozen=True)
class View:
    state: State
    entered: bool = False
    upstream: Site | None = None
    inferred: bool = False

    def __post_init__(self):
        if (self.state == State.WAITING_ON) != (self.upstream is not None):
            raise ValueError("only a waiting view has an upstream site")
        if self.state == State.SENT_HEALTHY and not self.entered:
            raise ValueError("a send witness requires entry")
        if self.inferred and (self.state != State.WAITING_ON or not self.entered):
            raise ValueError("a logical upstream requires entry")


UNKNOWN = View(State.UNKNOWN)


@dataclass(frozen=True)
class Request:
    target: Site
    asker: int
    nonce: int
    hops: int

    def pack(self):
        return WIRE.pack(self.target.comm, self.target.op, self.asker, self.target.rank,
                         self.nonce, QUERY, 0, self.hops)

    @classmethod
    def unpack(cls, payload):
        comm, op, asker, subject, nonce, kind, flags, hops = WIRE.unpack(payload)
        if kind != QUERY or flags or not 1 <= hops <= MAX_HOPS or not op:
            raise ValueError("invalid path request")
        return cls(Site(comm, op, subject), asker, nonce, hops)


def pack_reply(request, view):
    target = request.target
    ref = view.upstream or target
    flags = (ENTERED if view.entered else 0) | (INFERRED if view.inferred else 0)
    return WIRE.pack(ref.comm, ref.op, target.rank, ref.rank, request.nonce, view.state, flags, request.hops)


def unpack_reply(request, payload):
    comm, op, sender, rank, nonce, kind, flags, hops = WIRE.unpack(payload)
    if (sender != request.target.rank or nonce != request.nonce or flags & ~(ENTERED | INFERRED)
            or hops != request.hops):
        raise ValueError("path reply did not match its request")
    state = State(kind)
    ref = Site(comm, op, rank)
    if not op or (state != State.WAITING_ON and ref != request.target):
        raise ValueError("path reply has an invalid operation")
    return View(state, bool(flags & ENTERED), ref if state == State.WAITING_ON else None,
                inferred=bool(flags & INFERRED))


COHORT_QUERY = 129
COHORT_HEADER = struct.Struct("!II")  # echoed nonce and number of one-byte states
EXPLICIT_EDGE = struct.Struct("!QQI")
COHORT_ENTERED = 8
COHORT_INFERRED = 16


@dataclass(frozen=True)
class Cohort:
    ranks: tuple
    predecessors: tuple
    fingerprint: int


def domain_cohorts(domain, hosts):
    # A different registration order changes the inferred predecessor. Bind the
    # cohort request to both member order and predecessor before decoding it.
    grouped = defaultdict(list)
    for index, rank in enumerate(domain.ranks):
        grouped[hosts[rank]].append((rank, domain.ranks[index - 1]))
    result = {}
    for host, pairs in grouped.items():
        ranks, predecessors = zip(*pairs)
        digest = zlib.crc32(b"".join(struct.pack("!II", *pair) for pair in pairs))
        result[host] = Cohort(ranks, predecessors, digest)
    return result


def cohort_request(comm, op, cohort, nonce):
    return WIRE.pack(comm, op, cohort.fingerprint, len(cohort.ranks), nonce, COHORT_QUERY, 0, 1)


def cohort_reply(nonce, views):
    codes = bytearray()
    edges = bytearray()
    for view in views:
        code = int(view.state)
        if view.entered:
            code |= COHORT_ENTERED
        if view.inferred:
            code |= COHORT_INFERRED
        codes.append(code)
        if view.upstream is not None and not view.inferred:
            site = view.upstream
            edges.extend(EXPLICIT_EDGE.pack(site.comm, site.op, site.rank))
    return COHORT_HEADER.pack(nonce, len(codes)) + codes + edges


def decode_cohort(comm, op, cohort, codes, edges):
    result = []
    links = EXPLICIT_EDGE.iter_unpack(edges)
    for predecessor, code in zip(cohort.predecessors, codes, strict=True):
        if code & ~(7 | COHORT_ENTERED | COHORT_INFERRED):
            raise ValueError("unknown cohort state flags")
        state = State(code & 7)
        inferred = bool(code & COHORT_INFERRED)
        upstream = None
        if state == State.WAITING_ON:
            if inferred:
                upstream = Site(comm, op, predecessor)
            else:
                upstream = Site(*next(links))
                if not upstream.op:
                    raise ValueError("invalid explicit cohort wait")
        result.append(View(state, bool(code & COHORT_ENTERED), upstream, inferred))
    return tuple(result)


class PeerUnreachable(Exception):
    """A registered node agent did not answer within the transport budget."""


@dataclass(frozen=True)
class Finding:
    kind: str
    path: tuple[Site, ...]
    root: Site | None = None
    edge: tuple[Site, Site] | None = None
    cycle: tuple[Site, ...] = ()
    basis: str | None = None

    @property
    def identity(self):
        cycle = self.cycle
        if cycle:
            start = cycle.index(min(cycle))
            cycle = cycle[start:] + cycle[:start]
        return self.kind, self.root, self.edge, cycle, self.basis


def registered_ring(origin, upstream, replies, members):
    """Check a full logical cycle using the replies the caller has already gathered."""
    remaining = set(members)
    if origin.rank not in remaining:
        return None
    remaining.remove(origin.rank)
    path = [origin]
    while upstream != origin:
        if upstream.comm != origin.comm or upstream.op != origin.op or upstream.rank not in remaining:
            return None
        view = replies.get(upstream, UNKNOWN)
        if view.state != State.WAITING_ON or not view.entered:
            return None
        remaining.remove(upstream.rank)
        path.append(upstream)
        upstream = view.upstream
    if remaining or len(path) < 2:
        return None
    cycle = tuple(path)
    return Finding("L3-Symmetric", cycle, cycle=cycle, basis="registered_active_ring")


async def trace(origin, upstream, lookup, permits, *, entered=True, max_hops=16,
                first_inferred=False, cycle_members=()):
    """Follow validated edges. The originating agent retains the path vector."""
    if not 1 <= max_hops <= MAX_HOPS:
        raise ValueError("invalid hop budget")
    path = [origin]
    positions = {origin: 0}
    admitted = [entered]
    inferred = [first_inferred]
    for budget in range(max_hops, 0, -1):
        downstream = path[-1]
        if not permits(downstream, upstream):
            return None
        if upstream in positions:
            start = positions[upstream]
            cycle = tuple(path[start:])
            if not all(admitted[start:]):
                return None
            basis = None
            if any(inferred[start:]):
                if (not all(site.comm == origin.comm and site.op == origin.op for site in cycle)
                        or {site.rank for site in cycle} != set(cycle_members)):
                    return None
                basis = "registered_active_ring"
            return Finding("L3-Symmetric", tuple(path), cycle=cycle, basis=basis)
        positions[upstream] = len(path)
        path.append(upstream)
        try:
            view = await lookup(upstream, downstream, budget)
        except PeerUnreachable:
            return Finding("L2-Dead", tuple(path), root=upstream)
        if view.state == State.WAITING_ON:
            admitted.append(view.entered)
            inferred.append(view.inferred)
            upstream = view.upstream
            continue
        if view.state == State.L1_LATE:
            return Finding("L1-Late", tuple(path), root=upstream)
        if view.state == State.L2_FREEZE:
            return Finding("L2-Freeze", tuple(path), root=upstream)
        if view.state == State.SENT_HEALTHY and not inferred[-1] and upstream.comm == downstream.comm:
            return Finding("L3-Edge", tuple(path), edge=(upstream, downstream))
        return None
    # TTL bounds cascades even on acyclic paths. It does not establish a fault.
    return None


class Incident:
    """Promote an unchanged, re-observed diagnosis once the hang dwell elapses."""

    def __init__(self):
        self.finding = None
        self.severity = None

    def observe(self, value, age_ns, hang_ns, late=()):
        if value is None:
            self.finding = None
            self.severity = None
            return None
        identity = value.identity, frozenset(late) if value.kind == "L1-Late" else None
        if self.finding != identity:
            self.finding = identity
            self.severity = "Slow"
            return self.severity
        if self.severity == "Slow" and age_ns >= hang_ns:
            self.severity = "Hang"
            return self.severity
        return None
