"""Classify retained slow evidence using communicator membership and node clocks."""

from dataclasses import dataclass
from itertools import combinations


WAKEUP_JITTER_LIMIT_NS = 200_000_000


@dataclass(frozen=True)
class Domain:
    communicator: str
    ranks: frozenset[int]
    hosts: frozenset[str]

    def family(self, signature):
        return len(self.ranks), len(self.hosts), signature


@dataclass(frozen=True)
class Hit:
    communicator: str
    crossing: tuple[int, int]
    end_lower_ns: int
    signature: tuple = ()


@dataclass(frozen=True)
class Witness:
    kind: str
    host: str
    ranks: tuple[int, ...]
    source: str


@dataclass(frozen=True)
class Incident:
    onset: tuple[int, int]
    domains: tuple[str, ...]
    scope: str
    suspects: tuple[str, ...]
    families: tuple[tuple, ...]
    hits: frozenset[Hit] = frozenset()


def scope_catalog(membership, rank_hosts):
    return {
        comm: Domain(comm, frozenset(ranks), frozenset(rank_hosts[rank] for rank in ranks))
        for comm, ranks in membership.items()
    }


def bound_incident(catalog, hits):
    """Corroborate distinct cross-host rank sets whose slow intervals overlap."""
    cross = {comm: group for comm, group in catalog.items() if len(group.hosts) >= 2}
    train_hosts = {host for group in catalog.values() for host in group.hosts}
    usable = [h for h in hits if h.crossing[0] <= h.crossing[1] < h.end_lower_ns]
    if cross:
        usable = [h for h in usable if h.communicator in cross]
        if len({group.ranks for group in cross.values()}) > 1:
            involved = set()
            for a, b in combinations(usable, 2):
                if (cross[a.communicator].ranks.isdisjoint(cross[b.communicator].ranks)
                        and max(a.crossing[1], b.crossing[1]) < min(a.end_lower_ns, b.end_lower_ns)):
                    involved.update((a, b))
            usable = list(involved)
        scope = "Inter-Host"
    else:
        if len(train_hosts) != 1:
            return None
        scope = "Intra-Host"
    if not usable:
        return None

    comms = tuple(sorted({h.communicator for h in usable}))
    hosts = tuple(sorted({host for c in comms for host in catalog[c].hosts}))
    family = {catalog[h.communicator].family(h.signature) for h in usable}
    onset = tuple(min(h.crossing[i] for h in usable) for i in (0, 1))
    return Incident(onset, comms, scope, hosts, tuple(sorted(family, key=repr)), frozenset(usable))


def classify(incident, witnesses, jitter_ns, telemetry_source):
    """Give priority to qualified rank evidence, then a unique timed heartbeat."""
    accepted = {(w.kind, w.host, w.ranks) for w in witnesses if w.host in incident.suspects}
    state = {
        host: ("Unknown" if jitter_ns.get(host) is None else
               "Delayed" if jitter_ns[host] > WAKEUP_JITTER_LIMIT_NS else "Healthy")
        for host in incident.suspects
    }
    detail = dict(scope=incident.scope, domains=incident.domains, domain_count=len(incident.domains),
                  suspect_hosts=incident.suspects, domain_families=incident.families,
                  onset_ns=incident.onset, host_os=state, jitter_ns=jitter_ns,
                  heartbeat_source=telemetry_source)
    if len(accepted) == 1:
        (kind, host, ranks), = accepted
        sources = sorted({w.source for w in witnesses if (w.kind, w.host, w.ranks)==(kind, host, ranks)})
        return dict(**detail, tier="L1", kind=kind, host=host, roots=ranks, sources=sources)

    delayed = [host for host, status in state.items() if status == "Delayed"]
    if not accepted and len(delayed) == 1 and "Unknown" not in state.values():
        return dict(**detail, tier="L2", kind="Host-OS-Freeze", host=delayed[0], roots=(),
                    causal_confirmation=False)
    symmetric = incident.scope == "Inter-Host" and set(state.values()) == {"Healthy"}
    action = (("Inspect interconnect", "Enable Stage-2 directional probes")
              if incident.scope == "Inter-Host" else ("Inspect local collective timing",))
    return dict(**detail, tier="L3", kind="In-Comm-Symmetric-Slow" if symmetric else "In-Comm-Slow",
                host=None, roots=(), conflicting_l1=len(accepted)>1, diagnostic_actions=action)
