"""Group downstream late-entry evidence with an observed, still-relevant upstream operation."""

from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
import json


def clock_bounds(stamp, host, rows, now):
    """Use only calibration exchanges already completed when the observer received this notice."""
    lo = hi = None
    samples = rows.get(host)
    if samples is None:
        # Agent and clock publishers can report a short name and a FQDN. Resolve
        # only unambiguous aliases; two distinct FQDNs may share a short name.
        name = host.lower().rstrip(".")
        choices = [key for key in rows if key.lower().rstrip(".") == name
                   or (key.lower().split(".")[0] == name or name.split(".")[0] == key.lower())]
        samples = rows[choices[0]] if len(choices) == 1 else ()
    for clock, lower, upper in reversed(samples):
        if clock < stamp - 2_000_000_000:
            break
        age = abs(stamp - clock)
        if age > 2_000_000_000 or lower > upper or clock + upper > now:
            continue
        drift = (age + 999) // 1000
        lo = lower - drift if lo is None else max(lo, lower - drift)
        hi = upper + drift if hi is None else min(hi, upper + drift)
    if lo is not None and lo <= hi:
        return stamp + lo, stamp + hi
    return None


@dataclass
class Observation:
    host: str
    start: int
    end: int
    start_bounds: tuple | None
    end_bounds: tuple | None


@dataclass
class Witness:
    event: dict
    members: set
    late: set
    observations: dict = field(default_factory=dict)


def connected(parent, child, gap_ns):
    """The entire late cohort must lie on the upstream operation (or the observed frozen host)."""
    if parent.event["comm"] == child.event["comm"] or not child.late or not child.late <= parent.members:
        return False
    reverse_possible = bool(parent.late and parent.late <= child.members)
    for a in parent.observations.values():
        for b in child.observations.values():
            if a.host == b.host:
                left, end_left = (a.start, a.start), (a.end, a.end)
                right, end_right = (b.start, b.start), (b.end, b.end)
            else:
                left, end_left = a.start_bounds, a.end_bounds
                right, end_right = b.start_bounds, b.end_bounds
                if None in (left, end_left, right, end_right):
                    continue
            # When starts cannot be ordered within clock uncertainty, require a one-way dependency.
            # Endpoints must still overlap, allowing a bounded hand-off after the last upstream witness.
            if (left[0] <= right[1] and (left[1] < right[0] or not reverse_possible)
                    and right[1] <= end_left[0] + gap_ns and left[1] <= end_right[0]):
                return True
    return False


class CascadeStep:
    def __init__(self):
        self.nodes = {}
        self.parents = {}
        self.roots = {}

    def refresh(self, key, gap_ns):
        updated = self.nodes[key]
        for other, node in self.nodes.items():
            if other == key:
                continue
            for source, target, left, right in ((other, key, node, updated), (key, other, updated, node)):
                parents = self.parents.setdefault(target, set())
                if connected(left, right, gap_ns):
                    parents.add(source)
                else:
                    parents.discard(source)

        # Propagate only from a unique source. Cycles and converging independent incidents
        # keep their own primary. Neither can absorb an unrelated incident further downstream.
        previous = self.roots
        children = defaultdict(list)
        pending = {node: len(self.parents.get(node, ())) for node in self.nodes}
        for child, parents in self.parents.items():
            for parent in parents:
                children[parent].append(child)
        frontier = deque(node for node, count in pending.items() if count == 0)
        roots = {}
        while frontier:
            node = frontier.popleft()
            candidates = {roots[p] for p in self.parents.get(node, ())}
            if not candidates:
                roots[node] = node
            elif len(candidates) == 1:
                roots[node] = candidates.pop()
            else:
                roots[node] = None
            for child in children[node]:
                pending[child] -= 1
                if pending[child] == 0:
                    frontier.append(child)
        self.roots = {node: roots.get(node) or node for node in self.nodes}
        return {node: self.roots[node] for node in previous if previous[node] != self.roots[node]}


class CascadeIndex:
    def __init__(self, layout=None, clock_rows=None, *, gap_ms=100, steps=8):
        if gap_ms < 0 or steps < 1:
            raise ValueError("invalid cascade history")
        self.clock_rows = {} if clock_rows is None else clock_rows
        self.steps = OrderedDict()
        self.capacity = steps
        self.gap_ns = int(gap_ms * 1_000_000)
        self.register(layout or {})

    def register(self, layout):
        self.domains = {int(comm, 16): set(group["ranks"]) for comm, group in layout.get("communicators", {}).items()}
        self.hosts = {int(rank): host.lower().rstrip(".") for rank, host in layout.get("hosts", {}).items()}

    def observe(self, notice, now):
        if notice["phase"] != "localization":
            return notice
        comm, op = notice["comm"], notice["op"]
        scope, target = notice["scope"], notice["target"]
        key = json.dumps((comm, op, scope, target), separators=(",", ":"))
        out = dict(notice, evidence_id=key, primary_id=key, presentation="primary")
        start, end = notice.get("stalled_ns"), notice["detected_ns"]
        if comm not in self.domains or start is None or start > end:
            return out
        members = self.domains[comm]
        late = set()
        if scope == "observed_late_ranks" and tuple(target[:2]) == (comm, op):
            late = set(target[2])
            if not late or not late <= members or notice["reporting_rank"] in late:
                return out
        elif scope == "host_heartbeat":
            members = {rank for rank in members if self.hosts.get(rank) == target.lower().rstrip(".")}
        else:
            return out
        step = notice["step"]
        history = self.steps.setdefault(step, CascadeStep())
        self.steps.move_to_end(step)
        if len(self.steps) > self.capacity:
            self.steps.popitem(last=False)
        node = history.nodes.setdefault(key, Witness(notice, members, late))
        host = notice["node"]
        old = node.observations.get(host)
        if old is not None:
            start, end = min(start, old.start), max(end, old.end)
        node.observations[host] = Observation(host, start, end, clock_bounds(start, host, self.clock_rows, now),
                                             clock_bounds(end, host, self.clock_rows, now))
        changes = history.refresh(key, self.gap_ns)
        primary = history.roots[key]
        out["primary_id"] = primary
        if primary != key:
            out.update(phase="propagation", presentation="detail")
        if changes:
            # An observer cannot retract an earlier delivery. The delta updates existing evidence
            # identities, including a child restored to primary when a second source is found.
            out["reassign"] = changes
        children = {child: root for child, root in changes.items() if child != root}
        if primary != key:
            children[key] = primary
        if children:
            out["propagated_symptoms"] = [
                dict(evidence_id=child, primary_id=root, step=step,
                     scope=history.nodes[child].event["scope"], target=history.nodes[child].event["target"])
                for child, root in sorted(children.items())
            ]
        return out
