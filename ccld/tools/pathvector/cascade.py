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
    completed: bool = False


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
    # A single-rank phase measured for this operation stays visible even when
    # another group's membership and time interval could also explain late entry.
    if (len(child.late) == 1 and child.event.get("evidence_source") == "CCL-D passive handoff"
            and child.event["scope"] in {"compute_input_pending", "host_pre_enqueue_late"}):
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


RANK_SCOPES = {"observed_late_ranks", "host_pre_enqueue_late",
               "compute_input_pending", "gpu_start_not_observed"}
OPERATION_SCOPES = RANK_SCOPES | {"in_collective_stall"}


def delivered_primary_evidence(notices):
    """Apply subscriber revisions and retain each surviving root's original arrival."""
    first, parents = {}, {}
    for notice in notices:
        identity = notice.get("evidence_id")
        if identity is not None and notice.get("phase") != "evidence_update":
            first.setdefault(identity, notice)
            parents[identity] = notice.get("primary_id", identity)
        parents.update(notice.get("reassign", {}))
    return [notice for identity, notice in first.items() if parents[identity] == identity]


class CascadeGraph:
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

        previous = self.roots
        self.resolve()
        return {node: self.roots[node] for node in previous if previous[node] != self.roots[node]}

    def remove(self, expired):
        for node in expired:
            del self.nodes[node]
            self.parents.pop(node, None)
        for parents in self.parents.values():
            parents.difference_update(expired)
        self.resolve()

    def resolve(self):
        # Propagate only from a unique source. Cycles and converging independent incidents
        # keep their own primary. Neither can absorb an unrelated incident further downstream.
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


class CascadeIndex:
    def __init__(self, layout=None, clock_rows=None, *, gap_ms=100, steps=8):
        if gap_ms < 0 or steps < 1:
            raise ValueError("invalid cascade history")
        self.clock_rows = {} if clock_rows is None else clock_rows
        self.graph = CascadeGraph()
        self.by_step = defaultdict(set)
        self.completions = OrderedDict()
        self.latest_step = None
        self.capacity = steps
        self.gap_ns = int(gap_ms * 1_000_000)
        self.register(layout or {})

    def register(self, layout):
        self.domains = {int(comm, 16): set(group["ranks"]) for comm, group in layout.get("communicators", {}).items()}
        self.hosts = {int(rank): host.lower().rstrip(".") for rank, host in layout.get("hosts", {}).items()}

    def complete(self, event, now):
        """Extend an already observed operation using its own reporter's terminal timestamp."""
        reporter = event["node"], event["reporting_rank"]
        operation = event["comm"], event["op"]
        # The passive reply may arrive after this reporter has completed. Keep
        # recent closures for that exact key so the original interval is usable.
        key = (*operation, reporter)
        completed = self.completions.setdefault(key, event["completed_ns"])
        self.completions.move_to_end(key)
        if len(self.completions) > 1024:
            self.completions.popitem(last=False)
        matched = False
        for witness in self.graph.nodes.values():
            prior = witness.event
            if (prior["scope"] not in OPERATION_SCOPES
                    or (prior["comm"], prior["op"]) != operation):
                continue
            span = witness.observations.get(reporter)
            if span is None or span.completed or completed < span.end:
                continue
            span.end = completed
            span.end_bounds = clock_bounds(span.end, span.host, self.clock_rows, now)
            span.completed = True
            matched = True
        # Future notices can use the longer observed interval; already delivered answers stand.
        return matched

    def observe(self, notice, now):
        if notice.get("scope") == "gpu_start_not_observed" and notice.get("evidence_source") == "PyTorch Flight Recorder":
            identity = json.dumps((notice["comm"], notice["op"], notice["scope"], notice["evidence_source"]),
                                  separators=(",", ":"))
            return dict(notice, evidence_id=identity, primary_id=identity,
                        presentation="primary" if notice["status"] == "initial" else "update")
        if notice["phase"] != "localization":
            return notice
        comm, op = notice["comm"], notice["op"]
        scope, target = notice["scope"], notice["target"]
        key = json.dumps((comm, op, scope, target), separators=(",", ":"))
        out = dict(notice, evidence_id=key, primary_id=key, presentation="primary")
        witness = notice.get("blocked_witness")
        if witness is None:
            host, rank = notice["node"], notice["reporting_rank"]
            start, end = notice.get("stalled_ns"), notice["detected_ns"]
        else:
            # Passive answers are published on the observer's clock. The blocked
            # member carried the original operation's interval on its own clock.
            host, rank = witness["node"], witness["rank"]
            start, end = witness.get("stalled_ns"), witness.get("detected_ns")
        if comm not in self.domains or start is None or end is None or start > end:
            return out
        members = self.domains[comm]
        late = set()
        if scope in RANK_SCOPES:
            if len(target) != 3 or tuple(target[:2]) != (comm, op):
                return out
            late = set(target[2])
            if not late or not late <= members or (scope == "observed_late_ranks" and rank in late):
                return out
        elif scope == "host_heartbeat":
            members = {member for member in members if self.hosts.get(member) == target.lower().rstrip(".")}
        elif scope != "in_collective_stall":
            return out
        step = notice["step"]
        if self.latest_step is None or step > self.latest_step:
            self.latest_step = step
        first_step = self.latest_step - self.capacity + 1
        graph = self.graph
        expired = set()
        for old_step in [s for s in self.by_step if s < first_step]:
            expired.update(self.by_step.pop(old_step))
        if expired:
            graph.remove(expired)
        if step < first_step:
            return out
        if key not in graph.nodes:
            graph.nodes[key] = Witness(notice, members, late)
            self.by_step[step].add(key)
        node = graph.nodes[key]
        reporter = host, rank
        old = node.observations.get(reporter)
        if old is not None:
            start, end = min(start, old.start), max(end, old.end)
            if old.completed:
                end = old.end
        completion = self.completions.get((comm, op, reporter)) if scope in OPERATION_SCOPES else None
        completed = completion is not None and completion >= end
        if completed:
            end = completion
        node.observations[reporter] = Observation(host, start, end, clock_bounds(start, host, self.clock_rows, now),
                                                 clock_bounds(end, host, self.clock_rows, now),
                                                 completed or bool(old and old.completed))
        changes = graph.refresh(key, self.gap_ns)
        primary = graph.roots[key]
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
                dict(evidence_id=child, primary_id=root, step=graph.nodes[child].event["step"],
                     primary_step=graph.nodes[root].event["step"], scope=graph.nodes[child].event["scope"],
                     target=graph.nodes[child].event["target"])
                for child, root in sorted(children.items())
            ]
        return out
