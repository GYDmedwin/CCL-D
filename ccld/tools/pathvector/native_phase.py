"""Add observer-side Flight Recorder evidence to an explicitly bound, live NCCL incident."""

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
import json
import time


SOURCE = "PyTorch Flight Recorder"
SCOPE = "gpu_start_not_observed"
BLOCKED_SCOPES = {"collective_stall", "observed_late_ranks", "host_heartbeat", "wait_edge", "observed_wait_cycle"}


@dataclass(frozen=True)
class Binding:
    pg_id: int | None
    name: str
    description: str
    members: tuple
    sequence: int
    comm: int
    op: int
    local_pg_ids: tuple

    @property
    def native(self):
        return self.name, self.description, self.members, self.sequence

    @property
    def operation(self):
        return self.comm, self.op


def checked_binding(value):
    if isinstance(value, Binding):
        return value
    if not isinstance(value, Mapping):
        return None
    try:
        members = tuple(value["members"])
        name, desc, seq, comm, op = (value[k] for k in ("name", "description", "sequence", "comm", "op"))
    except (KeyError, TypeError):
        return None
    if (len(members) < 2 or any(type(r) is not int or r < 0 for r in members) or len(set(members)) != len(members)
            or not isinstance(name, str) or not name or not isinstance(desc, str) or not desc
            or type(seq) is not int or seq < 1 or type(op) is not int or op < 1
            or type(comm) is not int or not 0 <= comm < (1 << 64)):
        return None
    shared = value.get("pg_id")
    local = value.get("local_pg_ids")
    if local is None:
        uids = (shared,) * len(members)
    elif isinstance(local, Mapping):
        # JSON objects encode integer keys as strings. Reject aliases such as 2 and "2".
        normalized = {}
        for key, uid in local.items():
            if type(key) is int:
                rank = key
            elif isinstance(key, str) and key.isascii() and key.isdigit() and str(int(key)) == key:
                rank = int(key)
            else:
                return None
            if rank in normalized:
                return None
            normalized[rank] = uid
        if set(normalized) != set(members):
            return None
        uids = tuple(normalized[r] for r in members)
        if shared is not None and any(uid != shared for uid in uids):
            return None
    else:
        return None
    if any(type(uid) is not int or uid < 0 for uid in uids):
        return None
    common_id = uids[0] if len(set(uids)) == 1 else None
    return Binding(common_id, name, desc, members, seq, comm, op, uids)


def merge_member_bindings(replies_by_rank):
    """Join per-connection registration receipts by common PG name, members and NCCL operation."""
    if not replies_by_rank:
        return None
    common = None
    uids = {}
    for rank, reply in replies_by_rank.items():
        b = checked_binding(reply)
        if (b is None or rank not in b.members or b.pg_id is None
                or (common is not None and (b.native != common.native or b.operation != common.operation))):
            return None
        uids[rank] = b.pg_id
        common = b
    if set(uids) != set(common.members):
        return None
    return dict(name=common.name, description=common.description, members=list(common.members),
                sequence=common.sequence, comm=common.comm, op=common.op, local_pg_ids=uids)


def registered_snapshot(traces_by_rank, binding, sequence):
    """Select one registered PG and op from rank-authenticated dumps, in member order."""
    def unknown(reason):
        return {"scope": "inconclusive", "reason": reason}, None

    b = checked_binding(binding)
    if b is None:
        return unknown("incomplete_binding")
    if b.sequence != sequence:
        return unknown("sequence_mismatch")
    if not isinstance(traces_by_rank, Mapping):
        return unknown("missing_rank_provenance")
    if set(traces_by_rank) - set(b.members):
        return unknown("nonmember_snapshot")
    if set(b.members) - set(traces_by_rank):
        return unknown("missing_member_snapshot")
    signature, scheduled, started = None, [], []
    fields = ("input_sizes", "output_sizes", "input_dtypes", "output_dtypes")
    for rank, local_uid in zip(b.members, b.local_pg_ids):
        trace = traces_by_rank[rank]
        if not trace:
            return unknown("missing_member_snapshot")
        # PyTorch 2.4 keys pg_config by PG name. Its entries carry the process-local backend uid.
        cfg = trace.get("pg_config", {}).get(b.name, {})
        members = cfg.get("ranks")
        if isinstance(members, str):
            try:
                members = json.loads(members)
            except ValueError:
                return unknown("incomplete_group_registration")
        if (not isinstance(members, list) or tuple(members) != b.members
                or (cfg.get("name"), cfg.get("desc")) != (b.name, b.description)):
            return unknown("incomplete_group_registration")
        # A process may have other groups' sequence N. Both the target and its
        # native timing history must belong to this registration.
        same_group = [r for r in trace.get("entries", ()) if r.get("pg_id") == local_uid
                      and tuple(r.get("process_group") or ()) == (b.name, b.description)]
        targets = [r for r in same_group if r.get("collective_seq_id") == sequence]
        if len(targets) != 1:
            return unknown("absent_or_ambiguous_target")
        row = targets[0]
        shape = tuple(row.get(f) for f in fields)
        if (not all(shape) or row.get("is_p2p") is not False
                or row.get("profiling_name", "").lower().replace("_", "") != "nccl:allreduce"
                or (signature is not None and shape != signature)):
            return unknown("unmatched_collective")
        signature = shape
        if not any(0 < previous.get("collective_seq_id", 0) < sequence and previous.get("state") == "completed"
                   and previous.get("time_discovered_started_ns") is not None and previous.get("duration_ms") is not None
                   for previous in same_group):
            return unknown("no_prior_native_timing_on_every_rank")
        state = row.get("state")
        if (state not in ("started", "scheduled") or row.get("time_discovered_completed_ns") is not None
                or "time_discovered_started_ns" not in row
                or (state == "started") != (row["time_discovered_started_ns"] is not None)):
            return unknown("no_consistent_pending_start_state")
        (started if state == "started" else scheduled).append(rank)
    group = dict(pg_id=b.pg_id, local_pg_ids={str(rank): uid for rank, uid in zip(b.members, b.local_pg_ids)},
                 name=b.name, description=b.description, members=list(b.members))
    if not scheduled or not started:
        return dict(scope="inconclusive", reason="symmetric_start_state", process_group=group,
                    sequence=sequence), tuple(scheduled) if started else None
    return dict(scope=SCOPE, process_group=group, sequence=sequence, ranks=scheduled,
                started_ranks=started), tuple(scheduled)


def snapshot_membership(traces, assessment, sequence, *, binding=None):
    """Reconcile the attested group's identity and rank states with a verified start_assessment."""
    if binding is not None:
        selected, scheduled = registered_snapshot(traces, binding, sequence)
        if scheduled is None or selected != assessment:
            return None
        b = checked_binding(binding)
        return (b.local_pg_ids, *b.native), scheduled
    if isinstance(traces, Mapping):
        return None
    states, identity, signature = [], None, None
    for trace in traces:
        if not trace:
            return None
        rows = [r for r in trace.get("entries", ()) if r.get("collective_seq_id") == sequence]
        if len(rows) != 1:
            return None
        row = rows[0]
        pg_id = row.get("pg_id")
        cfg = trace.get("pg_config", {}).get(str(pg_id), {})
        members = cfg.get("ranks")
        if isinstance(members, str):
            try:
                members = json.loads(members)
            except ValueError:
                return None
        if not isinstance(members, list) or members != list(range(len(traces))):
            return None
        group = pg_id, cfg.get("name"), cfg.get("desc"), tuple(members), sequence
        shape = tuple(row.get(k) for k in ("input_sizes", "output_sizes", "input_dtypes", "output_dtypes"))
        if (tuple(row.get("process_group") or ()) != group[1:3] or not all(shape)
                or row.get("is_p2p") is not False or row.get("profiling_name", "").lower().replace("_", "") != "nccl:allreduce"
                or (identity is not None and (group != identity or shape != signature))):
            return None
        identity, signature = group, shape
        state = row.get("state")
        if (state not in ("scheduled", "started") or row.get("time_discovered_completed_ns") is not None
                or "time_discovered_started_ns" not in row
                or (state == "started") != (row["time_discovered_started_ns"] is not None)):
            return None
        states.append(state)
    scheduled = tuple(i for i, state in enumerate(states) if state == "scheduled")
    started = [i for i, state in enumerate(states) if state == "started"]
    if not started:
        return None
    if scheduled:
        if (assessment.get("scope") != SCOPE or list(scheduled) != assessment.get("ranks")
                or started != assessment.get("started_ranks") or assessment.get("sequence") != sequence):
            return None
    elif assessment.get("reason") != "symmetric_start_state":
        return None
    pg_id, name, desc, members, seq = identity
    return ((pg_id,) * len(members), name, desc, members, seq), scheduled


class NativePhase:
    """The owner calls these methods on the observer's event loop. An unused bridge does no work."""

    def __init__(self, is_pending, *, capacity=256):
        self.is_pending = is_pending
        self.capacity = capacity
        self.by_native = {}
        self.by_operation = {}
        self.ambiguous_native = set()
        self.ambiguous_ops = set()
        self.blocked = OrderedDict()
        self.samples = {}
        self.visible = {}
        self.sink = None

    def bind(self, *, name, description, members, sequence, comm, op, pg_id=None, local_pg_ids=None):
        b = checked_binding(dict(pg_id=pg_id, name=name, description=description, members=members,
                                 sequence=sequence, comm=comm, op=op, local_pg_ids=local_pg_ids))
        if b is None:
            return False
        same_seq = self.by_native.get(b.native)
        same_op = self.by_operation.get(b.operation)
        if ((same_seq is not None and same_seq != b) or (same_op is not None and same_op != b)):
            for conflict in (b, same_seq, same_op):
                if conflict is not None:
                    self.ambiguous_native.add(conflict.native)
                    self.ambiguous_ops.add(conflict.operation)
            return False
        if (b.native in self.ambiguous_native or b.operation in self.ambiguous_ops
                or (same_seq is None and len(self.by_native) >= self.capacity)):
            return False
        self.by_native[b.native] = self.by_operation[b.operation] = b
        return True

    def attach(self, sink):
        self.sink = sink
        if sink is not None:
            for b in tuple(self.samples):
                self._publish(b)

    def retire(self, comm, op):
        operation = comm, op
        b = self.by_operation.pop(operation, None)
        self.blocked.pop(operation, None)
        if b is not None:
            self.by_native.pop(b.native, None)
            self.samples.pop(b, None)
            self.visible.pop(b, None)

    def notice(self, row):
        if row["scope"] not in BLOCKED_SCOPES:
            return False
        key = row["comm"], row["op"]
        self.blocked[key] = row
        self.blocked.move_to_end(key)
        if len(self.blocked) > self.capacity:
            self.blocked.popitem(last=False)
        return self._publish(self.by_operation.get(key))

    def submit(self, traces, assessment, *, sample_id, sequence=None, observed_ns=None, binding=None):
        """Use the full rank-ordered request and its validated assessment; partial dumps abstain."""
        if sequence is not None and assessment.get("sequence", sequence) != sequence:
            return False
        sequence = assessment.get("sequence", sequence)
        if not traces or sequence is None or sample_id < 1:
            return False
        sampled = snapshot_membership(traces, assessment, sequence, binding=binding)
        if sampled is None:
            return False
        native, scheduled = sampled
        uids, *identity = native
        b = self.by_native.get(tuple(identity))
        if (b is None or b.local_pg_ids != uids or (binding is not None and b != checked_binding(binding))
                or self.samples.get(b, (0, ()))[0] >= sample_id):
            return False
        if not self.is_pending(b):
            return False
        self.samples[b] = sample_id, scheduled, time.monotonic_ns() if observed_ns is None else observed_ns
        return self._publish(b)

    def _publish(self, binding):
        if (binding is None or self.sink is None or binding.native in self.ambiguous_native
                or binding.operation in self.ambiguous_ops or binding not in self.samples):
            return False
        anchor = self.blocked.get(binding.operation)
        if anchor is None or anchor.get("reporting_rank") not in binding.members or not self.is_pending(binding):
            return False
        sample_id, ranks, observed_ns = self.samples[binding]
        previous = self.visible.get(binding)
        if (previous is None and not ranks) or (previous is not None and not set(ranks) < set(previous)):
            return False
        status = "initial" if previous is None else ("refined" if ranks else "resolved")
        delivered = self.sink(dict(comm=binding.comm, op=binding.op, step=anchor["step"], scope=SCOPE, target=list(ranks),
                       evidence_source=SOURCE, subject="GPU collective start state", status=status,
                       native_sequence=binding.sequence, snapshot_id=sample_id, sample_observer_ns=observed_ns,
                       process_group=dict(id=binding.pg_id, name=binding.name, description=binding.description,
                                          members=list(binding.members),
                                          local_pg_ids={str(rank): uid for rank, uid in zip(binding.members, binding.local_pg_ids)}),
                       blocked_witness=dict(node=anchor["node"], reporting_rank=anchor["reporting_rank"]),
                       severity=anchor["severity"], reporting_rank=None))
        if delivered is False:
            return False
        self.visible[binding] = ranks
        return True
