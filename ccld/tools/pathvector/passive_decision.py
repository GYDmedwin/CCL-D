"""Identify an execution boundary using existing handoff events and communicator telemetry."""
import asyncio
from collections import Counter, OrderedDict
from inspect import isawaitable
import time


SOURCE = "CCL-D passive handoff"
RANK_SCOPES = {"host_pre_enqueue_late", "compute_input_pending", "gpu_start_not_observed"}
GROUP_SCOPE = "in_collective_stall"
UNRESOLVED = "inputs_ready_execution_unresolved"


async def decide(comm, op, members, query, inspect, inspect_many=None, *, progress_stalled=None):
    """query returns (state, native event generation). inspect returns (admission, positive kernel evidence)."""
    ranks = tuple(members)
    evidence = dict(comm=comm, op=op, members=list(ranks), started_ns=time.monotonic_ns())

    def answer(scope=None, targets=(), reason=None):
        return dict(scope=scope, ranks=list(targets), reason=reason, evidence=evidence)

    async def admissions():
        if inspect_many is not None:
            return await inspect_many(comm, op, ranks)
        replies = await asyncio.gather(*(inspect(comm, op, r) for r in ranks))
        return dict(zip(ranks, replies))

    async def confirm_progress():
        stationary = progress_stalled(ranks) if progress_stalled is not None else False
        if isawaitable(stationary):
            stationary = await stationary
        if stationary:
            evidence["basis"] = "all_native_counters_stationary_within_dwell"
            return answer(GROUP_SCOPE)
        return answer(reason="progress_plateau_unconfirmed")

    if len(ranks) < 2 or len(ranks) != len(set(ranks)):
        return answer(reason="unregistered_membership")
    first = evidence["admission"] = await admissions()
    states = {state for state, _ in first.values()}
    if states == {"active", "not_entered"}:
        # A second observation of a missing member follows receipt of every active witness.
        final = evidence["last_admission"] = await admissions()
        late = [r for r in ranks if first[r][0] == "not_entered" and final[r][0] == "not_entered"]
        if (late and {s for s, _ in final.values()} <= states
                and all(final[r][0] == "active" for r in ranks if first[r][0] == "active")):
            if len(late) > 1:
                evidence["missing_ranks"] = late
                # Keep membership order in both rank spaces. This is a snapshot
                # of missing admissions, never an assignment of causal blame.
                absent = set(late)
                return dict(answer(reason="multiple_missing_upstream_unresolved"),
                            candidate_kind="H1", evidence_scope="local_absence",
                            candidate_ranks=[i for i, r in enumerate(ranks) if r in absent],
                            candidate_rank_space="communicator", candidate_global_ranks=list(late))
            return answer("host_pre_enqueue_late", late)
        return answer(reason="admission_changed")
    if states != {"active"}:
        return answer(reason="registration_or_liveness_incomplete")

    # Every member's primitive belongs to this exact operation and executes after its stream wait.
    # Once the group has crossed that boundary, re-recording upstream events cannot undo it.
    if all(progress for _, progress in first.values()):
        final = evidence["last_admission"] = await admissions()
        if all(state == "active" and progress for state, progress in final.values()):
            return await confirm_progress()
        return answer(reason="operation_advanced_or_unobserved")

    async def primitive_fallback(reason):
        missing = [r for r in ranks if not first[r][1]]
        if len(missing) < len(ranks):
            final = evidence["last_admission"] = await admissions()
            if (all(state == "active" for state, _ in final.values())
                    and [r for r in ranks if not final[r][1]] == missing):
                evidence["basis"] = "stable_missing_primitive_with_peer_progress"
                return answer("gpu_start_not_observed", missing, reason)
        return answer(reason=reason)

    replies = await asyncio.gather(*(query(comm, op, r, 0) for r in ranks))
    evidence["handoff"] = dict(zip(ranks, replies))
    evidence["sample_received_ns"] = time.monotonic_ns()
    if any(state not in ("ready", "pending") or generation <= 0 for state, generation in replies):
        return await primitive_fallback("handoff_unavailable")
    pending = [r for r, (state, _) in zip(ranks, replies) if state == "pending"]
    if len(pending) == len(ranks):
        return answer(reason="no_ready_peer")
    if pending:
        evidence["recheck_sent_ns"] = time.monotonic_ns()
        checked = await asyncio.gather(*(query(comm, op, r, evidence["handoff"][r][1]) for r in pending))
        evidence["rechecked"] = dict(zip(pending, checked))
        # Avoid silently omitting a second source if its operation or generation could no longer be read.
        if any(state not in ("ready", "pending") or generation != evidence["handoff"][r][1]
               for r, (state, generation) in zip(pending, checked)):
            return await primitive_fallback("generation_or_state_changed")
        pending = [r for r, (state, _) in zip(pending, checked) if state == "pending"]
        if not pending:
            return answer(reason="pending_cleared_before_confirmation")
    final = evidence["last_admission"] = await admissions()
    if any(state != "active" for state, _ in final.values()):
        return answer(reason="operation_advanced_or_unobserved")
    if pending:
        if any(final[r][1] for r in pending):
            return answer(reason="pending_conflicts_with_observed_kernel_progress")
        return answer("compute_input_pending", pending)
    if all(progress for _, progress in final.values()):
        return await confirm_progress()
    # A ready input and a blocked private communication stream can look identical to a quiet kernel.
    return answer(UNRESOLVED)


class PassiveObserver:
    """One request per published operation/severity. Network I/O stays off the notice ingest path."""
    def __init__(self, relay, publish, journal, *, max_in_flight=64, history=4096):
        self.relay = relay
        self.publish = publish
        self.journal = journal
        self.limit = max_in_flight
        self.tasks = {}
        self.severities = OrderedDict()
        self.history = history
        self.escalations = {}
        self.counts = Counter()
        self.errors = []

    def notice(self, row):
        scope = row["scope"]
        if scope not in {"collective_stall", "observed_late_ranks", "wait_edge", "observed_wait_cycle"}:
            return
        # A downstream warning can name another operation. Its original attribution stays visible.
        if scope == "observed_late_ranks" and row["target"][:2] != [row["comm"], row["op"]]:
            return
        key = (row["comm"], row["op"])
        previous = self.severities.get(key)
        if previous in ("Hang", row["severity"]):
            self.counts["repeated_warning"] += 1
            return
        if key in self.tasks:
            if row["severity"] == "Hang":
                self.escalations[key] = row
            return
        if len(self.tasks) >= self.limit:
            self.counts["observer_at_capacity"] += 1
            return
        self.severities[key] = row["severity"]
        self.severities.move_to_end(key)
        if len(self.severities) > self.history:
            self.severities.popitem(last=False)
        task = asyncio.create_task(self.collect(key, row))
        self.tasks[key] = task
        task.add_done_callback(lambda t: self.finished(key, t))

    def finished(self, key, task):
        self.tasks.pop(key, None)
        if not task.cancelled() and task.exception() is not None:
            self.errors.append(task.exception())
        following = self.escalations.pop(key, None)
        if following:
            self.notice(following)

    async def collect(self, key, row):
        comm, op = key
        try:
            progress = getattr(self.relay, "progress_stalled", None)
            result = await decide(comm, op, self.relay.members(comm), self.relay.query,
                                  self.relay.evidence, getattr(self.relay, "evidence_many", None),
                                  progress_stalled=None if progress is None else lambda ranks: progress(comm, op, ranks))
        except (OSError, asyncio.TimeoutError) as exc:
            result = dict(scope=None, ranks=[], reason=type(exc).__name__, evidence=dict(comm=comm, op=op))
        scope = result["scope"]
        self.counts["requests"] += 1
        self.counts[scope or result["reason"]] += 1
        finished = time.monotonic_ns()
        result.update(warning_ns=row["observer_ns"], finished_ns=finished)
        if scope is not None:
            target = [comm, op, result["ranks"]] if scope in RANK_SCOPES else [comm, op]
            result["published"] = self.publish(dict(comm=comm, op=op, step=row["step"], scope=scope,
                target=target, evidence_source=SOURCE, severity=row["severity"], reporting_rank=None,
                warning_ns=row["observer_ns"], blocked_witness=dict(node=row["node"], rank=row["reporting_rank"],
                    stalled_ns=row.get("stalled_ns"), detected_ns=row.get("detected_ns"))))
        self.journal(result)

    async def finish(self):
        while self.tasks:
            await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)
        if self.errors:
            raise self.errors[0]

    async def cancel(self):
        self.escalations.clear()
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
