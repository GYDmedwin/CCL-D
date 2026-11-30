"""Optional Flight Recorder start-state inference for the one-global-AllReduce-per-step benchmark."""

import json


def start_assessment(traces, stall, world):
    def unknown(reason):
        return {"scope": "inconclusive", "reason": reason}

    # The caller passes a receipt emitted by the common configured progress monitor.
    # Earlier receipts attest the same threshold without storing the elapsed interval.
    threshold = (stall or {}).get("stall_threshold_ns", 300_000_000)
    if (not stall or "trigger_ns" not in stall or threshold <= 0
            or stall.get("stall_interval_ns", 300_000_000) < threshold
            or len(stall.get("ranks_completed", [])) != world or world < 2):
        return unknown("no_qualified_stall")
    if len(traces) != world or any(trace is None for trace in traces):
        return unknown("missing_snapshot")
    sequence = stall["min_completed"] + 1
    if any(step != sequence - 1 for step in stall["ranks_completed"]):
        return unknown("step_frontiers_differ")
    return assess_bound_sequence(traces, sequence, world)


def assess_bound_sequence(traces, sequence, world, *, binding=None):
    """Evaluate native observations for an independently registered, already-stalled operation."""
    if binding is not None:
        # Normal staged package and standalone experiment checkout, respectively.
        try:
            from ccld.tools.pathvector.native_phase import registered_snapshot
        except ModuleNotFoundError:
            from native_phase import registered_snapshot
        result, _ = registered_snapshot(traces, binding, sequence)
        group = result.get("process_group")
        if group is not None and any(rank >= world for rank in group["members"]):
            return {"scope": "inconclusive", "reason": "member_outside_training_world"}
        return result

    def unknown(reason):
        return {"scope": "inconclusive", "reason": reason}

    if len(traces) != world or world < 2 or any(trace is None for trace in traces):
        return unknown("missing_snapshot")
    signature = None
    states = []
    fields = ("input_sizes", "output_sizes", "input_dtypes", "output_dtypes")
    for trace in traces:
        rows = trace.get("entries", [])
        candidates = [row for row in rows if row.get("collective_seq_id") == sequence]
        if len(candidates) != 1:
            return unknown("absent_or_ambiguous_target")
        row = candidates[0]
        group = row.get("process_group")
        config = trace.get("pg_config", {}).get(str(row.get("pg_id")), {})
        if (row.get("profiling_name", "").lower().replace("_", "") != "nccl:allreduce"
                or row.get("is_p2p") is not False or not group or not all(row.get(f) for f in fields)
                or tuple(group) != (config.get("name"), config.get("desc"))):
            return unknown("unmatched_collective")
        members = config.get("ranks")
        if isinstance(members, str):
            try:
                members = json.loads(members)
            except ValueError:
                return unknown("unknown_group_members")
        if members != list(range(world)):
            return unknown("not_full_world")
        current = (tuple(group), row["pg_id"], *(row[f] for f in fields))
        if signature is not None and signature != current:
            return unknown("unmatched_collective")
        signature = current
        if not any(prev.get("pg_id") == row["pg_id"] and prev.get("process_group") == group
                   and 0 < prev.get("collective_seq_id", 0) < sequence and prev.get("state") == "completed"
                   and prev.get("time_discovered_started_ns") is not None and prev.get("duration_ms") is not None
                   for prev in rows):
            return unknown("no_prior_native_timing_on_every_rank")
        state = row.get("state")
        if (state not in ("started", "scheduled") or row.get("time_discovered_completed_ns") is not None
                or "time_discovered_started_ns" not in row
                or (state == "started") != (row["time_discovered_started_ns"] is not None)):
            return unknown("no_consistent_pending_start_state")
        states.append(state)
    if len(set(states)) != 2:
        return unknown("symmetric_start_state")
    return dict(scope="gpu_start_not_observed", sequence=sequence,
                ranks=[r for r, s in enumerate(states) if s == "scheduled"],
                started_ranks=[r for r, s in enumerate(states) if s == "started"])
