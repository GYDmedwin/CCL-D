"""Build post-acquisition truth from custody-checked controls and trainer witnesses."""
from collections import defaultdict

from ccld.tools.pathvector.cascade import clock_bounds
from .holdout_contract import H100, QWEN, RECOVERY_WINDOW_NS, acquisition_window, segments, step_classes


def expected_answers(kind, comm, op, rank, arena):
    operation = [comm, op]
    target = [comm, op, [rank]]
    if kind in ("host", "skip"):
        exact = [[name, target] for name in ("observed_late_ranks", "host_pre_enqueue_late")]
    elif kind == "input":
        scopes = ("compute_input_pending",) if arena == QWEN else ("gpu_start_not_observed", "compute_input_pending")
        exact = [[name, target] for name in scopes]
    else:
        scope = "in_collective_stall" if kind == "post_send" else "inputs_ready_execution_unresolved"
        return [], [[scope, operation]]
    if arena == H100:
        exact.append(["root_rank", target])  # The H100 endpoint is rank attribution.
    fallback = [["gpu_start_not_observed", target]] if arena == QWEN and kind == "input" else []
    return exact, fallback


def native_operation(plan, control, layout):
    rank = control["source"]
    world = len(layout["hosts"])
    members = set(range(rank % 4, world, 4)) if plan["arena"] == QWEN else set(range(world))
    groups = [(key, group) for key, group in layout["communicators"].items()
              if set(group["ranks"]) == members]
    if len(groups) != 1 or rank not in members:
        return None
    communicator, domain = groups[0]
    bucket = domain["period"] if control["bucket"] == "last" else control["bucket"]
    sequence = domain["first"] + (control["step"] - 1) * domain["period"] + bucket - 1
    return int(communicator, 16), sequence, domain["ranks"], bucket


def translate(stamps, host, clocks, last, *, rank, rank_clocks):
    if len(stamps) != 2:
        return None
    if rank_clocks is not None:
        from hpdc.clock import estimate_clock
        bounds = [estimate_clock(rank_clocks.get(rank, ()), t) for t in stamps]
    else:
        bounds = [clock_bounds(t, host, clocks, last) for t in stamps]
    if all(bounds) and bounds[0][0] <= bounds[1][1]:
        return [bounds[0][0], bounds[1][1]]
    return None


def generate(plan, layout, witnesses, coverage, *, clocks=None, rank_clocks=None, cold_window=None):
    warmup, measured = acquisition_window(plan)
    step_coverage = {str(s): coverage.get(str(s), "gap") for s in range(warmup+1, warmup+measured+1)}
    indexed = {}
    for row in witnesses:
        key = row["step"], row["source"]
        if key in indexed:
            raise ValueError("duplicate trainer witness")
        indexed[key] = row
    last = max((t+hi for values in (clocks or {}).values() for t, _, hi in values), default=0) + 1
    events = defaultdict(list)
    for control in segments(plan):
        step, rank, kind = (control[key] for key in ("step", "source", "kind"))
        registered = native_operation(plan, control, layout)
        comm, op, members, bucket = registered or (None, None, [], control["bucket"])
        answers, secondary = expected_answers(kind, comm, op, rank, plan["arena"]) if registered else ([], [])
        operation_only = kind in ("pre_send", "post_send")
        fallback = [] if operation_only else secondary
        segment = dict(step=step, operations=[[comm, op]] if registered else [], answers=answers, fallback_answers=fallback,
                       operation_answers=secondary if operation_only else [],
                       kind=kind, source=rank, bucket=bucket)
        row = indexed.get((step, rank), {})
        valid = (registered and row.get("kind") == kind and row.get("bucket") == bucket
                 and row.get("host") == layout["hosts"].get(str(rank)))
        if plan["arena"] == QWEN:
            valid = valid and (row.get("comm"), row.get("op"), row.get("members"), row.get("actual_local")) == (
                comm, op, members, members.index(rank))
        elif valid:
            valid = row.get("op") == op
        def bounds(name):
            return translate(row.get(name, ()), row.get("host"), clocks, last,
                             rank=rank, rank_clocks=rank_clocks) if valid else None
        onset = bounds("onset_ns")
        recovery = bounds("end_ns") if kind != "skip" else None
        deadline = (cold_window["end_ns"] if kind == "skip" and cold_window else
                    recovery[1]+RECOVERY_WINDOW_NS if recovery else None)
        # Keep failed and partially observed controls. The base scorer consumes
        # only real clock intervals, so an absent interval has an empty sentinel
        # and unmistakably incomplete coverage.
        valid = onset and deadline is not None and onset[1] <= deadline and (
            kind == "skip" or recovery is not None and onset[1] < recovery[0])
        if not valid:
            onset, deadline = [0, 0], 0
            step_coverage[str(step)] = "gap"
        segment.update(onset_ns=onset, end_ns=deadline, recovery_ns=recovery, verified_witness=bool(valid))
        events[control["id"]].append(segment)
    drain, negative = step_classes(plan)
    return dict(events=[dict(id=k, segments=v) for k, v in events.items()], negative_steps=negative,
                post_fault_drain_steps=drain, step_coverage=step_coverage, arena=plan["arena"],
                profile=plan["profile"])
