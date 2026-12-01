"""Normalize actually published answers without consulting the injection plan."""
from .holdout_contract import H100


def notice(comm, op, step, stamp, scope, target=None):
    return dict(comm=comm, op=op, step=step, observer_ns=stamp, scope=scope, target=target,
                phase="symptom" if target is None else "localization")


def v2(decisions, layout):
    result = []
    for decision in decisions:
        for hop in decision.get("first_hop", ()):
            comm = hop["comm"]
            group = layout["communicators"][comm]
            op = hop["op"]
            step = 1 + (op - group["first"]) // group["period"]
            cid = int(comm, 16)
            ranks = sorted(set(decision.get("roots", ())) & set(hop["ranks"]))
            if ranks:
                result.append(notice(cid, op, step, decision["decided_mono_ns"], "root_rank", [cid, op, ranks]))
            else:
                result.append(notice(cid, op, step, decision["decided_mono_ns"], "collective_stall"))
    return sorted(result, key=lambda row: row["observer_ns"])


def fr_answer(answer, stamp, cid):
    if not answer or stamp is None or answer["scope"] not in (
            "observed_late_ranks", "gpu_start_not_observed", "collective_pending"):
        return None
    op = answer["sequence"]
    sign = answer["scope"]
    if sign == "collective_pending":
        return notice(cid, op, op, stamp, "collective_stall")
    return notice(cid, op, op, stamp, sign, [cid, op, sorted(answer["ranks"])])


def flight(acquisition, layout, backend):
    cid, = (int(key, 16) for key in layout["communicators"])
    rows = []
    if backend == "watchdog":
        row = fr_answer(acquisition.get("native_watchdog"),
                        acquisition.get("watchdog_clock", {}).get("decision_ns"), cid)
        return [row] if row else []
    request_rows = list(acquisition.get("requests", ()))
    if acquisition.get("completed_capture"):
        request_rows.append(acquisition["completed_capture"])
    for receipt in request_rows:
        if backend == "flight":
            for field, stamp in (("answer", "decision_ns"),
                                 ("native_start_assessment", "native_start_publication_return_ns")):
                row = fr_answer(receipt.get(field), receipt.get(stamp), cid)
                if row:
                    rows.append(row)
        elif backend == "duration":
            for answer in receipt.get("duration_only_answers", ()):
                op, ranks = answer["sequence"], answer["ranks"]
                stamp = receipt["duration_only_decision_ns"]
                rows.append(notice(cid, op, op, stamp, "root_rank", [cid, op, sorted(ranks)])
                            if ranks else notice(cid, op, op, stamp, "collective_stall"))
        else:
            raise ValueError("unknown Flight Recorder adapter")
    return sorted(rows, key=lambda row: row["observer_ns"])


def read_notices(backend, arena, layout, *, subscriber, scope, acquisition):
    if backend == "pathvector":
        return list(subscriber)
    if backend == "v2":
        return v2(scope.get("decisions", ()), layout)
    if backend in ("flight", "watchdog", "duration") and arena == H100:
        return flight(acquisition, layout, backend)
    if backend == "off":
        return []
    raise ValueError("unsupported comparison backend for the arena")
