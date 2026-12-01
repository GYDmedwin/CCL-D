"""Preserve the frozen scorer and add receipt-based secondary endpoints."""
from collections import Counter
import json

from .holdout_score import score


def presentation(notices):
    known, roles, first = {}, {}, {}
    visible = []
    for notice in notices:
        stamp = notice["observer_ns"]
        identity = notice.get("evidence_id")
        targets = {}
        if identity is not None:
            known[identity] = notice
        if notice["phase"] == "localization" and notice.get("presentation", "primary") == "primary":
            key = identity or json.dumps([notice[k] for k in ("comm", "op", "scope", "target")])
            targets[key] = notice
            roles.setdefault(key, "primary")
        for key, root in notice.get("reassign", {}).items():
            if key == root and roles.get(key) == "detail":
                targets[key] = known[key]
            roles[key] = "primary" if key == root else "detail"
        if identity is not None:
            roles[identity] = notice.get("presentation", "primary")
        for key, row in targets.items():
            concrete = {k: row[k] for k in ("comm", "op", "step", "scope", "target")}
            concrete["observer_ns"] = stamp
            first.setdefault(key, concrete)
            visible.append(concrete)
    return visible, [row for key, row in first.items() if roles[key] == "primary"]


def assessment(segment, rows):
    op = segment["operations"]
    start, stop = segment["onset_ns"][1], segment["end_ns"]
    eligible = [row for row in rows if row["step"] == segment["step"]
                and [row["comm"], row["op"]] in op and start <= row["observer_ns"] <= stop]
    return [dict(row, exact=[row["scope"], row["target"]] in segment["answers"],
                 group=[row["scope"], row["target"]] in segment["operation_answers"],
                 safe_fallback=[row["scope"], row["target"]] in segment["fallback_answers"])
            for row in eligible]


def summarize(truth, notices):
    base = score(truth, notices)
    visible, roots = presentation(notices)
    coverage = truth["step_coverage"]
    intervals = []
    results = {}
    for event in truth["events"]:
        rows = []
        for s in event["segments"]:
            end = s["recovery_ns"]
            valid = s["verified_witness"]
            if valid:
                intervals.append((s["onset_ns"][0], end[1] if end else s["end_ns"]))
            matched = assessment(s, visible)
            before = [row for row in matched if end and row["observer_ns"] <= end[0]]
            rows.append(dict(step=s["step"], covered=coverage[str(s["step"])] == "complete",
                             recovery_ns=end, before_recovery_receipts=before,
                             in_step_before_recovery=(any(r["exact"] or r["group"] for r in before)
                                 if valid and end and coverage[str(s["step"])] == "complete" else None),
                             final_primary=assessment(s, roots)))
        results[event["id"]] = rows
    outside = [row for row in visible if all(not lo <= row["observer_ns"] <= hi for lo, hi in intervals)]
    def cohorts(steps):
        steps = set(steps)
        observed = {s for s in steps if coverage.get(str(s)) == "complete"}
        notices_by_step = Counter(row["step"] for row in notices if row["step"] in observed)
        primaries = Counter(row["step"] for row in visible if row["step"] in observed)
        return dict(steps=sorted(steps), fully_observed=sorted(observed), notices=sum(notices_by_step.values()),
                    primary_targets=sum(primaries.values()), steps_with_primary=sorted(primaries),
                    outside_window_primaries=sum(row["step"] in observed for row in outside))
    return dict(original=base, events=results, primary_outside_annotated_windows=len(outside),
                post_fault_drain_steps=cohorts(truth["post_fault_drain_steps"]),
                negative_steps=cohorts(truth["negative_steps"]))
