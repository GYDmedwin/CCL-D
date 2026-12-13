"""Offline accounting for a completed, homogeneous single-item DP shadow run.

This reports instrumentation coverage. It never diagnoses the model from
absence of a record and never takes a training action. The independent
denominators come from the launch plan, including warm-up steps.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys


def natural(x):
    if type(x) is not int or x < 0:
        raise ValueError("counter must be a non-negative integer")
    return x


def nonempty(x):
    if not natural(x):
        raise ValueError("denominator must be positive")
    return x


def audit(rows, sealed, owner, events, nodes, expected_per_node, healthy=False):
    nodes, expected_per_node = nonempty(nodes), nonempty(expected_per_node)
    errors = []
    if len(rows) != nodes or sorted(natural(i) for i in sealed) != list(range(1, nodes)):
        errors.append("relay_set_incomplete")
    counts = Counter()
    for i, row in enumerate(rows):
        local = Counter({k: natural(v) for k,v in row.items()
                         if k.startswith("dp_") or k in ("late_after_terminal", "bound_dp_inputs")})
        counts.update(local)
        for key in ("dp_inputs_seen", "dp_receipts_registered", "dp_receipts_verified"):
            if local[key] != expected_per_node:
                errors.append(f"node_{i}_{key}")
        live = local["dp_live_rechecked"]
        if live != local["bound_dp_inputs"] or live + local["late_after_terminal"] + local["dp_lifecycle_unknown"] != local["dp_receipts_verified"]:
            errors.append(f"node_{i}_disposition_mismatch")
        if local["dp_prebound"] != local["dp_prebind_verified"]:
            errors.append(f"node_{i}_provisional_mismatch")
        if local["dp_page_reads"] < live or local["dp_probes"]:
            errors.append(f"node_{i}_unexpected_reader")
    for key in ("dp_lifecycle_unknown", "dp_inputs_unresolved", "dp_identity_unavailable",
                "dp_capacity_drop", "dp_inputs_expired_unbound", "dp_inputs_late_match",
                "dp_clock_invalid", "dp_gap_or_eviction", "dp_prebind_unverified"):
        if counts[key]:
            errors.append(key)
    owner = {k: natural(v) for k,v in owner.items()}
    live = counts["dp_live_rechecked"]
    for key in ("input_fence", "dp_at_owner", "dp_before_member_completion"):
        if owner.get(key,0) != live:
            errors.append("owner_" + key)
    if owner.get("dp_owner_miss",0):
        errors.append("owner_miss")
    if owner.get("dp_before_any_completion",0) > live:
        errors.append("owner_invalid_order")
    if not live:
        errors.append("no_live_observations")
    events = Counter({k:natural(v) for k,v in events.items()})
    if events["coverage_gap"]:
        errors.append("coverage_gap")
    if healthy and events["source_decision"]:
        errors.append("unanticipated_primary")
    total = nodes * expected_per_node
    return dict(accounted=not errors, issues=errors, planned=total,
                identity_verified=counts["dp_receipts_verified"], live_rechecked=live,
                late_after_terminal=counts["late_after_terminal"],
                unknown=counts["dp_lifecycle_unknown"], provisional=counts["dp_prebound"],
                over_250ms_live=counts["dp_live_over_250ms"],
                before_member_completion=owner.get("dp_before_member_completion",0),
                before_any_completion=owner.get("dp_before_any_completion",0),
                primary=events["source_decision"], candidates=events["candidate"],
                advisory=events["dp_live_decision"] + events["absence_snapshot"],
                coverage_gaps=events["coverage_gap"], probe_ms=round(counts["dp_probe_ns"]/1e6,4))


def last_record(path):
    line = ""
    with path.open() as stream:
        for line in stream:
            pass
    if not line.endswith("\n"):
        raise ValueError(f"missing or partial relay summary in {path.name}")
    return json.loads(line)


def inspect(run, nodes, per_node, healthy=False):
    if not (run/"completed").is_file():
        raise ValueError("missing completion marker")
    d = run/"diagnosis"
    relay = json.loads((d/"relay.json").read_text())
    registry = json.loads((d/"p2p-registry.json").read_text())
    names = {f"relay-{i}.log" for i in range(1, nonempty(nodes))}
    if names != {p.name for p in d.glob("relay-*.log")}:
        raise ValueError("unexpected or missing relay logs")
    rows = [relay["local_tp"]] + [last_record(d/f"relay-{i}.log") for i in range(1,nodes)]
    events = Counter()
    gap_notices, overflow_records, incomplete = Counter(), 0, 0
    streams = set()
    with (d/"online.jsonl").open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                raise ValueError("truncated online event")
            row = json.loads(line)
            event = row["event"]
            events[event] += 1
            if row.get("kind") == "absence_snapshot" and event != "absence_snapshot":
                events["absence_snapshot"] += 1
            if event == "coverage_gap":
                reason = row.get("reason","unknown")
                gap_notices[reason] += 1
                if row.get("comm_hash"):
                    streams.add(row["comm_hash"])
                if reason == "binary_queue_overflow":
                    if "dropped_records" in row:
                        overflow_records += natural(row["dropped_records"])
                    else:
                        incomplete += 1
    if not events:
        raise ValueError("empty event stream")
    result = audit(rows,relay["sealed_remote_nodes"],registry["dp_owner"],events,nodes,per_node,healthy)
    result.update(gap_notices_by_reason=dict(gap_notices), affected_domains=len(streams),
                  queue_reported_lost_records=overflow_records,
                  queue_notices_without_count=incomplete)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--nodes",type=int,required=True)
    parser.add_argument("--expected-per-node",type=int,required=True)
    parser.add_argument("--healthy-control",action="store_true",
                        help="require zero primary decisions on an independently known healthy control")
    args = parser.parse_args()
    try:
        result = inspect(args.run,args.nodes,args.expected_per_node,args.healthy_control)
    except (KeyError, AttributeError, OSError, TypeError, ValueError) as exc:
        result = dict(accounted=False,issues=["invalid_artifact",str(exc)])
    print(json.dumps(result,sort_keys=True))
    return 0 if result["accounted"] else 2


if __name__ == "__main__":
    sys.exit(main())
