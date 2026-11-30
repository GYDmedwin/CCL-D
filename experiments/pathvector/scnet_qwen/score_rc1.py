"""Score subscriber answers against trainer-only controls in full Qwen training."""
import argparse
from collections import Counter
import json
from pathlib import Path

from ccld.tools.pathvector.cascade import clock_bounds, delivered_primary_evidence
from ccld.tools.pathvector.passive_decision import SOURCE


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def score(run, plan):
    layout = read(run/"scope-layout.json")
    clocks = read(run/"scope-report-clock-input.json")["clocks"]
    last = 1 + max(clock + upper for samples in clocks.values() for clock, _, upper in samples)
    notices = lines(run/"pv-notices.jsonl")
    final_roots = delivered_primary_evidence(notices)
    requests = lines(run/"pv-passive-requests.jsonl")
    summary = read(run/"pv-notice-summary.json")
    if not summary["complete"]:
        raise ValueError("incomplete subscriber stream")
    truth = {(r["step"], r["source"]): r
             for path in sorted(run.glob("phase-truth-*.jsonl")) for r in lines(path)}
    by_step = {}
    cells = []
    for case in plan["cases"]:
        step, rank, kind = (case[k] for k in ("step", "source", "kind"))
        witness = truth.get((step, rank))
        result = dict(case, verified=False)
        cells.append(result)
        if witness is None or witness["kind"] != kind:
            result["reason"] = "missing trainer control witness"
            continue
        comm, op = witness["comm"], witness["op"]
        group = layout["communicators"].get(f"{comm:016x}")
        if group is None or witness["actual_local"] != witness["local"] or group["ranks"] != witness["members"]:
            result["reason"] = "missing native control identity"
            continue
        bucket = case.get("bucket", plan["bucket"])
        bucket = group["period"] if bucket == "last" else bucket
        if (group["ranks"][witness["local"]] != rank or witness["bucket"] != bucket
                or op != group["first"] + (step-1)*group["period"] + bucket-1):
            result["reason"] = "control source or bucket mismatch"
            continue
        stamp = {k: [clock_bounds(t, witness["host"], clocks, last) for t in witness.get(k, ())]
                 for k in ("onset_ns", "end_ns")}
        if any(len(v) != 2 or None in v for v in stamp.values()):
            result["reason"] = "missing calibrated onset or recovery"
            continue
        lower, upper = stamp["onset_ns"][0][0], stamp["onset_ns"][1][1]
        end, end_upper = stamp["end_ns"][0][0], stamp["end_ns"][1][1]
        if not upper < end:
            result["reason"] = "unresolved overlap in clock bounds"
            continue
        by_step.setdefault(step, []).append((lower, upper, end, end_upper))

        def as_received(notice):
            return dict(scope=notice["scope"], target=notice["target"], step=notice["step"],
                        delay_ms=[(notice["observer_ns"]-upper)/1e6, (notice["observer_ns"]-lower)/1e6],
                        primary=notice.get("presentation") == "primary")

        rank_scopes = {"host": {"observed_late_ranks", "host_pre_enqueue_late"},
                       "input": {"compute_input_pending"}}
        active = [n for n in notices if upper <= n["observer_ns"] <= end]
        primary = next((n for n in active if n.get("presentation") == "primary"), None)
        final = [n for n in final_roots if upper <= n["observer_ns"] <= end]
        exact = [n for n in active if (n["comm"], n["op"]) == (comm, op)]
        correct = []
        fallback = []
        for n in exact:
            if kind in rank_scopes and n["scope"] in rank_scopes[kind] and n["target"] == [comm,op,[rank]]:
                correct.append(n)
            elif kind == "post_send" and n["scope"] == "in_collective_stall" and n["target"] == [comm,op]:
                correct.append(n)
            elif (kind == "input" and n["scope"] == "gpu_start_not_observed"
                  and n.get("evidence_source") == SOURCE and n["target"] == [comm, op, [rank]]):
                fallback.append(n)
        operation_requests = [r for r in requests if (r["evidence"]["comm"], r["evidence"]["op"]) == (comm, op)]
        result.update(verified=True, comm=comm, op=op, members=group["ranks"], bucket=bucket,
                      fault_ms=[(end-upper)/1e6, (end_upper-lower)/1e6],
                      first_primary=as_received(primary) if primary else None,
                      first_primary_matches_phase=primary in correct,
                      final_primary=[as_received(n) for n in final],
                      final_primary_matches_phase=any(n in correct for n in final),
                      final_primary_safe_fallback=any(n in fallback for n in final),
                      first_matching_phase=as_received(correct[0]) if correct else None,
                      first_safe_fallback=as_received(fallback[0]) if fallback else None,
                      operation_requests=[dict(scope=r["scope"], reason=r["reason"],
                                               basis=r["evidence"].get("basis"),
                                               source_event=r["evidence"].get("handoff", {}).get(str(rank)))
                                          for r in operation_requests],
                      exact_scopes=Counter(n["scope"] for n in exact))
    overlaps = {k: max(0, min(x[2] for x in v)-max(x[1] for x in v))/1e6 for k,v in by_step.items() if len(v)>1}
    outside = [n for n in notices if all(n["observer_ns"] < a or n["observer_ns"] > d
                                        for dates in by_step.values() for a,_,_,d in dates)]
    stats = {}
    for path in (run/"handoff-stats").glob("rank-*.stats"):
        rank = int(path.stem.split("-")[1])
        if rank in stats:
            raise ValueError(f"duplicate passive rank receipt {rank}")
        fields = path.read_text().split()
        if len(fields)!=7 or fields[0]!="STATS":
            raise ValueError(f"invalid passive rank receipt {path}")
        stats[rank] = dict(zip(("record","wait","entered","bound","requests","native_queries"), map(int,fields[1:])))
    world = len(layout["hosts"])
    if set(stats) != set(range(world)):
        raise ValueError("incomplete passive rank coverage")
    totals = {k: sum(r[k] for r in stats.values()) for k in next(iter(stats.values()))}
    return dict(world=world, verified=sum(x["verified"] for x in cells),
                expected=len(cells), correct_phase=sum(x.get("first_matching_phase") is not None for x in cells),
                safe_fallback=sum(x.get("first_safe_fallback") is not None for x in cells),
                final_primary_matches_phase=sum(x.get("final_primary_matches_phase", False) for x in cells),
                final_primary_safe_fallback=sum(x.get("final_primary_safe_fallback", False) for x in cells),
                cases=cells, guaranteed_overlap_ms=overlaps, passive=totals, passive_by_rank=stats,
                primary_outside_annotated_windows=sum(n.get("presentation") == "primary" for n in outside),
                outside_scopes=Counter(n["scope"] for n in outside),
                observer_counts=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    result = score(args.run, read(args.plan))
    print(json.dumps(result, indent=2))
    if result["verified"] != result["expected"]:
        raise SystemExit("some injected phases have no auditable witness")
