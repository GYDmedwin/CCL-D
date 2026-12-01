"""Score a sealed holdout on the observer clock. Ground truth is read only after acquisition."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import NamedTuple


def delays(stamp, onset):
    return [(stamp - endpoint) / 1e6 for endpoint in reversed(onset)]


class Exposure(NamedTuple):
    receipt: int
    stamp: int
    verdict: str
    target: dict


def first_primary(exposures, onset, covered):
    """Count what the subscriber saw, keeping one publication atomic across promotions."""
    first_receipt = exposures[0].receipt if exposures else None
    first = [x for x in exposures if x.receipt == first_receipt]
    verdicts = {x.verdict for x in first}
    observed = "silent"
    if first:
        observed = first[0].verdict if len(verdicts) == 1 else "ambiguous"
    wrong_objects = set()
    first_correct = next((x.receipt for x in exposures if x.verdict == "correct"), None)
    for x in exposures:
        if x.receipt == first_correct:
            break
        if x.verdict == "wrong":
            wrong_objects.add(json.dumps([x.target["scope"], x.target["target"]], sort_keys=True))
    return dict(status=observed if covered else "unobserved", observed_status=observed,
                observer_ns=first[0].stamp if first else None,
                delay_ms=delays(first[0].stamp, onset) if first else None,
                targets=[dict(x.target, assessment=x.verdict) for x in first],
                wrong_objects_before_correct=len(wrong_objects) if covered else None)


def receipt_curve(events, field):
    """Fraction with an observed receipt by t within each predeclared scoring window."""
    delays = [event[field] for event in events if event[field] is not None]
    earliest, latest = (sorted(interval[i] for interval in delays) for i in (0, 1))
    return dict(denominator=len(events), received=len(delays), without_receipt=len(events)-len(delays),
                points=[dict(ms=t, definitely_received=bisect_right(latest, t),
                             possibly_received=bisect_right(earliest, t))
                        for t in sorted(set(earliest + latest))])


def score(truth, notices):
    # Each segment carries post-run truth on one measured step. Concurrent faults have distinct IDs.
    slots, by_step = {}, defaultdict(list)
    event_ids = set()
    for event in truth["events"]:
        if event["id"] in event_ids or not event["segments"]:
            raise ValueError("independent events need distinct IDs and at least one observed interval")
        event_ids.add(event["id"])
        for segment in event["segments"]:
            key = event["id"], segment["step"]
            start, end = segment["onset_ns"], segment["end_ns"]
            if key in slots or not start[0] <= start[1] <= end:
                raise ValueError("non-unique segment or invalid observer-clock interval")
            slots[key] = dict(truth=segment, first_signal=None, first_correct=None, ambiguous=0, exposures=[])
            by_step[segment["step"]].append(key)

    coverage = truth["step_coverage"]
    def complete(step):
        return coverage.get(str(step)) == "complete"

    totals, matched = Counter(), Counter()
    negative = set(map(int, truth["negative_steps"]))
    negative_alerted = set()
    negative_receipts = Counter()
    negative_primary = Counter()
    if negative & by_step.keys():
        raise ValueError("a step was labelled both injected and negative")
    known, roles = {}, {}
    step_exposures = defaultdict(list)
    previous_stamp = None
    for receipt, received in enumerate(notices):
        step, stamp = received["step"], received["observer_ns"]
        if previous_stamp is not None and stamp < previous_stamp:
            raise ValueError("subscriber receipts must be in observer order")
        previous_stamp = stamp
        totals["notifications"] += 1
        if step in negative:
            negative_alerted.add(step)
            negative_receipts[step] += 1
        if received.get("presentation") == "detail":
            totals["detail_updates"] += 1
        ident = received.get("evidence_id")
        if ident is not None:
            known[ident] = received

        # Evaluate primary evidence when it was shown. A retraction cannot erase first exposure.
        visible = []
        if received["phase"] == "localization" and received.get("presentation", "primary") == "primary":
            visible.append(received)
        for evidence_id, root in received.get("reassign", {}).items():
            if evidence_id == root and roles.get(evidence_id) not in (None, "primary") and evidence_id != ident:
                visible.append(known[evidence_id])
            if root != evidence_id and roles.get(evidence_id) == "primary":
                totals["demotions"] += 1
            roles[evidence_id] = "primary" if root == evidence_id else "detail"
        if ident is not None:
            roles[ident] = received.get("presentation", "primary")
        if step in negative:
            negative_primary[step] += len(visible)

        events = [(received, False)] if received["phase"] == "symptom" else []
        events.extend((row, True) for row in visible)
        for row, primary in events:
            operation = [row["comm"], row["op"]]
            eligible, uncertain, answers = [], [], []
            active = False
            for key in by_step[row["step"]]:
                slot, segment = slots[key], slots[key]["truth"]
                low, high = segment["onset_ns"]
                if stamp < low or stamp > segment["end_ns"]:
                    continue
                active = True
                if operation not in segment["operations"]:
                    continue
                if stamp < high:
                    slot["ambiguous"] += 1
                    uncertain.append(key)
                else:
                    eligible.append(key)
                if primary and [row["scope"], row["target"]] in segment["answers"]:
                    answers.append(key)
            if primary:
                totals["visible_localizations"] += 1
                verdict, attributable = "ambiguous", answers or (eligible + uncertain)
                if len(answers) == 1 and answers[0] in eligible:
                    key = answers[0]
                    verdict, attributable = "correct", answers
                    matched[key] += 1
                    if slots[key]["first_correct"] is None:
                        slots[key]["first_correct"] = stamp
                    eligible = answers
                else:
                    totals["ambiguous_primary" if answers else "unmatched_primary"] += 1
                    if not answers and len(eligible) == 1 and not uncertain and slots[eligible[0]]["truth"]["answers"]:
                        verdict = "wrong"
                if active and row["target"] is not None:
                    target = {field: row[field] for field in ("comm", "op", "scope", "target")}
                    exposure = Exposure(receipt, stamp, verdict, target)
                    step_exposures[row["step"]].append(exposure)
                    for key in attributable:
                        slots[key]["exposures"].append(exposure)
            uniquely_timed = not uncertain or (primary and verdict == "correct")
            if uniquely_timed and len(eligible) == 1 and slots[eligible[0]]["first_signal"] is None:
                slots[eligible[0]]["first_signal"] = stamp
            elif len(eligible) > 1:
                totals["ambiguous_signal"] += 1

    steps, events = {}, {}
    for key, state in slots.items():
        event_id, step = key
        segment = state["truth"]
        out = dict(complete=complete(step), matched_updates=matched[key], boundary_ambiguous=state["ambiguous"],
                   observation_window_ms=delays(segment["end_ns"], segment["onset_ns"]),
                   first_primary=first_primary(state["exposures"], segment["onset_ns"], complete(step)))
        for field in ("first_signal", "first_correct"):
            stamp = state[field]
            out[field + "_ms"] = None if stamp is None else delays(stamp, segment["onset_ns"])
        steps.setdefault(step, {})[event_id] = out

    for event in truth["events"]:
        segments = event["segments"]
        event_id = event["id"]
        states = [slots[event_id, s["step"]] for s in segments]
        start = [min(s["onset_ns"][i] for s in segments) for i in (0, 1)]
        out = dict(fully_observed=all(complete(s["step"]) for s in segments),
                   concrete_target_registered=any(s["answers"] for s in segments))
        seen = sorted((x for s in states for x in s["exposures"]), key=lambda x: x.receipt)
        out["first_primary"] = first_primary(seen, start, out["fully_observed"])
        for field in ("first_signal", "first_correct"):
            stamps = [s[field] for s in states if s[field] is not None]
            out[field + "_ms"] = delays(min(stamps), start) if stamps else None
        events[event_id] = out

    fully_observed = [e for e in events.values() if e["fully_observed"]]
    concrete = [e for e in fully_observed if e["concrete_target_registered"]]
    first_correct = sum(e["first_primary"]["status"] == "correct" for e in concrete)
    clean_complete = [s for s in negative if complete(s)]
    clean_receipts = sum(negative_receipts[s] for s in clean_complete)
    primary_receipts = sum(negative_primary[s] for s in clean_complete)
    complete_steps = [values for step, values in steps.items() if complete(step)]
    step_first = {}
    for step in steps:
        onsets = [slots[k]["truth"]["onset_ns"] for k in by_step[step]]
        first_onset = [min(bound[i] for bound in onsets) for i in (0, 1)]
        step_first[step] = first_primary(step_exposures[step], first_onset, complete(step))
    return dict(
        events=events, steps=steps, totals=dict(totals),
        step_first_primary=step_first,
        first_primary_counts=dict(
            events=dict(Counter(e["first_primary"]["status"] for e in events.values())),
            steps=dict(Counter(s["status"] for s in step_first.values()))),
        independent_events=dict(total=len(events), fully_observed=len(fully_observed),
                                matched=sum(e["first_correct_ms"] is not None for e in fully_observed),
                                silent=sum(e["first_signal_ms"] is None for e in fully_observed)),
        first_primary_accuracy=dict(correct=first_correct, denominator=len(concrete),
                                    rate=first_correct/len(concrete) if concrete else None,
                                    operation_only=len(fully_observed)-len(concrete),
                                    incomplete=len(events)-len(fully_observed)),
        subscriber_latency=dict(first_signal_ms=receipt_curve(fully_observed, "first_signal_ms"),
                                first_correct_primary_ms=receipt_curve(concrete, "first_correct_ms")),
        injected_steps=dict(total=len(steps), fully_observed=len(complete_steps),
                            all_sources_matched=sum(all(s["first_correct_ms"] is not None for s in row.values())
                                                    for row in complete_steps)),
        negative_steps=dict(registered=len(negative), fully_observed=len(clean_complete),
                            alerted=sorted(s for s in negative_alerted if complete(s)), receipts=clean_receipts,
                            primary_targets=primary_receipts, steps_with_primary=sorted(s for s in clean_complete if negative_primary[s]),
                            receipts_per_100_steps=100*clean_receipts/len(clean_complete) if clean_complete else None),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("notices", type=Path)
    args = parser.parse_args()
    with args.notices.open() as records:
        print(json.dumps(score(json.loads(args.truth.read_text()), map(json.loads, records)), indent=2))
