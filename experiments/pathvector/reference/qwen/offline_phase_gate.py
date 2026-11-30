"""Evaluate a training-scoped alert gate against independent 3D phase histories."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path


CLASSIFIED = {"S1", "S2", "S3"}
FIELDS = ("op", "count", "datatype", "algorithm", "protocol", "n_channels", "reduction_op")
MARGIN_NS = 150_000_000
MIN_STEPS = 50


def signature(profile):
    return tuple(profile[name] for name in FIELDS)


def phase_slot(group, slot):
    if len(group) > 1 and all(rank % 4 == group[0] % 4 for rank in group):
        return "DP", "after_pipeline", "gradient", None
    stage = int(group[0] % 4 >= 2)
    if stage:
        if slot == 300:
            return "TP", "cooldown", "gradient", None
        batch, residue = divmod(slot, 75)
        return "TP", "steady", "forward" if residue < 38 else "backward", batch + 1
    if slot < 37:
        return "TP", "warmup", "forward", 1
    if slot >= 256:
        return "TP", "cooldown", "backward" if slot < 292 else "gradient", 4
    batch, residue = divmod(slot - 37, 73)
    forward = residue < 37
    return "TP", "steady", "forward" if forward else "backward", batch + (2 if forward else 1)


def structural_shape(profile):
    return profile[0], profile[1], profile[2], profile[6]


def step_period(group):
    last_stage = group[0] % 4 >= 2
    return (301 if last_stage else 293) if len(group) == 2 else (128 if last_stage else 127)


def read_case(stage):
    case, = json.loads((stage / "audit.json").read_text())
    return case, stage / case["case"]


def quantiles(samples):
    ordered = sorted(samples)
    size = len(ordered)
    return dict(samples=size, p95_ns=ordered[math.ceil(.95 * size)-1],
                p99_ns=ordered[math.ceil(.99 * size)-1])


class Calibration:
    def __init__(self, stages):
        slots = defaultdict(list)
        phases = defaultdict(list)
        self.jobs = []
        self.phase_series = []
        self.shapes = defaultdict(set)
        for stage in stages:
            case, run = read_case(stage)
            if case["telemetry"]["dropped_records_by_reason"] or case["telemetry"]["communicators_with_gaps"]:
                raise ValueError(f"{stage}: incomplete calibration telemetry")
            excluded = set(case["slow_steps"])
            for path in run.glob("stall-rank-*-step-*.json"):
                excluded.add(json.loads(path.read_text())["step"])
            measured = set(map(int, case["wall_ms"]))
            ordinary = measured - excluded
            self.jobs.append(dict(job=(stage/"submitted").read_text().strip(),
                                  ordinary_steps=len(ordinary), excluded=sorted(excluded)))
            with gzip.open(run / "slot-history.json.gz", "rt") as stream:
                observed = json.load(stream)
            signatures = [tuple(key) for key in observed["signatures"]]
            job_series = defaultdict(dict)
            self.phase_series.append(job_series)
            for data in observed["groups"].values():
                ranks = tuple(data["members"])
                period = data["period"]
                if period != step_period(ranks):
                    raise ValueError(f"{stage}: invalid period for {ranks}")
                maxima = {}
                sequences = set()
                for seq, idx, peak, _, skew in zip(*data["columns"]):
                    sequences.add(seq)
                    step, slot = divmod(seq-1, period)
                    step += 1
                    self.shapes[(ranks,slot)].add(structural_shape(signatures[idx]))
                    if step not in measured:
                        continue
                    sig = signatures[idx]
                    _, phase, direction, _ = phase_slot(ranks, slot)
                    for metric, value in (("peak",peak), ("entry",skew)):
                        primary = ranks, sig, metric
                        if step in ordinary:
                            slots[(*primary,slot)].append(value)
                        bucket = *primary, phase, direction
                        key = (*bucket, step)
                        maxima[key] = max(value, maxima.get(key, 0))
                expected = max(map(int,case["wall_ms"])) * period
                if len(sequences) != expected or min(sequences) != 1 or max(sequences) != expected:
                    raise ValueError(f"{stage}: expected scoped timing history through {expected} for {ranks}")
                for key, value in maxima.items():
                    job_series[key[:-1]][key[-1]] = value
                    if key[-1] in ordinary:
                        phases[key[:-1]].append(value)
        self.slots = {k:quantiles(v) for k,v in slots.items() if len(v) >= MIN_STEPS}
        self.phases = {k:quantiles(v) for k,v in phases.items() if len(v) >= MIN_STEPS}


def short(host):
    return host.split(".",1)[0] if host else host


def resolve(case, run, shapes):
    ranks = {r["rank"]:r for r in case["ranks"]}
    spans = {rank:{s["step"]:s for s in row["step_spans"]} for rank,row in ranks.items()}
    samples = defaultdict(list)
    for item in case["alerts"]:
        samples[item["comm_hash"]].append(item)
    actual = defaultdict(dict)
    for file in run.glob("registry-*.json"):
        row = json.loads(file.read_text())
        for comm, rank, size in row["groups"]:
            actual[comm][rank] = row["global_rank"]
    groups = [tuple(range(i,i+2)) for i in range(0,16,2)]
    groups += [tuple(range(i,16,4)) for i in range(4)]
    choices = {}
    for comm, alerts in samples.items():
        layouts = [tuple(v for _,v in sorted(actual[comm].items()))] if comm in actual else groups
        plausible = []
        for group in layouts:
            if group not in groups:
                continue
            period = step_period(group)
            valid = True
            for item in alerts:
                step = ((item["op_count"]-1)//period)+1
                receipt = item["collective_timings"]
                if len(receipt) != len(group):
                    valid = False
                    break
                for t in receipt:
                    rank = group[t["comm_rank"]]
                    s = spans[rank].get(step)
                    if (not s or short(t["host"]) != short(ranks[rank]["host"]) or
                            not s["start_mono_ns"] <= t["start_mono_ns"] < s["end_mono_ns"]):
                        valid = False
                        break
                if not valid:
                    break
            if valid:
                plausible.append(group)
        if comm not in actual:
            compatible = []
            for group in plausible:
                period = step_period(group)
                for item in alerts:
                    slot = (item["op_count"]-1) % period
                    expected = shapes.get((group,slot), ())
                    if len(expected)==1 and structural_shape(signature(item["operation_profile"])) not in expected:
                        break
                else:
                    compatible.append(group)
            plausible = compatible or plausible
        choices[comm] = plausible
    return choices


def eligible(item, layouts, envelope):
    if item.get("category") != "slow" or item.get("kind") not in CLASSIFIED:
        return None, [], "outside_slow_gate"
    if not layouts:
        return True, [], "unresolved_context"
    timings = item["collective_timings"]
    request_entry = item["kind"] == "S1" and len({short(r["host"]) for r in timings}) == 1
    starts = [r["start_mono_ns"] for r in timings]
    metric = "entry" if request_entry else "peak"
    value = (max(starts)-min(starts)) if request_entry else max(r["duration_ns"] for r in timings)
    sig = signature(item["operation_profile"])
    checks = []
    for group in layouts:
        step, slot = divmod(item["op_count"]-1, step_period(group))
        domain, phase, direction, microbatch = phase_slot(group, slot)
        primary = group,sig,metric
        phase_key = *primary,phase,direction
        group_history = envelope.phases.get(phase_key)
        position_history = envelope.slots.get((*primary,slot))
        row = dict(ranks=group, step=step+1, slot=slot+1, domain=domain, phase=phase,
                   direction=direction, microbatch=microbatch, score_ns=value, metric=metric)
        if not group_history or not position_history:
            row.update(retain=True, reason="reference_missing")
        else:
            cap = group_history["p99_ns"] + MARGIN_NS
            keep = value > cap
            if hasattr(envelope,"admission") and (domain=="TP" or not getattr(envelope,"hybrid",False)):
                entry = envelope.admission.get(phase_key, {})
                cap = entry.get("limit_ns")
                keep = cap is None or value > cap or item["t_max_ms"] >= 5000
                row["adaptive"] = entry
            row.update(retain=keep, limit_ns=cap, phase_history=group_history,
                       slot_history=position_history)
            for label, dist in (("phase",group_history),("slot",position_history)):
                for q in ("p95","p99"):
                    ref = dist[q+"_ns"]
                    row[f"{label}_delta_{q}_ns"] = value-ref
                    row[f"{label}_ratio_{q}"] = value/ref if ref else None
        checks.append(row)
    return any(row["retain"] for row in checks), checks, "phase_envelope"


def evaluate(stage, policy, envelope):
    case, run = read_case(stage)
    full_3d = all(row["workload"]=="3d" and row["profile"]=="qwen3-8b"
                  and row["topology"]==dict(tp=2,pp=2,dp=4) for row in case["ranks"])
    layouts = resolve(case, run, envelope.shapes) if full_3d else {}
    counts = Counter()
    phases = Counter()
    rows = []
    for item in case["alerts"]:
        if item.get("policy", "release") != policy or item["kind"] not in CLASSIFIED:
            continue
        counts["input"] += 1
        if not full_3d:
            counts["retained"] += 1
            continue
        retain, checks, reason = eligible(item, layouts[item["comm_hash"]], envelope)
        if retain:
            counts["retained"] += 1
        if not checks or any("phase_history" not in row for row in checks):
            counts["context_missing"] += 1
        contexts = sorted({(row["domain"],row["phase"],row["direction"]) for row in checks})
        key = "/".join(contexts[0]) if len(contexts)==1 else "ambiguous" if contexts else "unmapped"
        phases[f"{item['kind']} {key}"] += 1
        rows.append(dict(kind=item["kind"], comm=item["comm_hash"], op_count=item["op_count"],
                         roots=item["roots"], retain=retain, reason=reason, contexts=checks))
    return dict(job=(stage/"submitted").read_text().strip(), policy=policy, full_3d=full_3d,
                slow_steps=case["slow_steps"], counts=counts, distribution=phases, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--target", nargs=2, metavar=("STAGE","POLICY"), action="append", required=True)
    args = parser.parse_args()
    reference = Calibration(args.reference)
    targets = [evaluate(Path(stage),policy,reference) for stage,policy in args.target]
    print(json.dumps(dict(references=reference.jobs, margin_ms=MARGIN_NS/1e6, targets=targets),
                     separators=(",",":")))
