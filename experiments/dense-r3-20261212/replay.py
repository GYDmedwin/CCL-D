"""Recalculate the packaged aggregate evidence with Python 3.10+ and its standard library."""

from pathlib import Path
import hashlib
import json
import math
import random
import statistics

HERE = Path(__file__).resolve().parent
METRICS = ("p50", "mean", "p95")
DRAW_COUNT = 10000
SEED = 20261212


def read(path):
    return json.loads((HERE / path).read_bytes())


def check(condition, info):
    if not condition:
        raise ValueError(info)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def quantile(ordered, q):
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    return ordered[lo] + (pos - lo) * (ordered[math.ceil(pos)] - ordered[lo])


def metrics(values):
    data = sorted(values)
    return (statistics.median(data), math.fsum(data) / len(data), quantile(data, 0.95))


def mix(x, y, w):
    return x + (y - x) * w


def intervals(series, test, left, right, weight, block):
    # Shared indices across arms keep matched training steps together.
    # Draw eight circular blocks when block=4. Slurm weights are fixed.
    rng = random.Random(SEED + block)
    x, y, z = (series[k] for k in (test, left, right))
    diff = [[] for _ in METRICS]
    pct = [[] for _ in METRICS]
    for _ in range(DRAW_COUNT):
        ids = [
            (j + offset) % 32
            for j in (rng.randrange(32) for _ in range(32 // block))
            for offset in range(block)
        ]
        xx, yy, zz = (metrics(v[i] for i in ids) for v in (x, y, z))
        for j in range(3):
            ref = mix(yy[j], zz[j], weight)
            delta = xx[j] - ref
            diff[j].append(delta)
            pct[j].append(100 * delta / ref)

    def bounds(seq):
        seq.sort()
        return [quantile(seq, q) for q in (0.025, 0.975)]

    return {name: dict(ms=bounds(diff[j]), pct=bounds(pct[j])) for j, name in enumerate(METRICS)}


def comparison(series, mids, target, left, right, blocks):
    w = (mids[target] - mids[left]) / (mids[right] - mids[left])
    check(0 < w < 1, (target, left, right, w))
    v, a, b = (metrics(series[k]) for k in (target, left, right))
    observed = {}
    for j, name in enumerate(METRICS):
        ref = mix(a[j], b[j], w)
        observed[name] = dict(value=v[j], baseline=ref, ms=v[j] - ref, pct=100 * (v[j] - ref) / ref)
    ci = {str(block): intervals(series, target, left, right, w, block) for block in blocks}
    return dict(left=left, right=right, weight=w, point=observed, ci=ci)


def storage():
    receipt = read("storage.json")
    answer = {}
    for name, sample in receipt["samples"].items():
        counts = sample["bytes"]
        check(counts["raw"] == receipt["record_bytes"] * sample["records"], name)
        audits = sample["observation_audits"]
        check(set(audits) == {"raw", "ring", "full", "compact", "guarded"}, name)
        check(all(a == audits["raw"] for a in audits.values()), name)
        check(sum(audits["raw"]["counts"].values()) == sample["records"], name)
        check(counts["compact"] < counts["full"] < counts["raw"], name)
        if name.startswith("96-"):
            results = sample["regression"]
            expected = list(range(8)) if name.endswith("injected") else []
            check(set(results) == set(audits) and sample["pp_pairs"] == 9216, name)
            check(all(len(v) == 3 and v == results["raw"] for v in results.values()), name)
            check(
                all(t["hit_indices"] == expected and not t["healthy_alerts"] for t in results["raw"]),
                name,
            )
        if name in receipt["steady"]:
            scale, rem = divmod(1000 - receipt["steps"], receipt["formal_steps"])
            check(rem == 0, name)
            projection = {k: counts[k] + scale * v for k, v in receipt["steady"][name].items()}
            projection["ring_cap"] = int(name.split("-")[0]) * 64 * (1 << 20)
            check(projection == sample["thousand_step_bytes"], name)
            answer[name] = projection
    ring = receipt["rollover"]
    check(
        ring["frozen_suffix_verified"]
        and ring["segments"] == 4
        and ring["live_bytes"] <= 64 * (1 << 20),
        "rollover",
    )
    return answer


def main():
    measurements = read("measurements.json")
    runtime = read("runtime.json")
    check(len(runtime["candidate_sha256"]) == 2, "pinned binaries")
    answer = {}
    for placement, run in measurements["timing"].items():
        check(all(len(v) == 32 for v in run["step_ms"].values()), placement)
        cases = {}
        for target, left, right in (("full-a", "off-a", "off-mid"), ("full-b", "off-mid", "off-b")):
            observed = comparison(run["step_ms"], run["midpoints_s"], target, left, right, [4])
            check(
                all(observed[k] == run["expected"][target][k] for k in ("point", "ci")),
                (placement, target),
            )
            cases[target] = [observed["point"]["p50"]["pct"], observed["ci"]["4"]["p50"]["pct"][1]]
        check(all(v[1] < 1 for v in cases.values()) == run["under_1_at_95pct"], placement)
        answer[placement] = cases
    for key, proof in measurements["qualification"].items():
        before = all(
            proof[stage]["before_completion"] == proof[stage]["expected_rank_buckets"]
            for stage in ("warmup", "measured")
        )
        check(before == proof["before_completion_all"], key)
        if proof["qualified"]:
            check(before and proof["teardown_all"] and proof["loss_matches"], key)
            check(all(proof["native"][k] == v for k, v in proof["expected_native"].items()), key)
            check(
                not any(
                    proof["native"][k]
                    for k in ("coverage_gap", "dropped", "rank_stream_lost", "unpaired_native")
                ),
                key,
            )
    for key, fault in measurements["attribution"].items():
        check(sum(c["exact_before_recovery"] for c in fault["cases"]) == fault["qualified_hits"], key)
    for name, expected in runtime["relay_sha256"].items():
        check(digest((HERE / "relay" / name).read_bytes()) == expected, name)
    answer["estimated_1000_steps_bytes"] = storage()
    print(json.dumps(answer, indent=2))


if __name__ == "__main__":
    main()
