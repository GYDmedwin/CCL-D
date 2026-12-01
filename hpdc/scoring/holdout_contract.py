"""Validate a custodian plan and project it into per-trainer inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


QWEN = "qwen-dp8-32"
H100 = "h100-dp2"
ARENAS = {
    QWEN: dict(world=32, warmup=6, measured=42, earliest=18, buckets=127,
               kinds=("host", "input", "pre_send", "post_send")),
    H100: dict(world=2, warmup=20, measured=42, earliest=31, buckets=1,
               kinds=("host", "input")),
}
RECOVERY_WINDOW_NS = 2_000_000_000
COLD_WINDOW_NS = 15_000_000_000
FR_PROGRESS_STALL_MS = 50
FR_COORD_MS = 10


def integer(value, first, last, name):
    if type(value) is not int or not first <= value <= last:
        raise ValueError(f"{name} must be an integer in [{first}, {last}]")
    return value


def acquisition_window(plan):
    if plan["profile"] == "cold":
        return 0, 1
    arena = ARENAS[plan["arena"]]
    return arena["warmup"], arena["measured"]


def validate_plan(plan):
    if set(plan) != {"version", "arena", "profile", "cases", "arms"} or plan["version"] != 1:
        raise ValueError("expected the version 1 custodian plan fields")
    arena, profile = plan["arena"], plan["profile"]
    spec = ARENAS.get(arena)
    if spec is None or profile not in {"steady", "cold"} or (profile == "cold" and arena != H100):
        raise ValueError("unknown arena or execution profile")
    cases = plan["cases"]
    if not isinstance(cases, list) or (arena == H100 and len(cases) > 1) or (profile == "cold" and len(cases) != 1):
        raise ValueError("wrong number of controls for the arena")
    arms = ["ccld"] if arena == QWEN else ["ccld", "fr_watchdog"]
    if arena == H100 and profile == "steady":
        arms = ["ccld", "fr_request", "off"] if cases else ["ccld", "fr_request", "off", "off"]
    given = plan["arms"]
    if not isinstance(given, list) or not all(isinstance(a, str) for a in given) or sorted(given) != sorted(arms):
        raise ValueError("the arm order must be a permutation of the registered arms")
    ids, active = set(), set()
    for case in cases:
        fields = {"id", "step", "source", "kind", "bucket", "duration_ms", "last_step"}
        required = fields - {"last_step", "duration_ms"} if profile == "cold" else fields - {"last_step"}
        if not required <= case.keys() <= fields:
            raise ValueError("unexpected control fields")
        name = case["id"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", name) or name in ids:
            raise ValueError("control IDs must be distinct identifiers")
        ids.add(name)
        source = integer(case["source"], 0, spec["world"] - 1, "source")
        if profile == "cold":
            for field in ("step", "bucket", "last_step"):
                integer(case.get(field, 1), 1, 1, field)
            if case["kind"] != "skip" or "duration_ms" in case:
                raise ValueError("the cold profile is a permanent first-AllReduce skip")
            continue
        if case["kind"] not in spec["kinds"]:
            raise ValueError("unsupported control kind for the arena")
        last = spec["warmup"] + spec["measured"] - 1
        start = integer(case["step"], spec["earliest"], last, "step")
        stop = integer(case.get("last_step", start), start, last, "last_step")
        integer(case["duration_ms"], 100, 3000, "duration_ms")
        bucket = case["bucket"]
        if bucket != "last" or arena != QWEN:
            integer(bucket, 1, spec["buckets"], "bucket")
        lane = source % 4 if arena == QWEN else 0
        for step in range(start, stop + 1):
            if (lane, step) in active:
                raise ValueError("independent simultaneous controls must use disjoint DP groups")
            active.add((lane, step))
    return plan


def load_plan(path, expected_sha):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha:
        raise ValueError("custodian plan SHA-256 mismatch")
    return validate_plan(json.loads(data))


def segments(plan):
    for case in plan["cases"]:
        for step in range(case["step"], case.get("last_step", case["step"]) + 1):
            yield dict(case, step=step)


def step_classes(plan):
    warmup, measured = acquisition_window(plan)
    steps = set(range(warmup + 1, warmup + measured + 1))
    injected = {row["step"] for row in segments(plan)}
    drain = {step + 1 for step in injected} & (steps - injected)
    return sorted(drain), sorted(steps - injected - drain)


def prepare(plan, destination):
    """The observer gets architecture metadata, the trainer gets its own controls."""
    destination.mkdir(mode=0o700)
    private = destination / "trainers"
    private.mkdir(mode=0o700)
    warmup, measured = acquisition_window(plan)
    rows = list(segments(plan))
    for rank in range(ARENAS[plan["arena"]]["world"]):
        cases = [{k: row[k] for k in row if k not in {"id", "last_step"}}
                 for row in rows if row["source"] == rank]
        (private / f"rank-{rank}.json").write_text(json.dumps(dict(
            cases=cases, bucket=1, duration_ms=0, warmup=warmup, measured=measured)) + "\n")
    public = dict(arena=plan["arena"], profile=plan["profile"], warmup=warmup,
                  measured=measured, arms=plan["arms"])
    (destination / "execution.json").write_text(json.dumps(public) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(load_plan(args.plan, args.sha256), args.destination)
