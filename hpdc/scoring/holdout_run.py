"""Seal acquisition receipts, then generate TRUTH and score an independent arm."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .holdout_adapters import read_notices
from .holdout_contract import ARENAS, H100, QWEN, acquisition_window, load_plan
from .holdout_report import summarize
from .holdout_truth import generate


def file_sha(path):
    h = sha256()
    with path.open("rb") as fd:
        for block in iter(lambda: fd.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def manifest(run):
    # The authentication token is transient. Schedules are held outside the
    # capture directory; trainer timing witnesses are part of this seal.
    paths = sorted(p for p in run.rglob("*") if p.is_file() and p.name != "token")
    if any(p.is_symlink() for p in paths):
        raise ValueError("sealed captures must contain the actual receipts")
    return {str(p.relative_to(run)): file_sha(p) for p in paths}


def read(path, missing=None):
    return json.loads(path.read_text()) if path.is_file() else missing


def jsonl(path):
    with path.open() as fd:
        yield from map(json.loads, fd)


def write_json(path, data):
    with path.open("x") as fd:
        json.dump(data, fd, indent=2)
        fd.write("\n")


def seal(run, target):
    if target.resolve().is_relative_to(run.resolve()):
        raise ValueError("put the seal outside the capture being hashed")
    write_json(target, manifest(run))


def capture(run, plan, backend):
    arena = plan["arena"]
    size = ARENAS[arena]["world"]
    warmup, measured = acquisition_window(plan)
    last_step = warmup + measured
    acquisition = read(run / "acquisition.json", {})
    scope = read(run / "scope-report.json", {})
    subscriber = read(run / "pv-notice-summary.json", {})
    layout = read(run / "scope-layout.json", dict(hosts={}, communicators={}))
    ranks = [read(run / f"rank-{r}.json", {}) for r in range(size)]
    cold = plan["profile"] == "cold"
    cold_window = acquisition.get("cold_window")
    rank_clocks = None
    clocks = None
    if arena == QWEN:
        clock_receipt = read(run / "scope-report-clock-input.json", {})
        clocks = clock_receipt.get("clocks", {})
        pattern = "phase-truth-*.jsonl"
        ended = (run / "complete").is_file() and all(len(row.get("wall_ms", ())) == measured for row in ranks)
    else:
        ready = {str(r): read(run / f"ready-{r}.json", {}) for r in range(size)}
        if not layout["communicators"] and backend not in ("pathvector", "v2"):
            layout = dict(hosts={rank: row["host"] for rank, row in ready.items() if "host" in row},
                          communicators={"1": dict(ranks=list(range(size)), period=1, first=1)})
        raw = read(run / "clock-calibration.json", {}).get("ranks", {})
        rank_clocks = {int(r): [(t["rank_ns"], t["observer_send_ns"], t["observer_recv_ns"]) for t in v["samples"]]
                       for r, v in raw.items()}
        pattern = "holdout-witness-*.jsonl"
        applicable = {"ccld": {"pathvector", "v2"}, "off": {"off"},
                      "fr_request": {"flight", "duration"}, "fr_watchdog": {"watchdog"}}
        mode = acquisition.get("mode")
        if mode and backend not in applicable[mode]:
            raise ValueError("comparison backend does not match the captured arm")
        ended = (len(rank_clocks) == size and acquisition.get("final_progress") == [last_step]*size
                 and all(len(read(run/f"training-{r}.json", {}).get("durations_ns", ())) == measured for r in range(size)))
        if cold:
            ended = (len(rank_clocks) == size and len(acquisition.get("progress_started", ())) == size
                     and bool(cold_window) and cold_window.get("cleanup_ns", -1) >= cold_window["end_ns"]
                     and (run / "timeout-work-enqueued.json").is_file())
        if backend == "flight":
            ended = ended and all(req.get("all_read_ns") for req in acquisition.get("requests", ()))
        if backend == "watchdog":
            ended = ended and acquisition.get("watchdog_clock", {}).get("all_read_ns") is not None
    if backend in ("pathvector", "v2"):
        wire = scope.get("wire", {}).get("counts", {})
        complete = (scope.get("last_closed_step") == last_step
                    and wire.get("entered", 0) == wire.get("complete", -1)
                    and wire.get("dropped", 0) == wire.get("rank_stream_lost", 0) == 0)
        if arena == QWEN:
            stats = [read(p) for p in sorted(run.glob("pv-stats-*.json"))]
            complete = complete and len(stats) == 4 and all(
                row.get("bootstrap_evictions") == row.get("pv_queue_overflow") == 0 for row in stats)
        ended = ended and bool(subscriber.get("complete")) and (cold and backend == "pathvector" or complete)
    duration_sequences = set(acquisition.get("duration_completed_sequences", ()))
    coverage = {str(step): "complete" if ended and (backend != "duration" or step in duration_sequences) else "gap"
                for step in range(warmup + 1, last_step + 1)}
    witness = (row for source in sorted(run.glob(pattern)) for row in jsonl(source))
    truth = generate(plan, layout, witness, coverage, clocks=clocks, rank_clocks=rank_clocks, cold_window=cold_window)
    stream = run / "pv-notices.jsonl"
    notices = read_notices(backend, arena, layout, subscriber=jsonl(stream) if stream.exists() else (),
                           scope=scope, acquisition=acquisition)
    return truth, notices


def evaluate(run, raw_seal, seal_sha, plan_file, plan_sha, backend, output):
    if file_sha(raw_seal) != seal_sha or read(raw_seal) != manifest(run):
        raise ValueError("capture seal does not match the original acquisition receipts")
    plan = load_plan(plan_file, plan_sha)
    truth, stream = capture(run, plan, backend)
    result = summarize(truth, stream)
    output.mkdir(mode=0o700)
    write_json(output / "TRUTH.json", truth)
    with (output / "NOTICES.jsonl").open("x") as fd:
        for row in stream:
            fd.write(json.dumps(row) + "\n")
    write_json(output / "SCORE.json", dict(plan_sha256=plan_sha, capture_sha256=seal_sha, backend=backend, **result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="verb", required=True)
    seal_args = sub.add_parser("seal")
    seal_args.add_argument("run", type=Path)
    seal_args.add_argument("manifest", type=Path)
    score_args = sub.add_parser("score")
    for name, kind in (("run", Path), ("manifest", Path), ("capture_sha", str),
                       ("plan", Path), ("plan_sha", str), ("backend", str), ("output", Path)):
        score_args.add_argument(name, type=kind)
    args = cli.parse_args()
    if args.verb == "seal":
        seal(args.run, args.manifest)
        print(file_sha(args.manifest))
    else:
        evaluate(args.run, args.manifest, args.capture_sha, args.plan, args.plan_sha, args.backend, args.output)
