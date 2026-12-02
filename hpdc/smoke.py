"""Run the same two-rank HPDC integration test with NCCL or RCCL."""

import argparse
from contextlib import ExitStack
import ctypes
from datetime import timedelta
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
import time

from .scoring.holdout_score import score


WORLD = 2
WARMUP = 20
MEASURED = 42
FAULT_STEP = 37
FAULT_RANK = 1
ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def until(check, seconds, description, processes=()):
    deadline = time.monotonic() + seconds
    while True:
        for process in processes:
            if process.poll() is not None:
                raise RuntimeError(f"{process.label} exited early ({process.returncode}); see its log")
        value = check()
        if value:
            return value
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        time.sleep(.025)


def terminate(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def spawn(files, output, label, env, command):
    log = files.enter_context((output / f"{label}.log").open("w"))
    process = subprocess.Popen(command, env=env, cwd=output, stdout=log, stderr=subprocess.STDOUT)
    process.label = label
    files.callback(terminate, process)
    return process


def log_line(output, label, prefix):
    return next((line for line in (output / f"{label}.log").read_text().splitlines()
                 if line.startswith(prefix)), None)


def wait_success(process, seconds):
    result = process.wait(timeout=seconds)
    if result:
        raise RuntimeError(f"{process.label} returned {result}; see its log")


def train(output, rank, package):
    # torch.cuda and ProcessGroupNCCL also expose the HIP device and RCCL in a HIP build.
    import torch
    from torch import distributed as dist

    manifest = json.loads((package / "build.json").read_text())
    device = torch.device("cuda", rank)
    if torch.cuda.device_count() != WORLD:
        raise RuntimeError("the smoke test needs exactly two visible, allocated accelerators")
    active_backend = "rccl" if torch.version.hip else "nccl"
    if not dist.is_nccl_available() or active_backend != manifest["backend"]:
        raise RuntimeError("PyTorch and the selected installation must support the same collective backend")
    torch.cuda.set_device(device)
    port_file = output / "store-port"
    timeout = timedelta(seconds=40)
    if rank == 0:
        store = dist.TCPStore("127.0.0.1", 0, WORLD, True, timeout, wait_for_workers=False)
        temporary = port_file.with_suffix(".tmp")
        temporary.write_text(str(store.port))
        temporary.replace(port_file)
    else:
        until(port_file.is_file, 30, "rank 0 rendezvous readiness")
        store = dist.TCPStore("127.0.0.1", int(port_file.read_text()), WORLD, False, timeout)
    dist.init_process_group("nccl", store=store, rank=rank, world_size=WORLD, timeout=timeout,
                            device_id=device)
    try:
        mapped = {Path(line.split(maxsplit=5)[-1]) for line in Path("/proc/self/maps").read_text().splitlines()
                  if line.split(maxsplit=5)[-1].startswith("/")}
        library = (package / manifest["library"]).resolve()
        handoff = (package / manifest["handoff"]).resolve()
        if library not in mapped or handoff not in mapped:
            raise RuntimeError("the trainer did not map both libraries advertised in build.json")
        lib_name = library.name.split(".so")[0] + ".so"
        if {p for p in mapped if p.name.startswith(lib_name)} != {library}:
            raise RuntimeError(f"the trainer mapped more than one {lib_name} implementation")
        get_version = ctypes.CDLL(str(library)).ncclGetVersion
        get_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
        version = ctypes.c_int()
        major, minor, patch = map(int, manifest["version"].split("-")[0].split("."))
        if get_version(ctypes.byref(version)) or version.value != 10000 * major + 100 * minor + patch:
            raise RuntimeError("the loaded collective library version differs from build.json")
        buffer = torch.empty(262144, device=device)
        for step in range(1, WARMUP + MEASURED + 1):
            # Give the agent enough normal iterations to form a baseline and align the clocks.
            time.sleep(.025)
            buffer.fill_(rank + 1)
            if step == FAULT_STEP and rank == FAULT_RANK:
                start = time.monotonic_ns()
                time.sleep(1.5)
                end = time.monotonic_ns()
                write_json(output / "fault.json", dict(rank=rank, step=step, start_ns=start, end_ns=end))
            dist.all_reduce(buffer)
            torch.cuda.synchronize()
            if not buffer.eq(3).all().item():
                raise ValueError(f"AllReduce result differs on rank {rank} at step {step}")
        write_json(output / f"rank-{rank}.json", dict(rank=rank, steps=step, backend=active_backend,
                   runtime_version=version.value, torch_version=torch.__version__,
                   device=torch.cuda.get_device_name(device), library=str(library), handoff=str(handoff)))
    finally:
        dist.destroy_process_group()


def validate(output, manifest):
    def read(name):
        return json.loads((output / name).read_text())

    last_step = WARMUP + MEASURED
    scope = read("scope-report.json")
    wire = scope["wire"]["counts"]
    subscriber = read("pv-notice-summary.json")
    stats, = [json.loads(path.read_text()) for path in output.glob("pv-stats-*.json")]
    if (scope["last_closed_step"] != last_step or not subscriber["complete"]
            or wire["entered"] != WORLD * last_step or wire["complete"] != wire["entered"]
            or wire.get("dropped", 0) or wire.get("rank_stream_lost", 0)
            or stats["pv_queue_overflow"] or stats["bootstrap_evictions"]):
        raise ValueError("the compact stream or Path-Vector worker lost records")
    entries = []
    for rank in range(WORLD):
        receipt, = (output / "handoff-stats").glob(f"rank-{rank}-*.stats")
        label, records, waits, enters, bound, queries, native_queries = receipt.read_text().split()
        if label != "STATS" or int(enters) < last_step or int(bound) == 0:
            raise ValueError(f"rank {rank} failed to bind passive handoff observations")
        entries.append(dict(rank=rank, records=int(records), waits=int(waits), enters=int(enters),
                            bound=int(bound), queries=int(queries), native_queries=int(native_queries)))
    layout = read("scope-layout.json")
    name, = layout["communicators"]
    communicator = int(name, 16)
    registry = layout["communicators"][name]
    op = registry["first"] + (FAULT_STEP - 1) * registry["period"]
    fault = read("fault.json")
    # The two trainers and the observer share the kernel monotonic clock in this test.
    # Use the same scorer as a sealed holdout and keep only the injection's actual lifetime.
    target = [communicator, op, [FAULT_RANK]]
    measured = range(WARMUP + 1, last_step + 1)
    segment = dict(step=FAULT_STEP, onset_ns=[fault["start_ns"]] * 2, end_ns=fault["end_ns"],
                   operations=[[communicator, op]], answers=[
                       ["observed_late_ranks", target], ["host_pre_enqueue_late", target]])
    truth = dict(events=[dict(id="host-delay", segments=[segment])],
                 step_coverage={str(step): "complete" for step in measured},
                 negative_steps=[step for step in measured if step != FAULT_STEP])
    write_json(output / "truth.json", truth)
    with (output / "pv-notices.jsonl").open() as stream:
        result = score(truth, map(json.loads, stream))
    write_json(output / "score.json", result)
    event = result["events"]["host-delay"]
    if event["first_primary"]["status"] != "correct" or result["negative_steps"]["steps_with_primary"]:
        raise ValueError("the shared scorer did not confirm the injected rank or flagged a healthy step")
    report = dict(backend=manifest["backend"], base_commit=manifest["base_commit"], arch=manifest["arch"],
                  entered=wire["entered"], completed=wire["complete"], lost=0,
                  fault_rank=FAULT_RANK, fault_step=FAULT_STEP, first_correct_ms=event["first_correct_ms"],
                  clean_steps_with_primary=len(result["negative_steps"]["steps_with_primary"]),
                  handoff=entries, ranks=[read(f"rank-{rank}.json") for rank in range(WORLD)])
    write_json(output / "smoke-report.json", report)
    print(output / "smoke-report.json")


def smoke(package, output, torch_python):
    manifest = json.loads((package / "build.json").read_text())
    output.mkdir(parents=True, mode=0o700)
    with ExitStack() as files:
        local = Path(files.enter_context(tempfile.TemporaryDirectory(prefix="hpdc-")))
        handoff = local / "handoff"
        handoff.mkdir(mode=0o700)
        stats = output / "handoff-stats"
        stats.mkdir(mode=0o700)
        rank_socket = str(local / "node.sock")
        python_path = os.pathsep.join((str(package / "python"), str(ROOT)))
        if extra := os.environ.get("PYTHONPATH"):
            python_path += os.pathsep + extra
        env = dict(os.environ, PYTHONPATH=python_path, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                   CCLD_PULL_TOKEN=secrets.token_hex(32), CCLD_PATHVECTOR_DIR=str(output),
                   CCLD_PV_NODE_ID="0", CCLD_PV_WORLD=str(WORLD), CCLD_PV_PERIOD="1", CCLD_PV_FIRST="1",
                   CCLD_PV_WARMUP_STEPS=str(WARMUP), CCLD_PV_HANG_MS="500", CCLD_PV_PASSIVE_HANDOFF="1",
                   CCLD_HANDOFF_DIR=str(handoff), CCLD_HANDOFF_STATS_DIR=str(stats))
        env.setdefault("CCLD_PV_BOOTSTRAP_RECORDS", "131072")
        agent = spawn(files, output, "agent", env, [sys.executable, "-u", "-m", "ccld.tools.live_transport",
                      "--socket", rank_socket, "--bind", "127.0.0.1", "--port", "0", "--records", "4096",
                      "--scope", "--no-compress"])
        ready = until(lambda: log_line(output, "agent", "CCLD_NODE_READY "), 20, "node agent readiness", (agent,))
        endpoint = ready.split()[1]
        observer = spawn(files, output, "observer", env,
                         [sys.executable, "-u", "-m", "ccld.analyzer.scope.compact_scope", "--node", endpoint,
                          "--world-size", str(WORLD), "--period", "1", "--first-op", "1",
                          "--warmup", str(WARMUP), "--steps", str(MEASURED), "--backend", "native", "--poll-s", ".003",
                          "--pathvector-notices", str(output), "--report", str(output / "scope-report.json")])
        until(lambda: log_line(output, "observer", "CCLD_ANALYZER_READY"), 20, "observer readiness",
              (agent, observer))
        library = (package / manifest["library"]).resolve()
        libraries = [str(library.parent)]
        if extra := env.get("LD_LIBRARY_PATH"):
            libraries.append(extra)
        trainer_env = dict(
            env, NCCL_CCLD_ENABLE="1", NCCL_CCLD_MODE="1", NCCL_CCLD_NODE_SOCKET=rank_socket,
            NCCL_CCLD_COMPLETION="event", NCCL_CCLD_REUSE_NCCL_COMPLETION_EVENT="0",
            NCCL_CCLD_WAIT_ENABLE="1", NCCL_CCLD_POLL_US="200", NCCL_CCLD_FRAME_BLOCKS="64",
            NCCL_CCLD_QUEUE_SLOTS="4096", NCCL_CCLD_DUMP_MS="60000", NCCL_ALGO="Ring", NCCL_PROTO="Simple",
            LD_PRELOAD=os.pathsep.join((str(package / manifest["handoff"]), str(library))),
            LD_LIBRARY_PATH=os.pathsep.join(libraries), WORLD_SIZE=str(WORLD),
        )
        trainers = [spawn(files, output, f"rank-{rank}", dict(trainer_env, RANK=str(rank)),
                          [str(torch_python), "-u", "-m", "hpdc.smoke", "--package", str(package),
                           "--output", str(output), "--rank", str(rank)]) for rank in range(WORLD)]
        for trainer in trainers:
            wait_success(trainer, 85)
        observer.send_signal(signal.SIGTERM)
        until(lambda: (output / "pv-input-drained").exists(), 20, "observer could not drain telemetry",
              (agent, observer))
        agent.send_signal(signal.SIGTERM)
        wait_success(agent, 20)
        wait_success(observer, 20)
    validate(output, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="installation with build.json")
    parser.add_argument("--output", type=Path, required=True, help="new per-run output directory")
    parser.add_argument("--torch-python", type=Path, default=Path(sys.executable),
                        help="interpreter with PyTorch for the selected accelerator")
    parser.add_argument("--rank", type=int, choices=range(WORLD), help=argparse.SUPPRESS)
    args = parser.parse_args()
    package = args.package.resolve()
    output = args.output.resolve()
    if args.rank is None:
        smoke(package, output, args.torch_python.absolute())
    else:
        train(output, args.rank, package)


if __name__ == "__main__":
    main()
