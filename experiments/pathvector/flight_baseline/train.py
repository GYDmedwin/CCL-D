"""A two-rank, one-bucket data-parallel training microbenchmark with common fault semantics."""

import datetime
import json
import os
from pathlib import Path
import signal
import socket
import sys
import threading
import time

import torch
import torch.distributed as dist
from common import serve_clock, wait_file, write
from progress import NUMBER, connect


def witness(run, rank, row):
    with (run / f"holdout-witness-{rank}.jsonl").open("a") as fd:
        fd.write(json.dumps(row) + "\n")


def measure_stream_delay(run, cycles, rank, host, step, device, case="gpu_stream", holdout=False):
    """Queue the same delay in every arm and bound its actual device interval off the trainer thread."""
    start = torch.cuda.Event(enable_timing=True)
    finish = torch.cuda.Event(enable_timing=True)
    requested = time.monotonic_ns()
    start.record()
    torch.cuda._sleep(cycles)
    finish.record()

    def collect():
        torch.cuda.set_device(device)
        lower = requested
        bounds = []
        for event in (start, finish):
            while True:
                before = time.monotonic_ns()
                if event.query():
                    bounds.append([lower, time.monotonic_ns()])
                    break
                lower = before
                time.sleep(.005)
            # The next event could have completed before the first was polled.
            lower = bounds[-1][0]
        if holdout:
            witness(run, rank, dict(kind="input", source=rank, host=host, step=step, op=step, bucket=1,
                                    onset_ns=bounds[0], end_ns=bounds[1], gpu_elapsed_ms=start.elapsed_time(finish)))
        else:
            write(run / "truth.json", dict(case=case, rank=rank, host=host, step=step,
                  onset=requested, gpu_onset_ns=bounds[0], gpu_end_ns=bounds[1], gpu_elapsed_ms=start.elapsed_time(finish)))

    sampler = threading.Thread(target=collect)
    sampler.start()
    return sampler


def train(run, case):
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    rank_plan = os.environ.get("HPDC_HOLDOUT_RANK_PLAN")
    config = json.loads(Path(rank_plan).read_text()) if rank_plan else None
    warmup = config["warmup"] if config else 20
    cases = {row["step"]: row for row in config["cases"]} if config else {}
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(18423)
    # Keep the process-group watchdog budget separate from Slurm startup.
    collective_timeout = 10 if config or case == "cold" else 8
    master, port = os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])
    routes = []
    for family, _, _, _, address in socket.getaddrinfo(master, port, type=socket.SOCK_STREAM):
        with socket.socket(family, socket.SOCK_DGRAM) as route:
            try:
                route.connect(address)
                routes.append([route.getsockname()[0], address[0]])
            except OSError:
                routes.append([None, address[0]])
    boot = dict(rank=rank, world=world, master=master, port=port, server=rank == 0, routes=routes,
                store_start_wall_ns=time.time_ns(), store_timeout_s=60, collective_timeout_s=collective_timeout,
                nccl_runtime_connect=os.environ.get("NCCL_RUNTIME_CONNECT"))
    try:
        store = dist.TCPStore(master, port, world, rank == 0, timeout=datetime.timedelta(seconds=60))
        boot.update(store_ready_wall_ns=time.time_ns(), socket=str(store))
        # device_id eagerly creates NCCL; no collective is issued before measured cold step 1.
        dist.init_process_group("nccl", store=store, rank=rank, world_size=world, device_id=device,
                                timeout=datetime.timedelta(seconds=collective_timeout))
        boot["group_ready_wall_ns"] = time.time_ns()
    finally:
        write(run / f"bootstrap-{rank}.json", boot)
    model = torch.nn.Linear(2048, 2048, bias=False, device=device)
    opt = torch.optim.SGD(model.parameters(), lr=.01)
    x = torch.randn(512, 2048, device=device)
    target = torch.randn_like(x)
    def objective():
        hidden = x
        for _ in range(6):
            hidden = hidden + .125 * model(hidden).relu()
        return (hidden - target).square().mean()
    # Initialize local compute and gradient buffers without issuing a collective.
    objective().backward()
    opt.zero_grad(set_to_none=True)
    start_evt, end_evt = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start_evt.record()
    torch.cuda._sleep(20_000_000)
    end_evt.record()
    end_evt.synchronize()
    cycles = int(20_000_000 * 1200 / start_evt.elapsed_time(end_evt))
    host = os.environ.get("SLURMD_NODENAME") or socket.gethostname()
    ready = dict(host=host, torch=torch.__version__, cuda=torch.version.cuda,
          flight_recorder_timing_env=os.environ.get("TORCH_NCCL_ENABLE_TIMING"),
          flight_recorder_coord_ms=os.environ.get("TORCH_NCCL_COORD_CHECK_MILSEC"),
          nccl=torch.cuda.nccl.version(), device=torch.cuda.get_device_name(), affinity=sorted(os.sched_getaffinity(0)),
          loaded_nccl=sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                              if "/libnccl.so" in line}))
    token = bytes.fromhex(os.environ["CCLD_PULL_TOKEN"])
    serve_clock(run, rank, token, ready)
    progress = connect(run, token, rank, b"P")
    wait_file(run / "go", 30)
    steps = warmup + config["measured"] if config else (100 if case == "healthy" else (1 if case == "cold" else 26))
    durations, losses = [], []
    cpu_start = None
    sampler = None
    holdout_samplers = []
    fault_rank = int(os.environ.get("HPDC_FAULT_RANK", "1"))
    if not 0 <= fault_rank < world:
        raise ValueError("fault rank is outside the process group")
    progress.sendall(NUMBER.pack(0))
    for step in range(1, steps + 1):
        if step == warmup + 1:
            cpu_start = time.process_time_ns()
        begin = time.monotonic_ns()
        opt.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        grad = model.weight.grad
        if config and (control := cases.get(step)):
            kind = control["kind"]
            if kind == "input":
                holdout_samplers.append(measure_stream_delay(
                    run, int(cycles * control["duration_ms"] / 1200), rank, host, step, device, holdout=True))
            else:
                start = time.monotonic_ns()
                row = dict(kind=kind, source=rank, host=host, step=step, op=step, bucket=1, onset_ns=[start]*2)
                if kind == "skip":
                    witness(run, rank, row)
                    wait_file(run / "cold-evaluation-closed", 30)
                    progress.close()
                    return
                time.sleep(control["duration_ms"] / 1000)
                row["end_ns"] = [time.monotonic_ns()] * 2
                witness(run, rank, row)
        elif not config and case == "gpu_stream" and rank == fault_rank and step == 19:
            sampler = measure_stream_delay(run, cycles, rank, host, step, device)
        elif not config and rank == fault_rank and ((case == "cold" and step == 1) or (case in ("slow", "heartbeat") and step == 19)):
            fault = dict(rank=rank, host=host, step=step, case=case, onset=time.monotonic_ns())
            if case == "cold":
                write(run / "truth.json", fault)
                # Keep the skipped rank alive through the configured watchdog timeout.
                wait_file(run / "cold-observed", 33)
                (run / "missing-rank-survived").touch()
                progress.close()
                return
            if case == "slow":
                time.sleep(1.2)
                fault["end"] = time.monotonic_ns()
                write(run / "truth.json", fault)
            else:
                # Every arm runs the same GPU delay. CCL-D alone has a wakeup thread to freeze.
                pid = os.environ.get("HPDC_AGENT_PID")
                if pid:
                    os.kill(int(pid), signal.SIGUSR1)
                sampler = measure_stream_delay(run, cycles, rank, host, step, device, case=case)
        if case == "cold":
            write(run / "timeout-anchor.json", time.monotonic_ns())
            work = dist.all_reduce(grad, async_op=True)
            stamp = time.monotonic_ns()
            print(f"rank {rank} returned asynchronous AllReduce work at {stamp}", flush=True)
            write(run / "timeout-work-enqueued.json", dict(rank=rank, returned_ns=stamp))
            work.wait()
        else:
            dist.all_reduce(grad)
        grad.div_(world)
        opt.step()
        torch.cuda.synchronize()
        progress.sendall(NUMBER.pack(step))
        durations.append(time.monotonic_ns() - begin)
        losses.append(loss.item())
    cpu_end = time.process_time_ns()
    progress.close()
    if sampler is not None:
        sampler.join()
    for sampler in holdout_samplers:
        sampler.join()
    if step > warmup:
        write(run / f"training-{rank}.json", dict(warmup=warmup, durations_ns=durations[warmup:],
              loss=losses, cpu_s=(cpu_end - cpu_start) / 1e9))
    if os.environ.get("HPDC_FR_CAPTURE_COMPLETED") == "1":
        wait_file(run / "completed-capture-done", 12)
    dist.destroy_process_group()


if __name__ == "__main__":
    train(Path(sys.argv[1]), sys.argv[2])
