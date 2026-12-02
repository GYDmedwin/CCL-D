"""Stagger fixed-period four-timestamp exchanges on numeric clock-only endpoints."""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import socket
import time

from ccld.tools.live_transport import job_token
from ccld.tools.node_heartbeat import sample_clock
from ._wire import Channel, core, host_matches, raw_sample, save, triplet, validate_placement
from .server import numeric_peer


PERIOD_S = .5
TIMEOUT_S = .25


async def collect_peer(host, port, address, token, epoch, stop, emit, phase=0):
    if not 0 <= phase < PERIOD_S:
        raise ValueError("phase must be within the sampling period")
    if not isinstance(epoch, bytes) or len(epoch) != 16:
        raise ValueError("expected an authenticated 16-byte data agent epoch")
    channel = Channel(numeric_peer(address, port))
    loop = asyncio.get_running_loop()
    due = loop.time() + phase
    try:
        while not stop.is_set():
            delay = due - loop.time()
            if delay > 0:
                try:
                    await asyncio.wait_for(stop.wait(), delay)
                    break
                except asyncio.TimeoutError:
                    pass
            try:
                reading = await sample_clock(host, port, token, TIMEOUT_S, connection=channel)
            except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError) as exc:
                emit(dict(kind="error", endpoint=host, port=port, error=type(exc).__name__,mono_ns=time.monotonic_ns()))
            else:
                if reading.epoch != epoch or reading.wakeups:
                    raise ValueError(f"{host} clock endpoint changed epoch or supplied data-plane rows")
                emit(raw_sample(host, port, reading, channel.header))
            due += PERIOD_S
            now = loop.time()
            if due < now:
                due += math.ceil((now - due) / PERIOD_S) * PERIOD_S
    finally:
        channel.close()


async def collect(a):
    out = a.out_dir
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("use an empty calibration receipt directory")
    plan = json.loads(a.cpu_layout.read_text())
    host = socket.gethostname()
    if not host_matches(host, a.coordinator_host) or not host_matches(host, plan["host"]):
        raise ValueError("collector and observer must share the host monotonic clock")
    validate_placement(a.cpu, plan, os.sched_getaffinity(0), core)
    if core(a.cpu) == core(plan["clock_service_cpu"]) or os.sched_getaffinity(0) != {a.cpu}:
        raise ValueError("clock collector core is shared or is not pinned")
    ns=Path("/proc/self/ns/time")
    own_ns=os.readlink(ns) if ns.exists() else None
    if own_ns is not None and own_ns != os.readlink(f"/proc/{os.getppid()}/ns/time"):
        raise ValueError("observer and client are in different time namespaces")
    job = a.job_id
    peers = json.loads(a.peers.read_text())
    names = [p["host"] for p in peers]
    if not names or len(set(n.lower().split(".")[0] for n in names)) != len(names):
        raise ValueError("duplicate or missing calibration host")
    for p in peers:
        if p["job"] != job or p["kind"] != "isolated-clock-v1":
            raise ValueError("clock server is outside the current job")
    meta=dict(job=job, host=host, pid=os.getpid(), parent_pid=os.getppid(), cpu=a.cpu,
              physical_core=core(a.cpu), affinity_after=[a.cpu], boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
              time_namespace=own_ns, clock="CLOCK_MONOTONIC", endpoints=[[p["host"],p["port"]] for p in peers],
              start_ns=time.monotonic_ns(), interval_s=PERIOD_S, timeout_s=TIMEOUT_S, proto="CCLDH002",
              channel="isolated-clock-v1", instances={p["host"]:p["instance"] for p in peers},
              source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(out/"start.json",meta)
    stop=asyncio.Event()
    loop=asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig,stop.set)
    token=job_token()
    counts,errors,epochs=Counter(),Counter(),{}
    with (out/"samples.jsonl").open("x",buffering=1) as fd:
        def emit(row):
            fd.write(json.dumps(row,separators=(",",":"))+"\n")
            h=row["endpoint"]
            if row["kind"]=="error":
                errors[h]+=1
                return
            counts[h]+=1
            if h not in epochs:
                epochs[h]=row["epoch"]
                if len(epochs)==len(peers):
                    save(out/"ready.json",dict(job=job,epochs=epochs,ready_ns=time.monotonic_ns()))
        tasks=[asyncio.create_task(collect_peer(p["host"],p["port"],p["numeric_ip"],token,bytes.fromhex(p["epoch"]),stop,emit,
                                               phase=PERIOD_S*i/len(peers))) for i,p in enumerate(peers)]
        try:
            await asyncio.gather(*tasks)
        finally:
            stop.set()
            for t in tasks:
                if not t.done(): t.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
    if len(epochs) != len(peers):
        raise RuntimeError("some isolated clock endpoints never authenticated")
    clocks={h:[] for h in names}
    with (out/"samples.jsonl").open() as fd:
        for line in fd:
            row=json.loads(line)
            if row["kind"]=="sample": clocks[row["endpoint"]].append(triplet(row))
    save(out/"clock-input.json",{"clocks":clocks})
    usage=resource.getrusage(resource.RUSAGE_SELF)
    save(out/"complete.json",dict(job=job,epochs=epochs,counts=counts,errors=errors,end_ns=time.monotonic_ns(),
         effective_affinity=sorted(os.sched_getaffinity(0)),cpu_s=usage.ru_utime+usage.ru_stime,
         sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in
                 ("start.json","ready.json","samples.jsonl","clock-input.json")}))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--peers",type=Path,required=True)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--coordinator-host",required=True)
    p.add_argument("--cpu",type=int,required=True)
    p.add_argument("--job-id", required=True)
    p.add_argument("--cpu-layout", type=Path, required=True)
    a=p.parse_args()
    try:
        asyncio.run(collect(a))
    except BaseException as exc:
        if a.out_dir.is_dir():
            save(a.out_dir/"failed.json",dict(error=repr(exc),time_ns=time.monotonic_ns()))
        raise
