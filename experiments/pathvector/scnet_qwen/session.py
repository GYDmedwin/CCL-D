"""Keep each comparison arm in one Slurm allocation and transmit live records to a pinned observer."""
import asyncio
from datetime import timedelta
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import sys
import time

import torch.distributed as dist

from slow_window_trial import Registry


def qwen_layout(run, ready, cards, workload):
    world = len(ready) * cards
    registry = Registry(run, world)
    registry.refresh()
    if not registry.ready:
        return None
    hosts = {n * cards + r: row["host"] for n, row in ready.items() for r in range(cards)}
    if workload == "3d":
        expected = {tuple(range(r, world, 4)) for r in range(4)}
        expected.update((r, r + 1) for r in range(0, world, 2))
        periods = registry.periods
    else:
        expected = {tuple(range(world))}
        periods = {comm: 110 for comm, members in registry.members.items() if len(members) == world}
    communicators = {}
    seen = set()
    for comm, period in periods.items():
        members = registry.members[comm]
        ranks = [members[i]["global_rank"] for i in range(len(members))]
        canonical = tuple(sorted(ranks))
        if canonical not in expected or canonical in seen:
            raise ValueError(f"unexpected or duplicate Qwen domain {comm}: {ranks}")
        if any(hosts[r].split(".")[0] != members[i]["host"] for i, r in enumerate(ranks)):
            raise ValueError("native communicator registration and Slurm rank placement differ")
        row = dict(ranks=ranks, period=period, first=1 if workload == "3d" else 2)
        if workload == "3d":
            from offline_phase_gate import phase_slot
            if ranks[0] % 4 == ranks[1] % 4:
                row["phases"] = [("after_pipeline", "gradient", None)] * period
            else:
                row["phases"] = [phase_slot(ranks, slot)[1:] for slot in range(period)]
        communicators[comm] = row
        seen.add(canonical)
    if seen != expected:
        raise ValueError(f"missing native Qwen domains: {sorted(expected - seen)}")
    return dict(hosts=hosts, communicators=communicators,
                coordinates={r: (r % 4 // 2, r % 2) for r in hosts})


async def main(run, workload, cards, steps, enabled):
    root = Path(__file__).resolve().parent
    nodes = int(os.environ["SLURM_JOB_NUM_NODES"])
    token = secrets.token_hex(32)
    ready, clients, armed, finished, closed = {}, {}, {}, set(), set()
    failures = []
    observer = None

    async def record(reader, expected):
        row = json.loads(await reader.readline())
        if row["kind"] != expected:
            raise ValueError(f"expected message {expected}, got {row['kind']}")
        return row

    async def handle(reader, writer):
        try:
            row = await record(reader, "ready")
            n = row["node"]
            if not secrets.compare_digest(row.pop("token"), token) or n not in range(nodes) or n in ready:
                raise ValueError("unexpected receiver identity for this allocation")
            ready[n], clients[n] = row, writer
            if enabled:
                armed[n] = (await record(reader, "registered"))["receipt"]
            status = (await record(reader, "finished"))["status"]
            if status != [0] * cards:
                raise RuntimeError(f"training exited on {row['host']}: {status}")
            finished.add(n)
            await record(reader, "closed")
            closed.add(n)
        except Exception as exc:
            failures.append(repr(exc))
        finally:
            writer.close()
            await writer.wait_closed()

    async def wait(label, condition, seconds, *, live_observer=False, allow_launcher_exit=False):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            result = condition()
            if result:
                return result
            if failures:
                raise RuntimeError(f"{label}: {failures}")
            if launcher.returncode is not None and not allow_launcher_exit:
                raise RuntimeError(f"{label}: srun exited {launcher.returncode}, see step.log")
            if live_observer and observer.returncode is not None:
                raise RuntimeError(f"{label}: observer exited {observer.returncode}, see observer.log")
            await asyncio.sleep(.10)
        raise TimeoutError(label)

    async def broadcast(data):
        for writer in clients.values():
            writer.write(data + b"\n")
            await writer.drain()

    host = socket.gethostname()
    # Let TCPStore bind an ephemeral port and keep it open for every rank.
    store = dist.TCPStore(host, 0, is_master=True, timeout=timedelta(seconds=150),
                          wait_for_workers=False)
    async with await asyncio.start_server(handle, host, 0) as server:
        env = dict(os.environ, CCLD_PULL_TOKEN=token, PYTHONPATH=str(root), MASTER_PORT=str(store.port),
                   CCLD_QWEN_COORD_HOST=host, CCLD_QWEN_COORD_PORT=str(server.sockets[0].getsockname()[1]))
        command = ["srun", "--kill-on-bad-exit=1", "--ntasks-per-node=1", "--cpu-bind=cores",
                   "-N", str(nodes), "-n", str(nodes), "-c", env["SLURM_CPUS_PER_TASK"], "--gres", f"dcu:Hygon:{cards}",
                   sys.executable, "-u", str(root / "node.py"), str(root), str(run), workload, str(cards),
                   str(steps), "on" if enabled else "off"]
        with (run / "step.log").open("w") as fd:
            launcher = await asyncio.create_subprocess_exec(*command, env=env, stdout=fd, stderr=fd)
        try:
            await wait("node receivers", lambda: len(ready) == nodes, 55)
            if ready[0]["host"] != host:
                raise ValueError("Slurm batch host differs from first node task")
            layout_file = run / "scope-layout.json"
            if enabled:
                for n, row in ready.items():
                    (run / f"pv-endpoint-{n}.json").write_text(json.dumps(row["peer"]) + "\n")
                obs = ["taskset", "-c", str(ready[0]["observer"]), sys.executable, "-u", "-m",
                       "ccld.analyzer.scope.compact_scope", "--layout", str(layout_file),
                       "--steps", str(steps), "--warmup", "6", "--backend", "native",
                       "--report", str(run / "scope-report.json"), "--usage", str(run / "observer-usage.json"),
                       "--pathvector-notices", str(run)]
                for n in range(nodes):
                    obs.extend(("--node", ready[n]["stream"]))
                log = run / "observer.log"
                observer_env = dict(env, CCLD_PV_PASSIVE_HANDOFF=str(int(bool(env.get("CCLD_QWEN_PASSIVE_SHIM")))))
                observer_env.pop("CCLD_QWEN_PHASE_PLAN", None)
                observer_env.pop("CCLD_QWEN_HOLDOUT_RANK_PLANS", None)
                with log.open("w") as fd:
                    observer = await asyncio.create_subprocess_exec(*obs, env=observer_env, stdout=fd, stderr=fd)
                await wait("live observer", lambda: "CCLD_ANALYZER_READY" in log.read_text(), 15, live_observer=True)
            await broadcast(b"GO")
            if enabled:
                layout = await wait("authenticated Qwen communicator layouts",
                                    lambda: qwen_layout(run, ready, cards, workload), 125, live_observer=True)
                temp = layout_file.with_suffix(".tmp")
                temp.write_text(json.dumps(layout) + "\n")
                temp.replace(layout_file)
                await broadcast(json.dumps(dict(layout=layout, peers={n: row["peer"] for n, row in ready.items()})).encode())
                await wait("local agent layout acknowledgement", lambda: len(armed) == nodes, 28, live_observer=True)
                if any(set(row["communicators"]) != set(layout["communicators"]) for row in armed.values()):
                    raise ValueError("node workers did not install the same registered domains")
                print(f"QWEN_READY {nodes * cards} ranks, {len(layout['communicators'])} native domains", flush=True)
                await broadcast(b"TRAIN")
            await wait("all Qwen trainers", lambda: len(finished) == nodes, 600, live_observer=enabled)
            if enabled:
                observer.send_signal(signal.SIGTERM)
                await wait("scope stream drain", (run / "pv-input-drained").is_file, 30, live_observer=True)
            await broadcast(b"STOP")
            await wait("all node streams", lambda: len(closed) == nodes, 30, allow_launcher_exit=True)
            if enabled and await asyncio.wait_for(observer.wait(), 25):
                raise RuntimeError("observer exit after draining, see observer.log")
            if await launcher.wait():
                raise RuntimeError("srun did not exit cleanly")
            (run / "complete").touch()
        finally:
            for child in (observer, launcher):
                if child is not None and child.returncode is None:
                    child.terminate()
                    try:
                        await asyncio.wait_for(child.wait(), 10)
                    except asyncio.TimeoutError:
                        child.kill()
                        await child.wait()


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] == "on"))
