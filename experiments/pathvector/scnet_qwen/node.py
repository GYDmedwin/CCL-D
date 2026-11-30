"""Launch fixed-affinity Qwen ranks and, in the enabled arm, the local CCL-D receiver."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time


def cpus_by_core():
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        top = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        identity = tuple((top / name).read_text().strip() for name in ("physical_package_id", "core_id"))
        cores.setdefault(identity, cpu)
    return list(cores.values())


def send(stream, data):
    stream.write((json.dumps(data) + "\n").encode())
    stream.flush()


def require(stream, expected):
    received = stream.readline()
    if received != expected + b"\n":
        raise RuntimeError(f"coordinator did not issue {expected!r}")


def cpu_seconds(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def main(root, run, workload, cards, measured, enabled):
    node = int(os.environ["SLURM_NODEID"])
    world = int(os.environ["SLURM_JOB_NUM_NODES"]) * cards
    host = socket.gethostname()
    cores = cpus_by_core()
    per_rank = (len(cores) - 3) // cards
    if per_rank < 2:
        raise RuntimeError(f"insufficient separate physical cores for {cards} ranks: {cores}")
    receiver, worker, observer = cores[-3:]
    training = [cores[r * per_rank:(r + 1) * per_rank] for r in range(cards)]
    plan = dict(node=node, host=host, trainer=training, receiver=receiver, worker=worker, observer=observer)
    (run / f"cpu-{node}.json").write_text(json.dumps(plan) + "\n")
    log = run / f"agent-{node}.log"

    address = (os.environ["CCLD_QWEN_COORD_HOST"], int(os.environ["CCLD_QWEN_COORD_PORT"]))
    with tempfile.TemporaryDirectory(prefix="e-zz-qwen-") as private, socket.create_connection(address, timeout=20) as conn:
        conn.settimeout(240)
        path = Path(private)
        pv = path / "pv"
        pv.mkdir()
        env = dict(os.environ, PYTHONPATH=str(root), MASTER_ADDR=address[0],
                   NCCL_CCLD_ENABLE=str(int(enabled)), CCLD_QWEN_LAYOUT_READY=str(path / "registered"))
        holdout_plans = env.pop("CCLD_QWEN_HOLDOUT_RANK_PLANS", None)
        python = sys.executable
        agent = None
        ranks = []
        with conn.makefile("rwb") as channel:
            try:
                collective = os.environ["CCLD_QWEN_RCCL"]
                preload = [collective]
                if enabled and (shim := os.environ.get("CCLD_QWEN_PASSIVE_SHIM")):
                    sockets = path / "handoff"
                    sockets.mkdir(mode=0o700)
                    env.update(CCLD_HANDOFF_DIR=str(sockets), CCLD_HANDOFF_STATS_DIR=str(run / "handoff-stats"))
                    preload.insert(0, shim)
                if enabled and (fixture := os.environ.get("CCLD_QWEN_PHASE_FIXTURE")):
                    preload.insert(0, fixture)
                if enabled:
                    shutil.copytree(root / "ccld", path / "ccld", ignore=shutil.ignore_patterns("__pycache__"))
                    env.update(PYTHONPATH=f"{path}:{root}", NCCL_CCLD_NODE_SOCKET=str(path / "agent"),
                               CCLD_PATHVECTOR_DIR=str(pv), CCLD_PV_HOST_ID=host, CCLD_PV_WORLD="0",
                               CCLD_PV_FIRST="1", CCLD_PV_PERIOD="1",
                               CCLD_PV_RECEIVER_CPU=str(receiver), CCLD_PV_WORKER_CPU=str(worker))
                    args = [python, "-u", "-m", "ccld.tools.live_transport",
                            "--socket", str(path / "agent"), "--bind", host, "--port", "0",
                            "--records", "131072", "--no-compress", "--scope"]
                    with log.open("w") as fd:
                        agent = subprocess.Popen(["taskset", "-c", f"{receiver},{worker}", *args],
                                                 cwd=path, env=env, stdout=fd, stderr=fd)
                    endpoint = pv / f"pv-endpoint-{node}.json"
                    deadline = time.monotonic() + 35
                    while time.monotonic() < deadline:
                        ready = [line.split()[1] for line in log.read_text().splitlines()
                                 if line.startswith("CCLD_NODE_READY ")]
                        if ready and endpoint.is_file():
                            break
                        if agent.poll() is not None:
                            raise RuntimeError(f"receiver exited with {agent.returncode}, see {log}")
                        time.sleep(.05)
                    else:
                        raise TimeoutError(f"receiver readiness timed out, see {log}")
                    peer = json.loads(endpoint.read_text())
                    plan.update(stream=ready[0], peer=peer)
                send(channel, dict(plan, token=env["CCLD_PULL_TOKEN"], kind="ready"))
                require(channel, b"GO")
                for local, mask in enumerate(training):
                    rank = node * cards + local
                    rank_env = dict(env, RANK=str(rank), LOCAL_RANK=str(local),
                                    WORLD_SIZE=str(world), LOCAL_WORLD_SIZE=str(cards),
                                    LD_PRELOAD=":".join(preload), CCLD_EXPECT_COLLECTIVE=collective)
                    if holdout_plans:
                        rank_env["CCLD_QWEN_PHASE_PLAN"] = str(Path(holdout_plans) / f"rank-{rank}.json")
                    with (run / f"train-{rank}.log").open("w") as fd:
                        ranks.append(subprocess.Popen(
                            ["taskset", "-c", ",".join(map(str, mask)), python, "-u",
                             str(root / "train_qwen.py"), str(run), workload, str(measured)],
                            cwd=root, env=rank_env, stdout=fd, stderr=fd))
                if enabled:
                    registration = json.loads(channel.readline())
                    (pv / "scope-layout.json").write_text(json.dumps(registration["layout"]) + "\n")
                    for peer_id, row in registration["peers"].items():
                        (pv / f"pv-endpoint-{peer_id}.json").write_text(json.dumps(row) + "\n")
                    ack = pv / "registration-ack.json"
                    deadline = time.monotonic() + 25
                    while not ack.is_file():
                        if time.monotonic() >= deadline or agent.poll() is not None:
                            raise TimeoutError(f"worker did not acknowledge communicator layout, see {log}")
                        time.sleep(.03)
                    send(channel, dict(kind="registered", receipt=json.loads(ack.read_text())))
                    require(channel, b"TRAIN")
                    worker_pid = peer["worker_pid"]
                    cpu0 = (cpu_seconds(agent.pid), cpu_seconds(worker_pid), time.monotonic())
                    (path / "registered").touch()
                while True:
                    status = [rank.poll() for rank in ranks]
                    if any(s not in (None, 0) for s in status) or all(s is not None for s in status):
                        break
                    time.sleep(.1)
                if enabled and not any(status):
                    usage = dict(receiver_s=cpu_seconds(agent.pid) - cpu0[0],
                                 worker_s=cpu_seconds(worker_pid) - cpu0[1], wall_s=time.monotonic() - cpu0[2])
                    (run / f"agent-cpu-{node}.json").write_text(json.dumps(usage) + "\n")
                send(channel, dict(kind="finished", status=status))
                if any(status):
                    raise RuntimeError(f"Qwen rank failures on {host}: {status}")
                require(channel, b"STOP")
            finally:
                for rank in ranks:
                    if rank.poll() is None:
                        rank.terminate()
                if agent is not None:
                    agent.terminate()
                    receiver_status = agent.wait(timeout=25)
                    if receiver_status:
                        print(f"receiver exit {receiver_status}, see {log}", file=sys.stderr)
                    for pattern in ("pv-stats-*.json", "pv-alerts-*.jsonl", "registration-ack.json"):
                        for artifact in pv.glob(pattern):
                            name = f"registration-ack-{node}.json" if artifact.name == "registration-ack.json" else artifact.name
                            shutil.copy2(artifact, run / name)
            send(channel, dict(kind="closed"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6] == "on")
