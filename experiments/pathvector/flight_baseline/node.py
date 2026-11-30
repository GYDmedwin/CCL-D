"""Launch one trainer and the selected monitoring process on its allocated node."""

import os
from pathlib import Path
import resource
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time

from common import write
from progress import DUMP, connect, read_request, relay_snapshot


def run_arm(run, case, mode):
    rank = int(os.environ["SLURM_PROCID"])
    hosts = os.environ["HPDC_TRAIN_HOSTS"].split(",")
    token = (run / "token").read_text().strip()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    env = dict(os.environ, RANK=str(rank), WORLD_SIZE=str(len(hosts)), MASTER_ADDR=hosts[0],
               MASTER_PORT=(run / "port").read_text().strip(), OMP_NUM_THREADS="1",
               CCLD_PULL_TOKEN=token, TORCH_NCCL_TRACE_BUFFER_SIZE="0", TORCH_NCCL_DUMP_ON_TIMEOUT="0",
               TORCH_NCCL_ENABLE_MONITORING="1", TORCH_NCCL_BLOCKING_WAIT="0", TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
               NCCL_CCLD_ENABLE="0", NCCL_ALGO="Ring", NCCL_PROTO="Simple")
    rank_plans = env.pop("HPDC_HOLDOUT_PLAN_DIRECTORY", None)
    lib = Path(os.environ["HPDC_NCCL_LIB"]).resolve()
    cc = mode == "ccld"
    if mode.startswith("fr"):
        env.update(TORCH_NCCL_TRACE_BUFFER_SIZE="1024", TORCH_NCCL_DUMP_ON_TIMEOUT="1",
                   TORCH_NCCL_COORD_CHECK_MILSEC=env.get("HPDC_FR_COORD_MS", "100"), TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC="3000",
                   TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="30", TORCH_NCCL_DEBUG_INFO_TEMP_FILE=str(run / "trace-"))
    if case == "cold":
        # Initialize the transport connections before the first measured collective.
        env.update(NCCL_RUNTIME_CONNECT="0", NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,NET,COLL",
                   TORCH_CPP_LOG_LEVEL="INFO", TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="15")
    completed_capture = mode == "fr_request" and env.get("HPDC_FR_CAPTURE_COMPLETED") == "1"
    env["HPDC_FR_CAPTURE_COMPLETED"] = "1" if completed_capture else "0"
    with tempfile.TemporaryDirectory(prefix="hpdc-fr-") as temp, (run / f"agent-{rank}.log").open("w") as agentlog:
        if mode == "fr_request":
            env["TORCH_NCCL_DEBUG_INFO_PIPE_FILE"] = str(Path(temp) / "request-")
            env["TORCH_NCCL_DEBUG_INFO_TEMP_FILE"] = str(Path(temp) / "trace-")
        agent = None
        trainer = None
        relay = None
        try:
            if cc:
                host = hosts[rank]
                sock = str(Path(temp) / "node.sock")
                env.update(NCCL_CCLD_ENABLE="1", NCCL_CCLD_MODE="1", NCCL_CCLD_NODE_SOCKET=sock,
                           NCCL_CCLD_COMPLETION="event", NCCL_CCLD_REUSE_NCCL_COMPLETION_EVENT="0",
                           NCCL_CCLD_WAIT_ENABLE="1", NCCL_CCLD_POLL_US="200", NCCL_CCLD_FRAME_BLOCKS="64",
                           NCCL_CCLD_QUEUE_SLOTS="4096", NCCL_CCLD_DUMP_MS=env.get("HPDC_RING_DUMP_MS", "60000"),
                           CCLD_PATHVECTOR_DIR=str(run), CCLD_PV_WORLD=str(len(hosts)), CCLD_PV_PERIOD="1",
                           CCLD_PV_FIRST="1", CCLD_PV_NODE_ID=str(rank), CCLD_PV_HANG_MS="500",
                           CCLD_PV_WARMUP_STEPS=env.get("HPDC_HOLDOUT_WARMUP", "5"),
                           CCLD_AGENT_HEARTBEAT_MS="100", CCLD_HEARTBEAT_TEST_DELAY_MS="1200")
                agent = subprocess.Popen([sys.executable, "-u", "-m", "ccld.tools.live_transport",
                                          "--socket", sock, "--bind", host, "--port", "0", "--records", "4096",
                                          "--scope", "--no-compress"], env=env, stdout=agentlog, stderr=subprocess.STDOUT)
                for _ in range(1000):
                    if Path(sock).is_socket() and (run / f"pv-endpoint-{rank}.json").is_file():
                        break
                    if agent.poll() is not None:
                        raise RuntimeError("agent exited before readiness")
                    time.sleep(.01)
                else:
                    raise TimeoutError("agent readiness deadline")
                env["HPDC_AGENT_PID"] = str(agent.pid)
            env["LD_PRELOAD"] = str(lib / "libnccl.so.2")
            env["LD_LIBRARY_PATH"] = str(lib) + ":" + env.get("LD_LIBRARY_PATH", "")
            if rank_plans:
                env["HPDC_HOLDOUT_RANK_PLAN"] = str(Path(rank_plans) / f"rank-{rank}.json")
            if mode == "fr_request":
                relay = connect(run, bytes.fromhex(token), rank, b"F")
            with (run / f"train-{rank}.log").open("w") as log:
                trainer = subprocess.Popen([env["HPDC_TORCH_PYTHON"], str(Path(__file__).with_name("train.py")),
                                            str(run), case], env=env, stdout=log, stderr=subprocess.STDOUT)
                native_ready = True
                deadline = None
                cleanup = None
                guard_used = False
                while trainer.poll() is None:
                    if case == "cold" and deadline is None and (run / "go").exists():
                        deadline = time.monotonic() + 35
                    if rank_plans and case == "cold" and cleanup is None and (run / "cold-evaluation-closed").exists():
                        cleanup = time.monotonic() + 1
                        deadline = cleanup
                    if deadline is not None and time.monotonic() >= deadline:
                        guard_used = True
                        trainer.kill()
                        break
                    if relay is None:
                        time.sleep(.025)
                    elif select.select([relay], [], [], .025)[0]:
                        req = read_request(relay)
                        if native_ready:
                            native_ready = relay_snapshot(relay, Path(temp) / f"request-{rank}.pipe",
                                                          Path(temp) / f"trace-{rank}", req)
                        else:
                            # A late dump following a timeout cannot be bound to a later request.
                            relay.sendall(DUMP.pack(req, 0, time.monotonic_ns(), 0))
                rc = trainer.wait()
            write(run / f"exit-{rank}.json", dict(code=rc, monotonic_ns=time.monotonic_ns(), guard_used=guard_used))
            if case == "cold" and not rank_plans:
                fault_rank = int(env["HPDC_FAULT_RANK"])
                if rank != fault_rank and rc == 0:
                    raise RuntimeError("expected an abort on the entered rank")
                if rank == fault_rank and rc != 0 and not (run / "truth.json").exists():
                    raise RuntimeError("skipping rank did not reach the injection")
            elif rc and case != "cold":
                raise RuntimeError(f"trainer returned {rc}")
            if cc and case != "cold":
                deadline = time.monotonic() + 20
                while not any((run / mark).exists() for mark in ("pv-input-drained", "allow-close")):
                    if time.monotonic() > deadline:
                        raise TimeoutError("observer did not drain trainer receipts")
                    time.sleep(.025)
        finally:
            if relay is not None:
                relay.close()
            if trainer is not None and trainer.poll() is None:
                trainer.kill()
                trainer.wait()
            if agent is not None:
                agent.send_signal(signal.SIGTERM)
                try:
                    agent.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    agent.kill()
                    agent.wait()
                    raise
            (run / f"closed-{rank}").touch()


if __name__ == "__main__":
    run_arm(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
