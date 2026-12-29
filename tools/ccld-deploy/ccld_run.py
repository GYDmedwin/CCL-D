#!/usr/bin/env python3
"""Run one foreground launcher per node. Leave the actual training command after --."""
import argparse
import asyncio
import ipaddress
import json
import os
import signal
import socket
import stat
import subprocess as sp
import sys
import threading
import tempfile
import rolling
import time
from pathlib import Path

from deploy import absolute, private, recorded

HERE = Path(__file__).resolve().parent
DEPLOY = [sys.executable, str(HERE / "deploy.py")]


def say(*items):
    print("[CCL-D]", *items, file=sys.stderr, flush=True)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def post(path, obj):
    # Ensure peers see complete JSON, even when the results directory is on NFS.
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("x") as f:
        json.dump(obj, f)
    os.replace(temp, path)


def drain_watch(run, watcher, budget):
    """After all writers seal, wait for committed progress within --wait-s."""
    idle = max(1, min(60, budget * 0.65))
    now = time.monotonic()
    deadline, idle_end = now + budget, now + idle
    high = None
    while watcher.poll() is None:
        try:
            state = load(run / "watch-status.json")
            cursor = state.get("cursor") if isinstance(state, dict) else None
            if (isinstance(cursor, list) and cursor and
                    all(type(v) is int and v >= 0 for v in cursor)):
                committed = sum(cursor)
                if high is not None and committed > high:
                    idle_end = time.monotonic() + idle
                high = max(high or 0, committed)
        except (OSError, ValueError):
            pass
        remaining = min(deadline, idle_end) - time.monotonic()
        if remaining <= 0:
            say("Watch drain reached", "--wait-s" if deadline <= idle_end else
                "the no-progress timeout", "at committed batches", high,
                "Check watch-status.json or resume follow.py.")
            stop(watcher, 25)
            return
        try:
            watcher.wait(timeout=min(remaining, 5.0, idle / 3))
            return
        except sp.TimeoutExpired:
            pass


def record_watch_exit(run, watcher, stage, nodes):
    """Supervisor receipt survives SIGKILL of the analyzer. Preserve each attempt."""
    code = watcher.poll()
    if code is None:
        return
    target = run / f"watch-exit-{watcher.pid}.json"
    try:
        if target.exists():
            return
        try:
            last = load(run / "watch-status.json")
        except (OSError, ValueError):
            last = {}
        if not isinstance(last, dict):
            last = {}
        post(target, dict(pid=watcher.pid, stage=stage, nodes=nodes, returncode=code,
                          signal=-code if code < 0 else None, recorded_ns=time.time_ns(),
                          last_checkpoint={k: last[k] for k in
                              ("state", "coverage_ok", "drain_complete", "resyncs", "error",
                               "reader_load", "backlog_this_process", "records_this_process")
                              if k in last}))
    except OSError as err:
        say("Cannot record watcher exit:", err)


def watch_outcome(status, returncode):
    # Return 2 can mean a completed but incomplete capture, or an exception.
    # A watcher killed after the last checkpoint is still a process failure.
    if returncode not in (0, 2) or status.get("state") != "finished" or status.get("error"):
        return "interrupted"
    if status.get("drain_complete") is not True:
        return "not_drained"
    if returncode == 2 or status.get("coverage_ok") is not True:
        return "drained_with_gaps"
    return "complete"


def load(path):
    return json.loads(path.read_text())


def stop(proc, seconds=6, trace=None):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            if trace is None:
                proc.wait(seconds)
            else:
                try:
                    proc.wait(seconds / 2)
                except sp.TimeoutExpired:
                    # Only the private child launched with --local-stack
                    # after READY has installed this native signal handler.
                    proc.send_signal(signal.SIGUSR1)
                    proc.wait(seconds / 2)
        except sp.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=2)
            except sp.TimeoutExpired:
                # A filesystem operation in uninterruptible sleep can outlive
                # SIGKILL. Never block all peers waiting for this helper.
                say("Owned helper still blocked after shutdown request.", proc.pid)
            say("Timeout stopping owned helper; check for incomplete coverage.")
        finally:
            if trace is not None:
                try:
                    with trace.open("rb") as f:
                        data = f.read(65536)
                    if data:
                        say("Collector slow shutdown. Local traceback follows.", data.decode(errors="replace"))
                    trace.unlink()
                except OSError:
                    pass


def address(nodes, explicit):
    ip = explicit or os.environ.get("CCLD_BIND_IP")
    if not ip and nodes == 1:
        return "127.0.0.1"
    if not ip:
        ip = socket.gethostbyname(socket.gethostname())
    addr = ipaddress.IPv4Address(ip)
    require(
        not addr.is_unspecified and not addr.is_multicast and (nodes == 1 or not addr.is_loopback),
        "Set --bind to this node’s IPv4 on the job network.",
    )
    return str(addr)


def forget_clock_key(run):
    try:
        (run / "clock.private").unlink(missing_ok=True)
    except OSError:
        say("WARNING: cannot remove clock.private. Keep this run private.")


def start_clock(run, nodes, bind):
    """Publish before auto.json so no reader can see a partial credential."""
    server = None
    created = False
    try:
        from clock_probe import make_server
        private(run)
        server = make_server(address(nodes, bind))
        fd = os.open(run / "clock.private", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        created = True
        with os.fdopen(fd, "w") as stream:
            json.dump(server.config, stream)
        return server
    except BaseException as exc:
        if created:
            forget_clock_key(run)
        if server is not None:
            server.close()
        if not isinstance(exc, Exception):
            raise
        say("WARNING: clock service unavailable. Continuing without clock samples.")
        return None


def collector_env(run, session):
    """Give only the rolling writer access to the per-job secret."""
    env = os.environ.copy()
    env.pop("CCLD_CLOCK_CONFIG", None)
    if session:
        try:
            # Never follow a link or block startup on a substituted FIFO.
            fd = os.open(run / "clock.private", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "r") as stream:
                st = os.fstat(fd)
                require(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid()
                        and not st.st_mode & 0o077 and st.st_size <= 4096,
                        "Untrusted clock configuration")
                data = json.load(stream)
            require(isinstance(data, dict) and data.get("session") == session,
                    "Clock session mismatch")
            env["CCLD_CLOCK_CONFIG"] = json.dumps(data)
        except (OSError, ValueError, RuntimeError, RecursionError):
            say("WARNING: no verified clock configuration. Continuing without clock samples.")
    return env


class Archive(threading.Thread):
    """Independent local cursor. Never blocks the analyzer or overwrites partial files."""

    def __init__(self, run, i, host, port, limit, home):
        super().__init__(daemon=True)
        self.run_dir, self.i, self.host, self.port, self.limit = run, i, host, port, limit
        self.ready = threading.Event()
        self.done = threading.Event()
        self.problem = None
        self.count = 0
        self.token = bytes.fromhex((run / "pull.token").read_text().strip())
        sys.path.insert(0, str(home))

    def run(self):
        try:
            asyncio.run(self.collect())
        except Exception as err:
            self.problem = f"{type(err).__name__}: {err}"
            say("Archive incomplete:", self.problem)
        finally:
            self.ready.set()

    async def collect(self):
        from ccld.tools.live_transport import pull, PullConnection

        conn = PullConnection(self.host, self.port)
        folder = self.run_dir / "traces" / f"node-{self.i}"
        folder.mkdir(parents=True)
        path = folder / "stream.ccldbin.partial"
        epoch = None
        try:
            with path.open("xb") as f:
                while True:
                    draining = self.done.is_set()
                    result = await pull(
                        self.host, self.port, self.token, self.count, 5, connection=conn
                    )
                    require(
                        not result.failed and epoch in (None, result.epoch),
                        "Agent restarted or stream failed",
                    )
                    epoch = result.epoch
                    require(result.oldest <= self.count <= result.end, "Raw cursor overrun")
                    if result.count:
                        require(
                            f.tell() + len(result.records) <= self.limit,
                            "Per-node --bin-mib limit reached",
                        )
                        f.write(result.records)
                        self.count += result.count
                    self.ready.set()
                    if self.count == result.end:
                        if draining and not result.active:
                            break
                        await asyncio.sleep(0.05)
                require(self.count > 0, "No records from the training library")
                f.flush()
                os.fsync(f.fileno())
            path.rename(folder / "stream.ccldbin")
        finally:
            await conn.close()


def summary_ok(run, nodes):
    path = run / "analysis.jsonl"
    if not path.is_file():
        return False
    pending = set()
    last = None
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("category") == "coverage_gap" or rolling.exchange_update(row, pending):
                return False
            last = row
    return bool(
        last
        and not pending
        and last.get("category") == "summary"
        and last["nodes"] == nodes
        and last["events"].get("comm_init", 0) > 0
        and (last["events"].get("complete", 0) > 0
             or any(last.get("completed_operations", {}).get(op, 0) > 0
                    for op in ("AllToAll", "AllToAllv")))
        and not last["incomplete_communicators"]
        and not last["communicators_with_gaps"]
    )


def main():
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    cmd = argv[cut + 1 :]
    p = argparse.ArgumentParser(
        usage="%(prog)s online|offline [options] -- PER_NODE_TRAINING_COMMAND ...",
        description=__doc__,
    )
    p.add_argument("mode", choices=["online", "offline"])
    p.add_argument(
        "--run", type=Path, help="new directory; required on shared filesystem for multiple nodes"
    )
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--bind", help="local job-network IPv4 (single-node default 127.0.0.1)")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--records", type=int, default=65536)
    p.add_argument(
        "--full-trace",
        action="store_true",
        help="offline only: opt into unbounded native per-rank files",
    )
    p.add_argument(
        "--save-bin",
        action="store_true",
        help="keep a separate per-node binary copy of online records",
    )
    p.add_argument(
        "--bin-mib",
        type=int,
        default=1024,
        help="archive limit in MiB per node; stop copying at limit",
    )
    p.add_argument(
        "--wait-s",
        type=int,
        default=180,
        help="startup and exit coordination deadline, not a training time limit",
    )
    p.add_argument(
        "--analyzer-arg", action="append", default=[], help="repeat, e.g. --analyzer-arg=--poll-s=0.1"
    )
    p.add_argument(
        "--watch",
        action="store_true",
        help="offline rolling files: run one incremental analyzer on node 0",
    )
    p.add_argument(
        "--clock-bounds", action="store_true",
        help="multi-node rolling offline only: collect authenticated clock bounds over job TCP",
    )
    a = p.parse_args(argv[:cut])
    if a.clock_bounds and (a.nodes < 2 or a.mode != "offline" or a.full_trace
                           or "--clock-bounds" not in argv[:cut]):
        p.error("--clock-bounds requires multi-node rolling offline mode")
    if a.watch and (a.full_trace or a.mode != "offline"):
        p.error("--watch requires rolling offline mode")
    n, i = a.nodes, a.index
    online = a.mode == "online"
    if online and a.full_trace:
        p.error("--full-trace is for offline mode only")
    if not online and not a.full_trace:
        for name in ("CCLD_OFFLINE_KEEP_SECONDS", "CCLD_OFFLINE_KEEP_OPS", "CCLD_OFFLINE_MAX_MIB"):
            if os.environ.get("NCCL_" + name):
                say(f"WARNING: NCCL_{name} is ignored. Use {name} for rolling retention.")
        # Choose bounded storage by default. A time limit on its own selects time-only retention.
        if not any(k in os.environ for k in ("CCLD_OFFLINE_KEEP_OPS", "CCLD_OFFLINE_KEEP_SECONDS")):
            os.environ["CCLD_OFFLINE_KEEP_OPS"] = "4096"
        recent = rolling.settings()
        if not recent:
            p.error("Set a positive offline limit or explicitly select --full-trace")
        say("Rolling offline policy per node", recent)
    else:
        recent = None
        if a.full_trace:
            say("WARNING: full native .ccldbin files grow with training duration")
    if (
        not cmd
        or not 0 <= i < n
        or a.wait_s < 1
        or a.bin_mib < 1
        or (n > 1 and not (a.run or os.environ.get("CCLD_RUN")))
        or (a.save_bin and not online)
    ):
        p.error(
            "Pass a per-node training command after --. For multiple nodes, set --nodes --index --run. --save-bin is online only."
        )
    if not online and not a.watch and a.analyzer_arg:
        p.error("For offline mode, pass analysis flags to deploy.py replay instead.")
    if any(
        v.split("=")[0]
        not in (
            "--hang-s",
            "--poll-s",
            "--timeout-s",
            "--window-s",
            "--baseline-ms",
            "--baseline-scope",
            "--baseline-rounds",
            "--baseline-s",
            "--baseline-skip",
            "--slow-warmup-ops",
            "--repeats",
            "--slow-multiplier",
            "--ring-wait-phases",
            "--single-operation-proof",
            "--tree-cross-host-phases",
            "--incident-jsonl",
            "--decode-workers",
            "--domain-workers",
        )
        for v in a.analyzer_arg
    ):
        p.error("Unknown analyzer option. Use --analyzer-arg=--option=value.")
    assigned = False
    for option in a.analyzer_arg:
        if option.split("=")[0] in ("--decode-workers", "--domain-workers"):
            if assigned:
                p.error("Select either decode workers or domain workers once")
            assigned = True
            count = option.partition("=")[2]
            if not online or count not in {str(k) for k in range(1, 33)}:
                p.error("Worker count requires online mode and an integer from 1 to 32")
    if a.watch and any(
        v.split("=")[0] in ("--tree-cross-host-phases", "--timeout-s") for v in a.analyzer_arg
    ):
        p.error("TCP timeout and Tree phase options require online mode")
    home = absolute("CCLD_HOME")
    require((home / "ccld/analyzer/live.py").is_file(), "Check CCLD_HOME")
    lib = absolute("CCLD_LIB") if os.getenv("CCLD_LIB") else home / "build-ccld-gfx936/librccl.so.1.0"
    require(
        lib.is_file() and "librccl" not in os.getenv("LD_PRELOAD", ""),
        "Check CCLD_LIB and remove pre-existing RCCL preload",
    )
    if a.run or os.environ.get("CCLD_RUN"):
        run = a.run.absolute() if a.run else absolute("CCLD_RUN")
    else:
        import datetime

        run = Path.cwd() / (
            "ccld-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + os.urandom(3).hex()
        )
    os.environ["CCLD_RUN"] = str(run)
    os.environ.pop("CCLD_PULL_TOKEN", None)
    os.environ.pop("CCLD_CLOCK_CONFIG", None)
    say("Run directory", run, "node", i)
    own = run / f"owner-{i}"
    abort = run / "startup-error"
    agent = center = train = arch = clock = None
    rc = None
    claimed = False

    def wait_for(test, label, services=(), check_abort=True, minimum=0):
        until = time.monotonic() + max(minimum, a.wait_s)
        refresh = 0.0
        invalidate = time.monotonic() + 3.0
        while True:
            # Some shared filesystems cache negative stat() results across nodes.
            # Refresh the directory entries during rendezvous only, never per training step.
            if n > 1 and time.monotonic() >= refresh:
                refresh = time.monotonic() + 0.8
                try:
                    if run.is_dir() and time.monotonic() >= invalidate:
                        private(run)
                        # Some clients cache a missing file until the directory mtime changes.
                        # Create only our own unique, immediately unlinked marker, never a peer file.
                        with tempfile.NamedTemporaryFile(prefix=".refresh-", dir=run):
                            pass
                        invalidate = time.monotonic() + 4.0
                    if not run.is_dir():
                        os.listdir(run.parent)
                    os.listdir(run)
                except (FileNotFoundError, NotADirectoryError):
                    pass
            if check_abort and abort.exists():
                raise RuntimeError("A launcher could not start. Inspect node logs.")
            for proc in services:
                require(
                    proc is None or proc.poll() is None,
                    f"Helper exited waiting for {label}. Inspect logs in {run}",
                )
            if test():
                return
            require(time.monotonic() < until, "Timed out waiting for " + label)
            time.sleep(0.15)

    def caught(signum, frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, caught)
    cfg = {
        "nodes": n,
        "mode": a.mode,
        "archive": a.save_bin,
        "bin_mib": a.bin_mib,
        "rolling": recent,
        "watch": a.watch,
        "clock_bounds": a.clock_bounds,
    }

    def spawn_watch(first):
        with (run / "watch.log").open("xb" if first else "ab") as f:
            return sp.Popen(
                [sys.executable, str(HERE / "follow.py"), str(run)],
                start_new_session=True,
                stdout=f,
                stderr=sp.STDOUT,
            )

    def collector_failure(stage):
        marker = run / f"collector-failed-{i}"
        if not marker.exists():
            post(marker, {"node": i, "stage": stage, "exit_code": agent.poll(),
                          "recorded_ns": time.time_ns()})
            say("Collector interrupted on node", i, "during", stage, "exit", agent.returncode,
                "Preserve rolling/, watch.jsonl and collector logs for recover.py.")

    def all_marks(name):
        return all((run / f"{name}-{j}.json").is_file() for j in range(n))

    try:
        if i == 0:
            sp.run([*DEPLOY, "init", a.mode, str(n)], check=True)
            if a.clock_bounds:
                clock = start_clock(run, n, a.bind)
            post(run / "auto.json", {**cfg, "analyzer_args": a.analyzer_arg,
                                     "clock_session": clock.config["session"] if clock else None})
            if recent:
                (run / "traces").rmdir()
        else:
            wait_for(lambda: (run / "auto.json").is_file(), "node 0 to initialize", check_abort=False)
        private(run)
        settings = load(run / "auto.json")
        require(
            all(settings.get(k) == v for k, v in cfg.items()),
            "Launcher settings differ between nodes",
        )
        require(
            not (run / "finished.json").exists() and not abort.exists(), "Use a new --run directory"
        )
        own.touch(mode=0o600, exist_ok=False)
        claimed = True
        if online:
            host = address(n, a.bind)
            agent = sp.Popen(
                [*DEPLOY, "agent", str(i), host, "--port", str(a.port), "--records", str(a.records)],
                start_new_session=True,
            )
            log = run / f"agent-{i}.log"

            def endpoint():
                return recorded(log, "CCLD_NODE_READY ").partition(" ")[2]

            wait_for(endpoint, "node agent", (agent,))
            if a.save_bin:
                arch = Archive(
                    run, i, host, int(endpoint().rsplit(":", 1)[1]), a.bin_mib * 1024 * 1024, home
                )
                arch.start()
                wait_for(arch.ready.is_set, "local archive", (agent,))
                require(not arch.problem, arch.problem)
        if recent:
            local = Path(tempfile.mkdtemp(dir="/tmp", prefix="ccld-")) / "ccld.sock"
            (run / f"node-{i}.socket-path").write_text(str(local) + "\n")
            log = run / f"collector-{i}.log"
            with log.open("xb") as f:
                agent = sp.Popen(
                    [sys.executable, str(HERE / "rolling.py"), "serve", str(i), str(local), "--local-stack"],
                    start_new_session=True,
                    env=collector_env(run, settings.get("clock_session") if a.clock_bounds else None),
                    stdout=f,
                    stderr=sp.STDOUT,
                )
            wait_for(lambda: recorded(log, "CCLD_OFFLINE_READY"), "local collector", (agent,))
        post(run / f"node-ready-{i}.json", {"hostname": socket.gethostname()})
        if i == 0:
            wait_for(lambda: all_marks("node-ready"), "all nodes", (agent,))
            if clock is not None:
                forget_clock_key(run)
            if online:
                center = sp.Popen([*DEPLOY, "center", "--", *a.analyzer_arg], start_new_session=True)
                wait_for(
                    lambda: recorded(run / "center.log", "CCLD_ANALYZER_READY"),
                    "analyzer",
                    (agent, center),
                )
            if a.watch:
                log = run / "watch.log"
                center = spawn_watch(True)
                wait_for(
                    lambda: recorded(log, "CCLD_WATCH_READY"), "rolling analyzer", (agent, center)
                )
            post(run / "launch.json", {"ready": True})
        wait_for(lambda: (run / "launch.json").is_file(), "global launch", (agent, center))
        say("Launching training on node", i)
        train = sp.Popen([*DEPLOY, "train", str(i), "--", *cmd])
        warned = restarted = False
        last_exit = None
        while train.poll() is None:
            if a.watch and i == 0 and center.poll() is not None and last_exit != center.pid:
                record_watch_exit(run, center, "training", n)
                last_exit = center.pid
            if a.watch and i == 0 and not restarted and center.poll() == -signal.SIGKILL:
                # One bounded recovery attempt. Never loop on bad data or user-requested stops.
                restarted = True
                say("Watcher killed. Trying one recovery from retained evidence.")
                try:
                    center = spawn_watch(False)
                except OSError as e:
                    say("Could not restart watcher:", e)
            if recent and agent.poll() is not None and not (run / f"collector-failed-{i}").exists():
                try:
                    collector_failure("training")
                except OSError as e:
                    say("Cannot record collector failure:", e)
            if not warned and any(pr and pr.poll() is not None for pr in (agent, center)):
                warned = True
                say("WARNING: monitoring interrupted; training will continue. Check coverage.")
            try:
                train.wait(timeout=2)
            except sp.TimeoutExpired:
                pass
        rc = train.returncode
        post(run / f"train-exit-{i}.json", {"rc": rc})
        # Rolling writers only receive from ranks on their own node.
        # Seal each local prefix before waiting for peers. A crashed rank
        # can otherwise strand its own evidence behind remote GPU timeouts.
        if not recent:
            if i == 0:
                wait_for(
                    lambda: all_marks("train-exit"),
                    "remaining training launchers to exit",
                    check_abort=False,
                )
                clean = True
                if online:
                    if center.poll() is None:
                        center.terminate()
                        center.wait(105)
                    clean = center.returncode == 0 and summary_ok(run, n)
                post(run / "drained.json", {"center_ok": clean})
            else:
                wait_for(lambda: (run / "drained.json").is_file(), "analyzer drain", check_abort=False, minimum=115)
        if arch:
            arch.done.set()
            arch.join(15)
        if online:
            ok = agent.poll() is None and not warned
            with (run / f"agent-{i}.log").open(errors="replace") as f:
                ok = ok and not any(
                    "CCLD_SOURCE_DROP" in line or "CCLD_STREAM_LOST" in line for line in f
                )
        elif recent:
            ok = not warned and agent.poll() is None
            # The receiver drains before the final commit and reader ACK.
            # Allow time for both phases plus shared filesystem lock waits.
            stop(agent, max(20, min(60, a.wait_s * 0.5)), local.with_suffix(".stack"))
            if agent.returncode != 0:
                collector_failure("drain")
            valid = run / "rolling" / f"node-{i}" / "status.json"
            report = load(valid) if valid.exists() else {}
            ok = bool(
                ok
                and agent.returncode == 0
                and report.get("received")
                and report.get("streams")
                and not report["unfinished_streams"]
                and not report["ambiguous_streams"]
                and not report["source_drops"]
                and not report.get("rank_stream_losses", 0)
                and (not report["pressure_evictions"]
                     or (a.watch and not report.get("unread_pressure_evictions", 1)))
                and report["parts"]
            )
            if not ok:
                say("Review retained coverage:", valid)
        else:
            ok = any(f.stat().st_size for f in (run / "traces" / f"node-{i}").glob("*.ccldbin"))
        post(
            run / f"check-{i}.json",
            {
                "node_ok": ok,
                **({"stream_terminations": report["stream_terminations"]}
                   if recent and "stream_terminations" in report else {}),
                "bin_ok": not arch or not (arch.problem or arch.is_alive()),
                "records_saved": arch.count if arch else None,
                "error": arch.problem if arch else None,
            },
        )
        if i == 0:
            wait_for(lambda: all_marks("check"), "node checks", check_abort=False)
            if recent:
                # Every check follows a training exit and local close.
                post(run / "drained.json", {"center_ok": True})
            checks = [load(run / f"check-{j}.json") for j in range(n)]
            clean = load(run / "drained.json")["center_ok"] and all(
                c["node_ok"] and c["bin_ok"] for c in checks
            )
            report = {
                "basic_checks_ok": clean,
                "training_exit_codes": [load(run / f"train-exit-{j}.json")["rc"] for j in range(n)],
                "nodes": checks,
            }
            if a.watch:
                # Do not wait for the watcher before sealing all node databases.
                drain_watch(run, center, a.wait_s)
                state = run / "watch-status.json"
                report["watch"] = load(state) if state.exists() else {}
                report["watch_returncode"] = center.returncode
                report["watch_outcome"] = watch_outcome(report["watch"], center.returncode)
                clean = (
                    clean
                    and report["watch_outcome"] == "complete"
                )
                report["basic_checks_ok"] = clean
            post(run / "finished.json", report)
            say(
                "Basic checks passed." if clean else "WARNING: verify coverage or archive.",
                run / "finished.json",
            )
        else:
            if a.watch:
                # Start the report budget at the same boundary as the leader.
                wait_for(lambda: (run / "drained.json").is_file(), "writer seals", check_abort=False)
            wait_for(lambda: (run / "finished.json").is_file(), "job report", check_abort=False,
                     minimum=a.wait_s + 30 if a.watch else 0)
        return rc if rc >= 0 else 128 - rc
    except KeyboardInterrupt:
        if claimed and rc is None:
            abort.touch(exist_ok=True)
        say("Interrupted. Treat telemetry as incomplete.")
        return 130
    except Exception as error:
        say("ERROR:", error)
        if claimed and rc is None:
            abort.touch(exist_ok=True)
        if rc is not None:
            say("Results incomplete; preserving the training exit code.")
            return rc if rc >= 0 else 128 - rc
        return 2
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        if clock is not None:
            forget_clock_key(run)
            clock.close()
        stop(train, 10)
        if recent and a.watch:
            # Keep the reader running while writers publish their terminal
            # batches. Window.finish waits for its ACK before trimming.
            # On interruption each launcher owns just its local collector.
            stop(agent, max(20, min(60, a.wait_s * 0.5)),
                 local.with_suffix(".stack") if agent is not None else None)
            stop(center, 25)
            if i == 0 and center is not None:
                record_watch_exit(run, center, "startup" if train is None else "drain", n)
        else:
            stop(center, 15)
        if arch and arch.is_alive():
            arch.done.set()
            arch.join(2)
        stop(agent)
        if claimed and (online or recent):
            if i == 0 and online:
                (run / "pull.token").unlink(missing_ok=True)
            try:
                local = Path((run / f"node-{i}.socket-path").read_text().strip()).parent
                if local.parent == Path("/tmp") and local.name.startswith("ccld-"):
                    local.rmdir()
            except OSError:
                pass


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, ValueError) as err:
        say("ERROR:", err)
        sys.exit(2)
