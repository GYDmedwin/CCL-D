#!/usr/bin/env python3
"""CCL-D RCCL 2.27.7 (DTK 26.10). One foreground command per role. Use a trusted private shared directory."""
import argparse
import ipaddress
import json
import os
import secrets
import stat
import sys
import tempfile
from pathlib import Path


def check(test, message):
    if not test:
        raise SystemExit(message)


def absolute(key):
    value = os.getenv(key, "")
    check(value.startswith("/"), f"Export an absolute path for {key}")
    return Path(value)


def private(path):
    st = path.lstat()
    check(
        stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and st.st_mode & 0o077 == 0,
        f"Use an owner-only (0700) directory under your account: {path}",
    )


def put(path, value):
    with path.open("x", encoding="utf8") as f:
        f.write(value + "\n")


def recorded(path, prefix):
    if path.is_file():
        with path.open(errors="replace") as f:
            for line in f:
                if line.startswith(prefix):
                    return line.strip()
    return ""


def redirect(path, *fds):
    stream = path.open("xb")
    for fd in fds:
        os.dup2(stream.fileno(), fd)
    stream.close()


def role_args():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="role", required=True)
    init = commands.add_parser("init", help="Run once in a new private shared job directory")
    init.add_argument("mode", choices=["offline", "online"])
    init.add_argument("nodes", type=int)
    a = commands.add_parser("agent", help="One per training node, leave in foreground")
    a.add_argument("index", type=int)
    a.add_argument("ipv4")
    a.add_argument("--port", type=int, default=0)
    a.add_argument("--records", type=int, default=65536)
    for name in ("center", "replay"):
        m = commands.add_parser(name, help="Extra analyzer flags go after --")
        m.add_argument("extra", nargs=argparse.REMAINDER)
    t = commands.add_parser("train", help="Run per-node launcher once, after --")
    t.add_argument("index", type=int)
    t.add_argument("extra", nargs=argparse.REMAINDER)
    commands.add_parser("status", help="Read recorded milestones, not a process liveness check")
    args = p.parse_args()
    if getattr(args, "extra", [])[:1] == ["--"]:
        args.extra = args.extra[1:]
    return args


def main():
    args = role_args()
    role = args.role
    if role != "train":
        os.umask(0o077)
    run = absolute("CCLD_RUN")
    if role == "init":
        check(args.nodes > 0, "nodes must be positive")
        run.mkdir(mode=0o700, parents=True, exist_ok=False)
        private(run)
        if args.mode == "online":
            put(run / "pull.token", secrets.token_hex(32))
        else:
            (run / "traces").mkdir()
        put(run / "job.json", json.dumps({"mode": args.mode, "nodes": args.nodes}))
        print(f"{args.mode}: {args.nodes} training node(s), {run}")
        return
    private(run)
    cfg = json.loads((run / "job.json").read_text())
    online = cfg["mode"] == "online"
    count = cfg["nodes"]
    auto = run / "auto.json"
    recent = json.loads(auto.read_text()).get("rolling") if auto.is_file() else None
    center_log = run / "center.log"

    def agent_log(i):
        return run / f"agent-{i}.log"

    def endpoint(i):
        return recorded(agent_log(i), "CCLD_NODE_READY ").partition(" ")[2]

    def ready():
        return recorded(center_log, "CCLD_ANALYZER_READY")

    if role == "status":
        print(cfg, "Recorded milestones only. Confirm processes in their own terminals.")
        for i in range(count):
            if online:
                print(i, endpoint(i) or "no ready marker")
            elif recent:
                store = run / "rolling" / f"node-{i}" / "recent.sqlite"
                print(
                    i,
                    "rolling archive bytes",
                    store.stat().st_size if store.exists() else 0,
                    recorded(run / f"collector-{i}.log", "CCLD_OFFLINE_READY"),
                )
            else:
                files = list((run / "traces" / f"node-{i}").glob("*.ccldbin"))
                print(i, len(files), "files,", sum(f.stat().st_size for f in files), "bytes")
        if online:
            print(ready() or "no analyzer ready marker")
        elif recent and (run / "watch-status.json").is_file():
            w = json.loads((run / "watch-status.json").read_text())
            print(
                "watch:",
                w["state"],
                "coverage_ok:",
                w["coverage_ok"],
                "rows:",
                w["rows"],
                "updated_ns:",
                w["updated_ns"],
            )
            if "drain_complete" in w:
                print("terminal batches evaluated:", w["drain_complete"],
                      "node seals:", w["node_seals"], "coverage issues:", w["coverage_issues"],
                      "source drops by node:", w["source_drops_by_node"])
            read = w.get("read_cursor", w["cursor"])
            print("unread batches at last check:", [h - c for h, c in zip(w["committed"], read)])
            print("read:", read, "evaluated:", w.get("evaluated_cursor", w["cursor"]),
                  "durably acknowledged:", w["cursor"])
            if w.get("gapped_domains"):
                print("incomplete domains:", w["gapped_domains"])
            if w.get("baseline_rebuilt_after_trim"):
                print("Baseline rebuilt from retained suffix. Review calibration depth.")
            if w.get("error"):
                print("watch error:", w["error"])
        return
    if hasattr(args, "index"):
        i = args.index
        check(0 <= i < count, f"Node index must be in [0,{count})")
        sock_file = run / f"node-{i}.socket-path"
    replay_copy = role == "replay" and online
    if replay_copy:
        report = run / "finished.json"
        check(
            report.exists() and json.loads(report.read_text())["basic_checks_ok"],
            "No clean auto-run report. Inspect coverage before replaying.",
        )
        check(not any((run / "traces").rglob("*.partial")), "Raw capture is incomplete")
    if role in ("agent", "center"):
        check(online, "Agent and center require an online run")
        if os.getenv("CCLD_OBSERVER_PLACEMENT")=="1":
            from ccld.tools.seats import sidecar
            sidecar(role,int(os.environ["CCLD_TRAIN_RANKS_PER_NODE"]))
        # Only the auxiliary online processes. Do not touch the trainer,
        # its HIP threads, allocation, or the operator's CPU binding.
        if os.environ.get("CCLD_BACKGROUND_REPORTING") == "1":
            try:
                print("CCLD_BACKGROUND_REPORTING", role, os.nice(5), flush=True)
            except (AttributeError, OSError) as error:
                print("CCLD_BACKGROUND_REPORTING unavailable", error, file=sys.stderr, flush=True)
    home = absolute("CCLD_HOME")
    check(
        (home / "ccld" / "analyzer" / "live.py").is_file(),
        "CCLD_HOME must point to the rccl checkout root",
    )
    env = os.environ.copy()
    env.pop("CCLD_PULL_TOKEN", None)
    if role == "train":
        check(args.extra, "Expected a per-node training command after --")
        lib = (
            absolute("CCLD_LIB")
            if env.get("CCLD_LIB")
            else home / "build-ccld-gfx936" / "librccl.so"
        )
        check(
            lib.is_file() and not any(ch.isspace() or ch == ":" for ch in str(lib)),
            "Check CCLD_LIB and avoid spaces or colons",
        )
        check(
            "librccl" not in env.get("LD_PRELOAD", ""),
            "Remove previous RCCL preload from launcher environment",
        )
        env.update(NCCL_CCLD_ENABLE="1", NCCL_CCLD_MODE="1", NCCL_CCLD_COUNT_MODE="1")
        for key in ("NCCL_CCLD_OUT_DIR", "NCCL_CCLD_NODE_SOCKET"):
            env.pop(key, None)
        if online or recent:
            check(recent or (ready() and endpoint(i)), "Wait for Agent and Analyzer READY first")
            path = Path(sock_file.read_text().strip())
            private(path.parent)
            check(path.is_socket(), "Missing node-local socket. Recheck index and /tmp mount.")
            env["NCCL_CCLD_NODE_SOCKET"] = str(path)
        else:
            path = run / "traces" / f"node-{i}"
            path.mkdir(exist_ok=False)
            # This path is an explicit full trace even if the caller's
            # shell has retention settings from a different job.
            for prefix in ("NCCL_CCLD_OFFLINE_", "CCLD_OFFLINE_"):
                for suffix in ("KEEP_SECONDS", "MAX_MIB", "KEEP_OPS"):
                    env.pop(prefix + suffix, None)
            env["NCCL_CCLD_OUT_DIR"] = str(path)
        for name, addition in [("LD_PRELOAD", lib), ("LD_LIBRARY_PATH", lib.parent)]:
            env[name] = str(addition) + (":" + env[name] if env.get(name) else "")
        cmd = args.extra
        os.execvpe(cmd[0], cmd, env)
    check(
        "librccl" not in env.get("LD_PRELOAD", ""),
        "Use a clean shell without RCCL preload for CPU roles",
    )
    env["PYTHONPATH"] = str(home) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if online and role != "replay":
        env["CCLD_PULL_TOKEN"] = (run / "pull.token").read_text().strip()
    if role == "agent":
        ip = ipaddress.IPv4Address(args.ipv4)
        check(not ip.is_unspecified and not ip.is_multicast, "Supply a reachable local IPv4")
        check(0 <= args.port <= 65535 and args.records >= 4096, "Invalid port or --records")
        check(not sock_file.exists(), "This node index has already been used. Choose a fresh job.")
        path = Path(tempfile.mkdtemp(dir="/tmp", prefix="ccld-")) / "ccld.sock"
        put(sock_file, str(path))
        cmd = [
            "ccld.tools.live_transport",
            "--socket",
            str(path),
            "--bind",
            str(ip),
            "--port",
            str(args.port),
            "--records",
            str(args.records),
        ]
        print(f"Agent {i} log: {agent_log(i)}. Leave this terminal running.", flush=True)
        redirect(agent_log(i), 1, 2)
    else:
        flags = ["--baseline-ms", "1", "--baseline-scope", "signature"]
        if role == "center":
            points = [endpoint(j) for j in range(count)]
            check(
                all(points) and len(set(points)) == count,
                "Need one distinct READY endpoint for every training node",
            )
            cmd = ["ccld.analyzer.live"]
            for point in points:
                cmd.extend(["--node", point])
            cmd.extend(["--poll-s", "0.2"])
            log = center_log
        elif recent:
            cmd = [str(Path(__file__).resolve().parent / "rolling.py"), "replay", *args.extra]
            log = run / "replay.log"
        else:
            traces = run / "traces"
            for j in range(count):
                check(
                    any(f.stat().st_size for f in (traces / f"node-{j}").glob("*.ccldbin")),
                    f"No nonempty trace for node {j}. Check training and CCLD_RUN.",
                )
            cmd = ["ccld.analyzer.ccld_analyze", str(traces), "--flush-last-window"]
            log = run / "replay.log"
        if not recent:
            cmd.extend(flags + args.extra)
        out = run / ("replayed.jsonl" if replay_copy else "analysis.jsonl")
        if recent and role == "replay" and "--complete-domains" in args.extra:
            log = run / "replay-complete-domains.log"
            out = run / "analysis-complete-domains.jsonl"
        check(
            not log.exists() and not out.exists(),
            "Already used. Use native commands with a different output for repeat analysis.",
        )
        print(f"Log: {log}  Results: {out}", flush=True)
        redirect(log, 2)
        redirect(out, 1)
    if recent and role == "replay":
        os.execve(sys.executable, [sys.executable, "-u", *cmd], env)
    os.chdir(home)
    os.execve(sys.executable, [sys.executable, "-u", "-m", *cmd], env)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(f"CCL-D deploy: {error}") from None
