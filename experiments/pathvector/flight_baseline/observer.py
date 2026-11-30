"""Independent observer with native Flight Recorder and CCL-D arms on the same trainer."""

import asyncio
import json
import os
from pathlib import Path
import pickle
import sys
import time

from common import calibrate_clocks, estimate_clock, read, write
from progress import Progress


def decode_traces(run, world):
    # Only deserialize files created by our own PyTorch jobs in this private run directory.
    traces = []
    for rank in range(world):
        path = run / f"trace-{rank}"
        if not path.is_file():
            return None
        try:
            trace = pickle.loads(path.read_bytes())
        except (EOFError, pickle.UnpicklingError):
            return None
        if not isinstance(trace, dict) or "entries" not in trace:
            raise ValueError("unsupported Flight Recorder schema")
        traces.append(trace)
    return traces


def classify(traces):
    records = [dict() for _ in traces]
    pending = set()
    for rank, trace in enumerate(traces):
        for row in trace["entries"]:
            if "allreduce" not in row["profiling_name"].lower().replace("_", ""):
                continue
            seq = row["collective_seq_id"]
            records[rank][seq] = row["state"]
            if row["state"] != "completed":
                pending.add(seq)
    if not pending:
        return dict(scope="no_pending_collective")
    # Prefer the first uncompleted operation in collective sequence order.
    seq = min(pending)
    missing = [rank for rank, states in enumerate(records) if seq not in states]
    return dict(scope="observed_late_ranks" if missing else "collective_pending",
                sequence=seq, ranks=missing, states=[states.get(seq, "absent") for states in records])


async def until(check, seconds):
    deadline = time.monotonic() + seconds
    while not check():
        if time.monotonic() > deadline:
            raise TimeoutError("observer did not receive an expected readiness or exit receipt")
        await asyncio.sleep(.01)


def matching_notice(event, truth, layout):
    if event.get("phase") != "localization" or event["step"] != truth["step"]:
        return False
    if truth["case"] in ("cold", "slow", "gpu_stream"):
        return (event["scope"] == "observed_late_ranks" and event["target"][0:2] == [event["comm"], event["op"]]
                and event["target"][2] == [truth["rank"]])
    if truth["case"] == "heartbeat":
        return event["scope"] == "host_heartbeat" and event["target"] == layout["hosts"][str(truth["rank"])]
    return False


def gpu_phase(stamp, onset, end):
    """Classify user visibility on the observer clock, retaining uncertainty at either boundary."""
    if stamp is None:
        return "no_answer"
    if onset is None or end is None:
        return "clock_unknown"
    if stamp < onset[0]:
        return "before_onset"
    if stamp > end[1]:
        return "after_recovery"
    if onset[1] <= stamp <= end[0]:
        return "during_delay"
    return "boundary_uncertain"


async def capture(progress, request, archive, run, duration=None):
    request["request_ns"] = time.monotonic_ns()
    try:
        ranks, payloads = await progress.capture(request["id"])
    except (asyncio.TimeoutError, asyncio.IncompleteReadError, OSError) as exc:
        request["transport_error"] = type(exc).__name__
        return
    request["ranks"] = ranks
    request["request_ns"] = min(r["request_sent_ns"] for r in ranks)
    archive[request["id"]] = payloads
    traces = None
    if all(payloads):
        request["all_read_ns"] = max(r["received_ns"] for r in ranks)
        traces = [pickle.loads(p) for p in payloads]
        request["answer"] = classify(traces)
        request["decision_ns"] = time.monotonic_ns()
    if os.environ.get("HPDC_FR_START_STATE_RULE") == "1":
        from native_start import start_assessment
        cpu_start = time.thread_time_ns()
        assessed = (start_assessment(traces, request, len(ranks)) if traces is not None
                    else dict(scope="inconclusive", reason="missing_snapshot"))
        request["native_start_assessment"] = assessed
        request["native_start_cpu_ns"] = time.thread_time_ns() - cpu_start
        request["native_start_decision_ns"] = time.monotonic_ns()
        write(run / f"fr-start-state-{request['id']}.json",
              dict(request_id=request["id"], decision_ns=request["native_start_decision_ns"], assessment=assessed))
        request["native_start_publication_return_ns"] = time.monotonic_ns()
    if duration is not None and traces is not None:
        request["duration_only_answers"] = duration.snapshot(traces, request["all_read_ns"])
        request["duration_only_decision_ns"] = time.monotonic_ns()


async def observe(run, case, mode, world):
    compact = None
    notices = None
    blind = os.environ.get("HPDC_HOLDOUT_PROFILE")
    warmup = int(os.environ["HPDC_HOLDOUT_WARMUP"]) if blind else 5
    measured = int(os.environ["HPDC_HOLDOUT_MEASURED"]) if blind else (95 if case == "healthy" else 21)
    duration = None
    if blind and mode == "fr_request":
        from duration_only import DurationOnly
        duration = DurationOnly(4)
    cold_window = None
    token = bytes.fromhex((run / "token").read_text().strip())
    progress = Progress(world, token, int(os.environ.get("HPDC_PROGRESS_STALL_MS", "300")))
    server = await progress.listen(run)
    requests, archive, active_capture = [], {}, None
    want_completed = mode == "fr_request" and case != "cold" and os.environ.get("HPDC_FR_CAPTURE_COMPLETED") == "1"
    completed_capture = None
    next_capture = 0
    env = dict(os.environ, CCLD_PULL_TOKEN=token.hex())
    scope_log = (run / "scope.log").open("w")
    scope_stdout = (run / "scope-events.jsonl").open("w")
    times, answer = {}, None
    try:
        if mode == "ccld":
            if case == "cold":
                # An intentionally incomplete collective cannot close the V2 final coverage check.
                from ccld.tools.pathvector.notices import observe_stage
                notices = asyncio.create_task(observe_stage(run, world, token, clock_rows={}))
            else:
                await until(lambda: all((run / f"agent-{r}.log").is_file() and "CCLD_NODE_READY " in
                                        (run / f"agent-{r}.log").read_text() for r in range(world)), 30)
                command = [sys.executable, "-u", "-m", "ccld.analyzer.scope.compact_scope",
                           "--world-size", str(world), "--period", "1", "--first-op", "1", "--warmup", str(warmup),
                           "--steps", str(measured), "--backend", "native",
                           "--report", str(run / "scope-report.json"), "--poll-s", ".003",
                           "--pathvector-notices", str(run)]
                for r in range(world):
                    point = next(line.split()[1] for line in (run / f"agent-{r}.log").read_text().splitlines()
                                 if line.startswith("CCLD_NODE_READY "))
                    command.extend(("--node", point))
                compact = await asyncio.create_subprocess_exec(*command, env=env, stdout=scope_stdout, stderr=scope_log)
                await until(lambda: "CCLD_ANALYZER_READY" in (run / "scope.log").read_text() or
                            compact.returncode is not None, 10)
                if compact.returncode is not None:
                    raise RuntimeError("compact observer exited before the run")
        await until(lambda: all((run / f"ready-{r}.json").is_file() for r in range(world)), 95)
        clocks = await calibrate_clocks(run, world, token)
        if mode == "fr_request":
            await until(lambda: len(progress.relays) == world, 10)
        if blind and case == "cold":
            from holdout_contract import COLD_WINDOW_NS
            start = time.monotonic_ns()
            cold_window = dict(armed_ns=start, end_ns=start + COLD_WINDOW_NS)
            write(run / "cold-window.json", cold_window)
        (run / "go").touch()
        final_step = warmup + measured if blind else (100 if case == "healthy" else (1 if case == "cold" else 26))
        deadline = time.monotonic() + 37
        while True:
            if progress.error:
                raise progress.error
            if active_capture is not None and active_capture.done():
                await active_capture
                active_capture = None
            stall = progress.stall(time.monotonic_ns(), final_step)
            if stall:
                stall["id"] = len(requests) + 1
                requests.append(stall)
            # Preserve every independent progress trigger while native FIFO captures remain serialized.
            if mode == "fr_request" and active_capture is None and next_capture < len(requests):
                active_capture = asyncio.create_task(capture(progress, requests[next_capture], archive, run, duration))
                next_capture += 1
            if (want_completed and completed_capture is None and active_capture is None
                    and progress.minimum == final_step and time.monotonic_ns() - progress.changed >= 250_000_000):
                # Give the watchdog time to retire completed work before reading its native durations.
                completed_capture = dict(id=len(requests) + 1, min_completed=final_step,
                                         ranks_completed=list(progress.steps), final_progress_ns=progress.changed)
                await capture(progress, completed_capture, archive, run, duration)
                (run / "completed-capture-done").touch()
            if mode == "fr_watchdog" and answer is None:
                now = time.monotonic_ns()
                for r in range(world):
                    if (run / f"trace-{r}").is_file():
                        times.setdefault(f"file_seen_{r}_ns", now)
                traces = decode_traces(run, world)
                if traces is not None:
                    times["all_read_ns"] = time.monotonic_ns()
                    answer = classify(traces)
                    times["decision_ns"] = time.monotonic_ns()
                    write(run / "fr-first.json", dict(answer=answer, **times))
                    if case == "cold":
                        (run / "cold-observed").touch()
            if not blind and case == "cold" and not (run / "cold-observed").exists():
                done = [r for r in range(world) if (run / f"exit-{r}.json").exists()]
                if any(read(run / f"exit-{r}.json")["code"] for r in done):
                    (run / "cold-observed").touch()
            if cold_window and time.monotonic_ns() >= cold_window["end_ns"] and "cleanup_ns" not in cold_window:
                cold_window["cleanup_ns"] = time.monotonic_ns()
                write(run / "cold-window.json", cold_window)
                (run / "cold-evaluation-closed").touch()
            if (not cold_window or "cleanup_ns" in cold_window) and all(
                    (run / f"exit-{r}.json").is_file() for r in range(world)):
                if mode != "fr_request" or (active_capture is None and next_capture == len(requests)):
                    break
            if time.monotonic() > deadline:
                raise TimeoutError("trainer exit deadline")
            await asyncio.sleep(.01)
        if active_capture is not None:
            await active_capture
        await until(lambda: len(progress.started) == world and (case == "cold" or progress.minimum == final_step), 3)
        for request_id, payloads in archive.items():
            for r, payload in enumerate(payloads):
                if payload:
                    (run / f"fr-{request_id}-rank-{r}.pkl").write_bytes(payload)
        if compact is not None:
            if compact.returncode is None:
                compact.terminate()
            status = await asyncio.wait_for(compact.wait(), 25)
            if status:
                raise RuntimeError(f"V2 coverage did not close, see {scope_log.name}")
        if notices is not None:
            receipt = await asyncio.wait_for(notices, 8)
            write(run / "pv-notice-summary.json", receipt)
        if blind:
            write(run / "acquisition.json", dict(mode=mode, profile=blind, final_progress=progress.steps,
                  progress_started=progress.started, completed_capture=completed_capture, requests=requests,
                  native_watchdog=answer, watchdog_clock=times, cold_window=cold_window,
                  duration_completed_sequences=sorted({seq for _, seq in duration.seen}) if duration else []))
            return
        truth = read(run / "truth.json") if case != "healthy" else None
        onset = estimate_clock(clocks[truth["rank"]], truth["onset"]) if truth else None
        end = None
        if case in ("gpu_stream", "heartbeat"):
            def observer_interval(key):
                low, high = (estimate_clock(clocks[truth["rank"]], v) for v in truth[key])
                return (low[0], high[1]) if low and high else None
            onset, end = observer_interval("gpu_onset_ns"), observer_interval("gpu_end_ns")
        elif truth and "end" in truth:
            end = estimate_clock(clocks[truth["rank"]], truth["end"])
        elif case == "cold":
            entered_rank, = set(range(world)) - {truth["rank"]}
            anchor = estimate_clock(clocks[entered_rank], read(run / "timeout-anchor.json"))
            timeout_s = read(run / f"bootstrap-{entered_rank}.json")["collective_timeout_s"]
            end = [v + timeout_s * 1_000_000_000 for v in anchor] if anchor else None
        def elapsed(stamp):
            if not onset or stamp is None:
                return None
            return [(stamp - onset[1]) / 1e6, (stamp - onset[0]) / 1e6]
        selected = None
        if mode == "fr_request" and truth:
            if requests:
                times["request_ns"] = requests[0]["request_ns"]
            for req in requests:
                req["request_ms"] = elapsed(req["request_ns"])
                req["request_phase"] = gpu_phase(req["request_ns"], onset, end)
                req["delivery_phase"] = gpu_phase(req.get("all_read_ns"), onset, end)
                req["decision_phase"] = gpu_phase(req.get("decision_ns"), onset, end)
                for r, receipt in enumerate(req.get("ranks", [])):
                    stamp = receipt["served_rank_ns"]
                    receipt["fifo_service_observer_bounds_ns"] = estimate_clock(clocks[r], stamp) if stamp else None
                # Use progress and timing only; never select a request because its answer was correct.
                if (selected is None and req["min_completed"] + 1 == truth["step"] and onset
                        and req["request_ns"] >= onset[1] and (end is None or req["request_ns"] <= end[0])):
                    selected = req
            if selected is not None:
                answer = selected.get("answer")
                if answer:
                    times.update(all_read_ns=selected["all_read_ns"], decision_ns=selected["decision_ns"])
            if requests:
                write(run / "fr-first.json", requests[0])
        result = dict(case=case, mode=mode, dumps_on_all_ranks=answer is not None,
                      observed_times_ns=times, onset_bounds_ns=onset, fr_observation=answer,
                      request_ms=elapsed(times.get("request_ns")), all_dumps_read_ms=elapsed(times.get("all_read_ns")),
                      progress_started_observer_ns=progress.started, progress_stall_threshold_ms=progress.stall_ns / 1e6,
                      final_progress=progress.steps,
                      stall_episodes=requests, first_localization_ms=None, first_warning_ms=None, match=False)
        if want_completed:
            result["completed_capture"] = completed_capture
        warning_ns = rank_ns = None
        if answer and truth:
            seq_ok = answer.get("sequence") == truth["step"]
            if seq_ok and answer["scope"] in ("observed_late_ranks", "collective_pending"):
                warning_ns = times["decision_ns"]
            if (seq_ok and truth["case"] in ("slow", "cold", "gpu_stream") and answer["scope"] == "observed_late_ranks"
                    and answer["ranks"] == [truth["rank"]]):
                rank_ns = times["decision_ns"]
        if case == "cold":
            log = (run / f"train-{entered_rank}.log").read_text(errors="replace").lower()
            work_receipt = run / "timeout-work-enqueued.json"
            result.update(natural_timeout_seen=("watchdog caught collective operation timeout" in log
                                                 or "timeout at nccl work" in log),
                          async_work_returned=read(work_receipt) if work_receipt.is_file() else None,
                          watchdog_exit=read(run / f"exit-{entered_rank}.json"),
                          configured_collective_timeout_s=timeout_s)
        if mode == "fr_request" and case != "healthy":
            if selected is None:
                provenance = "no_qualified_event_request"
            elif not answer:
                provenance = "no_joint_snapshot"
            elif end is None:
                provenance = "recovery_unbounded"
            elif selected["delivery_phase"] != "during_delay":
                provenance = "delivery_outside_or_uncertain"
            else:
                provenance = "on_demand"
            result.update(request_provenance=provenance, selected_request_id=selected["id"] if selected else None,
                          selected_request_ms=selected["request_ms"] if selected else None)
            if result["request_provenance"] != "on_demand":
                warning_ns = rank_ns = None
            result["pipe_serviced_ns_by_rank"] = [r["served_rank_ns"] for r in selected.get("ranks", [])] if selected else []
        if mode == "ccld" and truth:
            layout = read(run / "scope-layout.json")
            observed = [json.loads(v) for v in (run / "pv-notices.jsonl").read_text().splitlines()]
            current = [n for n in observed if n["step"] == truth["step"]]
            correct = [n for n in current if n.get("presentation", "primary") == "primary"
                       and matching_notice(n, truth, layout)]
            warning_ns = current[0]["observer_ns"] if current else None
            rank_ns = correct[0]["observer_ns"] if correct else None
            result["notices"] = len(current)
        result.update(first_warning_ms=elapsed(warning_ns), first_localization_ms=elapsed(rank_ns), match=rank_ns is not None)
        if case == "gpu_stream":
            result.update(injected_rank=truth["rank"], gpu_elapsed_ms=truth["gpu_elapsed_ms"],
                          gpu_end_bounds_ns=end, warning_phase=gpu_phase(warning_ns, onset, end),
                          exact_rank_phase=gpu_phase(rank_ns, onset, end))
        write(run / "result.json", result)
    finally:
        if active_capture is not None and not active_capture.done():
            active_capture.cancel()
            await asyncio.gather(active_capture, return_exceptions=True)
        progress.stop.set()
        server.close()
        await server.wait_closed()
        (run / "allow-close").touch()
        if compact is not None and compact.returncode is None:
            compact.kill()
            await compact.wait()
        if notices is not None and not notices.done():
            notices.cancel()
            await asyncio.gather(notices, return_exceptions=True)
        scope_log.close()
        scope_stdout.close()


if __name__ == "__main__":
    asyncio.run(observe(Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])))
