"""Reconcile fixed-placement Qwen training, telemetry and paired end-to-end timings."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median


PARAMETERS = 8_190_735_360


def read(path):
    return json.loads(path.read_text())


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def summarize(run, *, partial=False):
    workload, scored, devices, *modes = (run / "plan").read_text().splitlines()
    scored, devices = int(scored), int(devices)
    hosts = (run / "hosts").read_text().splitlines()
    world = len(hosts) * devices
    topology = dict(tp=2, pp=2, dp=world // 4) if workload == "3d" else dict(tp=1, pp=1, dp=world)
    result = dict(workload=workload, model="Qwen3-8B", parameters=PARAMETERS, hosts=hosts, world=world,
                  sequence=1024, topology=topology, warmup=6, measured=scored, order=modes, arms=[])
    placement = None
    reference = None
    transport = None
    for i, mode in enumerate(modes):
        path = run / f"arm-{i:02d}-{mode}"
        enabled = mode == "on"
        if not (path / "complete").exists():
            if partial:
                result["first_unfinished_arm"] = i
                break
            raise ValueError(f"unfinished arm: {path}")
        ranks = [read(path / f"rank-{r}.json") for r in range(world)]
        plans = [read(path / f"cpu-{n}.json") for n in range(len(hosts))]
        for r, rank in enumerate(ranks):
            node, local = divmod(r, devices)
            if (rank["rank"] != r or rank["local"] != local or rank["world"] != world
                    or rank["host"] != plans[node]["host"] or rank["affinity"] != sorted(plans[node]["trainer"][local])
                    or rank["parameters"] != PARAMETERS or rank["sequence"] != result["sequence"]
                    or rank["topology"] != topology or rank["workload"] != workload or rank["enabled"] != enabled
                    or rank["warmup"] != 6 or any(len(rank[k]) != scored for k in ("wall_ms", "gpu_ms"))
                    or len(rank["losses"]) != scored + 6):
                raise ValueError(f"training or placement mismatch in arm {i}, rank {r}")
        assignment = [(rank["host"], rank["pci"], rank["affinity"], rank["library"], rank["torch"], rank["hip"])
                      for rank in ranks]
        if len({(h, pci) for h, pci, *_ in assignment}) != world or (placement is not None and placement != assignment):
            raise ValueError(f"missing or changed physical placement in arm {i}")
        placement = assignment
        networks = sorted({network for r in range(world)
                           for network in re.findall(r"Using network ([^\s]+)",
                                                     (path / f"train-{r}.log").read_text(errors="replace"))})
        if not networks or (transport is not None and transport != networks):
            raise ValueError(f"missing or changed RCCL data transport in arm {i}: {networks}")
        transport = networks
        if reference is None:
            reference = ranks

        diffs = []
        for old, new in zip(reference, ranks):
            for left, right in zip(old["losses"], new["losses"]):
                if left is None and right is None:
                    continue
                if left is None or right is None or not math.isfinite(left) or not math.isfinite(right):
                    raise ValueError("loss producer changed")
                diffs.append(abs(left - right) / max(1e-12, abs(left)))
        loss_max = max(diffs)
        param_max = max(abs(a - b) for old, new in zip(reference, ranks)
                        for a, b in zip(old["parameter_sample"], new["parameter_sample"]))
        if loss_max > 0.0005 or param_max > 0.0001:
            raise ValueError(f"loss or parameter sample diverged in arm {i}: {loss_max}, {param_max}")

        wall = [max(row) for row in zip(*(rank["wall_ms"] for rank in ranks))]
        gpu = [max(row) for row in zip(*(rank["gpu_ms"] for rank in ranks))]
        row = dict(arm=i, mode=mode,
                   wall_p50_ms=median(wall), wall_p95_ms=percentile(wall, .95),
                   stream_p50_ms=median(gpu), stream_p95_ms=percentile(gpu, .95),
                   batch_ms_per_step=max(rank["elapsed_ns"] for rank in ranks) / scored / 1e6,
                   trainer_cpu_ms_per_step=sum(rank["cpu_ns"] for rank in ranks) / scored / 1e6,
                   max_loss_relative=loss_max, max_parameter_delta=param_max,
                   max_device_reserved_gib=max(rank["peak_gpu_reserved_bytes"] for rank in ranks) / 2**30,
                   max_rank_wall_ms=wall)
        if enabled:
            scope = read(path / "scope-report.json")
            wire = scope["wire"]["counts"]
            subscription = read(path / "pv-notice-summary.json")
            stats = [read(path / f"pv-stats-{n}.json") for n in range(len(hosts))]
            if (not wire.get("entered") or wire["entered"] != wire.get("complete")
                    or wire.get("dropped", 0) or wire.get("rank_stream_lost", 0)
                    or not subscription["complete"] or scope["last_closed_step"] != scored + 6
                    or any(s.get(k, 0) for s in stats for k in
                           ("pv_worker_failed", "pv_queue_overflow", "pv_queue_skipped", "bootstrap_evictions"))
                    or any(s.get("pv_enqueued") != s.get("pv_ingress_consumed") or not s.get("pv_worker_joined")
                           for s in stats)):
                raise ValueError(f"incomplete diagnostics in arm {i}: {wire}")
            row.update(wire=wire, last_closed_step=scope["last_closed_step"], subscription=subscription,
                       node_cpu=[read(path / f"agent-cpu-{n}.json") for n in range(len(hosts))],
                       observer_cpu=read(path / "observer-usage.json"))
        result["arms"].append(row)
    if placement is None:
        raise ValueError("no training arm completed")
    result["placement"] = placement
    result["rccl_data_transport"] = transport
    comparisons = []
    if modes == ["on"]:
        pairs = []
    elif modes == ["off", "on"]:
        pairs = [(0, 1)]
    elif modes == ["off", "on", "on", "off", "off", "off"]:
        pairs = [(0, 1), (3, 2), (4, 5)]
    else:
        raise ValueError(f"unexpected comparison order: {modes}")
    for a, b in pairs:
        if max(a, b) >= len(result["arms"]):
            continue
        old, new = result["arms"][a], result["arms"][b]
        metrics = ("wall_p50_ms", "wall_p95_ms", "stream_p50_ms", "stream_p95_ms",
                   "batch_ms_per_step", "trainer_cpu_ms_per_step")
        comparisons.append(dict(before=a, after=b, kind=f"{new['mode']}/{old['mode']}",
                                delta={k: new[k] - old[k] for k in metrics},
                                percent={k: 100 * (new[k] / old[k] - 1) for k in metrics}))
    result["comparisons"] = comparisons
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--partial", action="store_true", help="audit completed arms from a failed job")
    args = parser.parse_args()
    result = summarize(args.directory, partial=args.partial)
    name = "summary.partial.json" if args.partial else "summary.json"
    (args.directory / name).write_text(json.dumps(result, indent=2) + "\n")
    for comparison in result["comparisons"]:
        print(json.dumps(comparison))
