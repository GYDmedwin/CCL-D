"""Run a controlled data-parallel training workload and measure the local CPU threads."""
import ctypes
import json
import os
from pathlib import Path
import resource
import socket
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.functional import linear


def threads(pid):
    result = {}
    for task in Path(f'/proc/{pid}/task').iterdir():
        try:
            name = (task / 'comm').read_text().strip()
            runtime, waiting, _ = map(int, (task / 'schedstat').read_text().split())
            result[task.name] = (name, runtime, waiting)
        except FileNotFoundError:
            continue
    return result


def deltas(before, after):
    groups = {}
    for tid, (name, runtime, waiting) in after.items():
        old = before.get(tid)
        if old is None or old[0] != name:
            continue
        group = groups.setdefault(name, {'threads': 0, 'run_ns': 0, 'wait_ns': 0})
        group['threads'] += 1
        group['run_ns'] += runtime - old[1]
        group['wait_ns'] += waiting - old[2]
    return groups


def shared_worker_idle():
    time.sleep(.025)
    selected = {name: [tid for tid, item in threads('self').items() if item[0] == name]
                for name in ('ccld-probe', 'ccld-writer')}
    if any(len(ids) != 1 for ids in selected.values()):
        raise RuntimeError(f'expected one worker per process, found {selected}')
    probe = Path('/proc/self/task') / selected['ccld-probe'][0] / 'status'

    def idle_switches():
        for line in probe.read_text().splitlines():
            if line.startswith('voluntary_ctxt_switches:'):
                return int(line.split()[1])
        raise RuntimeError('missing probe scheduler counter')

    before = idle_switches()
    interval = .035
    time.sleep(interval)
    switches = idle_switches() - before
    if switches:
        raise RuntimeError(f'probe woke {switches} times in the idle window')
    return dict(pid=os.getpid(), probe=1, writer=1, idle_window_ms=35, idle_probe_switches=switches)


def usage():
    value = resource.getrusage(resource.RUSAGE_SELF)
    return value.ru_utime + value.ru_stime


def verify_collective_library(platform):
    libraries = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                        if f'/lib{platform}.so' in line})
    expected_lib = Path(os.environ['LD_PRELOAD']).resolve()
    if not libraries or any(Path(library).resolve() != expected_lib for library in libraries):
        raise ValueError(f'unexpected mapped collective library {libraries}')
    runtime_version = ctypes.c_int()
    if (ctypes.CDLL(None).ncclGetVersion(ctypes.byref(runtime_version)) != 0 or runtime_version.value <= 0 or
            (platform == 'nccl' and runtime_version.value != 22403)):
        raise ValueError(f'unexpected {platform} runtime version {runtime_version.value}')
    return libraries, runtime_version.value


def main():
    path = Path(sys.argv[1])
    local_rank, rank = int(os.environ['LOCAL_RANK']), int(os.environ['RANK'])
    world = int(os.environ['WORLD_SIZE'])
    local_world = int(os.environ['LOCAL_WORLD_SIZE'])
    platform = os.environ.get('CCLD_TEST_PLATFORM', 'nccl')
    agent_pid = int(sys.argv[2]) if local_rank == 0 else 0
    warmup, measured = 20, int(os.environ.get('CCLD_TEST_STEPS', '300'))
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    if torch.cuda.device_count() != local_world or world != 2 * local_world:
        raise ValueError(f'expected two hosts with {local_world} visible GPUs each')
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    dist.init_process_group('nccl')
    torch.manual_seed(812)
    domains = int(os.environ.get('CCLD_TEST_DOMAINS', '1'))
    if domains not in (1, 4, 8):
        raise ValueError('expected one, four, or eight communication domains')
    groups = [dist.group.WORLD]
    groups.extend(dist.new_group(backend='nccl') for _ in range(domains - 1))
    weights = torch.nn.Parameter(torch.randn(4096, 4096, device=device) * .015)
    tokens = torch.empty((64, 4096), pin_memory=True)
    generator = torch.Generator().manual_seed(481 + rank)
    elapsed = []
    shared_gate = os.environ.get('CCLD_TEST_SHARED_GATE') == '1'
    for step in range(warmup + measured):
        if step == warmup:
            if shared_gate:
                registry = shared_worker_idle()
            initial = threads('self')
            agent_initial = threads(agent_pid) if agent_pid else {}
            cpu_before = usage()
            start = time.perf_counter_ns()
        began = time.perf_counter_ns()
        tokens.normal_(generator=generator)
        batch = tokens.to(device, non_blocking=True)
        loss = linear(batch, weights).square().mean()
        loss.backward()
        if domains == 1:
            dist.all_reduce(weights.grad, op=dist.ReduceOp.SUM)
        else:
            for grad, group in zip(weights.grad.chunk(domains), groups, strict=True):
                dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=group)
        with torch.no_grad():
            weights.add_(weights.grad, alpha=-.03 / world)
        weights.grad = None
        torch.cuda.synchronize()
        if step >= warmup:
            elapsed.append(time.perf_counter_ns() - began)
    wall = time.perf_counter_ns() - start
    cpu = usage() - cpu_before
    measured_threads = deltas(initial, threads('self'))
    agent_threads = deltas(agent_initial, threads(agent_pid)) if agent_pid else {}
    libraries, runtime_version = verify_collective_library(platform)
    row = {
        'rank': rank, 'local_rank': local_rank, 'host': socket.gethostname().split('.')[0],
        'cpu_affinity': sorted(os.sched_getaffinity(0)), 'world': world, 'warmup': warmup,
        'elapsed_ns': elapsed, 'wall_ns': wall, 'rank_cpu_s': cpu, 'threads': measured_threads,
        'agent_threads': agent_threads, 'loss': float(loss.detach().cpu()),
        'torch': torch.__version__, 'torch_build_nccl': torch.cuda.nccl.version(),
        'nccl_runtime': runtime_version, 'platform': platform,
    }
    if 'CCLD_TEST_DOMAINS' in os.environ:
        row.update(domains=domains, mapped_library=libraries[0])
    if shared_gate:
        row['shared_registry'] = registry
    for group in reversed(groups[1:]):
        dist.destroy_process_group(group)
    dist.destroy_process_group()
    (path / f'rank-{rank}.json').write_text(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
