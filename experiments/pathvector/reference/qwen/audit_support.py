"""Read per-thread CPU counters and passive GPU state from Slurm benchmark arms."""
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time


DIAGNOSTIC_NAMES = {'ccld-probe', 'ccld-writer'}


def cpu_groups(train):
    train = {int(cpu) for cpu in train.split(',')}
    spare = sorted(os.sched_getaffinity(0) - train)
    if len(spare) < 4:
        raise ValueError('CPU audit requires spare CPUs outside the training affinity')
    monitor = spare[0]
    sibling_text = Path(f'/sys/devices/system/cpu/cpu{monitor}/topology/thread_siblings_list').read_text()
    siblings = set()
    for part in sibling_text.strip().split(','):
        first, _, last = part.partition('-')
        siblings.update(range(int(first), int(last or first) + 1))
    diag = [cpu for cpu in spare if cpu not in siblings]
    if not diag:
        raise ValueError('CPU audit requires separate monitor and diagnostic cores')
    return ','.join(map(str, diag)), str(monitor)


def snapshot():
    threads = {}
    for task in Path('/proc/self/task').iterdir():
        try:
            name = (task / 'comm').read_text().strip()
            run, wait, slices = map(int, (task / 'schedstat').read_text().split())
            mask = sorted(os.sched_getaffinity(int(task.name)))
        except (FileNotFoundError, ProcessLookupError):
            continue
        threads[int(task.name)] = name, run, wait, slices, mask
    return threads


def begin_cpu_audit():
    threads = snapshot()
    target = os.environ.get('CCLD_AUDIT_DIAG_CPUS')
    if target:
        cpus = {int(cpu) for cpu in target.split(',')}
        probe_names = {t[0] for t in threads.values()} & DIAGNOSTIC_NAMES
        if probe_names != DIAGNOSTIC_NAMES:
            raise RuntimeError('diagnostic threads must exist before affinity intervention')
        for tid, (name, *_) in threads.items():
            if name in DIAGNOSTIC_NAMES:
                os.sched_setaffinity(tid, cpus)
        threads = snapshot()
    return threads


def end_cpu_audit(path, before, steps):
    after = snapshot()
    target = os.environ.get('CCLD_AUDIT_DIAG_CPUS')
    cpus = sorted(map(int, target.split(','))) if target else None
    if cpus is not None:
        diagnostics = [(tid, values) for tid, values in after.items() if values[0] in DIAGNOSTIC_NAMES]
        if not diagnostics or any(tid not in before or values[4] != cpus for tid, values in diagnostics):
            raise RuntimeError('diagnostic thread affinity changed during the measured window')
    groups = defaultdict(lambda: dict(runtime_ns=0, runnable_ns=0, slices=0, threads=0))
    for tid in before.keys() & after.keys():
        name, run, wait, slices, _ = after[tid]
        old_name, old_run, old_wait, old_slices, _ = before[tid]
        if old_name != name:
            continue
        group = 'main' if tid == os.getpid() else name.lower()
        value = groups[group]
        value['runtime_ns'] += run - old_run
        value['runnable_ns'] += wait - old_wait
        value['slices'] += slices - old_slices
        value['threads'] += 1
    scheduler = Path('/proc/sys/kernel/sched_schedstats')
    rank = int(os.environ['RANK'])
    row = dict(rank=rank, pid=os.getpid(), measured_steps=steps, groups=groups, diagnostic_mask=cpus,
               training_mask=sorted(os.sched_getaffinity(0)),
               schedstats=scheduler.read_text().strip() if scheduler.exists() else None)
    (Path(path) / f'audit-cpu-{rank}.json').write_text(json.dumps(row) + '\n')


def query(arguments):
    output = subprocess.check_output(['nvidia-smi', arguments, '--format=csv,noheader,nounits'],
                                     text=True, timeout=4)
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def monitor(path):
    iterations = 0
    with Path(path).open('x', buffering=1) as stream:
        while True:
            snapshot_ns = time.monotonic_ns()
            gpu = query('--query-gpu=index,uuid,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,pstate')
            processes = query('--query-compute-apps=gpu_uuid,pid') if iterations % 4 == 0 else None
            print(json.dumps(dict(mono_ns=snapshot_ns, gpus=gpu, compute=processes)), file=stream)
            iterations += 1
            time.sleep(.25)


if __name__ == '__main__':
    if sys.argv[1] == 'cpus':
        print(*cpu_groups(sys.argv[2]))
    elif sys.argv[1] == 'monitor':
        monitor(sys.argv[2])
    else:
        raise SystemExit('expected cpus or monitor')
