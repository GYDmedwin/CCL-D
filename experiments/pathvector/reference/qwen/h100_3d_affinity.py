"""Capture and validate CPU placement for the full-diagnostic 3D experiment."""

from collections import defaultdict
import os

from audit_support import DIAGNOSTIC_NAMES, begin_cpu_audit, snapshot


def capture_affinity(agent_pid, *, pin):
    threads = begin_cpu_audit() if pin else snapshot()
    diagnostic = {}
    for name, *_, cpus in threads.values():
        if name in DIAGNOSTIC_NAMES:
            if name in diagnostic:
                raise RuntimeError(f'duplicate {name} thread')
            diagnostic[name] = cpus
    if os.environ['NCCL_CCLD_ENABLE'] == '1':
        if os.environ.get('CCLD_TRAIN_LIB') == os.environ.get('CCLD_LINEAGE_RELEASE') and set(diagnostic) != DIAGNOSTIC_NAMES:
            raise RuntimeError(f'missing CCL-D threads: {diagnostic}')
    elif diagnostic or agent_pid:
        raise RuntimeError('unexpected CCL-D process or thread in Off arm')

    agent = sorted(os.sched_getaffinity(agent_pid)) if agent_pid else []
    if agent and 'CCLD_3D_AGENT_CPU' in os.environ and agent != [int(os.environ['CCLD_3D_AGENT_CPU'])]:
        raise RuntimeError(f'incorrect node-agent affinity: {agent}')
    return dict(train=sorted(os.sched_getaffinity(0)), diagnostic=diagnostic, agent=agent)


def summarize_affinity(ranks, mode, steps, cores=20, *, threads_per_core=2):
    nodes = {}
    pending = defaultdict(dict)
    for rank in ranks:
        host = rank['host']
        place = rank['cpu_placement']
        train = set(place['train'])
        if len(train) != threads_per_core * cores:
            raise ValueError(f'{host}: expected twenty physical training cores, got {place["train"]}')
        enabled = mode != 'off'
        diag = place['diagnostic']
        if set(diag) != (DIAGNOSTIC_NAMES if enabled else set()):
            raise ValueError(f'{host}: incorrect diagnostic workers in {mode}')
        agent = set(place['agent'])
        if bool(agent) != (enabled and rank['local_rank'] == 0):
            raise ValueError(f'{host}: incorrect node-agent placement')
        if mode == 'regular-isolated':
            masks = [set(mask) for mask in diag.values()]
            if not all(masks) or masks[0] != masks[1] or masks[0] & (train | agent) or (
                    agent and (agent & train or len(agent) != 1)):
                raise ValueError(f'{host}: overlapping placement in the isolated arm')
        elif any(not set(mask) <= train for mask in diag.values()) or (agent and agent != train):
            raise ValueError(f'{host}: the shared arm escaped the training CPUs')

        node = nodes.setdefault(host, dict(train=place['train'], diagnostic_by_rank={}, agent=[],
                                          cpu_ms_per_step={}))
        if node['train'] != place['train']:
            raise ValueError(f'{host}: inconsistent training CPU affinity across ranks')
        node['diagnostic_by_rank'][rank['rank']] = diag
        if agent:
            node['agent'] = place['agent']
        for worker, counter in rank['worker_cpu'].items():
            if worker in DIAGNOSTIC_NAMES:
                totals = pending[host].setdefault(worker, dict(run=0, runnable=0))
                totals['run'] += counter['run_ns']
                totals['runnable'] += counter['wait_ns']
        if agent:
            pending[host]['agent'] = dict(
                run=sum(t['run_ns'] for t in rank['agent_cpu'].values()),
                runnable=sum(t['wait_ns'] for t in rank['agent_cpu'].values()))
    for host, node in nodes.items():
        if mode != 'off' and set(pending[host]) != DIAGNOSTIC_NAMES | {'agent'}:
            raise ValueError(f'{host}: diagnostic worker or node-agent CPU accounting is missing')
        if mode == 'regular-isolated':
            used = {tuple(cpus) for workers in node['diagnostic_by_rank'].values()
                    for cpus in workers.values()}
            if len(used) != 1 or set(next(iter(used))) & set(node['agent']):
                raise ValueError(f'{host}: isolated workers do not have a common agent-free mask')
        node['cpu_ms_per_step'] = {
            name: {metric: value / (steps * 1e6) for metric, value in counters.items()}
            for name, counters in pending[host].items()}
    return nodes
