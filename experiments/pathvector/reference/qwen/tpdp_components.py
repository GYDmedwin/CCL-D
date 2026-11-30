"""Train the repository's causal decoder with tensor and data parallel MLPs."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from ccld.tools.wait_observation import Operation, local_communicators, observe_wait
from fsdp_train import Decoder
from torch_collectives import mapped_nccl, runtime_nccl_version


class Group:
    def __init__(self, handle, rank, size):
        self.handle, self.rank, self.size = handle, rank, size
        self.sequence = 0
        self.comm = None

    def reduce(self, tensor):
        self.sequence += 1
        dist.all_reduce(tensor, group=self.handle)
        return tensor

    def operation(self, next_operation=False):
        return Operation(self.comm, self.sequence + int(next_operation), self.rank)


class CopyToTensorGroup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, gradient):
        return ctx.group.reduce(gradient.contiguous().clone()), None


class ReduceFromTensorGroup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, partial, group):
        return group.reduce(partial.contiguous().clone())

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


class ColumnParallelLinear(nn.Module):
    def __init__(self, source, group):
        super().__init__()
        start, end = shard(source.out_features, group)
        self.weight = nn.Parameter(source.weight[start:end].detach().clone())
        self.bias = None if source.bias is None else nn.Parameter(source.bias[start:end].detach().clone())
        self.group = group

    def forward(self, tensor):
        return F.linear(CopyToTensorGroup.apply(tensor, self.group), self.weight, self.bias)


class RowParallelLinear(nn.Module):
    def __init__(self, source, group):
        super().__init__()
        start, end = shard(source.in_features, group)
        self.weight = nn.Parameter(source.weight[:, start:end].detach().clone())
        self.bias = None if source.bias is None else nn.Parameter(source.bias.detach().clone())
        self.group = group

    def forward(self, tensor):
        partial = F.linear(tensor, self.weight)
        result = ReduceFromTensorGroup.apply(partial, self.group)
        return result if self.bias is None else result + self.bias


def shard(length, group):
    if length % group.size:
        raise ValueError('tensor shard must divide the intermediate width')
    width = length // group.size
    return group.rank * width, (group.rank + 1) * width


def bind(groups, exclude=()):
    deadline = time.monotonic() + 10
    last_error = None
    while time.monotonic() < deadline:
        try:
            registrations = [row for row in local_communicators() if row[0] not in exclude]
        except OSError as exc:
            last_error = exc
            time.sleep(.05)
            continue
        matches = [[comm for comm, rank, size in registrations if (rank, size) == (g.rank, g.size)]
                   for g in groups]
        if all(len(m) == 1 for m in matches):
            for group, match in zip(groups, matches):
                group.comm = match[0]
            return
        time.sleep(.02)
    raise RuntimeError('could not bind NCCL communicator instances') from last_error


def reduce_gradients(parameters, dp):
    grads = [p.grad for p in parameters]
    if any(g is None for g in grads):
        raise RuntimeError('expected a gradient for every parameter')
    flat = torch.cat([g.reshape(-1) for g in grads])
    dp.reduce(flat).div_(dp.size)
    offset = 0
    for gradient in grads:
        size = gradient.numel()
        gradient.copy_(flat[offset:offset+size].view_as(gradient))
        offset += size


def shared_worker_snapshot():
    counts = {'ccld-probe': 0, 'ccld-writer': 0}
    run_ns = dict.fromkeys(counts, 0)
    for name in Path('/proc/self/task').glob('*/comm'):
        try:
            thread = name.read_text().strip()
        except FileNotFoundError:
            continue
        if thread in counts:
            counts[thread] += 1
            run_ns[thread] += int(name.with_name('schedstat').read_text().split()[0])
    if tuple(counts.values()) != (1, 1):
        raise RuntimeError(f'unexpected shared CCL-D worker counts: {counts}')
    return counts, run_ns


def shared_telemetry_sockets():
    expected = os.environ['NCCL_CCLD_NODE_SOCKET']
    connected = 0
    for fd in Path('/proc/self/fd').iterdir():
        try:
            if not os.readlink(fd).startswith('socket:'):
                continue
            with socket.fromfd(int(fd.name), socket.AF_UNIX, socket.SOCK_STREAM) as peer:
                connected += peer.getpeername() == expected
        except OSError:
            continue
    if connected != 1:
        raise RuntimeError(f'expected one connection to the CCL-D agent, found {connected}')
    return connected


def configured_injection(args, rank, source_op):
    if args.case in ('send-delay', 'dual', 'shared-dual') and rank == args.fault_rank:
        kind = os.environ.get('CCLD_TPDS_INJECTION_KIND', 'S2')
        if os.environ.get('CCLD_TPDS_FR_TRIAL') == 'h3':
            kind = 'H3'
        if kind not in ('H3', 'S2'):
            raise ValueError(f'unknown injection kind {kind}')
        os.environ.update(NCCL_CCLD_FAULT_KIND=kind, NCCL_CCLD_FAULT_RANK=str(rank),
                          NCCL_CCLD_FAULT_OP=str(source_op), NCCL_CCLD_FAULT_CYCLES=str(args.cycles),
                          NCCL_CCLD_FAULT_COMM_SIZE=str(args.tp_size))


def run(args):
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    local = int(os.environ['LOCAL_RANK'])
    replicas, remainder = divmod(world, args.tp_size)
    if remainder or replicas < 2 or not 0 <= args.fault_rank < args.tp_size:
        raise ValueError('requires a full TP layout and a fault rank in the first replica')
    disjoint_tp = os.environ.get('CCLD_TPDS_TP4_CASES') == '1'
    if disjoint_tp and (args.tp_size, replicas) != (4, 4):
        raise ValueError('the disjoint TP experiment requires TP4 × DP4')
    if not disjoint_tp and replicas != 2 and (args.case != 'control' or not args.perf_block or args.mode == 'wait'):
        raise ValueError('fault and registered-wait experiments require two TP replicas')
    replica, lane = divmod(rank, args.tp_size)
    source_op = 1 + args.fault_step * 2 * args.layers + args.layers
    configured_injection(args, rank, source_op)
    torch.set_num_threads(1)
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    flight_trial = os.environ.get('CCLD_TPDS_FR_TRIAL')
    backend = 'nccl' if flight_trial else 'gloo'
    timeout = timedelta(seconds=6 if flight_trial else 90)
    dist.init_process_group(backend, timeout=timeout)
    control = dist.new_group(backend='gloo', timeout=timedelta(seconds=90)) if flight_trial else None
    group_options = dict(backend='nccl', timeout=timeout) if flight_trial else dict(backend='nccl')
    groups = [dist.new_group(ranks=list(range(i * args.tp_size, (i+1) * args.tp_size)),
                             **group_options) for i in range(replicas)]
    dp_groups = [dist.new_group(ranks=list(range(i, world, args.tp_size)),
                                **group_options) for i in range(args.tp_size)]
    shared_waiter = args.case in ('shared-independent', 'shared-dual')
    tp = Group(groups[replica], lane, args.tp_size)
    dp = Group(dp_groups[lane], replica, replicas)
    aux_members, aux = [], None
    if replicas == 2 or disjoint_tp:
        aux_members = [0 if shared_waiter else args.tp_size, args.tp_size + 1]
        aux_handle = dist.new_group(ranks=aux_members, **group_options)
        if rank in aux_members:
            aux = Group(aux_handle, aux_members.index(rank), 2)
    probe = args.mode != 'disabled'
    if probe and not os.environ.get('NCCL_CCLD_NODE_SOCKET'):
        raise RuntimeError('instrumented modes require the online node agent')

    torch.manual_seed(args.seed)
    model = Decoder(256, args.width, args.heads, args.layers)
    if args.verify_dense:
        import copy
        dense = copy.deepcopy(model).to(device)
    for block in model.blocks:
        block.fc1 = ColumnParallelLinear(block.fc1, tp)
        block.fc2 = RowParallelLinear(block.fc2, tp)
    model = model.to(device)
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=1e-4)
    raw_data = args.data.read_bytes()
    corpus = torch.tensor(list(raw_data), dtype=torch.long, device=device)
    if len(corpus) < args.seq + 2:
        raise ValueError('training corpus is too short')
    shifts = torch.arange(args.seq+1, device=device)

    # Warm both collectives to establish exact per-process memberships.
    tp.reduce(torch.zeros(16, device=device))
    if probe and tp.size == dp.size:
        torch.cuda.synchronize(device)
        bind((tp,))
    dp.reduce(torch.zeros(16, device=device))
    torch.cuda.synchronize(device)
    if probe:
        if tp.comm is None:
            bind((tp, dp))
        else:
            bind((dp,), exclude=(tp.comm,))
    if aux:
        aux.reduce(torch.zeros(16, device=device))
        torch.cuda.synchronize(device)
        if probe:
            bind((aux,), exclude=(tp.comm, dp.comm))
    dist.barrier(group=control)
    libraries = mapped_nccl()
    if (len(libraries) != 1 or not Path(libraries[0]).resolve().is_relative_to(args.nccl_prefix)
            or runtime_nccl_version(libraries) != 22403):
        raise RuntimeError(f'unexpected NCCL library {libraries}')

    with (args.log_dir / f'rank-{rank}.ndjson').open('x', buffering=1) as stream:
        metric = None
        if os.environ.get('CCLD_LAYER_WORKLOAD') == 'tpdp':
            from layer_metrics import StepMetrics
            metric = StepMetrics(args.log_dir, rank, args.warmup)

        def log(event, **fields):
            print(json.dumps({'event': event, 'rank': rank, 'host': socket.gethostname(),
                              'mono_ns': time.monotonic_ns(), **fields}), file=stream)

        diagnostics = {}
        if os.environ.get('CCLD_TPDS_VERIFY_WORKERS') == '1':
            diagnostics['shared_worker_counts'], worker_start = shared_worker_snapshot()
            worker_clock = time.monotonic_ns()
        verify_socket = os.environ.get('CCLD_TPDS_VERIFY_SOCKET') == '1'
        if verify_socket:
            diagnostics['shared_telemetry_sockets'] = shared_telemetry_sockets()
        log('bindings', tp=tp.comm, dp=dp.comm, aux=aux.comm if aux else None,
            tp_rank=lane, dp_rank=replica, tp_size=tp.size, dp_size=dp.size,
            aux_rank=aux.rank if aux else None,
            source_op=source_op, data_sha256=hashlib.sha256(raw_data).hexdigest(),
            parameters=sum(p.numel() for p in parameters), library=libraries[0], pid=os.getpid(), **diagnostics)
        if flight_trial:
            reduce_tp = tp.reduce

            def traced_reduce(tensor):
                if tp.sequence + 1 == source_op:
                    log('source_enqueue', op=source_op, group=getattr(tp.handle, 'group_name', None),
                        wall_ns=time.time_ns(), torch_version=torch.__version__)
                return reduce_tp(tensor)

            tp.reduce = traced_reduce
        for step in range(args.steps):
            block = (step-args.warmup)//args.perf_block if args.perf_block and step >= args.warmup else -1
            observe = args.mode == 'wait'
            is_target = step == args.fault_step and not args.perf_block
            if is_target:
                # Align the start of the controlled experiment in every arm.
                dist.barrier(group=control)
            if args.perf_block and block >= 0 and (step-args.warmup) % args.perf_block == 0:
                dist.barrier(group=control)
            step_start = time.perf_counter_ns()
            cpu_start = time.process_time_ns()
            if metric is not None:
                metric.begin(step)
            late_aux = shared_waiter and is_target
            if late_aux and replica == 0:
                # Align the probe with an already outstanding unrelated aux
                # operation. Use the same offset in the matched negative arm.
                time.sleep(.075)
            span = len(corpus)-args.seq-1
            starts = (args.seed + (replicas * step + replica) * 173 + torch.arange(args.batch, device=device)*137) % span
            rows = corpus[starts[:, None]+shifts]
            tokens, targets = rows[:, :-1], rows[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits = model(tokens)
                loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
            if is_target:
                if tp.sequence != source_op:
                    raise RuntimeError('TP operation sequence drifted before the target')
                log('target_boundary', tp_op=tp.sequence, dp_op=dp.sequence+1)
            # Finite-loss validation requires a host reading before computing
            # and reducing gradients in both the baseline and instrumented arms.
            scope = observe_wait(tp.operation(), [dp.operation(True)]) if observe else nullcontext(False)
            with scope as recorded:
                loss_value = float(loss.item())
            if not math.isfinite(loss_value):
                raise RuntimeError('nonfinite training loss')
            if args.verify_dense and step == 0:
                with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    expected = dense(tokens)
                torch.testing.assert_close(logits.detach(), expected, atol=0.025, rtol=0.025)
                del dense
            # This small statistics collective runs only on the other TP group.
            # It creates an independently delayed communicator in the dual arm.
            if aux and not late_aux:
                if args.case in ('independent', 'dual') and is_target and rank == aux_members[0]:
                    log('independent_delay', op=aux.sequence+1, seconds=args.aux_delay)
                    time.sleep(args.aux_delay)
                aux.reduce(loss.detach().repeat(4))
            loss.backward()
            if late_aux and rank == aux_members[1]:
                # Launch after the healthy TP replica's backward collectives,
                # allowing its other ranks to enter their DP collectives.
                aux.reduce(loss.detach().repeat(4))
            if late_aux and rank == args.tp_size:
                time.sleep(.030)
            reduce_gradients(parameters, dp)
            optimizer.step()
            torch.cuda.synchronize(device)
            if late_aux and rank == aux_members[0]:
                release_ns = step_start + int(args.aux_delay * 1e9)
                remaining = (release_ns-time.perf_counter_ns())/1e9
                if remaining <= 0:
                    raise RuntimeError('training crossed the independent aux release deadline')
                log('independent_delay', op=aux.sequence+1, seconds=args.aux_delay, deadline_ns=release_ns)
                time.sleep(remaining)
                aux.reduce(loss.detach().repeat(4))
                torch.cuda.synchronize(device)
            if metric is not None:
                metric.end(step)
            log('step', step=step, block=block, wait_enabled=observe, recorded=bool(recorded),
                loss=loss_value, tp_ops=tp.sequence, dp_ops=dp.sequence, aux_ops=aux.sequence if aux else 0,
                step_ns=time.perf_counter_ns()-step_start, cpu_ns=time.process_time_ns()-cpu_start)
        if metric is not None:
            metric.write()
        if verify_socket:
            shared_telemetry_sockets()
        if 'shared_worker_counts' in diagnostics:
            _, worker_end = shared_worker_snapshot()
            log('shared_worker_runtime', duration_ns=time.monotonic_ns() - worker_clock,
                run_ns={name: worker_end[name] - worker_start[name] for name in worker_end})
        if flight_trial == 's2':
            payload = torch._C._distributed_c10d._dump_nccl_trace(True, True, False)
            (args.log_dir.parent / 'flight' / f'manual-{rank}').write_bytes(payload)
        if aux:
            dist.destroy_process_group(aux.handle)
        dist.destroy_process_group(dp.handle)
        dist.destroy_process_group(tp.handle)
        if control is not None:
            dist.destroy_process_group(control)
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('control', 'send-delay', 'dual', 'independent',
                                          'shared-dual', 'shared-independent'), required=True)
    parser.add_argument('--mode', choices=('disabled', 'probe', 'wait'), default='wait')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--log-dir', type=Path, required=True)
    parser.add_argument('--nccl-prefix', type=Path, required=True)
    parser.add_argument('--tp-size', type=int, choices=(4, 8), required=True)
    parser.add_argument('--seed', type=int, default=426)
    parser.add_argument('--steps', type=int, default=9)
    parser.add_argument('--fault-step', type=int, default=5)
    parser.add_argument('--fault-rank', type=int, default=2)
    parser.add_argument('--cycles', type=int, default=50000000)
    parser.add_argument('--aux-delay', type=float, default=1.2)
    parser.add_argument('--width', type=int, default=384)
    parser.add_argument('--heads', type=int, default=6)
    parser.add_argument('--layers', type=int, default=4)
    parser.add_argument('--seq', type=int, default=128)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--perf-block', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=8)
    parser.add_argument('--verify-dense', action='store_true')
    args = parser.parse_args()
    if args.perf_block:
        if args.case != 'control' or args.perf_block < 8:
            parser.error('performance blocks require a control and at least eight steps per block')
        args.steps = args.warmup + 4 * args.perf_block
    cycle_limit = 18_000_000_000 if os.environ.get('CCLD_TPDS_FR_TRIAL') == 'h3' else 3_000_000_000
    if (not args.perf_block and not 1 <= args.fault_step < args.steps) or not 1 <= args.cycles <= cycle_limit:
        parser.error('invalid target step or cycle count')
    run(args)
