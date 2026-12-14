"""Inject bounded delays through an external wrapper around the unchanged GPT trainer."""

from functools import wraps
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time

import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu

from placement import armed_placement, ranked_groups, tag


def ns():
    return time.monotonic_ns()


def frequency():
    """Calibrate the test delay on the actual rank device."""
    observed = []
    for _ in range(3):
        before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        before.record()
        torch.cuda._sleep(20_000_000)
        after.record()
        after.synchronize()
        observed.append(20_000_000 / before.elapsed_time(after))
    return statistics.median(observed)


def gpu_interval(before, after, row, writer):
    first_active = last_pending = first_ready = None
    deadline = ns() + 12_000_000_000
    while ns() < deadline:
        start = ns()
        if before.query() and first_active is None:
            first_active = ns()
        if after.query():
            first_ready = ns()
            break
        last_pending = start
        time.sleep(.01)
    writer(dict(row, device_first_active_ns=first_active, last_pending_ns=last_pending,
                first_ready_ns=first_ready))


def main(model, run):
    rank = int(os.environ["RANK"])
    spec = importlib.util.spec_from_file_location("dense_model", model)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    cases = json.loads((run / "truth" / "plans.json").read_text())
    own = {r["step"]: r for r in cases if r["rank"] == rank}
    threads, injected = [], set()
    step = -1
    tail=[]
    scratch=None
    ordinal = {}
    groups = {}
    membership = {}
    # Public non-interleaved schedule with P2P batches issued by the same
    # thread. No fault plan, step ID or microbatch ID enters this evidence.
    from ccld.analyzer.pipeline_tail import PipelineTail
    forward_tail=PipelineTail(rank)
    rate = None
    reduce = dist.all_reduce
    batch = dist.batch_isend_irecv
    initialize = mpu.initialize_model_parallel
    schedule_factory = trainer.get_forward_backward_func

    with (run / "truth" / f"rank-{rank}.jsonl").open("x", buffering=1) as sink:
        lock = threading.Lock()

        def record(value):
            with lock:
                print(json.dumps(value, separators=(",", ":")), file=sink, flush=True)

        @wraps(initialize)
        def init(*args, **kwargs):
            nonlocal rate, scratch
            placement = armed_placement()
            if placement == "cross":
                kwargs["order"] = ("tp-cp-ep-pp-dp" if os.getenv("DENSE_DP_PLACEMENT") == "inter"
                                   else "tp-cp-ep-dp-pp")
            result = initialize(*args, **kwargs)
            groups.update(tp=mpu.get_tensor_model_parallel_group(),
                          dp=mpu.get_data_parallel_group(with_context_parallel=True),
                          pp=mpu.get_pipeline_model_parallel_group())
            cp_size=int(os.getenv("DENSE_CP","1"))
            if cp_size>1:
                cp=mpu.get_context_parallel_group()
                if dist.get_world_size(group=cp)!=cp_size:
                    raise ValueError("CP registration disagrees with the model")
                groups["cp"]=cp
                if "dp_only" in ranked_groups(placement):
                    groups["dp_only"]=mpu.get_data_parallel_group(with_context_parallel=False)
            for axis, group in groups.items():
                members = dist.get_process_group_ranks(group)
                membership[axis] = members
                assert tuple(members) in ranked_groups(placement)[axis]
                count = tag(axis, members)
                marker_tensor = torch.ones(count, device="cuda", dtype=torch.float32)
                reduce(marker_tensor, group=group)
                torch.cuda.synchronize()
                if marker_tensor[0].item() != len(members):
                    raise RuntimeError("communicator registration collective is incorrect")
            if any(r["kind"] == "compute" for r in own.values()):
                x=torch.zeros((3072,3072),device="cuda",dtype=torch.bfloat16)
                scratch=(x,torch.empty_like(x))
                torch.mm(x,x,out=scratch[1])
                torch.cuda.synchronize()
            if any(r["kind"] == "gpu" for r in own.values()):
                rate = frequency()
            return result

        @wraps(schedule_factory)
        def schedule(*args, **kwargs):
            original = schedule_factory(*args, **kwargs)

            @wraps(original)
            def forward_backward(*inner, **named):
                nonlocal step
                ordinal.clear()
                step += 1
                record({"event": "step", "step": step, "ns": ns()})
                forward_tail.begin(original,membership['pp'])
                try:
                    value = original(*inner, **named)
                finally:
                    forward_tail.end()
                if step<4:
                    record(dict(event='tail',step=step,rank=rank,observed=tail[-1:] if tail else [],
                                totals=ordinal.get("tp"),pp=[(str(k),v) for k,v in ordinal.items() if isinstance(k,tuple)]))
                case = own.get(step)
                if case is not None and step not in injected:
                    raise RuntimeError(f"target collective missing on rank {rank}, step {step}")
                return value
            return forward_backward

        @wraps(reduce)
        def all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
            if step < 0 or not groups:
                return reduce(tensor, op, group, async_op)
            case = own.get(step)
            if group is groups["tp"]:
                axis = "tp"
            elif tensor.numel() > 1_000_000 and tensor.dtype == torch.float32 and group is not None:
                axis = "dp" if dist.get_process_group_ranks(group) == membership["dp"] else None
            else:
                axis = None
            if axis is not None:
                ordinal[axis] = ordinal.get(axis, 0) + 1
            if axis=="dp" and ordinal[axis]==1:
                tail.append(ordinal.get("tp",0))
            target=case.get("ordinal") if case else None
            if target==-1 and len(tail)>=3 and len(set(tail[-3:]))==1:
                target=tail[-1]
            if not case or axis != case["axis"] or ordinal.get(axis) != target or step in injected:
                return reduce(tensor, op, group, async_op)
            injected.add(step)
            row = dict(event="fault", **case, count=tensor.numel(), started_ns=ns())
            row.update(local_ordinal=target,async_op=async_op)
            if case["kind"] == "host":
                time.sleep(case["delay_ms"] / 1000)
                row["recovery_ns"] = ns()
            else:
                start, end = torch.cuda.Event(), torch.cuda.Event()
                start.record()
                remaining = int(rate * case["delay_ms"])
                while remaining:
                    cycles = min(remaining, 320_000_000)
                    torch.cuda._sleep(cycles)
                    remaining -= cycles
                end.record()
            row["call_begin_ns"] = ns()
            result = reduce(tensor, op, group, async_op)
            row["call_end_ns"] = ns()
            record(row)
            if case["kind"] == "gpu":
                thread = threading.Thread(target=gpu_interval,
                                          args=(start, end, dict(row, event="device"), record))
                threads.append(thread)
                thread.start()
            return result

        @wraps(batch)
        def batch_p2p(ops):
            if step < 0 or any(x.group is not groups.get("pp") for x in ops):
                return batch(ops)
            endpoints = []
            for operation in ops:
                direction = "send" if operation.op.__name__ == "isend" else "recv"
                peer = operation.peer
                slot = (direction, peer)
                ordinal[slot] = ordinal.get(slot, 0) + 1
                endpoints.append(dict(direction=direction, peer=peer, ordinal=ordinal[slot],
                                      count=operation.tensor.numel()))
            forward_tail.submitted(endpoints)
            case = own.get(step)
            delayed = None
            if case and case["axis"] == "pp" and step not in injected:
                targets = [row for row in endpoints
                           if row["direction"] == case["direction"] and row["ordinal"] == case["ordinal"]
                           and ("peer" not in case or row["peer"] == case["peer"])]
                if targets:
                    injected.add(step)
                    delayed = dict(event="fault", **case, **{
                        key: value for key, value in targets[0].items() if key not in case
                    }, started_ns=ns())
                    time.sleep(case["delay_ms"] / 1000)
                    delayed["recovery_ns"] = ns()
            before = ns()
            value = batch(ops)
            after = ns()
            record(dict(event="pp_call", step=step, rank=rank, endpoints=endpoints,
                        call_begin_ns=before, call_end_ns=after, requests=len(value)))
            if delayed is not None:
                record(dict(delayed, call_begin_ns=before, call_end_ns=after))
            return value

        mpu.initialize_model_parallel = init
        trainer.get_forward_backward_func = schedule
        dist.all_reduce = all_reduce
        dist.batch_isend_irecv = batch_p2p
        from ccld.analyzer.cp_admission import cp_forward
        gather=dist.all_gather_into_tensor
        scatter=dist.reduce_scatter_tensor
        cp_seq=1
        trial_serial=0

        @wraps(gather)
        def gather_kv(output_tensor,input_tensor,group=None,async_op=False):
            nonlocal cp_seq,trial_serial
            if group is None or group is not groups.get("cp"):
                return gather(output_tensor,input_tensor,group=group,async_op=async_op)
            cp_seq+=1
            trial_serial+=1
            ordinal["cp"]=ordinal.get("cp",0)+1
            expected=cp_seq
            assert input_tensor.dtype==torch.bfloat16
            def call():
                case=own.get(step)
                if case and case["axis"]=="cp" and ordinal["cp"]==case["ordinal"] and step not in injected:
                    injected.add(step)
                    st=ns()
                    time.sleep(case["delay_ms"]/1000)
                    recovery=ns()
                    value=gather(output_tensor,input_tensor,group=group,async_op=async_op)
                    record(dict(event='fault',**case,started_ns=st,recovery_ns=recovery,call_begin_ns=recovery,
                                call_end_ns=ns(),count=input_tensor.numel(),native_ordinal=expected))
                    return value
                return gather(output_tensor,input_tensor,group=group,async_op=async_op)
            if not cp_calls:
                return call()
            if watcher and watcher.cp_slot:
                return watcher.cp_slot.invoke(call,trial_serial,expected,input_tensor.numel(),
                                              membership['cp'],forward_tail.next_send())
            with cp_forward(rank,membership['cp'],trial_serial,'AllGather',expected,input_tensor.numel(),'ncclBfloat16'):
                return call()

        @wraps(scatter)
        def scatter_kv(output,input,op=dist.ReduceOp.SUM,group=None,async_op=False):
            nonlocal cp_seq
            if group is not None and group is groups.get('cp'):cp_seq+=1
            return scatter(output,input,op=op,group=group,async_op=async_op)

        cp_calls=os.getenv('DENSE_CP_CALLS')=='1'
        dist.all_gather_into_tensor=gather_kv
        dist.reduce_scatter_tensor=scatter_kv

        from call_scope import install
        watcher = install(dist, groups, rank)
        inner_reduce=dist.all_reduce
        @wraps(inner_reduce)
        def before_api(tensor,op=dist.ReduceOp.SUM,group=None,async_op=False):
            case=own.get(step)
            if case and case['axis']=='dp' and group is groups.get('dp') and step not in injected:
                # Negative control only. Finish prior work, allow the passive
                # completion poll to drain, and verify the order independently.
                torch.cuda.synchronize()
                time.sleep(.020)
            if case and case['axis']=='gemm' and group is groups.get('dp') and step not in injected:
                injected.add(step)
                start=ns()
                loops=0
                while ns()-start < case['delay_ms']*1000000:
                    for _ in range(16):
                        torch.mm(scratch[0],scratch[0],out=scratch[1])
                    torch.cuda.current_stream().synchronize()
                    loops+=16
                record(dict(event='fault',**case,started_ns=start,recovery_ns=ns(),loops=loops))
            return inner_reduce(tensor,op,group,async_op)
        dist.all_reduce=before_api
        try:
            trainer.main()
        finally:
            if watcher: watcher.close()
            for thread in threads:
                thread.join()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
