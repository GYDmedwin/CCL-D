"""Optional public-call boundary for registered Dense groups.

All ranks use the same wrapper. The sampler sees only an immutable API argument
summary, a monotonic timestamp and a process-local serial. No application step,
training plan or model state is involved.
"""

from functools import wraps
from contextlib import contextmanager
import sys
import ctypes
import json
import os
from pathlib import Path
import threading
import time


class CallScope:
    def __init__(self, path, rank, groups, interval=0.025):
        self.rank, self.groups, self.interval = rank, groups, interval
        self.batch_gen = 0
        self.batch = None
        self.batch_lock = threading.Lock()
        self.c10d = None
        self.aliases = []
        self.pending = {}
        self.events = {}
        self.probe = os.getenv("DENSE_DP_PRE_EVENT") == "1"
        self.serial = self.bucket = 0
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.tp_index = self.last_width = self.repeats = 0
        self.poll_pp = self.queue = None
        self.ticket = self.batch_ticket = None
        self.lifetime = os.getenv("DENSE_DP_LIFETIME") == "1"
        self.cross = os.environ.get("CCLD_HANDOFF_KEEP_COLLECTIVE_WAIT") == "1"
        if self.cross:
            try:
                self.poll_pp = ctypes.CDLL(None).ccldPassivePendingPp
                self.poll_pp.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
                self.poll_pp.restype = ctypes.c_int
                self.queue = ctypes.CDLL(None).ccldPassiveLastQueue
                self.queue.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
                self.queue.restype = ctypes.c_int
            except AttributeError:
                self.poll_pp = None
        if self.lifetime and self.queue is not None:
            try:
                lib = ctypes.CDLL(None)
                begin, end = lib.ccldPassiveBeginDpReceipt, lib.ccldPassiveEndDpReceipt
                begin.argtypes, begin.restype = [], None
                end.argtypes, end.restype = [ctypes.POINTER(ctypes.c_uint64)], ctypes.c_int
                self.ticket = (begin, end)
                if os.getenv("DENSE_DP_MULTI") == "1":
                    finish = lib.ccldPassiveEndDpBatch
                    finish.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint]
                    finish.restype = ctypes.c_int
                    self.batch_ticket = finish
            except AttributeError:
                pass  # The observer records unavailability, never implies activity.
        self.cp_slot=None
        if os.getenv('DENSE_CP_LONG_ONLY')=='1' and os.getenv('DENSE_CP_CALLS')=='1':
            from ccld.analyzer.cp_admission import LongScope
            self.cp_slot=LongScope(rank)
        self.fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        self.worker = threading.Thread(target=self.sample, daemon=True)
        self.worker.start()

    def close(self):
        for module, original, hook in self.aliases:
            if getattr(module, "_coalescing_manager", None) is hook:
                module._coalescing_manager = original
        self.stop.set()
        self.wake.set()
        self.worker.join()
        os.close(self.fd)
        if self.cp_slot:
            print('scope-audit',self.rank,*self.cp_slot.counters,flush=True)

    def sample(self):
        sent = None
        published = set()
        delay = self.interval
        while True:
            self.wake.wait(delay)
            self.wake.clear()
            closing = self.stop.is_set()
            delay = self.interval
            if self.cp_slot:self.cp_slot.poll()
            if self.poll_pp:
                value = (ctypes.c_uint64 * 4)()
                if self.poll_pp(value) and time.monotonic_ns() - value[3] >= 120_000_000:
                    self.write(
                        dict(
                            pp_sync=True,
                            key=[f"{value[0]:016x}", value[1], value[2]],
                            since=value[3],
                            sampled_ns=time.monotonic_ns(),
                        )
                    )
            for number, event in tuple(self.events.items()):
                token, start, end, count, bucket, receipt = event[:6]
                # Queue identity is known at enqueue. A downstream input
                # fence can remain pending precisely because this queue stalls.
                if receipt and number not in published:
                    self.write(
                        dict(
                            queue_issued=True,
                            axis="tp",
                            serial=number,
                            queue=receipt,
                            started_ns=start,
                            returned_ns=end,
                            count=count,
                        )
                    )
                    published.add(number)
                try:
                    ready = token.query()
                except RuntimeError:
                    ready = False
                if ready:
                    self.write(
                        dict(
                            pre_ready=True,
                            axis="tp" if bucket < 0 else "dp",
                            serial=number,
                            queue=receipt,
                            started_ns=start,
                            returned_ns=end,
                            count=count,
                            bucket=bucket,
                            ready_ns=time.monotonic_ns(),
                            **(event[6] if len(event) == 7 else {}),
                        )
                    )
                # Bound fast queries to the short DP submission window. A real
                # stall falls back to the ordinary sampler cadence.
                age = time.monotonic_ns() - end
                if not ready and bucket > 0 and age < 35_000_000:
                    delay = min(delay, 0.003)
                if ready or age > 5_000_000_000:
                    self.events.pop(number, None)
                    published.discard(number)
            state = tuple(self.pending.values())
            current = state[0] if len(state) == 1 and not closing else None
            now = time.monotonic_ns()
            if sent and (not current or current[0] != sent):
                self.write(dict(active=False, serial=sent, sampled_ns=now))
                sent = None
            if current and now - current[1] >= 120_000_000:
                serial, start, axis, entries = current
                if axis != "pp":
                    entries = [("allreduce", -1, entries)]
                self.write(
                    dict(
                        active=True,
                        serial=serial,
                        started_ns=start,
                        sampled_ns=now,
                        axis=axis,
                        entries=entries,
                    )
                )
                sent = serial
            if closing:
                return

    def write(self, fields):
        data = json.dumps(dict(fields, global_rank=self.rank), separators=(",", ":")).encode() + b"\n"
        if len(data) <= 2048:
            os.write(self.fd, data)

    def _batch_matches_queue(self, batch):
        # Check the actual c10d queue. Direct aliases or an unsupported
        # collective may have appended an item unseen by our public wrapper.
        items = batch["items"]
        if batch["invalid"] or not 0 < len(items) <= 16:
            return False
        try:
            ops = self.c10d._world.pg_coalesce_state[batch["group"]]
            return len(ops) == len(items) and all(
                op.op is self.c10d.all_reduce and id(op.tensor) == item[4]
                and op.redop == ops[0].redop for op, item in zip(ops, items)
            )
        except (AttributeError, KeyError, TypeError, IndexError, RuntimeError):
            return False

    def _native_tail(self):
        # A thread-local receipt is meaningful only across this exact dispatch.
        if self.queue is None:
            return None
        q = (ctypes.c_uint64 * 5)()
        if not self.queue(q) or not q[1] or not q[4]:
            return None
        return [f"{q[0]:016x}", *q[1:]]

    @contextmanager
    def _watch_batch(self, manager, group):
        with self.batch_lock:
            self.batch_gen += 1
            batch = dict(group=group, owner=threading.get_ident(), gen=self.batch_gen,
                         items=[], invalid=self.batch is not None)
            if self.batch is not None:
                self.batch["invalid"] = True
            else:
                self.batch = batch
        complete = False
        pending = None
        native = None
        armed = False
        stamp = stamps = None
        try:
            with manager as value:
                yield value
                # The underlying __exit__ dispatches allreduce_coalesced.
                # Keep the old API interval as an independent audit field.
                if self._batch_matches_queue(batch):
                    items = batch["items"]
                    previous = self._native_tail() if len(items) == 1 else None
                    start = time.monotonic_ns()
                    if len(items) == 1:
                        self.serial += 1
                        pending = self.serial
                        self.pending[pending] = (pending, start, "dp", items[0][2])
                        if self.ticket:
                            self.ticket[0]()
                            armed = True
                    elif getattr(self, "batch_ticket", None):
                        self.ticket[0]()
                        armed = True
                    complete = True
            if complete:
                end = time.monotonic_ns()
                if len(items) == 1:
                    if armed:
                        fields = (ctypes.c_uint64 * 8)()
                        captured = self.ticket[1](fields)
                        armed = False
                        if captured:
                            stamp = list(fields[5:])
                            after = [f"{fields[0]:016x}", *fields[1:5]]
                        else:
                            after = self._native_tail()
                    else:
                        after = self._native_tail()
                    if after and (not previous or after[:3] != previous[:3]):
                        native = after
                elif armed:
                    fields = (ctypes.c_uint64 * (8 * len(items)))()
                    captured = self.batch_ticket(fields, len(items))
                    armed = False
                    if captured:
                        stamps = [fields[j:j+8] for j in range(0, len(fields), 8)]
        except BaseException:
            complete = False
            raise
        finally:
            if armed:
                self.ticket[1](None)
            if pending is not None:
                self.pending.pop(pending, None)
            with self.batch_lock:
                if self.batch is batch:
                    self.batch = None
                if complete and not batch["invalid"] and len(self.events) + len(items) <= 16:
                    for i, (k, bucket, count, token, _, dtype, begin, returned) in enumerate(items):
                        meta = dict(coalesced=True, batch_gen=batch["gen"], batch_index=i,
                                    batch_size=len(items), dtype_name=dtype,
                                    enqueue_started_ns=begin, enqueue_returned_ns=returned)
                        if stamps:
                            values = stamps[i]
                            meta["dp_native"] = [f"{values[0]:016x}", *values[1:5]]
                            meta["dp_ticket"] = values[5:]
                        if native:
                            meta["dp_native"] = native
                            if stamp:
                                meta["dp_ticket"] = stamp
                        self.events[k] = (token, start, end, count, bucket, None, meta)
                    self.wake.set()

    def hook_manager(self, dist):
        self.c10d = getattr(dist, "distributed_c10d", None)
        modules = [dist, self.c10d]
        originals = [getattr(m, "_coalescing_manager", None) for m in modules]
        modules.extend(m for name, m in tuple(sys.modules.items())
                       if name.startswith("megatron.") and m is not None)
        hooks = {}
        def wrap_manager(original):
            @wraps(original)
            def wrapped(*args, **kw):
                group = args[0] if args else kw.get("group")
                manager = original(*args, **kw)
                if group is None or group is not self.groups.get("dp") or not self.probe:
                    return manager
                return self._watch_batch(manager, group)
            return wrapped
        for module in modules:
            if module is None:
                continue
            current = vars(module).get("_coalescing_manager")
            if current is None or not any(current is original for original in originals):
                continue
            if current not in hooks:
                hooks[current] = wrap_manager(current)
            module._coalescing_manager = hooks[current]
            self.aliases.append((module, current, hooks[current]))

    def wrap(self, function, pp):
        @wraps(function)
        def wrapped(*args, **kw):
            group = self.groups
            if not group:
                return function(*args, **kw)
            # A regular positional TP submission needs no event or PP
            # expansion. Keep the public-call interval visible to the sampler.
            if (not pp and len(args) == 4 and not kw and args[2] is not None
                    and args[2] is group.get("tp") and self.repeats >= 3
                    and self.tp_index + 1 != self.last_width):
                self.tp_index += 1
                self.serial += 1
                k = self.serial
                count = args[0].numel()
                self.pending[k] = (k, time.monotonic_ns(), "tp", count)
                try:
                    return function(*args)
                finally:
                    self.pending.pop(k, None)
            try:
                if pp:
                    ops = args[0] if args else kw["p2p_op_list"]
                    if not isinstance(ops, (list, tuple)) or not 0 < len(ops) <= 8:
                        raise ValueError("unsupported batch")
                    entries = []
                    for op in ops:
                        if op.group is not group.get("pp") or op.op.__name__ not in ("isend", "irecv"):
                            break
                        entries.append((op.op.__name__[1:], int(op.peer), op.tensor.numel()))
                    axis = "pp" if len(entries) == len(ops) else None
                else:
                    pg = args[2] if len(args) > 2 else kw.get("group")
                    axis = (
                        "tp"
                        if pg is not None and pg is group.get("tp")
                        else "dp" if pg is not None and pg is group.get("dp") else None
                    )
                    tensor = args[0] if args else kw["tensor"]
                    count = tensor.numel() if axis else 0
                    entries = count
            except (AttributeError, TypeError, KeyError, ValueError, IndexError):
                axis = None
            if not axis:
                return function(*args, **kw)
            self.serial += 1
            k = self.serial
            token = None
            is_dp = axis == "dp" and count > 1_000_000
            batch = self.batch if axis == "dp" else None
            if batch is not None and (not is_dp or batch["owner"] != threading.get_ident()
                                      or batch["group"] is not pg or len(batch["items"]) >= 16):
                batch["invalid"] = True
            if axis == "tp":
                self.tp_index += 1
            is_tail = self.cross and axis == "tp" and self.repeats >= 3 and self.tp_index == self.last_width
            if is_dp:
                self.repeats = self.repeats + 1 if self.tp_index == self.last_width else 1
                self.last_width, self.tp_index = self.tp_index, 0
                self.bucket += 1
            if self.probe and (is_dp or is_tail):
                bucket = self.bucket if is_dp else -(self.bucket + 1)
                try:
                    if len(self.events) >= 16:
                        raise RuntimeError("input probe capacity")
                    import torch

                    token = torch.cuda.Event(enable_timing=False)
                    current = torch.cuda.current_stream()
                    token.record(current)
                except RuntimeError:
                    token = None
            began = time.monotonic_ns()
            self.pending[k] = (k, began, axis, entries)
            try:
                result = function(*args, **kw)
            except BaseException:
                if batch is not None:
                    batch["invalid"] = True
                raise
            finally:
                self.pending.pop(k, None)
            if batch is not None:
                if token is None:
                    batch["invalid"] = True
                elif not batch["invalid"]:
                    batch["items"].append((k, bucket, count, token, id(tensor),
                                          str(tensor.dtype), began, time.monotonic_ns()))
                return result
            if token is not None:
                # An unhooked manager must not silently take the direct path.
                if is_dp and pg in getattr(getattr(self.c10d, "_world", None), "pg_coalesce_state", {}):
                    return result
                end = time.monotonic_ns()
                receipt = None
                if is_tail and self.queue:
                    q = (ctypes.c_uint64 * 5)()
                    if self.queue(q):
                        receipt = [f"{q[0]:016x}", *q[1:]]
                self.events[k] = (token, began, end, count, bucket, receipt)
                if is_dp:
                    self.wake.set()
            return result

        return wrapped


def install(dist, groups, rank):
    if os.getenv("DENSE_CALL_SCOPE") != "1":
        return None
    root = Path(os.environ["NCCL_CCLD_NODE_SOCKET"]).parent
    watcher = CallScope(root / "calls.jsonl", rank, groups)
    watcher.hook_manager(dist)
    dist.all_reduce = watcher.wrap(dist.all_reduce, False)
    dist.batch_isend_irecv = watcher.wrap(dist.batch_isend_irecv, True)
    return watcher
