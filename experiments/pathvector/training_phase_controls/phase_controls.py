"""Trainer-only interventions for a real DP gradient bucket. No control labels go to the observer."""
import ctypes as ct
import json
import socket
import threading
import time


class Controls:
    def __init__(self, run, rank, dp, config, *, audit_peers=False):
        self.run, self.rank = run, rank
        self.cases = {case["step"]: (case["kind"], case.get("bucket", config["bucket"]),
                                    case.get("duration_ms", config["duration_ms"]) * 1_000_000)
                      for case in config["cases"] if case["source"] == rank}
        if audit_peers:
            import torch.distributed as dist
            members = dist.get_process_group_ranks(dp.handle)
            self.cases.update({case["step"]: ("peer", case.get("bucket", config["bucket"]),
                                             case.get("duration_ms", config["duration_ms"]) * 1_000_000)
                               for case in config["cases"]
                               if case["source"] != rank and case["source"] in members})
        self.thread = None
        self.current = None
        self.original = dp.reduce
        if not self.cases:
            return
        import torch.distributed as dist
        self.members = dist.get_process_group_ranks(dp.handle)
        self.local = dp.rank
        self.lib = ct.CDLL(None)
        self.lib.phaseArm.argtypes = (ct.c_int, ct.c_uint64)
        self.lib.phaseArm.restype = None
        self.lib.phaseIdentity.argtypes = (ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_int))
        self.lib.phaseIdentity.restype = None
        self.lib.phaseDelayInput.argtypes = (ct.c_void_p,)
        if self.lib.phaseInit() != 0:
            raise RuntimeError("could not allocate the trainer-only control witness")
        self.dp = dp

    def start_step(self, step):
        if self.current is not None:
            self.flush()
        if not self.cases:
            return
        self.step = step
        if step in self.cases:
            self.start_seq = self.dp.sequence
            self.dp.reduce = self.reduce
        else:
            self.dp.reduce = self.original

    def read_flags(self, row):
        last = time.monotonic_ns()
        self.monitor_ready.set()
        deadline = last + 8_000_000_000
        while last < deadline:
            flag = self.lib.phaseRead()
            now = time.monotonic_ns()
            if flag >= 1 and "onset_ns" not in row:
                row["onset_ns"] = [last, now]
            if flag == 2:
                row["end_ns"] = [last, now]
                return
            last = now
            time.sleep(.0005)

    def reduce(self, tensor):
        kind, bucket, duration = self.cases[self.step]
        if self.dp.sequence - self.start_seq + 1 != bucket:
            return self.original(tensor)
        import torch
        row = self.current = dict(kind=kind, step=self.step, bucket=bucket, source=self.rank,
                                  members=self.members, local=self.local, host=socket.gethostname().split(".")[0])
        self.lib.phaseArm({"host": 1, "input": 2, "pre_send": 3, "post_send": 4, "peer": 5}[kind], duration)
        if kind == "host":
            start = time.monotonic_ns()
            row["onset_ns"] = [start, start]
            time.sleep(duration / 1e9)
            end = time.monotonic_ns()
            row["end_ns"] = [end, end]
        elif kind != "peer":
            self.monitor_ready = threading.Event()
            self.thread = threading.Thread(target=self.read_flags, args=(row,))
            self.thread.start()
            self.monitor_ready.wait()
            if kind == "input" and self.lib.phaseDelayInput(torch.cuda.current_stream().cuda_stream):
                raise RuntimeError("failed to launch the input dependency delay")
        row["call_ns"] = time.monotonic_ns()
        value = self.original(tensor)
        row["return_ns"] = time.monotonic_ns()
        comm, op, local = ct.c_uint64(), ct.c_uint64(), ct.c_int()
        self.lib.phaseIdentity(ct.byref(comm), ct.byref(op), ct.byref(local))
        row.update(comm=comm.value, op=op.value, actual_local=local.value)
        return value

    def flush(self):
        if self.thread:
            self.thread.join()
            self.thread = None
        if self.current is not None:
            prefix = "phase-peer" if self.current["kind"] == "peer" else "phase-truth"
            with (self.run/f"{prefix}-{self.rank}.jsonl").open("a") as out:
                out.write(json.dumps(self.current) + "\n")
            self.current = None
