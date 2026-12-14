"""Bind PyTorch submissions to native operation IDs without editing the application."""
import atexit
import ctypes
from datetime import timedelta
from functools import partial, wraps, update_wrapper
import json
import os
import socket
import threading
import time
from weakref import ref

from .wait_observation import LIMIT, SOCKET_TIMEOUT, wait_socket


class CoalescedSubmission:
    """Scope the context exit where c10d actually launches deferred collectives."""
    def __init__(self, manager, submit, asynchronous, manager_type):
        self.manager = manager
        self.contents = None
        self.manager_type = manager_type
        self.exit = submit(manager.__exit__, known_async=asynchronous, eager=True,
                           work_result=self.completed_work)

    def __enter__(self):
        self.contents = self.manager.__enter__()
        return self.contents

    def __exit__(self, exc_type, exc, traceback):
        try:
            return self.exit(exc_type, exc, traceback)
        finally:
            self.contents = None

    def completed_work(self, result):
        if type(self.contents) is self.manager_type:
            return self.contents.works
        return result


class EdgeChannel:
    """Open a private connection on the first observed edge and reuse it."""
    def __init__(self):
        self.socket = None
        self.stream = None

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        if self.socket is not None:
            self.socket.close()
            self.socket = None

    def publish(self, body):
        if self.socket is None:
            location = os.environ.get("NCCL_CCLD_NODE_SOCKET")
            if not location:
                raise OSError("node telemetry socket is unset")
            self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.socket.settimeout(SOCKET_TIMEOUT)
            self.socket.connect(wait_socket(location))
            self.stream = self.socket.makefile("rb")
        wire = json.dumps(body, separators=(",", ":")).encode() + b"\n"
        if len(wire) > LIMIT:
            raise ValueError("native edge request is too large")
        self.socket.sendall(wire)
        response = json.loads(self.stream.readline(LIMIT))
        if response.get("ok") is not True:
            raise ValueError("native edge was rejected")


class Operation(ctypes.Structure):
    _fields_ = [("comm", ctypes.c_uint64), ("op", ctypes.c_uint64), ("rank", ctypes.c_int)]

    def fields(self):
        return [f"{self.comm:016x}", self.op, self.rank]


class Edge(ctypes.Structure):
    _fields_ = [("producer", Operation), ("consumer", Operation),
                ("began", ctypes.c_uint64), ("observed", ctypes.c_uint64),
                ("host", ctypes.c_uint64)]

    def message(self):
        return dict(command="native_edge", producer=self.producer.fields(),
                    consumer=self.consumer.fields(), began=self.began,
                    observed=self.observed, host=bool(self.host))


def bind(library, name, result, *arguments):
    function = getattr(library, name)
    function.argtypes = arguments
    function.restype = result
    return function


def limit(table, capacity):
    if len(table) > capacity:
        for identity in tuple(table)[:capacity // 4]:
            table.pop(identity, None)


class WorkEntry:
    __slots__ = ("reference", "key", "waited", "host_done")

    def __init__(self, work, key):
        self.reference = ref(work)
        self.key = key if type(key) is tuple else (key.comm, key.op, key.rank)
        self.waited = False
        self.host_done = False


class GroupState:
    __slots__ = ("identity", "outstanding", "promoted", "inflight")

    def __init__(self, identity):
        self.identity = ref(identity)
        self.inflight = set()
        self.outstanding = None
        self.promoted = False

    def pending(self, works):
        if self.outstanding is not None:
            identity, entry = self.outstanding
            if not entry.waited and works.get(identity) is entry and entry.reference() is not None:
                return entry.reference
        return None


class Runtime:
    def __init__(self, library, host_waits, tls_library=None):
        self.armed_only = os.environ.get("CCLD_HANDOFF_ARMED_ONLY") == "1"
        tls = tls_library if tls_library is not None else library
        self.begin = bind(tls, "ccldPassiveBeginSubmission", None)
        if self.armed_only:
            begin_scoped = bind(tls, "ccldPassiveBeginSubmissionWithShadow", ctypes.c_uint64,
                                ctypes.c_int)
            self.begin = partial(begin_scoped, 1)
            self.begin_capture_only = partial(begin_scoped, 0)
        self.end = bind(tls, "ccldPassiveEndSubmission", ctypes.c_int, ctypes.POINTER(Operation))
        self.work_waited = bind(library, "ccldPassiveWorkWaited", None, ctypes.c_uint64,
                                ctypes.c_uint64, ctypes.c_int, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_int)
        if host_waits:
            self.wait_edges = bind(library, "ccldPassiveWaitEdges", ctypes.c_size_t,
                                   ctypes.POINTER(Edge), ctypes.c_size_t)
            self.close_relay = bind(library, "ccldPassiveCloseWaitRelay", None)
        try:
            self.begin_work_wait = bind(library, "ccldPassiveBeginWorkWait", None)
            self.end_work_wait = bind(library, "ccldPassiveEndWorkWait", ctypes.c_int,
                                      ctypes.POINTER(ctypes.c_size_t))
        except AttributeError:
            self.begin_work_wait = self.end_work_wait = None
        self.finish_timed_wait = None
        if host_waits and os.environ.get("CCLD_HANDOFF_FAST_PATH") == "1":
            try:
                self.begin_timed_wait = bind(tls, "ccldPassiveBeginTimedWorkWait", ctypes.c_uint64)
                self.report_timed_fallback = bind(library, "ccldPassiveReportTimedWorkWaitFallback", None,
                                                  ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_size_t,
                                                  ctypes.c_uint64, ctypes.c_uint64)
                self.finish_timed_wait = bind(library, "ccldPassiveFinishTimedWorkWait", ctypes.c_uint64,
                                              ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int,
                                              ctypes.c_uint64, ctypes.c_int)
            except AttributeError:
                pass
        self.native_fast = None
        if self.finish_timed_wait is not None and os.environ.get("CCLD_HANDOFF_NATIVE_PYTHON") == "1":
            try:
                from . import _native_fast
            except ImportError:
                pass
            else:
                if hasattr(_native_fast, "WorkRecord"):
                    self.native_fast = _native_fast
        self.host_waits = host_waits
        self.adaptive = self.armed_only and os.environ.get("CCLD_HANDOFF_ADAPTIVE") == "1"
        self.async_scope = self.armed_only or os.environ.get("CCLD_HANDOFF_ASYNC_SCOPE") == "1"
        self.blocking_wait = os.environ.get("TORCH_NCCL_BLOCKING_WAIT") == "1"
        self.work = {}
        self.groups = {}
        self.submission = threading.local()
        self.default_group = None
        self.coalesced_type = None

    def sweep_expired(self, table, field, threshold_name, minimum):
        if len(table) <= getattr(self, threshold_name, minimum):
            return
        # The capacity is a cleanup trigger. Even a previously waited Work
        # may be consumed again on a different stream.
        forget = getattr(self.native_fast, "forget_expired", None)
        for identity, entry in tuple(table.items()):
            if getattr(entry, field)() is not None:
                continue
            if forget is not None:
                forget(table, identity, entry)
            elif table.get(identity) is entry:
                table.pop(identity, None)
        setattr(self, threshold_name, max(minimum, len(table) + len(table) // 2))

    def group_state(self, group):
        if group is None and self.default_group is not None:
            try:
                group = self.default_group()
            except (RuntimeError, ValueError):
                return None
        if group is None:
            return None
        identity = id(group)
        state = self.groups.get(identity)
        if state is not None and state.identity() is group:
            return state
        try:
            factory = getattr(self.native_fast, "group_state", None)
            state = factory(group, GroupState.pending) if factory else GroupState(group)
        except TypeError:
            return None
        # A dead reference proves that this id's prior group is unrelated.
        # setdefault converges simultaneous first registrations of a live group.
        previous = self.groups.get(identity)
        if previous is not None and previous.identity() is not group:
            self.groups.pop(identity, None)
        state = self.groups.setdefault(identity, state)
        if self.finish_timed_wait is not None:
            self.sweep_expired(self.groups, "identity", "_group_cleanup_at", 64)
        else:
            limit(self.groups, 64)
        return state

    def remember_work(self, work, key, group, prior):
        identity = id(work)
        try:
            entry = key if self.native_fast and type(key) is self.native_fast.WorkRecord else WorkEntry(work, key)
        except TypeError:
            return
        existing = self.work.get(identity)
        if existing is not None:
            if existing.reference() is work:
                # An alias reused for a different submission has no exact key.
                if existing.key != entry.key:
                    self.work.pop(identity, None)
                return
            self.work.pop(identity, None)
        if self.work.setdefault(identity, entry) is not entry:
            return
        if self.finish_timed_wait is not None:
            self.sweep_expired(self.work, "reference", "_work_cleanup_at", 128)
        else:
            limit(self.work, 128)
        if group is not None and not group.promoted:
            prior = prior if prior is not None else group.pending(self.work)
            if prior is not None and prior() is not work:
                group.promoted = True
                group.outstanding = None
            else:
                group.outstanding = (identity, entry)

    def operation_buffer(self):
        key = getattr(self.submission, "key", None)
        if key is None:
            key = self.submission.key = Operation()
            self.submission.key_pointer = ctypes.byref(key)
        return key

    def collective(self, original, *, async_position=None, group_position=None, known_async=None,
                   capture_only=False, eager=False, work_result=None, native_scope=False):
        begin_arm = self.begin
        begin_capture = self.begin_capture_only if self.armed_only else begin_arm
        end = self.end
        state = self.submission
        works = self.work
        adaptive = self.adaptive and not eager and not capture_only
        lookup_work = self.host_waits or adaptive
        async_scope = self.async_scope
        native_call = self.native_fast.scope_call if self.native_fast and native_scope and adaptive else None

        @wraps(original)
        def wrapped(*args, **kwargs):
            if async_scope:
                asynchronous = known_async
                if asynchronous is None:
                    positional = args[async_position] if async_position is not None and len(args) > async_position else False
                    asynchronous = kwargs.get("async_op", positional)
                if not asynchronous:
                    return original(*args, **kwargs)
            if getattr(state, "active", False):
                return original(*args, **kwargs)
            group = prior = work = key = None
            begin = begin_capture if capture_only else begin_arm
            if adaptive:
                positional = args[group_position] if group_position is not None and len(args) > group_position else None
                group = self.group_state(kwargs.get("group", positional))
            if group is not None:
                token = object()
                group.inflight.add(token)
            try:
                if adaptive:
                    if group is not None and not group.promoted:
                        prior = group.pending(works)
                    if group is None or not (group.promoted or prior is not None or len(group.inflight) > 1):
                        begin = begin_capture
                state.active = True
                if native_call is not None:
                    try:
                        result, work, identity = native_call(original, args, kwargs, begin is begin_arm,
                                                       self.work_type, self.deferred_work, True)
                    finally:
                        state.active = False
                    if identity is not None:
                        self.remember_work(work, identity, group, prior)
                    return result
                begun = False
                try:
                    begin()
                    begun = True
                    result = original(*args, **kwargs)
                    if lookup_work:
                        work = result if work_result is None else work_result(result)
                        if issubclass(type(work), (list, tuple)):
                            work = work[0] if len(work) == 1 else None
                        # c10d can return an IllegalWork marker inside a deferred
                        # context. Attribute access on it raises before launch.
                        work_class = type(work)
                        if work_class is not self.deferred_work and issubclass(work_class, self.work_type):
                            key = self.operation_buffer()
                finally:
                    try:
                        valid = begun and end(state.key_pointer if key is not None else None)
                    finally:
                        state.active = False
                if valid and key is not None:
                    self.remember_work(work, key, group, prior)
                return result
            finally:
                if group is not None:
                    group.inflight.remove(token)
        if native_call is not None and hasattr(self.native_fast, "serial_call"):
            entry = partial(self.native_fast.serial_call, original, wrapped, self.work, self.groups,
                            self.submission, self.work_type, self.deferred_work, self.remember_work)
            return update_wrapper(entry, original)
        return wrapped

    def wait(self, original, current_stream):
        if self.finish_timed_wait is not None:
            return self.fast_wait(original, current_stream)
        works = self.work
        begin = self.begin_work_wait
        end = self.end_work_wait
        report = self.work_waited
        state = self.submission

        @wraps(original)
        def wrapped(work, *args, **kwargs):
            identity = id(work)
            entry = works.get(identity)
            if entry is None or entry.reference() is not work:
                return original(work, *args, **kwargs)
            if not self.host_waits:
                result = original(work, *args, **kwargs)
                if result is not False:
                    works.pop(identity, None)
                return result
            timeout = kwargs.get("timeout", args[0] if args else None)
            blocking = self.blocking_wait or isinstance(timeout, timedelta) and timeout >= timedelta(0)
            observed = time.monotonic_ns()
            captured = False
            if not blocking and begin is not None:
                stream = getattr(state, "wait_stream", None)
                if stream is None:
                    stream = state.wait_stream = ctypes.c_size_t()
                begin()
                try:
                    result = original(work, *args, **kwargs)
                finally:
                    captured = bool(end(ctypes.byref(stream)))
            else:
                result = original(work, *args, **kwargs)
            finished = None
            if result is not False:
                finished = works.pop(identity, None) if self.adaptive else works.get(identity)
            if finished is entry:
                try:
                    handle = 0 if blocking else stream.value if captured else current_stream().cuda_stream
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    # Passive evidence cannot change the Work.wait() outcome.
                    return result
                report(*entry.key, handle, observed, blocking)
            return result
        return wrapped

    def fast_wait(self, original, current_stream):
        works = self.work
        begin = self.begin_timed_wait
        finish = self.finish_timed_wait
        report = self.work_waited
        report_fallback = self.report_timed_fallback
        always_blocking = self.blocking_wait
        nonnegative = timedelta(0)
        native_wait = self.native_fast.wait_default if self.native_fast and not always_blocking else None

        def native_fallback(comm, op, rank, observed, generation):
            try:
                handle = current_stream().cuda_stream
            except (AttributeError, RuntimeError, TypeError, ValueError):
                return
            report_fallback(comm, op, rank, handle, observed, generation)

        @wraps(original)
        def wrapped(work, *args, **kwargs):
            if native_wait is not None and not args and not kwargs:
                return native_wait(original, works, native_fallback, work)
            identity = id(work)
            entry = works.get(identity)
            if entry is None or entry.reference() is not work:
                return original(work, *args, **kwargs)
            timeout = kwargs.get("timeout", args[0] if args else None)
            if always_blocking or isinstance(timeout, timedelta) and timeout >= nonnegative:
                if entry.host_done:
                    return original(work, *args, **kwargs)
                observed = time.monotonic_ns()
                result = original(work, *args, **kwargs)
                if result is not False and works.get(identity) is entry:
                    entry.waited = True
                    entry.host_done = True
                    report(*entry.key, 0, observed, True)
                return result
            observed = begin()
            succeeded = False
            try:
                result = original(work, *args, **kwargs)
                succeeded = result is not False and works.get(identity) is entry
                if succeeded:
                    # Future waits on this exact Work can target other streams.
                    # Promotion only counts Works before their first successful wait.
                    entry.waited = True
            finally:
                generation = finish(*entry.key, observed, succeeded)
            if generation:
                try:
                    handle = current_stream().cuda_stream
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    return result
                report_fallback(*entry.key, handle, observed, generation)
            return result
        if native_wait is not None and hasattr(self.native_fast, "vector_wait"):
            entry = partial(self.native_fast.vector_wait, wrapped, original, works, native_fallback)
            return self.native_fast.as_method(update_wrapper(entry, original))
        return wrapped

    def relay(self):
        edges = (Edge * 32)()
        channel = EdgeChannel()
        try:
            while True:
                count = self.wait_edges(edges, len(edges))
                if not count:
                    return
                for edge in edges[:count]:
                    for _ in range(2):
                        try:
                            channel.publish(edge.message())
                            break
                        except OSError:
                            channel.close()
                        except ValueError:
                            # The group can arrive on its rank stream just after the edge.
                            channel.close()
        finally:
            channel.close()

    def shutdown(self, thread):
        self.close_relay()
        thread.join(timeout=.25)

    def coalescing(self, original):
        @wraps(original)
        def wrapped(*args, **kwargs):
            asynchronous = kwargs.get("async_ops", args[2] if len(args) > 2 else False)
            return CoalescedSubmission(original(*args, **kwargs), self.collective, asynchronous,
                                       self.coalesced_type)
        return wrapped

    def start(self, dist, cuda):
        native = dist.distributed_c10d
        self.work_type = dist.Work
        self.deferred_work = getattr(native, "_IllegalWork", None)
        self.default_group = getattr(native, "_get_default_group", None)
        self.coalesced_type = getattr(native, "_CoalescingManager", None)
        if self.host_waits or self.adaptive:
            try:
                dist.Work.wait = self.wait(dist.Work.wait, cuda.current_stream)
            except (AttributeError, TypeError):
                # Without a lifecycle hook, treating native completion lag as
                # outstanding user Work would promote ordinary TP collectives.
                self.adaptive = False
        manager = getattr(native, "_coalescing_manager", None)
        if manager is not None:
            wrapped_manager = self.coalescing(manager)
            if getattr(dist, "_coalescing_manager", None) is manager:
                dist._coalescing_manager = wrapped_manager
            native._coalescing_manager = wrapped_manager
        async_positions = {"all_reduce": 3, "broadcast": 3, "reduce": 4, "all_gather": 3,
                           "all_gather_into_tensor": 3, "_all_gather_base": 3, "reduce_scatter": 4,
                           "reduce_scatter_tensor": 4, "_reduce_scatter_base": 4, "all_to_all_single": 5}
        p2p = ("send", "recv", "isend", "irecv", "batch_isend_irecv")
        for name in (*async_positions, *p2p):
            function = getattr(native, name, None)
            if function is None:
                continue
            # Legacy mode anchors P2P on the communication stream. Scoped
            # mode keeps the Work identity for waits without recording shadows.
            capture_only = self.armed_only and name in p2p
            if capture_only and (name in ("send", "recv") or not self.host_waits):
                continue
            wrapped = self.collective(function, async_position=async_positions.get(name),
                                      group_position=async_positions[name] - 1 if name in async_positions else None,
                                      known_async=True if name in p2p else None,
                                      capture_only=capture_only, native_scope=name == "all_reduce")
            if getattr(dist, name, None) is function:
                setattr(dist, name, wrapped)
            setattr(native, name, wrapped)
        if self.native_fast is not None:
            atexit.register(self.write_native_receipt)
        if self.host_waits:
            thread = threading.Thread(target=self.relay, name="ccld-wait-relay", daemon=True)
            thread.start()
            atexit.register(self.shutdown, thread)


    def write_native_receipt(self):
        folder = os.environ.get("CCLD_HANDOFF_STATS_DIR")
        rank = os.environ.get("RANK")
        if folder and rank and rank.isdecimal():
            path = os.path.join(folder, f"rank-{rank}-{os.getpid()}.native-python.json")
            with open(path, "x") as receipt:
                json.dump({**self.native_fast.counts(), **self.native_fast.vector_counts()}, receipt)


_runtime = None


def install():
    global _runtime
    if _runtime is not None:
        return
    try:
        library = ctypes.CDLL(None)
        # Only pure TLS scopes hold the GIL. Wait evidence and relay APIs can lock.
        tls = ctypes.PyDLL(None) if os.environ.get("CCLD_HANDOFF_FAST_PATH") == "1" else None
        runtime = Runtime(library, os.environ.get("CCLD_HANDOFF_TRANSPARENT_WAITS") == "1", tls)
    except (AttributeError, OSError):
        return
    import torch
    import torch.distributed as dist

    runtime.start(dist, torch.cuda)
    _runtime = runtime
