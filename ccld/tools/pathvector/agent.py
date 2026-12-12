"""The private node-agent overlay for step-local path diagnosis."""

import asyncio
from functools import partial
from collections import Counter, defaultdict, deque
from contextlib import nullcontext, suppress
from dataclasses import asdict
import hmac
from itertools import islice
import json
import os
from pathlib import Path
import secrets
import socket
import struct
import time
from urllib.parse import quote, unquote

try:
    from .notices import NoticeJournal
    from .evidence import Board, DEFAULT_WARMUP_STEPS, MS, Registry, host_identity
    from .protocol import (COHORT_HEADER, COHORT_INFERRED, COHORT_QUERY, EXPLICIT_EDGE,
                           Finding, Incident, PeerUnreachable, Request, Site, State, UNKNOWN, WIRE,
                           cohort_reply, cohort_request, decode_cohort, domain_cohorts,
                           pack_reply, registered_ring, trace, unpack_reply)
except ImportError:
    from notices import NoticeJournal
    from evidence import Board, DEFAULT_WARMUP_STEPS, MS, Registry, host_identity
    from protocol import (COHORT_HEADER, COHORT_INFERRED, COHORT_QUERY, EXPLICIT_EDGE,
                           Finding, Incident, PeerUnreachable, Request, Site, State, UNKNOWN, WIRE,
                           cohort_reply, cohort_request, decode_cohort, domain_cohorts,
                          pack_reply, registered_ring, trace, unpack_reply)


PATH_PROTOCOL = b"CCLDPV01"
AUTH = struct.Struct("!8s32sQ")
IDLE_SECONDS = 600
REPLY_DRAIN_SECONDS = 2
POLL_SECONDS = .020
FIRST_ATTEMPT_SECONDS = .050
RETRY_ATTEMPT_SECONDS = .100
REACHABILITY_RETRY_SECONDS = .020
REACHABILITY_COOLDOWN_SECONDS = .100
ALERT_FLUSH_SECONDS = .250
MAX_BUFFERED_ALERTS = 8192
MAX_ACTIVE = 16
MAX_POLL_BACKLOG = 64
CACHE_NS = 20 * MS
RETRY_NS = 100 * MS
WEAK_RING_RETRY_NS = 25 * MS
HOST_LIMIT = 128
BOOTSTRAP_RECORDS = 65536
BOOTSTRAP_REPLAY_BATCH = 2048
ENDPOINT_REFRESH_NS = 200 * MS
STREAM_LOSS_SAMPLES = 32


def atomic_json(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    tmp.replace(path)


def append_alerts(path, rows):
    with path.open("a") as log:
        log.writelines(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)


def runtime_host(host=None):
    name = host_identity(host or os.environ.get("CCLD_PV_HOST_ID") or socket.gethostname())
    if not name:
        raise ValueError("Path-Vector requires a node hostname or logical host ID")
    return name


def node_identifier(host, node_id=None):
    if node_id is None:
        node_id = os.environ.get("CCLD_PV_NODE_ID") or os.environ.get("SLURM_NODEID") or host
    if not str(node_id).strip():
        raise ValueError("Path-Vector receipt ID cannot be empty")
    return str(node_id)


def receipt_key(host, node_id=None):
    return quote(node_identifier(host, node_id), safe="")


def enable_nodelay(writer):
    sock = writer.get_extra_info("socket")
    if sock is not None and sock.family in (socket.AF_INET, socket.AF_INET6):
        with suppress(OSError):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class Connection:
    """Reuse one job-authenticated direct connection per remote node agent."""

    def __init__(self, host, port, token, counts):
        self.host, self.port, self.token = host, port, token
        self.counts = counts
        self.reader = self.writer = None
        self.lock = asyncio.Lock()
        self.unreachable_until = 0.0

    async def close(self, *, abort=False):
        writer = self.writer
        self.reader = self.writer = None
        if writer is not None:
            if abort:
                # An unresolved batch cannot share its stream with a retry.
                writer.transport.abort()
            else:
                writer.close()
                with suppress(OSError, asyncio.TimeoutError):
                    await asyncio.wait_for(writer.wait_closed(), .1)

    async def query(self, request, timeout):
        reply, = await self.query_many((request,), timeout)
        return reply

    async def read_response(self, reader, size, mark_reachable, frame_bytes=0):
        # A valid prefix can remain buffered until a deadline. Read available
        # bytes as they arrive so the timeout cannot erase reachability evidence.
        collected = bytearray()
        while len(collected) < size:
            part = await reader.read(size - len(collected))
            if not part:
                raise asyncio.IncompleteReadError(bytes(collected), size)
            mark_reachable()
            self.counts["response_bytes"] += len(part)
            if frame_bytes:
                self.counts["replies"] += ((len(collected) + len(part)) // frame_bytes
                                           - len(collected) // frame_bytes)
            if len(part) == size:
                return part
            collected.extend(part)
        return bytes(collected)

    async def query_many(self, requests, timeout):
        requests = tuple(requests)
        if not requests:
            return ()
        payload = b"".join(request.pack() for request in requests)
        async def decode(reader, mark_reachable):
            data = await self.read_response(reader, len(payload), mark_reachable, WIRE.size)
            return tuple(unpack_reply(req, data[i:i + WIRE.size])
                         for req, i in zip(requests, range(0, len(data), WIRE.size)))

        return await self.exchange(payload, len(requests), timeout, decode, (UNKNOWN,) * len(requests))

    async def query_cohort(self, comm, op, cohort, nonce, timeout):
        async def decode(reader, mark_reachable):
            header = await self.read_response(reader, COHORT_HEADER.size, mark_reachable)
            echoed, n = COHORT_HEADER.unpack(header)
            if echoed != nonce or n not in (0, len(cohort.ranks)):
                raise ValueError("invalid cohort response header")
            self.counts["replies"] += 1
            if n == 0:
                return (UNKNOWN,) * len(cohort.ranks)
            codes = await self.read_response(reader, n, mark_reachable)
            explicit = sum((code & 7) == State.WAITING_ON and not (code & COHORT_INFERRED) for code in codes)
            edges = await self.read_response(reader, explicit * EXPLICIT_EDGE.size, mark_reachable)
            return decode_cohort(comm, op, cohort, codes, edges)

        return await self.exchange(cohort_request(comm, op, cohort, nonce), 1, timeout, decode,
                                   (UNKNOWN,) * len(cohort.ranks))

    async def exchange(self, payload, count, timeout, decode, inconclusive):
        saw_response_bytes = False

        def mark_reachable():
            nonlocal saw_response_bytes
            saw_response_bytes = True

        async def exchange():
            if self.writer is not None and (self.writer.is_closing() or self.reader.at_eof()):
                await self.close(abort=True)
            if self.writer is None:
                self.reader, self.writer = await asyncio.open_connection(self.host, self.port)
                enable_nodelay(self.writer)
                self.writer.write(AUTH.pack(PATH_PROTOCOL, self.token, 0) + payload)
                self.counts["auth_bytes"] += AUTH.size
            else:
                self.writer.write(payload)
            self.counts["requests"] += count
            self.counts["request_bytes"] += len(payload)
            await self.writer.drain()
            return await decode(self.reader, mark_reachable)

        async with self.lock:
            if time.monotonic() < self.unreachable_until:
                raise PeerUnreachable
            for attempt, cap in (("first", FIRST_ATTEMPT_SECONDS), ("retry", RETRY_ATTEMPT_SECONDS)):
                start = time.monotonic_ns()
                try:
                    return await asyncio.wait_for(exchange(), min(timeout, cap))
                except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError):
                    await self.close(abort=True)
                except ValueError:
                    await self.close(abort=True)
                    return inconclusive
                except asyncio.CancelledError:
                    await self.close(abort=True)
                    raise
                finally:
                    self.counts[f"{attempt}_attempt_count"] += 1
                    self.counts[f"{attempt}_attempt_ns"] += time.monotonic_ns() - start
                if attempt == "first":
                    self.counts["reachability_retries"] += 1
                    await asyncio.sleep(REACHABILITY_RETRY_SECONDS)
            if saw_response_bytes:
                # A partial batch establishes reachability. Mixing peer states
                # from different attempts would manufacture a complete sweep.
                self.counts["incomplete_peer_batches"] += 1
                return inconclusive
            self.counts["confirmed_unreachable"] += 1
            self.unreachable_until = time.monotonic() + REACHABILITY_COOLDOWN_SECONDS
            raise PeerUnreachable


class Agent:
    def __init__(self, node, run, token, *, host=None, node_id=None, probe_ms=30, hang_ms=1000, timeout_ms=150,
                 heartbeat_reader=None):
        if not 100 <= timeout_ms <= 200 or hang_ms <= probe_ms:
            raise ValueError("invalid path-vector timing")
        self.node = node
        self.heartbeat_reader = heartbeat_reader
        self.run_dir = run
        self.host = runtime_host(host)
        self.index = receipt_key(self.host, node_id)
        self.token = token
        self.probe_ms = probe_ms
        self.hang_ns = hang_ms * MS
        self.timeout = timeout_ms / 1000
        self.board = None
        bootstrap_records = int(os.environ.get("CCLD_PV_BOOTSTRAP_RECORDS", BOOTSTRAP_RECORDS))
        if bootstrap_records < 1:
            raise ValueError("CCLD_PV_BOOTSTRAP_RECORDS must be positive")
        self.bootstrap = deque(maxlen=bootstrap_records)
        self.endpoints = {}
        self.cohort_hosts = set()
        self.last_endpoint_refresh = None
        self.connections = {}
        self.counters = Counter()
        self.counters["bootstrap_capacity_records"] = self.bootstrap.maxlen
        self.remote_inquiries_by_step = Counter()
        self.remote_batches_by_step = Counter()
        self.max_remote_batch_ns_by_step = Counter()
        self.unclosed_peer_states = Counter()
        self.active = {}
        self.incidents = {}
        self.next_probe = {}
        self.request_id = secrets.randbits(32)
        self.budget_second = None
        self.host_query_limit = int(os.environ.get("CCLD_PV_HOST_QUERY_LIMIT", HOST_LIMIT))
        self.max_inquiry_peers = int(os.environ.get("CCLD_PV_MAX_INQUIRY_PEERS", 0))
        if self.host_query_limit < 1 or self.max_inquiry_peers < 0:
            raise ValueError("invalid Path-Vector peer limits")
        self.budget_spent = 0
        self.query_mode = os.environ.get("CCLD_PV_QUERY_MODE", "cohort")
        if self.query_mode not in ("cohort", "rank"):
            raise ValueError("CCLD_PV_QUERY_MODE must be cohort or rank")
        self.cohort_cache = {}
        # Bound simultaneous cold TCP opens separately from established probes.
        self.cohort_connect_slots = asyncio.Semaphore(16)
        self.cache = {}
        self.inflight = {}
        self.alerts = []
        self.notice_journal = NoticeJournal()
        self.loss_samples = []
        self.warmup_steps = int(os.environ.get("CCLD_PV_WARMUP_STEPS", DEFAULT_WARMUP_STEPS))
        self.flat_world = int(os.environ.get("CCLD_PV_WORLD", 0))
        self.flat_period = int(os.environ.get("CCLD_PV_PERIOD", 0))
        self.flat_first = int(os.environ.get("CCLD_PV_FIRST", 1))
        if self.flat_world and (self.flat_world < 2 or self.flat_period < 1 or self.flat_first < 1):
            raise ValueError("invalid full-world registry settings")
        self.full_world_ranks = defaultdict(set)
        self.flat_changed = False
        self.cold_hang_ms = int(os.environ.get("CCLD_PV_COLD_HANG_MS", 2000))
        # A framework may publish a new domain after its INIT reaches this worker.
        self.pending_comms = set()
        self.unregistered = deque(maxlen=BOOTSTRAP_RECORDS)
        self.next_layout_check = 0

    def publish_flat_layout(self, filename):
        if self.flat_changed:
            name = self.run_dir / f"pv-rankmap-{quote(self.host, safe='')}.json"
            atomic_json(name, {f"{comm:x}": sorted(ranks) for comm, ranks in self.full_world_ranks.items()})
            self.flat_changed = False
        ranks = defaultdict(dict)
        bad = set()
        for mark in self.run_dir.glob("pv-rankmap-*.json"):
            node = unquote(mark.stem.removeprefix("pv-rankmap-"))
            for comm, members in json.loads(mark.read_text()).items():
                for rank in members:
                    if rank in ranks[comm] and ranks[comm][rank] != node:
                        bad.add(comm)
                    ranks[comm][rank] = node
        found = [comm for comm, members in ranks.items() if comm not in bad and
                 set(members) == set(range(self.flat_world))]
        if len(found) == 1:
            comm, = found
            atomic_json(filename, dict(hosts=ranks[comm], communicators={
                comm: dict(ranks=list(range(self.flat_world)), period=self.flat_period, first=self.flat_first),
            }))

    async def registry(self):
        filename = self.run_dir / "scope-layout.json"
        if self.board is not None:
            now = time.monotonic_ns()
            if not self.pending_comms or now < self.next_layout_check:
                return
            self.next_layout_check = now + ENDPOINT_REFRESH_NS
            layout = Registry(json.loads(filename.read_text()))
            if not self.pending_comms.intersection(layout.domains):
                return
            previous = self.board.registry
            if (not previous.hosts.items() <= layout.hosts.items()
                    or not previous.domains.items() <= layout.domains.items()):
                raise ValueError("active Path-Vector registrations changed during domain addition")
            self.board.registry = layout
            self.pending_comms.difference_update(layout.domains)
            backlog, self.unregistered = self.unregistered, deque(maxlen=BOOTSTRAP_RECORDS)
            for raw in backlog:
                self.record_on_registered_board(self.board, raw)
            self.counters["layout_extensions"] += 1
            return
        if self.flat_world and not filename.is_file():
            self.publish_flat_layout(filename)
        if not filename.is_file():
            return
        layout = Registry(json.loads(filename.read_text()))
        host = layout.resolve_host(self.host)
        if host is None:
            raise ValueError(f"node {self.host!r} is absent or ambiguous in the Path-Vector registry")
        self.host = host
        board = Board(layout, host, probe_ms=self.probe_ms, warmup_steps=self.warmup_steps,
                      cold_hang_ms=self.cold_hang_ms)
        # Publish only after replay. A peer request can run between batches.
        self.counters["bootstrap_records_at_registration"] = len(self.bootstrap)
        while self.bootstrap:
            for _ in range(min(len(self.bootstrap), BOOTSTRAP_REPLAY_BATCH)):
                self.record_on_registered_board(board, self.bootstrap.popleft())
            if self.bootstrap:
                await asyncio.sleep(0)
        self.board = board
        self.counters["registry_ready_ns"] = time.monotonic_ns()

    def refresh_endpoints(self):
        values = {}
        for path in self.run_dir.glob("pv-endpoint-*.json"):
            try:
                row = json.loads(path.read_text())
                name = self.board.registry.resolve_host(row["name"]) if self.board is not None else host_identity(row["name"])
                if name is not None:
                    values[name] = (row["bind"], row["port"])
                    if row.get("cohort_protocol") == 1:
                        self.cohort_hosts.add(name)
                    else:
                        self.cohort_hosts.discard(name)
            except (OSError, ValueError, KeyError, TypeError):
                self.counters["endpoint_receipt_errors"] += 1
        self.endpoints.update(values)

    def apply_to_board(self, board, raw):
        try:
            return board.record(raw)
        except (ValueError, KeyError, IndexError, struct.error):
            self.counters["pathvector_rejected_records"] += 1

    def record_on_registered_board(self, board, raw):
        if self.apply_to_board(board, raw) is not False:
            return
        comm, = struct.unpack_from("<Q", raw, 16)
        if raw[8] == 1 and comm not in board.registry.domains:
            self.pending_comms.add(comm)
        if comm in self.pending_comms:
            if len(self.unregistered) == self.unregistered.maxlen:
                self.counters["unregistered_record_evictions"] += 1
            self.unregistered.append(raw)

    def record(self, raw):
        kind = raw[8]
        if kind == 1 and self.flat_world and self.board is None:
            rank, world = struct.unpack_from("<II", raw, 72)
            if world == self.flat_world:
                comm, = struct.unpack_from("<Q", raw, 16)
                self.full_world_ranks[comm].add(rank)
                self.flat_changed = True
        if kind == 6:
            why = raw[232:296].split(b"\0", 1)[0].decode("ascii", "replace")
            self.counters[f"drop_{why}"] += 1
        elif kind == 11:
            self.counters["rank_stream_lost"] += 1
            self.counters["rank_stream_lost_after_exit"] += int(raw[12] == 1)
            stamp, = struct.unpack_from("<Q", raw, 32)
            self.counters.setdefault("first_lost_ns", stamp)
            self.counters["last_lost_ns"] = stamp
            if len(self.loss_samples) < STREAM_LOSS_SAMPLES:
                comm, last_op = struct.unpack_from("<QQ", raw, 16)
                rank, world = struct.unpack_from("<II", raw, 72)
                self.loss_samples.append(dict(comm=comm, last_op=last_op, communicator_rank=rank,
                                              world=world, detected_ns=stamp, exited=bool(raw[12])))
        elif kind in (3, 7, 9):
            self.counters[f"records_{kind}"] += 1
            if kind == 7 and raw[12] == 3:
                self.counters["periodic_direction_records"] += 1
        # Terminal direction frames are counted but carry no live Board transition.
        if kind == 7 and raw[12] != 3:
            return
        if self.board is None:
            if len(self.bootstrap) == self.bootstrap.maxlen:
                self.counters["bootstrap_evictions"] += 1
            self.bootstrap.append(raw)
        else:
            self.record_on_registered_board(self.board, raw)

    def update_heartbeat(self, board):
        if self.heartbeat_reader is not None:
            stamp = self.heartbeat_reader()
            if stamp:
                board.last_heartbeat = stamp
        elif self.node is not None and self.node.heartbeat is not None:
            heartbeat = self.node.heartbeat
            with heartbeat.lock:
                if heartbeat.samples:
                    board.last_heartbeat = heartbeat.samples[-1].end_ns

    def local_operation(self, site, now):
        board = self.board
        if board is None:
            return "unknown", False
        self.update_heartbeat(board)
        state, progress = board.specific_operation(site)
        if state in ("active", "not_entered"):
            stamp = board.last_heartbeat
            if stamp is None or now - stamp > board.heartbeat_ns:
                self.counters["passive_admission_missing_heartbeat" if stamp is None else "passive_admission_stale_heartbeat"] += 1
                return "unknown", False
        return state, progress

    def local_view(self, ref, now, *, as_peer=False):
        board = self.board
        if board is None or board.registry.hosts.get(ref.rank) != self.host:
            return UNKNOWN
        self.update_heartbeat(board)
        return board.view(ref, now, as_peer=as_peer)

    def cohorts(self, comm):
        registry = self.board.registry
        domain = registry.domains[comm]
        entry = self.cohort_cache.get(comm)
        if entry is None or entry[0] is not registry or entry[1] is not domain:
            entry = self.cohort_cache[comm] = (registry, domain, domain_cohorts(domain, registry.hosts))
        return entry[2]

    async def serve_peer(self, reader, writer, *, refresh=None):
        # live_transport already validated the job credential.
        while True:
            data = await asyncio.wait_for(reader.readexactly(WIRE.size), IDLE_SECONDS)
            backlog = refresh() if refresh is not None else 0
            ready = self.board is not None and backlog is not None and backlog <= MAX_POLL_BACKLOG
            now = time.monotonic_ns()
            comm, op, fingerprint, count, nonce, kind, flags, hops = WIRE.unpack(data)
            if kind == COHORT_QUERY:
                views = ()
                if ready and comm in self.board.registry.domains:
                    cohort = self.cohorts(comm).get(self.host)
                    if (cohort is not None and count == len(cohort.ranks) and fingerprint == cohort.fingerprint
                            and op >= self.board.registry.domains[comm].first and not flags and hops == 1):
                        views = (self.local_view(Site(comm, op, rank), now, as_peer=True) for rank in cohort.ranks)
                writer.write(cohort_reply(nonce, views))
                self.counters["cohorts_served"] += 1
            else:
                request = Request.unpack(data)
                view = self.local_view(request.target, now, as_peer=True) if ready else UNKNOWN
                writer.write(pack_reply(request, view))
            self.counters["queries_served"] += 1
            await asyncio.wait_for(writer.drain(), REPLY_DRAIN_SECONDS)

    async def remote_many(self, refs, asker, budget, host, endpoint):
        now = time.monotonic_ns()
        second = now // (1000 * MS)
        if self.budget_second != second:
            self.budget_second = second
            self.budget_spent = 0
        limit = self.host_query_limit
        whole = False
        if self.query_mode == "cohort":
            # Every discovery sweep has one (comm, op); a traced explicit edge
            # requests one site through the legacy rank RPC on the same socket.
            cohorts = self.cohorts(refs[0].comm)
            group = cohorts[host]
            limit = max(limit, 2 * (len(cohorts) - int(self.host in cohorts)))
            whole = (host in self.cohort_hosts and len(refs) > 1 and len(refs) == len(group.ranks)
                     and all((r.comm, r.op) == (refs[0].comm, refs[0].op) for r in refs))
        available = max(0, limit - self.budget_spent)
        admitted = refs if whole and available else refs[:available]
        self.budget_spent += 1 if whole and admitted else len(admitted)
        result = dict.fromkeys(refs, UNKNOWN)
        self.counters["budget_deferred"] += len(refs) - len(admitted)
        if admitted:
            step, _ = self.board.registry.position(asker)
            self.remote_inquiries_by_step[step] += len(admitted)
            self.remote_batches_by_step[step] += 1
            self.counters["max_remote_batch_frames"] = max(self.counters["max_remote_batch_frames"], len(admitted))
            conn = self.connections.get(host)
            if conn is None:
                conn = self.connections[host] = Connection(*endpoint, self.token, self.counters)
            try:
                if whole:
                    self.request_id = (self.request_id + 1) & 0xffffffff
                    comm, op = refs[0].comm, refs[0].op
                    nonce = self.request_id
                    open_slot = self.cohort_connect_slots if conn.writer is None else nullcontext()
                    async with open_slot:
                        replies = await conn.query_cohort(comm, op, group, nonce, self.timeout)
                    result.update((Site(comm, op, rank), view) for rank, view in zip(group.ranks, replies, strict=True))
                    self.counters["cohort_queries"] += 1
                else:
                    requests = []
                    for ref in admitted:
                        self.request_id = (self.request_id + 1) & 0xffffffff
                        requests.append(Request(ref, asker.rank, self.request_id, budget))
                    result.update(zip(admitted, await conn.query_many(requests, self.timeout), strict=True))
            except PeerUnreachable:
                result.update(dict.fromkeys(admitted))
            elapsed = time.monotonic_ns() - now
            self.max_remote_batch_ns_by_step[step] = max(self.max_remote_batch_ns_by_step[step], elapsed)
        expires = time.monotonic_ns() + CACHE_NS
        self.cache.update((ref, (expires, value)) for ref, value in result.items() if value is not None)
        return result

    def forget_batch(self, task, refs):
        for ref in refs:
            if self.inflight.get(ref) is task:
                del self.inflight[ref]

    async def lookup_many(self, refs, asker, budget):
        now = time.monotonic_ns()
        result = {}
        by_host = defaultdict(list)
        pending = defaultdict(list)
        for ref in refs:
            host = self.board.registry.hosts[ref.rank]
            if host == self.host:
                self.counters["local_lookups"] += 1
                result[ref] = self.local_view(ref, now, as_peer=True)
                continue
            found = self.cache.get(ref)
            if found and now < found[0]:
                self.counters["cache_hits"] += 1
                result[ref] = found[1]
                continue
            task = self.inflight.get(ref)
            if task is not None:
                self.counters["shared_queries"] += 1
                pending[task].append(ref)
                continue
            endpoint = self.endpoints.get(host)
            if endpoint is None:
                if self.last_endpoint_refresh is None or now - self.last_endpoint_refresh >= ENDPOINT_REFRESH_NS:
                    self.last_endpoint_refresh = now
                    self.refresh_endpoints()
                endpoint = self.endpoints.get(host)
            if endpoint is None:
                result[ref] = UNKNOWN
            else:
                by_host[host].append(ref)
        for host, members in by_host.items():
            task = asyncio.create_task(self.remote_many(members, asker, budget, host, self.endpoints[host]))
            for ref in members:
                self.inflight[ref] = task
            pending[task].extend(members)
            task.add_done_callback(lambda finished, refs=members: self.forget_batch(finished, refs))
        for task, members in pending.items():
            replies = await asyncio.shield(task)
            result.update((ref, replies[ref]) for ref in members)
        return result

    async def lookup(self, ref, asker, budget):
        reply = (await self.lookup_many((ref,), asker, budget))[ref]
        if reply is None:
            raise PeerUnreachable
        return reply

    async def inquire_peers(self, origin, origin_view, peers):
        board = self.board
        late = []
        peers = tuple(peers)
        self.counters["peer_inquiries"] += len(peers)
        replies = await self.lookup_many(peers, origin, 1)
        for peer in peers:
            reply = replies[peer]
            if reply is None:
                return Finding("L2-Dead", (origin, peer), root=peer), late
            if reply.state == State.L1_LATE:
                late.append(peer)
            elif reply.state == State.L2_FREEZE:
                return Finding("L2-Freeze", (origin, peer), root=peer), late
            elif reply.state == State.WAITING_ON and not reply.inferred:
                # The registry locates the peer. Evidence for the path begins at
                # that peer's reported dependency, which may be in another domain.
                finding = await trace(peer, reply.upstream, self.lookup, board.registry.permits,
                                      entered=reply.entered)
                if finding is not None:
                    return finding, late
        if late:
            if any(v.state == State.UNKNOWN and not v.entered for v in replies.values()):
                self.counters["incomplete_late_sweeps"] += 1
                return None, late
            return Finding("L1-Late", (origin, late[0]), root=late[0]), late
        if origin_view.inferred:
            finding = registered_ring(origin, origin_view.upstream, replies,
                                      board.registry.domains[origin.comm].ranks)
            if finding is None:
                self.unclosed_peer_states.update(reply.state.name for reply in replies.values())
            return finding, late
        return None, late

    async def diagnose(self, group, origin, progress):
        board = self.board
        learned = board.threshold(origin)
        limit = learned if learned is not None else board.cold_hang_ns
        now = time.monotonic_ns()
        view = self.local_view(origin, now)
        finding = None
        late = []
        if view.state == State.L2_FREEZE:
            finding = Finding("L2-Freeze", (origin,), root=origin)
        elif view.state == State.WAITING_ON and not view.inferred:
            finding = await trace(origin, view.upstream, self.lookup, board.registry.permits,
                                  entered=view.entered)
        elif view.inferred or (view.state == State.UNKNOWN and view.entered):
            peers = islice(board.registry.peers(origin), self.max_inquiry_peers or None)
            finding, late = await self.inquire_peers(origin, view, peers)
        now = time.monotonic_ns()
        current = board.active.get(origin)
        if (current is None or now - progress < limit or board.probe_since(origin, current) != progress
                or not board.is_probe_eligible(origin, current, now)):
            self.incidents.pop(group, None)
            self.next_probe.pop(group, None)
            return
        previous = self.incidents.get(group)
        if previous is None or previous[:2] != (origin, progress):
            previous = self.incidents[group] = (origin, progress, Incident())
        incident = previous[2]
        hang_age = limit + self.hang_ns
        severity = incident.observe(finding, now - progress, hang_age, late)
        if learned is None and severity is not None:
            # The first actionable finding already crossed the static hang deadline.
            incident.severity = severity = "Hang"
        weak_ring = finding is not None and finding.basis == "registered_active_ring"
        local_ring = weak_ring and all(board.registry.hosts[rank] == self.host
                                       for rank in board.registry.domains[origin.comm].ranks)
        if severity is not None and local_ring:
            self.counters["local_ring_suppressed"] += 1
        elif severity is not None:
            self.counters[f"alarm_{severity.lower()}"] += 1
            step, slot = board.registry.position(origin)
            hosts = board.registry.hosts
            row = dict(asdict(finding), tier=finding.kind, node=self.host, severity=severity,
                       step=step, slot=slot, origin=asdict(origin),
                       root_host=hosts[finding.root.rank] if finding.root else None,
                       late_peers=[asdict(site) for site in late],
                       edge_hosts=[hosts[site.rank] for site in finding.edge] if finding.edge else None,
                       detected_ns=now, stalled_ns=progress,
                       detection_ms=(now - progress) / MS, probe_limit_ms=limit / MS,
                       threshold_source="learned" if learned is not None else "cold_static")
            if len(self.alerts) < MAX_BUFFERED_ALERTS:
                self.alerts.append(row)
            else:
                self.counters["alert_queue_overflow"] += 1
            if os.getenv('CCLD_TRACE_TRIGGER'):
                from ccld.tools.trace_agent import notify
                notify('observer')
            notice = self.notice_journal.publish(row)
            scope = notice["scope"]
            watch = scope in {"collective_stall", "wait_edge", "observed_wait_cycle"}
            if scope == "observed_late_ranks":
                comm, op, ranks = notice["target"]
                watch = ((comm, op) == (origin.comm, origin.op) and origin.rank not in ranks
                         and ranks and set(ranks).issubset(board.registry.domains[comm].ranks))
            if watch:
                # The board belongs to this worker. Arm the reporter while its operation is active.
                board.completion_watches.setdefault(origin, partial(self.notice_journal.complete, notice))
        if weak_ring and incident.severity != "Hang":
            self.next_probe[group] = now + WEAK_RING_RETRY_NS
        elif weak_ring:
            self.next_probe[group] = now + (RETRY_NS if local_ring else max(RETRY_NS, self.hang_ns))
        elif incident.severity == "Hang":
            self.next_probe[group] = 2**63 - 1
        elif incident.severity == "Slow":
            self.next_probe[group] = max(now + RETRY_NS, progress + hang_age)
        else:
            self.next_probe[group] = now + RETRY_NS

    def poll(self, now):
        candidates = self.board.candidates(now)
        for group, task in list(self.active.items()):
            if task.done():
                task.result()
                del self.active[group]
        for group in self.next_probe.keys() - candidates.keys():
            if group not in self.active:
                self.next_probe.pop(group, None)
                self.incidents.pop(group, None)
        self.cache = {ref: value for ref, value in self.cache.items() if now < value[0]}
        for group, (origin, state) in sorted(
                candidates.items(), key=lambda item: self.board.probe_since(*item[1])):
            if len(self.active) >= MAX_ACTIVE:
                break
            if group in self.active:
                continue
            start = self.board.probe_since(origin, state)
            previous = self.incidents.get(group)
            if previous is not None and previous[:2] != (origin, start):
                self.incidents.pop(group, None)
                self.next_probe.pop(group, None)
            if self.next_probe.get(group, 0) <= now:
                self.active[group] = asyncio.create_task(self.diagnose(group, origin, start))

    async def write_alerts(self, stop, path):
        await asyncio.to_thread(path.write_text, "")
        while True:
            try:
                await asyncio.wait_for(stop.wait(), ALERT_FLUSH_SECONDS)
            except asyncio.TimeoutError:
                pass
            if self.alerts:
                rows, self.alerts = self.alerts, []
                await asyncio.to_thread(append_alerts, path, rows)
            if stop.is_set() and not self.alerts:
                return

    async def monitor(self, stop, bind, port, *, catch_up, final_drain, shutdown_stats):
        from ..numeric_tcp import resolve_tcp

        index = self.index
        # The allocation fixes the peer addresses. Publish a numeric address while
        # keeping the hostname separately for registry and authentication.
        override = os.environ.get("CCLD_PV_ADVERTISE_HOST")
        address = resolve_tcp(override, port)[0][4][0] if override else bind
        atomic_json(self.run_dir / f"pv-endpoint-{index}.json",
                    dict(name=self.host, bind=address, port=port, worker_pid=os.getpid(), cohort_protocol=1))
        writer_stop = asyncio.Event()
        writer = asyncio.create_task(self.write_alerts(writer_stop, self.run_dir / f"pv-alerts-{index}.jsonl"))
        self.counters["max_poll_backlog"] = 0
        self.counters.setdefault("bootstrap_evictions", 0)
        try:
            while not stop.is_set():
                if writer.done():
                    writer.result()
                backlog = await catch_up()
                if stop.is_set():
                    break
                if self.board is None or self.pending_comms:
                    await self.registry()
                    if self.board is not None:
                        backlog = await catch_up()
                if not stop.is_set() and self.board is not None and backlog <= MAX_POLL_BACKLOG:
                    self.counters["max_poll_backlog"] = max(self.counters["max_poll_backlog"], backlog)
                    self.poll(time.monotonic_ns())
                try:
                    await asyncio.wait_for(stop.wait(), POLL_SECONDS)
                except asyncio.TimeoutError:
                    pass
        finally:
            stop.set()
            final_drain()
            await self.registry()
            tasks = set(self.active.values()) | set(self.inflight.values())
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for conn in self.connections.values():
                await conn.close()
            writer_stop.set()
            try:
                await writer
            finally:
                stats = dict(self.counters, remote_inquiries_by_step=self.remote_inquiries_by_step,
                             remote_batches_by_step=self.remote_batches_by_step,
                             max_remote_batch_ns_by_step=self.max_remote_batch_ns_by_step,
                             unclosed_peer_states=self.unclosed_peer_states)
                if self.board is not None:
                    stats["dwell_audit"] = self.board.dwell_audit
                if self.loss_samples:
                    stats["rank_stream_loss_samples"] = self.loss_samples
                stats.update(shutdown_stats())
                atomic_json(self.run_dir / f"pv-stats-{index}.json", stats)


def accepts_auth(header, token):
    protocol, supplied, reserved = AUTH.unpack(header)
    return protocol == PATH_PROTOCOL and reserved == 0 and hmac.compare_digest(supplied, token)
