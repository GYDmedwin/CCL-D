"""Process complete rolling domains in parallel, with a single durable reader cursor.

The rolling wire format deliberately excludes type 9 cross-domain edges.
Never fan out a stream of transparent wait observations. Each owner sees all
ranks, nodes and ordinals of its communicator in the serial reader's order.
"""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_EXCEPTION
from collections import Counter
import multiprocessing
import os
import time

from rolling import HEAD, require, unpack
import wide_decode


def workers_for(nodes):
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    auto = min(8, 2 * nodes, max(1, cpus // 4)) if nodes > 1 else 1
    count = int(os.environ.get("CCLD_WATCH_WORKERS", auto))
    require(1 <= count <= 32, "CCLD_WATCH_WORKERS must be between 1 and 32")
    return count


def attach_clocks(engine, bindings):
    """Keep the analyzer's standard behavior for archives without observations."""
    if any(b is not None for b in bindings):
        from rolling_clock import History
        engine.clocks = History(bindings)
        return engine.clocks
    return None


def credits(engine):
    """Inclusive high ordinal safe before taking the next pressure reading.

    Each *distinct* ordinal from next_op through the high watermark can
    add at most one item across pending and completed_by_time. Repeated
    snapshots and multiple ranks do not multiply this bound. Draining a
    prefix can only free space. Require strict slack below reader_pressure.
    """
    result = {}
    for comm, state in engine.comms.items():
        room = state.MAX_PENDING // 2 - len(state.pending) - len(state.completed_by_time)
        if not state.gap and room <= 0:
            result[-1] = 0
        if not state.gap and room > 0:
            result[int(comm, 16)] = state.next_op + room - 2
    return result


class _Progress:
    """Report only actual completed input work. This is never a durable ACK."""
    def __init__(self, pipe):
        self.pipe = pipe
        self.last = time.monotonic()
        self.count = 0

    def __call__(self, count):
        self.count += count
        now = time.monotonic()
        if count and now - self.last >= 1.0:
            self.pipe.send(("progress", self.count))
            self.last = now


def _owner(pipe, cfg, nodes, floors, anchors, bindings=(), lanes=(), send=None):
    from ccld.analyzer.live import LiveAnalysis, Endpoint
    from follow import consume_ordered, reader_pressure, replay_frontiers

    rows = []
    engine = LiveAnalysis(cfg, rows.append)
    engine.rolling_pairs = True
    history = attach_clocks(engine, bindings)
    decoders = [Endpoint("rolling", i).decoder for i in range(nodes)]
    excluded = set()
    # One decoder lane per owner. Decompression releases the GIL and can
    # overlap the previous block without pickling expanded channel records.
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ccld-decode")
    try:
        while True:
            work = pipe.recv()
            if work is None:
                return
            blocks, lost, partial, exhausted, finish, deltas, *extra = work
            token, job = extra if extra else (0, None)
            if history is not None:
                history.extend(deltas)
            gaps = {}
            for comm in lost:
                excluded.add(comm)
                state = engine.comms.pop(comm, None)
                gaps[comm] = state.next_op if state else None
            start = time.monotonic_ns()
            progress = _Progress(pipe)
            assisted = replayed = 0
            if job and job[0] == 'expand':
                wide_decode.expand(send, token, job[1], floors, progress)
                total = 0
            elif job:
                require(not excluded and job[0] == 'merge', 'Invalid decode assistance')
                total, assisted, replayed = wide_decode.merge(
                    engine, decoders, blocks, floors, anchors, lanes, token, job[1], progress)
            else:
                total = consume_ordered(engine, decoders, blocks, floors, anchors, excluded, executor, progress)
            evaluated = time.monotonic_ns()
            engine.evaluate(allow_partial_hang=partial)
            done = time.monotonic_ns()
            if finish:
                for decoder in decoders:
                    decoder.finish()
                engine.exchanges.close()
                for state in engine.comms.values():
                    state.mark_gap(state.next_op, "unclosed or partially registered communicator")
            pressure = reader_pressure(engine, nodes, exhausted)
            # A partial wait or a V2 fragment may precede creation of
            # the communicator. Never move the remainder to another decoder.
            # Keep active ownership and the earliest ordinal required
            # after a restart together in one bounded membership map.
            live = replay_frontiers(engine, decoders)
            for comm in engine.comms:
                live.setdefault(comm, None)

            pipe.send((None, rows, total, engine.events, engine.completed, gaps, pressure,
                       bool(engine.gaps or (finish and engine.comms)),
                       history.status() if history is not None else None,
                       (evaluated - start, done - evaluated, live), credits(engine), assisted, replayed))
            rows.clear()
    except EOFError:
        pass
    except Exception as exc:
        pipe.send((f"{type(exc).__name__}: {exc}",))
    finally:
        executor.shutdown(wait=True)
        pipe.close()
        if send is not None:
            send.close()
        for lane in lanes:
            lane.close()


def exchange(pipe, request, activity, index):
    # The transfer itself remains subject to the silence deadline. Each
    # owner has one serial lane; another worker cannot extend its lease.
    pipe.send(request)
    last = 0
    while True:
        reply = pipe.recv()
        if len(reply) != 2 or reply[0] != "progress":
            break
        require(type(reply[1]) is int and reply[1] > last, "Invalid worker progress")
        last = reply[1]
        activity[index] = time.monotonic()
    if reply[0]:
        raise ValueError(reply[0])
    activity[index] = time.monotonic()
    return reply


def collect_replies(jobs, links, deadline, activity=None, timeout=0.):
    # With high fan-in, a single cut can take longer than the silence
    # budget. Track each lane independently, including queued transfers.
    pending = dict(zip(jobs, range(len(jobs))))
    while pending:
        def expires(i):
            return max(deadline, activity[i] + timeout) if activity is not None else deadline
        until = min(expires(i) for i in pending.values())
        done, _ = wait(pending, timeout=max(0., until - time.monotonic()),
                       return_when=FIRST_EXCEPTION)
        for job in done:
            job.result()
            del pending[job]
        now = time.monotonic()
        silent = [str(links[i][1].pid) for job, i in pending.items()
                  if now >= expires(i) and not job.done()]
        if silent:
            raise TimeoutError(f"Analysis workers {', '.join(silent)} did not finish transfer and analysis")
    return [job.result() for job in jobs]


class Placement:
    """Assign new domains from the current cut, with no access to future data.

    Balance distinct membership layouts separately, so simultaneously opened
    node-local domains cannot accidentally pin all wide rings to one CPU.
    Existing domains stay on their original owner through retirement.
    """
    def __init__(self, count):
        self.count = count
        self.owner = {}
        self.group = {}
        self.quarantine = set()
        self.recent = [0.0] * count
        self.records = [0] * count
        self.ingest_ns = [0] * count
        self.evaluate_ns = [0] * count
        self.cuts = 0
        self.max_busy = self.skew = 0

    def route(self, batches, lost):
        size, members, world, parsed, counts = Counter(), {}, {}, [], Counter()
        for i, (_, _, metadata, blocks, _, _) in enumerate(batches):
            tagged = []
            for row in metadata:
                raw, = unpack(row[1])
                h = HEAD.unpack_from(raw)
                c = h[3]
                tagged.append((c, row))
                size[c] += len(row[1])
                if row[0] == 1:
                    counts[c] += 1
                    world[c] = h[7]
                    members.setdefault(c, set()).add(i)
            parsed.append(tagged)
            for key, _, body in blocks:
                c = int(key.partition('/')[0], 16)
                size[c] += len(body)
                members.setdefault(c, set()).add(i)
        for comm in lost:
            size.setdefault(int(comm, 16), 0)
            self.quarantine.add(int(comm, 16))

        # Largest new inputs first. Use current compressed bytes for the
        # present cut and measured owner time as a tie breaker across cuts.
        load = [0] * self.count
        for c, amount in size.items():
            if c in self.owner:
                load[self.owner[c]] += amount
        strata = Counter((self.group[c], idx) for c,idx in self.owner.items())
        extent = Counter(self.owner.values())
        for c in sorted(size.keys() - self.owner.keys(), key=lambda c: (-size[c], c)):
            # A multi-node domain can open over several cuts. The number
            # of nodes visible *so far* is not its eventual membership.
            # Distinguish a proven node-local group from all others.
            group = (world.get(c, 0), len(members.get(c, ())) == 1
                     and counts[c] == world.get(c, -1))
            idx = min(range(self.count), key=lambda j: (
                strata[group,j], extent[j], load[j], self.recent[j], j))
            self.owner[c] = idx
            self.group[c] = group
            strata[group,idx] += 1
            extent[idx] += 1
            load[idx] += size[c]
        return parsed

    def observe(self, replies, engine, retire=True):
        self.cuts += 1
        active = set()
        frontiers = {}
        for i, reply in enumerate(replies):
            self.records[i] += reply[2]
            if len(reply) > 9:
                ingest, evaluate, live = reply[9]
                self.ingest_ns[i] += ingest
                self.evaluate_ns[i] += evaluate
                self.recent[i] = (self.recent[i] + ingest + evaluate) / 2
                active.update(int(c.partition('/')[0], 16) for c in live)
                if isinstance(live, dict):
                    frontiers.update((c, n) for c, n in live.items() if n is not None)
        engine.replay_frontiers = frontiers
        cpu = [r[9][0]+r[9][1] for r in replies if len(r) > 9]
        if cpu:
            critical = max(cpu)
            self.max_busy += critical
            self.skew += critical - sum(cpu) / len(cpu)
        # Pin exclusions as well. Their decoders must keep rejecting data
        # for quarantined domains even after a later cut has no lost entry.
        for c in (list(self.owner) if retire else ()):
            if c not in active and c not in self.quarantine:
                del self.owner[c], self.group[c]
        engine.analysis_load = dict(
            cuts=self.cuts, records=list(self.records),
            critical_ms=round(self.max_busy / 1e6, 2),
            imbalance_ms=round(self.skew / 1e6, 2),
            ingest_ms=[round(t / 1e6, 2) for t in self.ingest_ns],
            evaluate_ms=[round(t / 1e6, 2) for t in self.evaluate_ns])


class Workers:
    def __init__(self, count, nodes, cfg, floors, anchors, bindings=()):
        self.links = []
        self.activity = [0.] * count
        self.lanes = []
        self.pending = []
        self.credits = {}
        self.queued_bytes = self.peak = self.overlapped = 0
        self.placement = Placement(count)
        self.paused = set()
        self.count = count
        self.nodes = nodes
        # One unidirectional pipe per possible helper. Only one merge owner
        # can read them in a wave. Reassign only after a complete barrier.
        self.merge_owner = None
        self.token = self.assisted = self.assisted_cuts = self.fallback_chunks = 0
        context = multiprocessing.get_context('spawn')
        pipes = [context.Pipe(duplex=False) for _ in range(count)]
        lanes = tuple(q[0] for q in pipes)
        try:
            for _, sender in pipes:
                host, remote = context.Pipe()
                p = context.Process(target=_owner, args=(remote, cfg, nodes, floors, anchors, bindings, lanes, sender),
                                    daemon=True)
                p.start()
                remote.close()
                self.links.append((host, p))
                self.lanes.append(ThreadPoolExecutor(max_workers=1, thread_name_prefix="ccld-owner"))
        except BaseException:
            self.close()
            raise
        finally:
            for reader, sender in pipes:
                reader.close()
                sender.close()

    def close(self):
        # With outstanding transfers close the far ends first. Joining a
        # blocked sender before stopping its peer could hang on shutdown.
        if self.pending:
            for _, process in self.links:
                if process.is_alive():
                    process.kill()
        for lane in self.lanes:
            lane.shutdown(wait=True)
        for pipe, _ in self.links:
            pipe.close()
        for _, process in self.links:
            process.join(1)
            if process.is_alive():
                process.kill()
                process.join(1)

    MAX_CUTS = 6
    MAX_QUEUED = 48 * 1024 * 1024
    TIMEOUT = 60.0

    def submit(self, batches, lost, partial, exhausted, finish, deltas, *, advance=False):
        """Return whether a further cut can be sent without reading replies.

        Credits come from the last completed barrier, never from estimated
        rates. No advance past a lifecycle change, loss, uncertain capacity,
        or an open partial-Hang evaluation. The last cut may use up credit,
        in which case we immediately drain it before the next read.
        """
        advance = (advance and -1 not in self.credits and not (lost or partial or finish or self.paused)
                   and len(self.pending) + 1 < self.MAX_CUTS)
        metadata = self.placement.route(batches, lost)
        owners = self.placement.owner
        parts = [[([], []) for _ in range(self.nodes)] for _ in self.links]
        for i, (_, _, _, blocks, _, _) in enumerate(batches):
            for c, row in metadata[i]:
                parts[owners[c]][i][0].append(row)
                self.queued_bytes += len(row[1])
                if row[0] != 5:
                    advance = False
            for row in blocks:
                c = int(row[0].partition('/')[0], 16)
                owner = owners[c]
                self.queued_bytes += len(row[2])
                if advance and row[1] > self.credits.get(c, -1):
                    advance = False
                parts[owner][i][1].append(row)
        if self.queued_bytes >= self.MAX_QUEUED:
            advance = False
        jobs = []
        assistance = {}
        if (self.count > 1 and not self.placement.quarantine and not lost
                and not self.paused and all(b[4] == 1 for b in batches)):
            assistance = wide_decode.plan(parts, self.merge_owner)
            if assistance:
                self.merge_owner = next(iter(assistance))
                self.token += 1
        self.pending.append((jobs, time.monotonic() + self.TIMEOUT, lost, bool(deltas), advance))
        self.peak = max(self.peak, len(self.pending))
        if len(self.pending) > 1:
            self.overlapped += 1
        for j, (pipe, _) in enumerate(self.links):
            excluded = [c for c in lost if owners[int(c, 16)] == j]
            packet = (parts[j], excluded, partial, set(exhausted), finish, deltas)
            if j in assistance:
                packet += (self.token, assistance[j])
            jobs.append(self.lanes[j].submit(exchange, pipe, packet, self.activity, j))
        return advance

    def _reply(self, request):
        jobs, deadline, lost, clocks, advance = request
        replies = collect_replies(jobs, self.links, deadline, self.activity, self.TIMEOUT)
        if advance and any(r[6][0] or r[6][1] for r in replies):
            raise ValueError("Uncertified reader pressure in queued work")
        return replies, lost, clocks

    def drain(self, log, engine):
        # Check ALL replies before emitting any row of the wave. Route()
        # cannot run during this loop. An owner map can only be retired
        # against the last reply, since later work is already in flight.
        wave = [self._reply(request) for request in self.pending]
        return self._publish(wave, log, engine)

    def _publish(self, wave, log, engine):
        total = 0
        for idx, (replies, lost, clocks) in enumerate(wave):
            total += self._apply(replies, lost, clocks, log, engine, idx == len(wave) - 1)
        self.pending.clear()
        self.merge_owner = None
        self.queued_bytes = 0
        return total

    def cut(self, batches, lost, partial, exhausted, finish, log, engine, deltas=()):
        self.submit(batches, lost, partial, exhausted, finish, deltas)
        return self.drain(log, engine)

    def _apply(self, replies, lost, deltas, log, engine, last):
        self.placement.observe(replies, engine, retire=last)
        if last:
            self.credits = {c: hi for reply in replies for c, hi in reply[10].items()}
        helped = sum(r[11] for r in replies)
        self.assisted += helped
        self.assisted_cuts += int(helped > 0)
        self.fallback_chunks += sum(r[12] for r in replies)
        engine.analysis_load.update(peak_inflight=self.peak, overlapped_cuts=self.overlapped,
                                    assisted_records=self.assisted, assisted_cuts=self.assisted_cuts,
                                    local_replay_chunks=self.fallback_chunks)
        engine.events.clear()
        engine.completed.clear()
        total = 0
        ahead, needed = set(), set()
        if deltas:
            # Samples are replicated; only owner-side offset queries are
            # disjoint. Replace cumulative totals instead of summing cuts.
            for field in ("hits", "misses", "conflicts"):
                setattr(engine.clocks, field, sum(reply[8][field] for reply in replies))
        for _, rows, count, events, completed, gaps, pressure, failed, *_ in replies:
            engine.events.update(events)
            engine.completed.update(completed)
            if failed:
                log.ok = False
            total += count
            ahead.update(pressure[0])
            needed.update(pressure[1])
            for comm, op in gaps.items():
                if comm not in log.gapped:
                    log.emit(dict(category="coverage_gap", kind="undetermined", roots=[],
                                  comm_hash=comm, op_count=op, reason=lost[comm]))
            for row in rows:
                log.emit(row)
        self.paused = ahead - needed
        return total


class ReplayWorkers(Workers):
    """Slide over validated, sealed files without widening an evaluation cut.

    The oldest certified reply can free input capacity while later cuts
    are still decoding. Results stay private until a full barrier. Neither
    ownership nor the durable cursor changes on a speculative reply.
    """
    MAX_CUTS = 12
    MAX_STAGED = 32

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.sizes = []
        self.staged = []
        self.staged_rows = self.slides = 0

    def submit(self, batches, lost, partial, exhausted, finish, deltas, *, advance=False):
        require(all(b[4] for b in batches), "Parallel replay requires sealed inputs")
        # Bound both raw bytes and the number of completed result batches.
        # A large result (e.g. a candidate set spanning every rank) makes
        # this a barrier immediately, even if the next input is tiny.
        while (advance and len(self.pending) > 1 and
               (len(self.pending) >= self.MAX_CUTS - 1 or self.queued_bytes >= self.MAX_QUEUED // 2)):
            response = self._reply(self.pending[0])
            replies = response[0]
            self.staged.append(response)
            self.pending.pop(0)
            self.queued_bytes -= self.sizes.pop(0)
            self.slides += 1
            self.credits = {c: hi for r in replies for c, hi in r[10].items()}
            self.staged_rows += sum(len(r[1]) for r in replies)
            if (len(self.staged) >= self.MAX_STAGED or self.staged_rows >= 512
                    or any(r[7] for r in replies)):
                advance = False
        before = self.queued_bytes
        more = super().submit(batches, lost, partial, exhausted, finish, deltas, advance=advance)
        self.sizes.append(self.queued_bytes - before)
        return more

    def drain(self, log, engine):
        wave = self.staged + [self._reply(req) for req in self.pending]
        total = self._publish(wave, log, engine)
        engine.analysis_load['sealed_slides'] = self.slides
        self.sizes.clear()
        self.staged.clear()
        self.staged_rows = 0
        return total
