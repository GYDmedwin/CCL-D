"""Process complete rolling domains in parallel, with a single durable reader cursor.

The rolling wire format deliberately excludes type 9 cross-domain edges.
Never fan out a stream of transparent wait observations. Each owner sees all
ranks, nodes and ordinals of its communicator in the serial reader's order.
"""
import multiprocessing
import os
import time

from rolling import HEAD, require, unpack


def workers_for(nodes):
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    auto = min(8, 2 * nodes, max(1, cpus // 4)) if nodes > 1 else 1
    count = int(os.environ.get("CCLD_WATCH_WORKERS", auto))
    require(1 <= count <= 32, "CCLD_WATCH_WORKERS must be between 1 and 32")
    return count


def _owner(pipe, cfg, nodes, floors, anchors):
    from ccld.analyzer.live import LiveAnalysis, Endpoint
    from follow import consume, reader_pressure

    rows = []
    engine = LiveAnalysis(cfg, rows.append)
    decoders = [Endpoint("rolling", i).decoder for i in range(nodes)]
    excluded = set()
    try:
        while True:
            work = pipe.recv()
            if work is None:
                return
            blocks, lost, partial, exhausted, finish = work
            gaps = {}
            for comm in lost:
                excluded.add(comm)
                state = engine.comms.pop(comm, None)
                gaps[comm] = state.next_op if state else None
            total = 0
            for i, (meta, parts) in enumerate(blocks):
                total += consume(engine, decoders[i], meta, parts, floors, anchors, i, excluded)
            engine.evaluate(allow_partial_hang=partial)
            if finish:
                for decoder in decoders:
                    decoder.finish()
                for state in engine.comms.values():
                    state.mark_gap(state.next_op, "unclosed or partially registered communicator")
            pressure = reader_pressure(engine, nodes, exhausted)
            pipe.send((None, rows, total, engine.events, engine.completed, gaps, pressure,
                       bool(engine.gaps or (finish and engine.comms))))
            rows.clear()
    except EOFError:
        pass
    except Exception as exc:
        pipe.send((f"{type(exc).__name__}: {exc}",))
    finally:
        pipe.close()


def collect_replies(links, timeout=60.0):
    """One deadline for the entire cut. A silent owner must never be ACKed."""
    deadline = time.monotonic() + timeout
    replies = []
    for pipe, process in links:
        if not pipe.poll(max(0, deadline - time.monotonic())):
            raise TimeoutError(f"Analysis worker {process.pid} did not return a completed batch")
        replies.append(pipe.recv())
    return replies


class Workers:
    def __init__(self, count, nodes, cfg, floors, anchors):
        self.links = []
        self.paused = set()
        self.count = count
        self.nodes = nodes
        context = multiprocessing.get_context('spawn')
        try:
            for _ in range(count):
                host, remote = context.Pipe()
                p = context.Process(target=_owner, args=(remote, cfg, nodes, floors, anchors), daemon=True)
                p.start()
                remote.close()
                self.links.append((host, p))
        except BaseException:
            self.close()
            raise

    def close(self):
        # Closing the only writer also releases workers if the watcher dies.
        for pipe, _ in self.links:
            pipe.close()
        for _, process in self.links:
            process.join(1)
            if process.is_alive():
                process.terminate()
                process.join(1)

    def cut(self, batches, lost, partial, exhausted, finish, log, engine):
        parts = [[([], []) for _ in range(self.nodes)] for _ in self.links]
        for i, (_, _, metadata, blocks, _, _) in enumerate(batches):
            for row in metadata:
                raw, = unpack(row[1])
                owner = HEAD.unpack_from(raw)[3] % self.count
                parts[owner][i][0].append(row)
            for row in blocks:
                owner = int(row[0].partition('/')[0], 16) % self.count
                parts[owner][i][1].append(row)
        for j, (pipe, _) in enumerate(self.links):
            excluded = [c for c in lost if int(c, 16) % self.count == j]
            pipe.send((parts[j], excluded, partial, exhausted, finish))
        # No journal writes or acknowledgments until every owner succeeded.
        replies = collect_replies(self.links)
        for reply in replies:
            if reply[0]:
                raise ValueError(reply[0])
        engine.events.clear()
        engine.completed.clear()
        total = 0
        ahead, needed = set(), set()
        for _, rows, count, events, completed, gaps, pressure, failed in replies:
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
