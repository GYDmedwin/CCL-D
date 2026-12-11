"""Record ordered PP endpoints and the native collectives waiting on a receive."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import astuple, dataclass
import json
import math
from pathlib import Path
import socket
import time

from ..analyzer.ccld_analyze import load_records


DENSE_COLLECTIVES = frozenset(('allreduce', 'allgather', 'reducescatter', 'broadcast', 'reduce'))


@dataclass(frozen=True)
class PipelineEdge:
    step: int
    microbatch: int
    direction: str
    source: int
    destination: int

    def __post_init__(self):
        numbers = (self.step, self.microbatch, self.source, self.destination)
        if (any(type(value) is not int or value < 0 for value in numbers)
                or self.direction not in ('forward', 'backward') or self.source == self.destination):
            raise ValueError('invalid pipeline edge')


@dataclass(frozen=True)
class Receive:
    edge: PipelineEdge
    fence: object


class PipelineTrace:
    """Use the completion event recorded after the actual receive wait."""

    def __init__(self, directory, rank):
        self.rank = rank
        self.host = socket.gethostname()
        self.output = (Path(directory) / f'pp-{rank}.jsonl').open('x', buffering=1)
        self.pending = {}

    def _write(self, kind, edge, **fields):
        row = dict(kind=kind, edge=astuple(edge), rank=self.rank, host=self.host, **fields)
        self.output.write(json.dumps(row, separators=(',', ':')) + '\n')

    def ready(self, edge, payload_bytes):
        """Mark when the scheduler can enqueue the sender's payload on its stream."""
        if self.rank != edge.source or payload_bytes <= 0 or edge in self.pending:
            raise ValueError('invalid pipeline send readiness')
        self._write('ready', edge, mono_ns=time.monotonic_ns(), payload_bytes=payload_bytes)

    def submitted(self, edge, payload_bytes):
        if self.rank not in (edge.source, edge.destination) or payload_bytes <= 0 or edge in self.pending:
            raise ValueError('invalid or repeated pipeline endpoint submission')
        self.pending[edge] = None
        self._write('submit', edge, mono_ns=time.monotonic_ns(), payload_bytes=payload_bytes)

    def fenced(self, edge, fence):
        if edge not in self.pending or self.pending[edge] is not None:
            raise ValueError('unexpected pipeline endpoint fence')
        self.pending[edge] = fence
        return Receive(edge, fence) if self.rank == edge.destination else None

    @contextmanager
    def consumer(self, receive, domain, stream, op, count):
        if (receive.edge.destination != self.rank or domain not in ('tp', 'dp')
                or op.lower() not in DENSE_COLLECTIVES or count <= 0):
            raise ValueError('invalid receive dependency')
        # Use the exact dependency installed by the framework, even if the
        # caller stream already inherits it through its compute work.
        stream.wait_event(receive.fence)
        pending = not receive.fence.query()
        start = time.monotonic_ns()
        yield
        self._write('consumer', receive.edge, domain=domain, op=op, count=count,
                    pending=pending, start_ns=start, end_ns=time.monotonic_ns())

    def collect(self):
        for edge, fence in list(self.pending.items()):
            if fence is not None and fence.query():
                self._write('complete', edge, mono_ns=time.monotonic_ns())
                del self.pending[edge]

    def close(self):
        self.collect()
        self.output.close()


def attribute(rows, native_by_rank, threshold_ms, *, include_waits=False):
    """Require a ready sender for attribution and retain weaker wait evidence on request."""
    endpoints = defaultdict(list)
    readiness = defaultdict(list)
    for row in rows:
        if row['kind'] == 'submit':
            endpoints[(tuple(row['edge']), row['rank'])].append(row)
        elif row['kind'] == 'ready':
            readiness[(tuple(row['edge']), row['rank'])].append(row)
    records = {}
    for rank, native in native_by_rank.items():
        entered = defaultdict(list)
        for row in native:
            op = row.get('op', '').lower()
            if row['event'] == 'entered' and op in DENSE_COLLECTIVES:
                entered[(op, row.get('count'))].append(row)
        records[rank] = {}
        for key, matched in entered.items():
            matched.sort(key=lambda event: event['mono_ns'])
            records[rank][key] = ([event['mono_ns'] for event in matched], matched)

    consumers = defaultdict(set)
    for usage in rows:
        if usage['kind'] != 'consumer' or not usage['pending']:
            continue
        edge = PipelineEdge(*usage['edge'])
        rank = usage['rank']
        if rank != edge.destination or usage['domain'] not in ('tp', 'dp'):
            continue
        key = tuple(usage['edge'])
        send = endpoints.get((key, edge.source), [])
        recv = endpoints.get((key, rank), [])
        if len(send) != 1 or len(recv) != 1:
            continue
        send, recv = send[0], recv[0]
        # A single host monotonic clock brackets actual API and native entry
        # times. Cross-host traces need an independent clock interval.
        if (not usage.get('host') or send['host'] != usage['host'] or recv['host'] != usage['host']
                or recv['payload_bytes'] != send['payload_bytes']
                or not recv['mono_ns'] <= usage['start_ns'] <= usage['end_ns'] < send['mono_ns']):
            continue
        delay_ms = (send['mono_ns'] - recv['mono_ns']) / 1e6
        if delay_ms < threshold_ms:
            continue
        times, entered = records.get(rank, {}).get((usage['op'].lower(), usage['count']), ((), ()))
        lower = bisect_left(times, usage['start_ns'])
        upper = bisect_right(times, usage['end_ns'], lo=lower)
        if upper != lower + 1:
            continue
        operation = entered[lower]
        consumers[key].add((usage['domain'], operation['comm_hash'], operation['op_count'],
                            operation['rank'], operation['op']))

    findings = []
    for key, links in sorted(consumers.items()):
        edge = PipelineEdge(*key)
        send, = endpoints[(key, edge.source)]
        recv, = endpoints[(key, edge.destination)]
        sender_ready = readiness.get((key, edge.source), ())
        ready_wait_ms = 0
        if len(sender_ready) == 1:
            ready = sender_ready[0]
            if (ready['host'] == send['host'] and ready['payload_bytes'] == send['payload_bytes']
                    and ready['mono_ns'] <= send['mono_ns']):
                ready_wait_ms = (send['mono_ns'] - max(ready['mono_ns'], recv['mono_ns'])) / 1e6
        late = ready_wait_ms >= threshold_ms
        if not (late or include_waits):
            continue
        findings.append(dict(
            category='cross_domain', kind='pp_peer_late' if late else 'pp_receive_wait',
            roots=[edge.source] if late else [],
            step=edge.step, microbatch=edge.microbatch, direction=edge.direction,
            source_rank=edge.source, destination_rank=edge.destination,
            receive_wait_ms=(send['mono_ns'] - recv['mono_ns']) / 1e6,
            consumers=[dict(domain=domain, comm_hash=comm, op_count=op, local_rank=rank, op=name)
                       for domain, comm, op, rank, name in sorted(links)],
            **({'ready_wait_ms': ready_wait_ms} if late else {}),
        ))
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pipeline', type=Path)
    parser.add_argument('native', type=Path, help='decoded CCL-D files in rank-N subdirectories')
    parser.add_argument('--threshold-ms', type=float, default=200)
    parser.add_argument('--include-waits', action='store_true', help='also report waiting without a confirmed dispatch delay')
    args = parser.parse_args()
    if not math.isfinite(args.threshold_ms) or args.threshold_ms <= 0:
        parser.error('threshold must be positive')
    rows = [json.loads(line) for path in sorted(args.pipeline.glob('pp-*.jsonl'))
            for line in path.read_text().splitlines() if line]
    by_rank = {}
    for directory in sorted(args.native.glob('rank-*')):
        native, problems = load_records(sorted(directory.glob('*.jsonl')))
        if problems:
            parser.exit(2, problems[0] + '\n')
        by_rank[int(directory.name.split('-')[-1])] = native
    for finding in attribute(rows, by_rank, args.threshold_ms, include_waits=args.include_waits):
        print(json.dumps(finding, separators=(',', ':')))


if __name__ == '__main__':
    main()
