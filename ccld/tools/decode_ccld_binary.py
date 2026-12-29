#!/usr/bin/env python3
"""Decode fixed-size CCL-D binary records into the existing JSONL contract."""
import argparse
import ctypes
import functools
from types import MappingProxyType
import json
from pathlib import Path
import signal
import struct
import time

RECORD_CHANNELS = 32
MAX_CHANNELS = 128
FRAGMENT_VERSION = 2
RING_WAIT = 7
TREE_WAIT = 10
FRAGMENT_KINDS = (3, 4, RING_WAIT, TREE_WAIT)
OBSERVED_PROGRESS = 1 << 31
BUILTIN_REDUCTION = 1 << 30
REDUCTIONS = ('sum', 'prod', 'max', 'min', 'avg')


class Channel(ctypes.LittleEndianStructure):
    _fields_ = [('id', ctypes.c_int32), ('parent', ctypes.c_int32),
                ('send', ctypes.c_uint64), ('recv', ctypes.c_uint64),
                ('sendChanges', ctypes.c_uint64), ('recvChanges', ctypes.c_uint64),
                ('sendDelta', ctypes.c_uint64), ('recvDelta', ctypes.c_uint64)]


class Event(ctypes.LittleEndianStructure):
    _fields_ = [('magic', ctypes.c_uint32), ('version', ctypes.c_uint32),
                ('type', ctypes.c_uint32), ('reserved', ctypes.c_uint32),
                ('hash', ctypes.c_uint64), ('seq', ctypes.c_uint64),
                ('nowNs', ctypes.c_uint64), ('startNs', ctypes.c_uint64),
                ('count', ctypes.c_uint64), ('bytes', ctypes.c_uint64), ('windowNs', ctypes.c_uint64),
                ('rank', ctypes.c_uint32), ('nranks', ctypes.c_uint32),
                ('frameBytes', ctypes.c_uint32), ('frameChannels', ctypes.c_uint32),
                ('frameGroups', ctypes.c_uint32), ('pollUs', ctypes.c_uint32),
                ('mode', ctypes.c_uint32), ('nChannels', ctypes.c_uint32),
                ('host', ctypes.c_char * 64), ('op', ctypes.c_char * 16),
                ('algorithm', ctypes.c_char * 16), ('protocol', ctypes.c_char * 16),
                ('datatype', ctypes.c_char * 16), ('reason', ctypes.c_char * 64),
                ('channels', Channel * RECORD_CHANNELS)]


# Versioned use of otherwise unused fields, only on type 9 transparent opens.
WAIT_BEGIN_V1 = 0x57425431
RANK_STREAM_LOST = 11
RECORD_BYTES = 2088
assert ctypes.sizeof(Channel) == 56 and ctypes.sizeof(Event) == RECORD_BYTES
KINDS = {15: 'exchange', 1: 'comm_init', 2: 'entered', 3: 'snapshot', 4: 'complete', 5: 'heartbeat',
         6: 'dropped', 7: 'coverage_gap', 8: 'comm_end', 9: 'wait_observation', RANK_STREAM_LOST: 'rank_stream_lost'}
CHANNEL_FIELDS = struct.Struct('<ii6Q')
CHANNEL_PARENTS = struct.Struct('<ii48x')
WAIT_CHANNEL_FIELDS = struct.Struct('<ii3Q24x')
# Only Ring wait payloads can carry RDW1. Legacy rows have a zero suffix.
_RING_OBSERVATIONS = struct.Struct('<ii6Q')
TREE_WAIT_CHANNEL_FIELDS = struct.Struct('<5i9I')
assert (ctypes.sizeof(Channel) == CHANNEL_FIELDS.size == CHANNEL_PARENTS.size
        == WAIT_CHANNEL_FIELDS.size == TREE_WAIT_CHANNEL_FIELDS.size)


def channel_payload(raw, n_channels):
    offset = Event.channels.offset
    return bytes(raw[offset:offset + n_channels * CHANNEL_FIELDS.size])


_COUNTERS = struct.Struct('<iiQQ32x')


@functools.lru_cache(maxsize=256)
def _counter_summary(payload):
    # Keyed by every channel byte, including channel ID and parent. Wait
    # counters are a separate payload and are never shared or reconstructed.
    vector = {}
    active = False
    for cid, parent, send, recv in _COUNTERS.iter_unpack(payload):
        vector[cid] = (parent, send, recv)
        if send or recv:
            active = True
    if len(vector) * _COUNTERS.size != len(payload):
        return None, active  # duplicate IDs invalidate a progress history
    return MappingProxyType(vector), active


class ChannelMetrics:
    """Keep binary channel data compact until a decision needs its metrics."""
    __slots__ = ('payload', 'window_ns', 'wait_payload', 'tree_wait_payload', '_decoded')

    def __init__(self, payload, window_ns, wait_payload=None, tree_wait_payload=None):
        self.payload = payload
        self.window_ns = window_ns
        self.wait_payload = wait_payload
        self.tree_wait_payload = tree_wait_payload
        self._decoded = None

    def __reduce__(self):
        return (type(self), (self.payload, self.window_ns, self.wait_payload, self.tree_wait_payload))

    def counter_summary(self):
        """Use the fixed-width counters until the mutable dictionary view is exposed."""
        if self._decoded is not None or type(self.payload) is not bytes:
            return None
        return _counter_summary(self.payload)

    def parents(self):
        return dict(CHANNEL_PARENTS.iter_unpack(self.payload))

    def __len__(self):
        return len(self.payload) // CHANNEL_FIELDS.size

    def __iter__(self):
        return iter(self._metrics())

    def __getitem__(self, index):
        return self._metrics()[index]

    def _metrics(self):
        if self._decoded is None:
            wait = {}
            if self.wait_payload is not None:
                wait = {cid: (prev, nxt, data, credit, first, tag, reserved)
                        for cid, prev, data, credit, nxt, first, tag, reserved
                        in _RING_OBSERVATIONS.iter_unpack(self.wait_payload)}
            tree = {}
            if self.tree_wait_payload is not None:
                for cid, parent, child0, child1, child2, _, *counts in TREE_WAIT_CHANNEL_FIELDS.iter_unpack(self.tree_wait_payload):
                    neighbors = (parent, child0, child1, child2)
                    tree[cid] = [dict(rank=peer, data_spins=counts[index], credit_spins=counts[index + 4])
                                 for index, peer in enumerate(neighbors) if peer >= 0]
            channels = []
            for cid, parent, send, recv, send_changes, recv_changes, send_delta, recv_delta in CHANNEL_FIELDS.iter_unpack(self.payload):
                channel = {'id': cid, 'tree_parent': parent,
                           'send_count': send, 'recv_count': recv,
                           'send_rate': 1 / send_changes if send_changes else None,
                           'recv_rate': 1 / recv_changes if recv_changes else None,
                           'send_delta_per_ms': send_delta * 1e6 / self.window_ns,
                           'recv_delta_per_ms': recv_delta * 1e6 / self.window_ns}
                if wait:
                    prev, nxt, data, credit, first, tag, stamp = wait[cid]
                    v2 = tag >> 32 == 0x32574452
                    if v2:
                        # RDW2: lower bound on the sample age, two exact
                        # prefixes and flags for subsequent visible work.
                        channel['wait_cut_age_ns'] = tag & 0xffffffff
                        channel['wait_cut_data'] = stamp & 0x7fffffff
                        channel['wait_cut_credit'] = (stamp >> 32) & 0x7fffffff
                        channel['wait_cut_recv_pending'] = bool(stamp & (1 << 31))
                        channel['wait_cut_send_pending'] = bool(stamp & (1 << 63))
                    if first and data and (v2 or (tag == 0x31574452 and not stamp)):
                        channel['first_data_wait_observed_mono_ns'] = first
                    channel.update(ring_prev=prev, ring_next=nxt, wait_data_spins=data,
                                   wait_credit_spins=credit)
                if tree:
                    channel['tree_wait_peers'] = tree[cid]
                channels.append(channel)
            self._decoded = channels
        return self._decoded


def text(value):
    return bytes(value).split(b'\0', 1)[0].decode('utf-8')


def parse_event(raw):
    if len(raw) != RECORD_BYTES:
        raise ValueError('incomplete CCL-D binary record')
    return Event.from_buffer_copy(raw)


def decode_exchange(e, raw, result):
    """A2A1 is orthogonal to the Dense sequence and PP ordinal namespaces."""
    n, base, size = e.nranks, e.frameBytes, e.frameChannels
    if e.mode == 4:
        if (e.reserved != 0x31413241 or e.frameGroups != 4 or not e.count
                or not 0 < e.seq < 1 << 63 or e.startNs != e.nowNs or e.nChannels):
            raise ValueError('invalid exchange loss notification')
        result.update(phase='source_loss', missing_records=e.count)
        return result
    if (e.reserved != 0x31413241 or e.mode not in (1, 2, 3)
            or not 0 < e.seq < 1 << 63 or not 0 < e.startNs <= e.nowNs
            or base >= n or e.nChannels or e.version != 1):
        raise ValueError('invalid exchange header')
    result.update(op=('AllToAll', 'AllToAllv', 'GroupedP2P')[e.mode-1],
                  start_mono_ns=e.startNs, peer_base=base)
    if e.frameGroups == 1:
        if (base % 112 or size != min(112, n-base) or e.bytes
                or e.nowNs != e.startNs):
            raise ValueError('invalid exchange row fragment')
        if e.count:
            if e.mode == 3 or e.count+1 != e.seq:
                raise ValueError('invalid same-stream predecessor')
            result['previous_exchange'] = e.count
        stop = Event.channels.offset + size * 16
        result.update(phase='declared', pairs=[
            [None if x == (1 << 64)-1 else x for x in pair]
            for pair in struct.iter_unpack('<QQ', raw[Event.channels.offset:stop])])
    elif e.frameGroups in (5, 6):
        if (e.mode == 3 or base % 32 or size != min(32, n-base)
                or not e.bytes or e.bytes >> (size*2)
                or 0 <= e.rank-base < size and e.bytes & (3 << (2*(e.rank-base)))):
            raise ValueError('invalid peer block')
        # Keys are 2*peer (credit / send), 2*peer+1 (data / receive).
        samples = []
        start = Event.channels.offset
        block = raw[start:start + size*CHANNEL_FIELDS.size]
        bits = e.bytes
        final = e.frameGroups == 6
        for i, (state, parts, tx, rx, credit, data, a, b) in enumerate(
                CHANNEL_FIELDS.iter_unpack(block)):
            if state >> 16 or parts >> 16:
                raise ValueError('invalid peer measurement flags')
            key = 2*(base+i)
            for flag, phase, n_parts, done, wait, local in (
                    (1, state & 255, parts & 255, tx, credit, a),
                    (2, state >> 8, parts >> 8, rx, data, b)):
                if bits & flag:
                    if (not n_parts or phase > 2 or final and phase != 2
                            or phase == 0 and (done or wait or local)):
                        raise ValueError('inconsistent peer state')
                    samples.append([key+flag-1, phase, n_parts, done, wait, local])
                elif phase or n_parts or done or wait or local:
                    raise ValueError('unclaimed peer measurement')
            bits >>= 2
        result.update(phase='plan_seen' if e.frameGroups == 6 else 'peer_snapshot',
                      mask=e.bytes, peer_progress=samples)
    else:
        if (e.mode == 3 or e.frameGroups not in (2, 3) or base % 32 or size
                or not e.bytes or e.bytes >> (2 * min(32, n-base))
                or (0 <= e.rank-base < 32 and e.bytes & (3 << (2*(e.rank-base))))):
            raise ValueError('invalid exchange plan mask')
        result.update(phase='plan_seen' if e.frameGroups == 2 else 'unobserved',
                      mask=e.bytes)
        if e.frameGroups == 3:
            result['reason'] = text(e.reason)
    return result



def attach_entry(result, e, raw):
    """An entry's optional proof belongs to one operation only."""
    if e.reason == b'seqSPv1' and not e.nChannels and e.seq and 0 <= e.rank < e.nranks:
        kind = {b'AllGather': 1, b'ReduceScatter': 2}.get(e.op)
        expected = (e.seq, e.hash, e.nowNs, e.rank, e.nranks, e.count, kind)
        if kind and struct.unpack_from('<7Q', raw, 240) == expected:
            result['_sequence_scope'] = 'SP'
    if e.reason == b'hipInV1' and result['op'].lower() == 'allreduce' and not e.nChannels:
        begin, release, cpu, api, seq, comm, start = struct.unpack_from('<7Q', raw, 240)
        if (api in (1, 2, 3) and (seq, comm, start) == (e.seq, e.hash, e.nowNs)
                and 0 < begin <= release <= start and cpu <= start - release):
            result['_input_scope'] = (begin, release, cpu, api, start)


_SPAN = struct.Struct('<5Q')


def attach_stream(result, tag, body, seq, comm, start, stamp):
    """Validate the operation binding on every path, including layout hits."""
    link, q, h, p, r = _SPAN.unpack(body)
    if (link == (seq ^ comm ^ start) and 0 < start <= h <= r <= stamp
            and (not q or start <= q <= h) and (not p or h <= p <= r)):
        prefix = tag[3] == ord('P')
        if not prefix or (not q and h == start):
            result['_stream_span'] = (q, h, p, r)
            result['_stream_prefix'] = prefix
            if tag[5] == ord('2'):
                result['_source_at_record'] = 'ready' if tag[6] == ord('R') else 'pending'


def decode_event(e, raw, allow_fragment=False):
    if (e.magic != 0x444c4343 or e.type not in KINDS or
            (e.version != 1 and not (allow_fragment and e.version == FRAGMENT_VERSION and e.type in (3, 4))) or
            e.nranks < 1 or e.rank >= e.nranks or e.nChannels > RECORD_CHANNELS):
        raise ValueError('invalid CCL-D binary header')
    result = {'event': KINDS[e.type], 'comm_hash': f'{e.hash:016x}', 'rank': e.rank,
              'world_size': e.nranks, 'mono_ns': e.nowNs, 'op_count': e.seq}
    if e.type == 15:
        return decode_exchange(e, raw, result)
    if e.mode & (1 << 29):
        op = text(e.op)
        ordinal = (e.frameGroups << 32) | e.frameChannels
        if (e.type not in (2, 4, 6) or op not in ("Send", "Recv") or not (e.seq >> 63)
                or not ordinal or e.frameBytes >= e.nranks or e.frameBytes == e.rank
                or not 0 < e.startNs <= e.nowNs or e.nChannels):
            raise ValueError("invalid native point-to-point record")
        result.update(op=op, count=e.count, bytes=e.bytes, datatype=text(e.datatype),
                      peer=e.frameBytes, peer_ordinal=ordinal, native_p2p=True)
        if e.type == 4:
            result.update(start_mono_ns=e.startNs, duration_ns=e.nowNs-e.startNs,
                          completion_scope="plan_event")
        if e.type == 6:
            result["reason"] = text(e.reason)
        return result
    if e.type == 1:
        if e.algorithm == b'rank_v1':
            if not e.protocol.isdigit() or not e.datatype.isdigit():
                raise ValueError('invalid global rank registration')
            rank, world = int(e.protocol), int(e.datatype)
            if not (rank < world <= 2147483647 and e.nranks <= world):
                raise ValueError('global rank registration outside job')
            result.update(global_rank=rank, global_world_size=world)
        # Original v1 init records have reserved=0 and always used eight blocks.
        result.update(host=text(e.host), frame_bytes=e.frameBytes, frame_channels=e.frameChannels,
                      frame_groups=e.frameGroups, frame_blocks=e.reserved or 8,
                      queue_slots=e.bytes or 128, queue_bytes=e.windowNs or None,
                      poll_us=e.pollUs, mode=e.mode, completion=text(e.reason))
    elif e.type in (2, 3, 4) and e.reason in (b'completion_only', b'plan_completion'):
        mixed = e.reason == b'plan_completion'
        rooted = e.op in (b'Broadcast', b'Reduce')
        rootless = e.op in (b'AllReduce', b'AllGather', b'ReduceScatter')
        if (e.version != 1 or e.type == 3 or e.nChannels or e.windowNs or e.mode & ~BUILTIN_REDUCTION or
                not (rooted or (mixed and rootless)) or (mixed and e.type != 4) or
                not e.seq or not e.count or not e.datatype or
                (rooted and e.reserved >= e.nranks) or (not rooted and e.reserved != 0xffffffff) or
                (e.type == 2 and e.startNs) or (e.type == 4 and not 0 < e.startNs <= e.nowNs)):
            raise ValueError('invalid launch fence record')
        result.update(coverage='plan_completion_only' if mixed else 'completion_only',
                      op=text(e.op), count=e.count, bytes=e.bytes, datatype=text(e.datatype))
        if rooted:
            result['root'] = e.reserved
        if e.type == 4:
            result.update(start_mono_ns=e.startNs, duration_ns=e.nowNs - e.startNs)
    elif e.type == 2:
        result.update(op=text(e.op), count=e.count, bytes=e.bytes, datatype=text(e.datatype))
        attach_entry(result, e, raw)
    elif e.type in (5, 8) and text(e.reason) == 'frame_pool_v1':
        result['frame_pool'] = dict(capacity=e.reserved, peak_active=e.count,
                                    mapped_frame_bytes=e.frameBytes, mapped_wait_bytes=e.frameChannels,
                                    synchronous_growths=e.bytes, background_growths=e.windowNs,
                                    allocation_failed=bool(e.mode))
    elif e.type in (3, 4):
        if e.windowNs == 0 or e.nChannels == 0:
            raise ValueError('invalid channel snapshot dimensions')
        duration = max(0, e.nowNs - e.startNs)
        channels = ChannelMetrics(channel_payload(raw, e.nChannels), e.windowNs)
        result.update(start_mono_ns=e.startNs, duration_ns=duration, op=text(e.op),
                      algorithm=text(e.algorithm), protocol=text(e.protocol), datatype=text(e.datatype),
                      count=e.count, bytes=e.bytes, n_channels=e.nChannels, channels=channels)
        if e.mode & OBSERVED_PROGRESS:
            first_progress = (e.frameChannels << 32) | e.frameBytes
            if not e.startNs <= first_progress < e.nowNs:
                raise ValueError('first progress is outside the observed operation')
            result['first_progress_observed_mono_ns'] = first_progress
        if (e.type == 4 and e.reason == b'ring_wait_v1' and
                e.op.lower() in (b'allreduce', b'allgather', b'reducescatter')
                and e.algorithm.lower()==b'ring' and raw[248:256] in (b'hipWv1\0\0', b'hipPv1\0\0', b'hipWv2R\0', b'hipWv2B\0')):
            attach_stream(result, raw[248:256], raw[256:296], e.seq, e.hash, e.startNs, e.nowNs)
        if result['op'] == 'P2PAllPeers':
            result.update(pattern='p2p_all_peers', duration_scope=text(e.reason))
        if e.type == 4:
            factor = 2.0 if text(e.op) == 'AllReduce' else 1.0
            result['busbw_gbps'] = e.bytes * factor * (e.nranks - 1) / e.nranks / duration if duration else 0.0
    elif e.type in (6, 7):
        result['reason'] = text(e.reason)
        if e.type == 6 and result['reason'] == 'binary_queue_overflow':
            result['dropped_records'] = e.count
    elif e.type == RANK_STREAM_LOST:
        if e.reserved not in (0, 1) or e.nChannels or e.startNs:
            raise ValueError('invalid rank stream closure record')
        result['process_exited'] = bool(e.reserved)
        if e.host:
            result['host'] = text(e.host)
        if e.reason == b'truncated_rank_record':
            result['partial_record'] = True
    elif e.type == 9:
        if (e.reserved not in (1, 2) or not e.windowNs or not e.seq or not e.count
                or e.startNs == e.hash or e.bytes >= 2**32):
            raise ValueError('invalid wait observation record')
        result.update(active=e.reserved == 1, wait_id=e.windowNs, producer_comm=f'{e.startNs:016x}',
                      producer_op=e.count, producer_rank=e.bytes)
        if e.reason:
            result['wait_source'] = text(e.reason)
        if e.frameBytes == WAIT_BEGIN_V1:
            began = (e.frameGroups << 32) | e.frameChannels
            if (e.reserved != 1 or not 0 < began <= e.nowNs or
                    e.reason not in (b'transparent_device', b'transparent_host')):
                raise ValueError('invalid transparent wait interval')
            result['wait_began_ns'] = began
    if e.type in (2, 3, 4) and e.mode & BUILTIN_REDUCTION:
        if not 1 <= e.frameGroups <= len(REDUCTIONS):
            raise ValueError('invalid builtin reduction')
        result['reduction_op'] = REDUCTIONS[e.frameGroups - 1]
    return result


def decode_record(raw):
    record = decode_event(parse_event(raw), raw)
    if 'channels' in record:
        record['channels'] = list(record['channels'])
    return record


def decode_file(source, target, decoder_factory=None):
    if __package__:
        from .trace_storage import events, sources
    else:
        from trace_storage import events, sources
    count = 0
    with Path(target).open('x') as stream:
        for record in events(sources(source), decoder_factory() if decoder_factory else None):
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')
            count += 1
    return count


def follow(source_dir, target_dir, interval):
    source_dir, target_dir = Path(source_dir), Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    offsets, outputs = {}, {}
    stopping = False

    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        while True:
            for source in sorted(source_dir.glob('ccld-*.ccldbin')):
                if source not in outputs:
                    outputs[source] = (target_dir / (source.stem + '.jsonl')).open('x')
                    offsets[source] = 0
                with source.open('rb') as stream:
                    stream.seek(offsets[source])
                    while True:
                        raw = stream.read(RECORD_BYTES)
                        if len(raw) < RECORD_BYTES:
                            if stopping and raw:
                                raise ValueError(f'{source}: incomplete final binary record')
                            break
                        outputs[source].write(json.dumps(decode_record(raw), ensure_ascii=False, sort_keys=True) + '\n')
                        offsets[source] += RECORD_BYTES
                outputs[source].flush()
            if stopping:
                return
            time.sleep(interval)
    finally:
        for output in outputs.values():
            output.close()
        signal.signal(signal.SIGTERM, previous)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('target', type=Path)
    p.add_argument('--follow', action='store_true')
    p.add_argument('--interval-s', type=float, default=0.05)
    a = p.parse_args()
    if a.interval_s <= 0:
        p.error('interval must be positive')
    if a.follow:
        follow(a.source, a.target, a.interval_s)
    elif a.source.is_dir() and any(a.source.rglob('*.ccldt')):
        a.target.mkdir(parents=True, exist_ok=True)
        decode_file(a.source, a.target / 'ccld-archive.jsonl')
    elif a.source.is_dir():
        a.target.mkdir(parents=True, exist_ok=True)
        for source in sorted(a.source.glob('ccld-*.ccldbin')):
            decode_file(source, a.target / (source.stem + '.jsonl'))
    else:
        decode_file(a.source, a.target)


if __name__ == '__main__':
    main()
