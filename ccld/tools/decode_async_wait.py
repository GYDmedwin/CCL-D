#!/usr/bin/env python3
"""Decode paired directional wait records, including live follow."""
import argparse
import json
import os
from pathlib import Path
import signal
import struct
import sys
import time

REPRO = Path(os.environ.get('CCLD_REPRO_ROOT', Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPRO / 'tools'))
if __package__:
    from .decode_ccld_binary import (CHANNEL_PARENTS, FRAGMENT_KINDS, FRAGMENT_VERSION, MAX_CHANNELS,
                                     RANK_STREAM_LOST, RECORD_BYTES, RECORD_CHANNELS, RING_WAIT, TREE_WAIT,
                                     TREE_WAIT_CHANNEL_FIELDS, WAIT_CHANNEL_FIELDS, ChannelMetrics,
                                     Event, channel_payload, decode_event, parse_event, text)
else:
    from decode_ccld_binary import (CHANNEL_PARENTS, FRAGMENT_KINDS, FRAGMENT_VERSION, MAX_CHANNELS,
                                    RANK_STREAM_LOST, RECORD_BYTES, RECORD_CHANNELS, RING_WAIT, TREE_WAIT,
                                    TREE_WAIT_CHANNEL_FIELDS, WAIT_CHANNEL_FIELDS, ChannelMetrics,
                                    Event, channel_payload, decode_event, parse_event, text)


def fragment_info(e):
    kind = e.reserved & 0xff
    index = (e.reserved >> 8) & 0xff
    total = (e.reserved >> 16) & 0xff
    if (e.type not in FRAGMENT_KINDS or e.reserved >> 24 or kind not in (3, 4) or
            (e.type in (3, 4) and kind != e.type) or not 2 <= total <= MAX_CHANNELS // RECORD_CHANNELS or
            index >= total or not 1 <= e.nChannels <= RECORD_CHANNELS or
            (index < total - 1 and e.nChannels != RECORD_CHANNELS)):
        raise ValueError('invalid CCL-D fragment header')
    return kind, index, total


def progress_key(e, kind):
    return e.hash, e.rank, e.seq, e.nowNs, kind


# Compare exactly the bytes used by the normal decoder to validate a Ring.
# Read IDs, predecessor and successor in C, skipping only *dynamic* counters.
# A concatenation of fixed-width integer fields is injective (no digest).
_SNAPSHOT_TOPOLOGY = tuple(struct.Struct('<' + 'Q48x' * n)
                           for n in range(RECORD_CHANNELS + 1))
_RING_TOPOLOGY = tuple(struct.Struct('<' + 'Q16xQ24x' * n)
                       for n in range(RECORD_CHANNELS + 1))
_U64 = struct.Struct('<Q')


class SnapshotTemplate:
    """One validated V1 wait/snapshot or wait/complete pair. Never cache a mutable channel view.

    Caller verifies that the two headers agree on op and timestamp and the
    decoder has no outstanding pair/fragment. On a topology or header change
    the standard decoder validates the entire new pair.
    """
    def __init__(self, wait, raw, event):
        self.wait_prefix = wait[:24]
        self.wait_header = wait[40:Event.channels.offset]
        self.prefix = raw[:24]
        self.work = raw[48:64]
        self.members = raw[72:80]
        self.header = raw[88:Event.channels.offset]
        self.prototype = event.copy()
        self.bandwidth = None
        if event['event'] == 'complete':
            n = event['world_size']
            factor = 2.0 if event['op'] == 'AllReduce' else 1.0
            self.bandwidth = event['bytes'] * factor * (n - 1) / n
        channels = self.prototype.pop('channels')
        self.payload = channels.payload
        self.ring = channels.wait_payload
        self.tree = channels.tree_wait_payload
        self.topology = _SNAPSHOT_TOPOLOGY[len(channels)].unpack
        self.peers = self.topology(self.payload)
        if self.ring is not None:
            self.wait_topology = _RING_TOPOLOGY[len(self.ring) // WAIT_CHANNEL_FIELDS.size].unpack
            self.neighbors = self.wait_topology(self.ring)

    def decode(self, wait, raw, op, stamp):
        offset = Event.channels.offset
        if (wait[:24] != self.wait_prefix or wait[40:offset] != self.wait_header or
                raw[:24] != self.prefix or raw[48:64] != self.work or
                raw[72:80] != self.members or raw[88:offset] != self.header):
            return None
        # Wait records can carry RDW1/RDW2 data, prefixes, and pending bits.
        # Preserve the new bytes even when all counters appear unchanged.
        ring, tree = self.ring, self.tree
        if ring is not None:
            updated = wait[offset:offset + len(ring)]
            if updated != ring:
                if self.wait_topology(updated) != self.neighbors:
                    return None
                ring = updated
        elif wait[offset:offset + len(tree)] != tree:
            # Tree also enforces zero counters on absent neighbors.
            return None
        payload = raw[offset:offset + len(self.payload)]
        if payload == self.payload:
            payload = self.payload
        elif self.topology(payload) != self.peers:
            return None
        start = _U64.unpack_from(raw, 40)[0]
        window = _U64.unpack_from(raw, 64)[0]
        if not window:
            raise ValueError('invalid channel snapshot dimensions')
        event = self.prototype.copy()
        if 'first_progress_observed_mono_ns' in event:
            first = _U64.unpack_from(raw, 80)[0]
            if not start <= first < stamp:
                raise ValueError('first progress is outside the observed operation')
            event['first_progress_observed_mono_ns'] = first
        event['mono_ns'], event['op_count'] = stamp, op
        event['start_mono_ns'], event['duration_ns'] = start, max(0, stamp - start)
        if self.bandwidth is not None:
            duration = event['duration_ns']
            event['busbw_gbps'] = self.bandwidth / duration if duration else 0.0
        event['channels'] = ChannelMetrics(payload, window, ring, tree)
        self.payload, self.ring = payload, ring
        return event


class WaitDecoder:
    """Join wait records and publish only complete progress observations."""

    def __init__(self, defer_channels=False):
        self.pending = {}
        self.fragments = {}
        self.defer_channels = defer_channels
        self._headers = {}
        self._ring = None

    def _record(self, e, raw):
        """One validated V1 layout per kind. No pending key or channel view is reused."""
        # Exclude every dynamic word. Header identity includes the exact
        # type, rank, world, operation signature, mode, layout and reason.
        # The first sample, every fence and every native P2P record goes
        # through the general decoder, including its extra field checks.
        header = raw[:24], raw[48:64], raw[72:80], raw[88:Event.channels.offset]
        previous = self._headers.get(e.type)
        if previous is None or previous[0] != header:
            record = decode_event(e, raw)
            if not record.get('coverage') and not record.get('native_p2p'):
                template = record.copy()
                template.pop('channels', None)
                self._headers[e.type] = header, template
            return record
        record = previous[1].copy()
        record['mono_ns'], record['op_count'] = e.nowNs, e.seq
        if e.type != 2:
            if not e.windowNs:
                raise ValueError('invalid channel snapshot dimensions')
            start, stamp = e.startNs, e.nowNs
            duration = max(0, stamp - start)
            record['start_mono_ns'], record['duration_ns'] = start, duration
            if 'first_progress_observed_mono_ns' in record:
                first = (e.frameChannels << 32) | e.frameBytes
                if not start <= first < stamp:
                    raise ValueError('first progress is outside the observed operation')
                record['first_progress_observed_mono_ns'] = first
            record['channels'] = ChannelMetrics(channel_payload(raw, e.nChannels), e.windowNs)
            if e.type == 4:
                factor = 2.0 if record['op'] == 'AllReduce' else 1.0
                record['busbw_gbps'] = e.bytes * factor * (e.nranks - 1) / e.nranks / duration if duration else 0.0
        return record

    def consume(self, raw):
        e = parse_event(raw)
        part = fragment_info(e) if e.version == FRAGMENT_VERSION else None
        if e.type == 1 and e.startNs:
            raise ValueError('new device-frame format requires decode_frame_wait.py')
        # Legacy coverage gaps and directional Ring probes share kind 7.
        if e.type == RING_WAIT and e.version == 1 and not e.nChannels and e.reserved not in (3, 4):
            return decode_event(e, raw)
        if e.type in (RING_WAIT, TREE_WAIT):
            if (e.magic != 0x444c4343 or e.nranks < 1 or e.rank >= e.nranks or
                    not 1 <= e.nChannels <= RECORD_CHANNELS or
                    (part is None and (e.version != 1 or e.reserved not in (3, 4)))):
                raise ValueError('invalid directional wait record')
            key = progress_key(e, e.reserved) if part is None else (*progress_key(e, part[0]), *part[1:])
            if key in self.pending or len(self.pending) >= 4096:
                raise ValueError('duplicate or excessive unmatched wait records')
            payload = channel_payload(raw, e.nChannels)
            peers = {}
            if e.type == RING_WAIT:
                # A block boundary may split a pair. Even on a topology hit,
                # check its pending key and attach this record's entire payload.
                identity = (e.nranks, _RING_TOPOLOGY[e.nChannels].unpack(payload))
                if self._ring is not None and self._ring[0] == identity:
                    peers = self._ring[1].copy()
                else:
                    for cid, prev, _, _, nxt in WAIT_CHANNEL_FIELDS.iter_unpack(payload):
                        if cid in peers or not 0 <= cid < MAX_CHANNELS or not 0 <= prev < e.nranks or nxt >= e.nranks:
                            raise ValueError('invalid Ring-wait channel or neighbor')
                        peers[cid] = prev
                    self._ring = identity, peers.copy()
            else:
                for cid, parent, c0, c1, c2, reserved, *counts in TREE_WAIT_CHANNEL_FIELDS.iter_unpack(payload):
                    neighbors = (parent, c0, c1, c2)
                    active = [p for p in neighbors if p != -1]
                    if (cid in peers or not 0 <= cid < MAX_CHANNELS or reserved or
                            len(set(active)) != len(active) or
                            any(not 0 <= p < e.nranks or p == e.rank for p in active) or
                            any(counts[i] or counts[i + 4] for i, p in enumerate(neighbors) if p == -1)):
                        raise ValueError('invalid Tree-wait channel or neighbor')
                    peers[cid] = parent
            self.pending[key] = (e.type, peers, payload)
            return None
        if self.defer_channels and type(raw) is bytes and e.version == 1 and e.type in (2, 3, 4):
            record = self._record(e, raw)
        else:
            record = decode_event(e, raw, allow_fragment=part is not None)
        if record.get("native_p2p"):
            return record
        if e.type == RANK_STREAM_LOST or (e.type == 6 and record['reason'] == 'agent_reconnect'):
            stream = e.hash, e.rank
            for key in [key for key in self.pending if key[:2] == stream]:
                del self.pending[key]

            for key in [key for key in self.fragments if key[:2] == stream]:
                del self.fragments[key]
        elif e.type == 1:
            record['wait_frame_bytes'] = e.count
            record['wait_requested'] = bool(e.count)
        elif e.type in (3, 4) and record.get('coverage') not in ('completion_only', 'plan_completion_only'):
            channels = record['channels']
            layout = text(e.reason)
            record['wait_probe'] = layout == 'ring_wait_v1'
            if layout == 'tree_wait_v1':
                record['tree_wait_probe'] = True
            if record['wait_probe'] or record.get('tree_wait_probe'):
                key = progress_key(e, e.type)
                if part is not None:
                    key = (*key, *part[1:])
                wait = self.pending.pop(key, None)
                parents = channels.parents()
                if record['wait_probe']:
                    if wait is None or wait[0] != RING_WAIT or wait[1].keys() != parents.keys():
                        raise ValueError('missing or inconsistent Ring-wait pair')
                    channels.wait_payload = wait[2]
                else:
                    if wait is None or wait[0] != TREE_WAIT or wait[1] != parents:
                        raise ValueError('missing or inconsistent Tree-wait pair')
                    channels.tree_wait_payload = wait[2]
            if part is not None:
                record = self.join_fragments(progress_key(e, e.type), part[1], part[2], record)
                if record is None:
                    return None
            if not self.defer_channels:
                record['channels'] = list(record['channels'])
        return record

    def join_fragments(self, key, index, total, record):
        header = {k: v for k, v in record.items() if k not in ('channels', 'n_channels')}
        if index == 0:
            if key in self.fragments or len(self.fragments) >= 4096:
                raise ValueError('duplicate or excessive progress fragments')
            self.fragments[key] = (total, header, [])
        current = self.fragments.get(key)
        if current is None:
            raise ValueError('out of order progress fragment')
        expected, first, channels = current
        if expected != total or len(channels) != index or first != header:
            raise ValueError('inconsistent progress fragments')
        channels.append(record['channels'])
        if len(channels) < total:
            return None
        del self.fragments[key]
        payload = b''.join(chunk.payload for chunk in channels)
        ids = [cid for cid, _ in CHANNEL_PARENTS.iter_unpack(payload)]
        if ids[0] < 0 or ids[-1] >= MAX_CHANNELS or ids != list(range(ids[0], ids[0] + len(ids))):
            raise ValueError('invalid channels in progress fragments')
        wait = b''.join(chunk.wait_payload for chunk in channels) if first['wait_probe'] else None
        tree = b''.join(chunk.tree_wait_payload for chunk in channels) if first.get('tree_wait_probe') else None
        return dict(first, n_channels=len(ids), channels=ChannelMetrics(payload, channels[0].window_ns, wait, tree))

    def finish(self):
        if self.pending:
            raise ValueError('unmatched final wait records')
        if self.fragments:
            raise ValueError('incomplete final progress fragments')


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


def follow(source_dir, target_dir, interval, decoder_factory=WaitDecoder):
    source_dir, target_dir = Path(source_dir), Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    offsets, outputs, decoders = {}, {}, {}
    stopping = False

    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        while True:
            final_pass = stopping
            for source in sorted(source_dir.glob('ccld-*.ccldbin')):
                if source not in outputs:
                    outputs[source] = (target_dir / (source.stem + '.jsonl')).open('x')
                    offsets[source], decoders[source] = 0, decoder_factory()
                with source.open('rb') as stream:
                    stream.seek(offsets[source])
                    while True:
                        raw = stream.read(RECORD_BYTES)
                        if len(raw) < RECORD_BYTES:
                            if final_pass and raw:
                                raise ValueError(f'{source}: incomplete final binary record')
                            break
                        record = decoders[source].consume(raw)
                        if record is not None:
                            outputs[source].write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')
                        offsets[source] += RECORD_BYTES
                outputs[source].flush()
            if final_pass:
                for decoder in decoders.values():
                    decoder.finish()
                return
            if not stopping:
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
