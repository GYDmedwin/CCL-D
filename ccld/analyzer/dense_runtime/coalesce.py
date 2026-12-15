"""Forward evidence from queued, inactive AllReduce work without repeating empty counters.

The node keeps paired records in wire order. Only identical Ring/Simple zero-progress
observations behind an open operation are coalesced. Never suppress the frontier,
a transition, an entry, a completion, an unsupported format, or a loss.
"""
from collections import Counter, OrderedDict
from struct import Struct
from ccld.tools.decode_ccld_binary import RECORD_BYTES, Event

_HEAD = Struct('<IIIIQQQQQQQII')
_CH = Struct('<ii6Q')
_CHANNEL_OFFSET = Event.channels.offset
_ZERO = bytes(48)


class QueuedSnapshots:
    def __init__(self, send, *, min_world=8, refresh_ns=100_000_000, limit=4096):
        if not (2 <= min_world and 0 < refresh_ns <= 500_000_000 and 1 <= limit <= 16384):
            raise ValueError('invalid queued snapshot bounds')
        self.send = send
        self.min_world = min_world
        self.refresh = refresh_ns
        self.limit = limit
        self.active = {}
        self.keys = OrderedDict()
        self.held = None
        self.stats = Counter()

    def flush(self):
        if self.held:
            raw, _ = self.held
            self.held = None
            self.send(raw)

    def _idle(self, wait, snap):
        channels = int.from_bytes(snap[100:104], 'little')
        if (not 1 <= channels <= 32 or wait[100:104] != snap[100:104]
                or snap[168:184].split(b'\0', 1)[0] != b'AllReduce'
                or snap[184:200].split(b'\0', 1)[0] != b'Ring'
                or snap[200:216].split(b'\0', 1)[0] != b'Simple'
                or snap[232:248].split(b'\0', 1)[0] != b'ring_wait_v1'):
            return False
        for i in range(_CHANNEL_OFFSET, _CHANNEL_OFFSET + channels * _CH.size, _CH.size):
            if (snap[i+8:i+56] != _ZERO or wait[i+8:i+24] != _ZERO[:16]
                    or snap[i:i+4] != wait[i:i+4]):
                return False
        return True

    def _pair(self, prefix, raw, header, state):
        now = header[6]
        self.stats['queued_pairs'] += 1
        # Exclude only the sample timestamp and reporting interval. Compare
        # the complete counters and source identity, including stream generation.
        if (state and prefix[:32] == state[0][:32] and prefix[40:] == state[0][40:]
                and raw[:32] == state[1][:32] and raw[40:64] == state[1][40:64]
                and raw[72:] == state[1][72:]
                and _HEAD.unpack_from(raw)[10] and now > state[4]):
            state[4] = now
            if state[2] >= 2 and now - state[3] < self.refresh:
                self.stats['coalesced_pairs'] += 1
                return
            state[2] += 1
            state[3] = now
        elif self._idle(prefix, raw):
            state[:] = [prefix, raw, 1, now, now]
        else:
            state.clear()
        self.send(prefix)
        self.send(raw)

    def append(self, raw):
        if len(raw) != RECORD_BYTES:
            self.flush()
            return self.send(raw)
        header = _HEAD.unpack_from(raw)
        magic, version, kind, reserved, comm, n, t, _, _, _, _, rank, world = header
        k = comm, rank, n
        stream = comm, rank
        if self.held:
            prefix, old = self.held
            self.held = None
            if (kind == 3 and header[:2] == old[:2] and header[4:7] == old[4:7]
                    and header[-2:] == old[-2:] and k in self.keys):
                return self._pair(prefix, raw, header, self.keys[k])
            self.send(prefix)
        if magic == 0x444c4343 and (kind in (1, 6, 8, 11) or (kind==7 and reserved not in (3,4))):
            for number in self.active.pop(stream, {}):
                self.keys.pop((comm, rank, number), None)
            return self.send(raw)
        if magic != 0x444c4343 or world < self.min_world or n >> 63:
            return self.send(raw)
        if kind == 2:
            if len(self.keys) >= self.limit:
                # A missing predecessor is conservative. Disable compression
                # until a subsequent pair of fully observed entries.
                self.active.clear()
                self.keys.clear()
                self.stats['capacity_reset'] += 1
            self.active.setdefault(stream, {})[n] = None
            self.keys[k] = []
        elif kind == 4:
            self.keys.pop(k, None)
            known = self.active.get(stream)
            if known:
                known.pop(n, None)
                if not known:
                    del self.active[stream]
        elif (version == 1 and kind == 7 and reserved == 3 and k in self.keys
                and n > next(iter(self.active[stream]))):
            self.held = (raw, header)
            return
        elif k in self.keys:
            self.keys[k].clear()
        self.send(raw)
