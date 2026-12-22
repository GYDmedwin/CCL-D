"""Optional lossless fast path. Only a whole, validated row can use this path."""
import ctypes as C
import struct
import sys
from pathlib import Path
from functools import lru_cache

from .exchange_progress import Observations
from ..tools.decode_ccld_binary import RECORD_BYTES, decode_record

_HEADER = struct.Struct('<6Q8x5I4xI')
_popcount = getattr(int, 'bit_count', lambda m: bin(m).count('1'))
_PROGRESS = struct.Struct('<ii6Q')


@lru_cache(maxsize=1)
def native():
    if sys.byteorder != 'little':
        return None
    try:
        lib = C.CDLL(str(Path(__file__).with_name('_exchange_batch.so')))
        if lib.ccld_exchange_abi_v1() != RECORD_BYTES:
            return None
        for fn, ret, args in (
                (lib.ccld_exchange_scan_v2, None, [C.c_char_p, C.c_size_t, C.c_void_p, C.c_void_p]),
                (lib.ccld_exchange_declared, C.c_int, [C.c_char_p, C.c_size_t, C.c_uint]),
                (lib.ccld_exchange_seal, C.c_int, [C.c_char_p, C.c_size_t, C.c_uint,
                                                    C.c_char_p, C.c_size_t, C.c_void_p])):
            fn.restype, fn.argtypes = ret, args
        return lib
    except (OSError, AttributeError):
        return None


class _Terminal:
    """Retain each exact part count, credit/data wait, bytes and local ticks."""
    def __init__(self, blocks):
        self.blocks, self.index = blocks, None

    def __getitem__(self, key):
        r, idx = key
        if self.index is None:
            self.index = {}
            for raw in self.blocks:
                owner, _, base = struct.unpack_from('<III', raw, 72)
                self.index.setdefault((owner, base), []).append(raw)
        for raw in self.index[r, idx//64*32]:
            if raw[56 + idx%64//8] & (1 << (idx % 8)):
                vals = _PROGRESS.unpack_from(raw, 296 + 56*(idx//2 % 32))
                d = idx % 2
                return vals[2+d], vals[4+d], vals[6+d], (vals[1] >> (8*d)) & 255
        raise KeyError(key)

    def items(self):
        for raw in self.blocks:
            r, _, base, count = struct.unpack_from('<4I', raw, 72)
            mask, = struct.unpack_from('<Q', raw, 56)
            for i in range(count):
                pair = _PROGRESS.unpack_from(raw, 296+56*i)
                for d in (0, 1):
                    if mask & (1 << (2*i+d)):
                        yield (r, 2*(base+i)+d), (pair[2+d], pair[4+d], pair[6+d],
                                                     (pair[1] >> (8*d)) & 255)


class _Observations(Observations):
    def validate_final(self, x):
        # seal() is a prerequisite to the fast _result() path.
        return 'complete' if self.sealed_tails is not None else 'partial'


class Packed:
    """A reversible representation sharing the ordinary book's capacity and FIFO."""
    gaps = conflict = reported = False
    unknown = mismatches = 0
    sealed = False

    def __init__(self, seq, op, n):
        self.seq, self.op, self.n = seq, op, n
        self.cells = self.directions = self.matched = 0
        self.starts, self.rows, self.seen = {}, {}, {}
        self.has_snapshots = False
        self.probe = _Observations()
        self.probe.sealed_tails = None
        self.raw, self.ends = [], []
        self.declarations = None

    def complete_rows(self):
        return len(self.rows) == self.n

    def unpack(self, factory, validate):
        ordinary = factory(self.n, self.op)
        for data in self.raw:
            row = decode_record(data)
            ordinary.add(row, validate(row))
        if self.has_snapshots:
            # Only the ordinary endpoint state survives; no snapshot replay
            # list can grow with the length of a hang.
            snap = self.probe
            ordinary.probe.active = snap.active
            ordinary.probe.queued = snap.queued
            ordinary.probe.pending = snap.pending
            ordinary.probe.bad_clock |= snap.bad_clock
            ordinary.probe.announced = snap.announced
            ordinary.cells += len(snap.pending)
            for r,stamp in self.starts.items():
                ordinary.conflict |= ordinary.starts.setdefault(r,stamp) != stamp
        return ordinary

    def observe_snapshot(self, row):
        if (row['world_size'] != self.n or row['op'] != self.op or
                self.starts.setdefault(row['rank'],row['start_mono_ns']) != row['start_mono_ns']):
            return False
        self.has_snapshots = True
        size = len(self.probe.pending)
        self.probe.add(row)
        self.cells += len(self.probe.pending) - size
        return True

    def snapshot(self, raw, header, queued, active):
        """Keep only the state consumed by Observations.add on transient parts.

        The native validator has checked *all* fields including inactive
        directions. A final uses the full counters and a separate byte check.
        """
        _, _, stamp, start, _, _, r, n, base, _, _, mode = header
        if (self.n != n or self.op != ('AllToAll' if mode == 1 else 'AllToAllv')
                or self.starts.setdefault(r, start) != start):
            return False
        self.has_snapshots = True
        obs = self.probe
        if queued:
            obs.queued[r] = max(obs.queued.get(r, 0), stamp)
        elif active:
            obs.active[r] = max(obs.active.get(r, 0), stamp)
            before = len(obs.pending)
            while active:
                bit = active & -active
                i = bit.bit_length() - 1
                values = _PROGRESS.unpack_from(raw, 296 + (i // 2) * 56)
                obs.observe_running((r, 2*base+i), values[2+i%2], stamp, values[4+i%2])
                active ^= bit
            self.cells += len(obs.pending)-before
        return True

    def push(self, lib, data, header, kind):
        # False requests a lossless replay (including the current record).
        self.raw.append(data)
        _, _, stamp, start, prev, mask, r, n, base, size, _, mode = header
        if (self.n != n or self.op != ('AllToAll' if mode == 1 else 'AllToAllv')
                or self.starts.setdefault(r, start) != start):
            return False
        if kind == 1:
            if r in self.rows:
                return False
            self.rows[r] = data
            self.probe.previous[r] = prev or None
            self.cells += n
            if len(self.rows) == n:
                block = self.declarations = b''.join(self.rows[i] for i in range(n))
                status = lib.ccld_exchange_declared(block, len(block), n)
                if not status or (status == 2 and mode == 1):
                    return False
                self.matched = n*n
        else:
            key = r, base
            prior = self.seen.get(key, 0)
            if prior & mask:
                return False
            self.seen[key] = prior | mask
            self.ends.append(data)
            self.probe.ends[r] = max(stamp, self.probe.ends.get(r, 0))
            count = _popcount(mask)
            self.directions += count
            self.cells += count + (not prior)
        if self.declarations is not None and self.directions == 2*n*(n-1):
            block = b''.join(self.ends)
            tails = (C.c_uint64 * 3)()
            if not lib.ccld_exchange_seal(self.declarations, len(self.declarations), n,
                                           block, len(block), tails):
                return False
            self.probe.sealed_tails = tuple(tails)
            self.probe.terminal = _Terminal(self.ends)
            if self.has_snapshots:
                if self.probe.bad_clock:
                    return False
                for key, period in self.probe.pending.items():
                    if period[0]>self.probe.terminal[key][0]:
                        return False
            self.sealed = True
        return True


def dispatch(analysis, decoder, records, regular):
    if (not records or type(records) is not bytes or len(records) % RECORD_BYTES
            or 15 not in records[8::RECORD_BYTES]):
        return False
    lib = native()
    if lib is None:
        return False
    flags = (C.c_ubyte * (len(records)//RECORD_BYTES))()
    active = (C.c_uint64 * len(flags))()
    lib.ccld_exchange_scan_v2(records, len(records), flags, active)
    begin = 0
    book = analysis.exchanges
    for i, kind in enumerate(flags):
        if not kind:
            continue
        off = i*RECORD_BYTES
        if off != begin:
            regular(decoder, records[begin:off])
        begin = off+RECORD_BYTES
        analysis.events['exchange'] += 1
        book.add_packed(lib, records[off:begin], _HEADER.unpack_from(records, off+16), kind, active[i])
    if begin < len(records):
        regular(decoder, records[begin:])
    return True
