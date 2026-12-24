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
        lib.vector_ingest = _vector_api(lib)
        if hasattr(lib, 'ccld_receiver_controls_v1'):
            lib.ccld_receiver_controls_v1.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
            lib.ccld_receiver_controls_v1.restype = C.c_size_t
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
        ordinary.reported = self.reported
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
            ordinary.probe.rx_complete = snap.rx_complete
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
        if not queued:
            rx = header[5] & 0xaaaaaaaaaaaaaaaa
            seen = obs.rx_complete.get(r, 0)
            while rx:
                i = ((rx & -rx).bit_length() - 1)//2
                v = _PROGRESS.unpack_from(raw, 296 + i*56)
                if (v[0] >> 8) == 2 and v[3]:
                    seen |= 1 << (base+i)
                rx &= rx-1
            if seen:
                obs.rx_complete[r] = seen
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


def dispatch(analysis, decoder, records, regular, start=0, stop=None):
    if stop is None:
        stop = len(records)
    if (not records or type(records) is not bytes or len(records) % RECORD_BYTES
            or 15 not in records[start+8:stop:RECORD_BYTES]):
        return False
    lib = native()
    if lib is None:
        return False
    if lib.vector_ingest:
        book = analysis.exchanges
        if not hasattr(book, 'router'):
            book.router = _Router()
        book.router.ingest(lib,analysis,decoder,records,regular,start,stop)
        return True
    records = records[start:stop]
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


def _vector_api(lib):
    address, number = C.c_void_p, C.c_uint64
    try:
        for fn, ret, args in (
                (lib.ccld_ingest_v3, C.c_int, [C.c_char_p,C.c_size_t,C.c_size_t,address,number,address]),
                (lib.ccld_slot_new, address, [number,number,C.c_uint,C.c_uint]),
                (lib.ccld_slot_read, None, [address,address,address]),
                (lib.ccld_slot_rx_v1, address, [address]),
                (lib.ccld_slot_delete, None, [address])):
            fn.restype, fn.argtypes = ret, args
        return True
    except AttributeError:
        return False


class _DeferredTerminal(_Terminal):
    """The common case only needs the certified maxima. Copy on first query."""
    def __init__(self, ptr, count, owner):
        self.ptr, self.count, self.owner = ptr, count, owner
        self.index = None

    @property
    def blocks(self):
        if self.owner:
            raw = C.string_at(self.ptr, self.count*RECORD_BYTES)
            self._blocks = [raw[i:i+RECORD_BYTES] for i in range(0,len(raw),RECORD_BYTES)]
            self.owner = None
        return self._blocks


class _Vector(Packed):
    def __init__(self, lib, header, key):
        from weakref import finalize
        n, mode = header[7], header[-1]
        super().__init__(header[1], 'AllToAll' if mode == 1 else 'AllToAllv', n)
        self.key = key
        self.ptr = lib.ccld_slot_new(header[0], self.seq, n, mode)
        if not self.ptr:
            raise MemoryError('exchange state allocation failed')
        self._owner = _Allocation()
        self.release = finalize(self._owner,lib.ccld_slot_delete,self.ptr)
        self.read = lib.ccld_slot_read
        self.read_receives = lib.ccld_slot_rx_v1
        self.fold = getattr(lib, 'ccld_receiver_controls_v1', None)
        self.info, self.addr = (C.c_uint64*9)(), (C.c_void_p*5)()

    def observe_snapshot(self, row):
        return False  # replay before mixing in any unvalidated snapshot

    def may_hang(self, lease):
        self.read(self.ptr,self.info,self.addr)
        return self.info[3] and self.info[1] >= lease

    def _materialize(self):
        m, p = self.info, self.addr
        self.read(self.ptr,m,p)
        self.cells = m[0]
        probe = self.probe
        for r,start,end,prev,active,queued in struct.iter_unpack('<6Q',C.string_at(p[0],48*m[2])):
            self.starts[r] = start
            if end:
                probe.ends[r] = end
            if active:
                probe.active[r] = active
            if queued:
                probe.queued[r] = queued
            if self.sealed:
                probe.previous[r] = prev or None
        if m[3]:
            for r,i,*period in struct.iter_unpack('<7Q',C.string_at(p[1],56*m[3])):
                probe.pending[r,i] = period
        self.has_snapshots = True

    def seal(self):
        self.sealed = True
        self._materialize()
        self.matched = self.n*self.n
        self.directions = 2*self.n*(self.n-1)
        self.probe.sealed_tails = tuple(self.info[6:9])
        if self.fold is not None:
            # First attempt covers up to four partition classes per receiver.
            # Retry with a full bound, never publish a truncated history.
            for width in (min(4, self.n-1), self.n-1):
                buf = C.create_string_buffer(24*self.n*width)
                used = self.fold(self.ptr, buf, len(buf))
                if used <= len(buf):
                    self.probe.receiver_controls = buf[:used]
                    break
            else:
                raise ValueError('invalid sealed receiver profile')
        # Keep the allocation alive for lazy access, without a reference cycle.
        self.probe.terminal = _DeferredTerminal(self.addr[4],self.info[5],self._owner)

    def complete_rows(self):
        return self.sealed

    def unpack(self, factory, validate):
        self._materialize()
        # A live probe may inspect the same FIFO again before it seals.
        # Rebuild from the current prefix exactly once per inspection.
        addr = self.read_receives(self.ptr)
        if addr:
            stride = ((self.n+63)//64)*8
            raw = C.string_at(addr, self.n*stride)
            self.probe.rx_complete = {
                r: int.from_bytes(raw[r*stride:(r+1)*stride], 'little') for r in self.starts}
        self.raw.clear()
        meta, ptr = self.info, self.addr
        for (idx,) in struct.iter_unpack('<I',C.string_at(ptr[2],4*meta[4])):
            addr = ptr[3]+idx*RECORD_BYTES if idx<self.n else ptr[4]+(idx-self.n)*RECORD_BYTES
            self.raw.append(C.string_at(addr,RECORD_BYTES))
        return super().unpack(factory,validate)


class _Allocation:
    pass


class _Router:
    """Direct-mapped cache, not an operation limit. The book owns every slot."""
    def __init__(self):
        self.slots = (C.c_void_p*256)()
        self.owners = [None]*256
        self.out = (C.c_uint64*4)()
        self.accepted = 0

    def forget(self, x):
        i = x.seq & 255
        if self.owners[i] is x:
            self.slots[i] = None
            self.owners[i] = None

    def ingest(self, lib, analysis, decoder, records, regular, start, end):
        book = analysis.exchanges
        pos, count = start//RECORD_BYTES, end//RECORD_BYTES
        while pos < count:
            if lib.ccld_ingest_v3(records,end,pos,self.slots,
                                  book.max_cells-book.cells,self.out):
                raise MemoryError('exchange ingest failed')
            cut, delta, action, slot = self.out
            if cut > pos:
                self.accepted += cut-pos
                analysis.events['exchange'] += cut-pos
                book.packed_records += cut-pos
                book.cells += delta
                pos = cut
            if action in (1,3):
                x = self.owners[slot]
                self.forget(x)
                if action == 1:
                    x.seal()
                    book.packed_seals += 1
                    book._reconcile(x.key)
                else:
                    book._advance(x.key,book._expand(x.key,x))
            book._bound()
            if action in (0,1,3):
                continue
            offset = pos*RECORD_BYTES
            if action == 4:
                stop = pos+1
                while stop<count and records[stop*RECORD_BYTES+8]!=15:
                    stop += 1
                regular(decoder,records[offset:stop*RECORD_BYTES])
                pos = stop
                continue
            header = _HEADER.unpack_from(records,offset+16)
            comm, seq, n = f'{header[0]:016x}', header[1], header[7]
            key = comm,seq,None
            if action == 5 and key not in book.ready and key not in book.recent:
                x = book.pending.get(key)
                if x is None and len(book.pending)<book.max_ops:
                    if book.world.setdefault(comm,n) != n:
                        book.invalid.add(comm)
                    x = book.pending[key] = _Vector(lib,header,key)
                if isinstance(x,_Vector):
                    self.owners[slot] = x
                    self.slots[slot] = x.ptr
                    continue
            # Unknown format, identity change, overlapping masks, or ordinary
            # state. Never infer a match. Replay the FIFO, then this record.
            if action == 2:
                x = book.pending[key]
                book._expand(key,x)
            regular(decoder,records[offset:offset+RECORD_BYTES])
            pos += 1
