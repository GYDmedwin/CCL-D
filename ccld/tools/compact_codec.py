"""Compact rank time spans with raw cursor references for detail recovery."""

from dataclasses import dataclass, replace
from pathlib import Path
import ctypes
import struct
import sys


RECORD_BYTES = 2088
MAX_PULL = 4096
MAGIC = 0x444C4343
COUNTS = struct.Struct("<13I")
GROUP = struct.Struct("<QQQIIII16s16s16s16s")
SPAN = struct.Struct("<QQII")
REDUCTIONS = ("", "sum", "prod", "max", "min", "avg")
KINDS = ("complete_fragment", "comm_init", "entered", "snapshot", "complete", "heartbeat",
         "dropped", "ring_wait", "comm_end", "wait_observation", "tree_wait", "rank_stream_lost")
POSITION_MASK = MAX_PULL - 1
WAIT_PREFIX = 1 << 15
FRAGMENT_SHIFT = 16
MAX_PENDING_FRAGMENTS = 4096
MAX_PARTS = 4


class Encoder:
    def __init__(self, path=None):
        if sys.byteorder != "little":
            raise ValueError("compact encoder requires the existing little-endian event ABI")
        self.library = ctypes.CDLL(str(path or Path(__file__).with_name("_compact_codec_native.so")))
        self.pack = self.library.ccld_pack_spans
        self.pack.argtypes = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t
        self.pack.restype = ctypes.c_int
        self.output = ctypes.create_string_buffer(COUNTS.size + MAX_PULL * (GROUP.size + SPAN.size))

    def __call__(self, raw):
        count, rest = divmod(len(raw), RECORD_BYTES)
        if rest or count > MAX_PULL:
            raise ValueError("invalid input to compact event encoder")
        if not count:
            return b""
        source = (ctypes.c_char_p(raw) if isinstance(raw, bytes)
                  else ctypes.byref(ctypes.c_char.from_buffer(raw)))
        length = self.pack(source, count, self.output, len(self.output))
        if length < 0:
            raise ValueError(f"unsupported compact event batch, encoder status {length}")
        return self.output[:length]


@dataclass(frozen=True, slots=True)
class Operation:
    communicator: str
    ordinal: int
    ranks: int
    profile: tuple


def profile(count, channels, reduction, op, algorithm, protocol, datatype):
    op, datatype, algorithm, protocol = (
        value.split(b"\0", 1)[0].decode().strip().lower()
        for value in (op, datatype, algorithm, protocol)
    )
    if not all((op, datatype, algorithm, protocol)) or not 1 <= channels <= 32 or reduction >= len(REDUCTIONS):
        raise ValueError("invalid compact operation profile")
    return op, count, datatype, algorithm, protocol, channels, REDUCTIONS[reduction]


def decode(body, count):
    if not count and not body:
        return {}, []
    if len(body) < COUNTS.size or not 1 <= count <= MAX_PULL:
        raise ValueError("invalid compact response size")
    counts = COUNTS.unpack_from(body)
    if sum(counts[:-1]) != count or counts[-1] > counts[4] + counts[0]:
        raise ValueError("inconsistent compact record counts")
    result = []
    complete = 0
    offset = COUNTS.size
    seen = set()
    for _ in range(counts[-1]):
        if offset + GROUP.size > len(body):
            raise ValueError("incomplete compact span group")
        comm, ordinal, problem_size, ranks, channels, reduction, spans, *names = GROUP.unpack_from(body, offset)
        if ranks < 1 or spans == 0 or spans > count or offset + GROUP.size + spans * SPAN.size > len(body):
            raise ValueError("invalid compact span group")
        op = Operation(f"{comm:016x}", ordinal, ranks, profile(problem_size, channels, reduction, *names))
        offset += GROUP.size
        rows = []
        for i in range(spans):
            start, end, rank, source = SPAN.unpack_from(body, offset + i * SPAN.size)
            position = source & POSITION_MASK
            parts, index = source >> 24, (source >> FRAGMENT_SHIFT) & 0xff
            if (start > end or rank >= ranks or position in seen or position >= count or
                    source & ((1 << FRAGMENT_SHIFT) - 1) & ~(POSITION_MASK | WAIT_PREFIX) or
                    (parts == 0 and index != 0) or
                    (parts != 0 and (not 2 <= parts <= MAX_PARTS or index >= parts))):
                raise ValueError("invalid or duplicate compact rank span")
            seen.add(position)
            rows.append((rank, start, end, source))
        offset += spans * SPAN.size
        complete += spans
        result.append((op, rows))
    if complete != counts[4] + counts[0] or offset != len(body):
        raise ValueError("incomplete compact span response")
    return {kind: number for kind, number in zip(KINDS, counts[:-1]) if number}, result


class SpanAssembler:
    """Join logical wide-rank completions across group and pull boundaries."""

    def __init__(self):
        self.pending = {}

    def accept(self, operation, rank, start, end, source):
        parts, index = source >> 24, (source >> FRAGMENT_SHIFT) & 0xff
        key = operation.communicator, operation.ordinal, rank
        if not parts:
            if key in self.pending:
                raise ValueError("mixed completion frame versions for a rank")
            return operation
        signature = (parts, start, end, operation.ranks, operation.profile[:5], operation.profile[6])
        current = self.pending.get(key)
        if current is None:
            if len(self.pending) >= MAX_PENDING_FRAGMENTS:
                raise ValueError("excessive compact completion fragments")
            current = self.pending[key] = (signature, {})
        prior, channels = current
        chunk = operation.profile[5]
        if signature != prior or index in channels or (index + 1 < parts and chunk != 32):
            raise ValueError("inconsistent compact completion fragments")
        channels[index] = chunk
        if len(channels) != parts:
            return None
        del self.pending[key]
        return replace(operation, profile=operation.profile[:5] + (sum(channels.values()), operation.profile[6]))
