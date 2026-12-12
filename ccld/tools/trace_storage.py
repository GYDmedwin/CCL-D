"""Versioned, block-checked offline traces. The native event ABI is unchanged."""

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import struct
import zlib

if __package__:
    from .decode_ccld_binary import Event, RECORD_BYTES, BUILTIN_REDUCTION, REDUCTIONS
else:
    from decode_ccld_binary import Event, RECORD_BYTES, BUILTIN_REDUCTION, REDUCTIONS

try:
    import zstandard as zstd
except ImportError:
    zstd = None

MAGIC = b"CCLDTR01"
FILE = struct.Struct("<8sBQ")
BLOCK = struct.Struct("<BIII")  # codec, stored, expanded, crc32 of plaintext
EOF = bytes(BLOCK.size)
MAX_BLOCK = 4 << 20
MODES = ("ring", "compact", "full")
CODECS = ("none", "zlib", "zstd")
OPS = (b"AllReduce", b"ReduceScatter", b"AllGather", b"Broadcast", b"Reduce")
DTYPES = tuple(
    b"nccl" + s
    for s in (
        b"Bfloat16",
        b"Float16",
        b"Float32",
        b"Float64",
        b"Int8",
        b"Uint8",
        b"Int32",
        b"Uint32",
        b"Int64",
        b"Uint64",
        b"BFloat16",
    )
)
ALGOS = (b"Ring", b"Tree")
PROTOS = (b"Simple", b"LL", b"LL128")
# Keep the exact positions of admission and completion even for interleaved work.
# The completion references its entry index in this block. Times are nanoseconds.
ENTER = struct.Struct("<B5QII3B")
DONE = struct.Struct("<BIIBBB")
assert ENTER.size + DONE.size == 64
RAW = b"R"
FORMAT_ERRORS = (struct.error, IndexError, zlib.error) + ((zstd.ZstdError,) if zstd else ())


@dataclass(frozen=True)
class Settings:
    mode: str = "ring"
    ring_mb: int = 64
    codec: str = "auto"
    slow_ms: int = 160
    timeout_ms: int = 10_000

    def __post_init__(self):
        if self.mode not in MODES or self.codec not in ("auto", *CODECS):
            raise ValueError("unknown trace mode or compression")
        if self.ring_mb < 1 or self.slow_ms < 1 or self.timeout_ms < 1:
            raise ValueError("trace limits must be positive")
        if self.codec == "zstd" and zstd is None:
            raise ValueError("zstandard is unavailable, use auto or zlib")

    @classmethod
    def env(cls):
        get = os.environ.get
        return cls(
            get("CCLD_TRACE_STORAGE_MODE", "ring"),
            int(get("CCLD_TRACE_RING_MB", "64")),
            get("CCLD_TRACE_COMPRESSION", "auto"),
            int(get("CCLD_TRACE_SLOW_MS", "160")),
            int(get("CCLD_TRACE_TIMEOUT_MS", "10000")),
        )

    @property
    def compression(self):
        if self.mode == "ring":
            return "none"
        return ("zstd" if zstd else "zlib") if self.codec == "auto" else self.codec


def pair(start, end, index, limit):
    duration = end.nowNs - end.startNs
    if (
        start.rank >= start.nranks
        or not start.nowNs
        or start.nowNs != end.startNs
        or not 0 <= duration < min(limit, 1 << 32)
        or start.version != 1
        or end.version != 1
        or end.reason
        or not end.windowNs
        or not 1 <= end.nChannels <= 32
        or (start.mode | end.mode) & (1 << 29)
    ):
        return

    def identity(e):
        return (
            e.nranks,
            e.count,
            e.bytes,
            e.op,
            e.datatype,
            e.frameGroups if e.mode & BUILTIN_REDUCTION else 0,
        )

    if identity(start) != identity(end):
        return
    red = identity(end)[-1]
    if red > len(REDUCTIONS) or ((start.mode | end.mode) & BUILTIN_REDUCTION and not red):
        return
    try:
        return (
            ENTER.pack(
                69,
                start.hash,
                start.seq,
                start.nowNs,
                end.count,
                end.bytes,
                start.rank,
                start.nranks,
                OPS.index(end.op),
                DTYPES.index(end.datatype),
                red,
            ),
            DONE.pack(
                68, index, duration, ALGOS.index(end.algorithm), PROTOS.index(end.protocol), end.nChannels
            ),
        )
    except ValueError:
        return  # unknown labels keep their complete payload


def compact(rows, limit):
    # Fail open to full evidence for every incomplete or nontrivial operation.
    entries, excluded, result = {}, set(), []
    for i, (raw, protected) in enumerate(rows):
        e = Event.from_buffer_copy(raw)
        key = e.hash, e.rank, e.seq
        result.append(RAW + raw)
        if protected or e.type in (3, 6, 7, 10) or e.version != 1:
            excluded.add(key)
        if e.type == 2:
            if key in entries:
                excluded.add(key)
            entries[key] = i, e
        elif e.type == 4 and key in entries and key not in excluded:
            j, entry = entries.pop(key)
            encoded = pair(entry, e, j, limit)
            if encoded:
                result[j], result[i] = encoded
    return b"".join(result)


def expand(data):
    pending = {}
    offset = index = 0
    while offset < len(data):
        kind = data[offset : offset + 1]
        if kind == RAW:
            end = offset + 1 + RECORD_BYTES
            if end > len(data):
                raise ValueError("short raw event in compact block")
            yield data[offset + 1 : end]
            offset = end
        elif kind == b"E":
            _, comm, op, start, count, size, rank, world, name, dtype, reduction = ENTER.unpack_from(
                data, offset
            )
            if rank >= world or reduction > len(REDUCTIONS):
                raise ValueError("invalid compact entry")
            record = dict(
                event="entered",
                comm_hash=f"{comm:016x}",
                op_count=op,
                mono_ns=start,
                count=count,
                bytes=size,
                rank=rank,
                world_size=world,
                op=OPS[name].decode(),
                datatype=DTYPES[dtype].decode(),
                trace_detail="summary",
            )
            if reduction:
                record["reduction_op"] = REDUCTIONS[reduction - 1]
            pending[index] = record.copy()
            yield record
            offset += ENTER.size
        elif kind == b"D":
            _, ref, duration, algo, protocol, channels = DONE.unpack_from(data, offset)
            if ref not in pending or not 1 <= channels <= 32:
                raise ValueError("orphan compact completion")
            record = pending.pop(ref)
            start = record["mono_ns"]
            world = record["world_size"]
            factor = 2 if record["op"] == "AllReduce" else 1
            yield dict(
                record,
                event="complete",
                start_mono_ns=start,
                mono_ns=start + duration,
                duration_ns=duration,
                algorithm=ALGOS[algo].decode(),
                protocol=PROTOS[protocol].decode(),
                busbw_gbps=record["bytes"] * factor * (world - 1) / world / duration if duration else 0.0,
                n_channels=channels,
                channels=[],
            )
            offset += DONE.size
        else:
            raise ValueError("unknown compact record")
        index += 1
    if pending:
        raise ValueError("incomplete compact pair")


class TraceWriter:
    """One stream per training process across all of its communicators."""

    def __init__(self, path, settings=None):
        self.path = Path(path)
        self.path.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.settings = settings or Settings.env()
        self.codec = self.settings.compression
        self.compressor = zstd.ZstdCompressor(level=1) if self.codec == "zstd" else None
        self.ring = self.settings.mode == "ring"
        self.quarter = self.settings.ring_mb * (1 << 18)
        self.seq = 0
        self.pending = []
        self.protect_until = -1
        self._open()

    def _open(self):
        self.file = (self.path / f"{self.seq:016d}.ccldt").open("xb")
        self.file.write(FILE.pack(MAGIC, MODES.index(self.settings.mode), self.seq))

    def _seal(self):
        self.file.write(EOF)
        self.file.close()

    def _write(self, plain):
        encoded = plain
        if self.codec == "zstd":
            encoded = self.compressor.compress(plain)
        elif self.codec == "zlib":
            encoded = zlib.compress(plain, 1)
        if len(encoded) >= len(plain):
            encoded = plain
        codec = CODECS.index(self.codec) if encoded is not plain else 0
        self.file.write(BLOCK.pack(codec, len(encoded), len(plain), zlib.crc32(plain)))
        self.file.write(encoded)

    def append(self, raw):
        if len(raw) != RECORD_BYTES or raw[:4] != b"CCLD":
            raise ValueError("expected one native CCL-D event")
        if self.settings.mode == "compact":
            ts = struct.unpack_from("<Q", raw, 32)[0]
            self.pending.append((raw, ts <= self.protect_until))
            # Delay decisions by one half-block for evidence arriving after completion.
            if len(self.pending) == 1024:
                self._compact(512)
        elif self.ring:
            self.pending.append(raw)
            if len(self.pending) >= 64:
                self.flush()
        else:
            self.pending.append(raw)
            if len(self.pending) >= 512:
                self.flush()

    def _compact(self, count):
        self._write(compact(self.pending[:count], self.settings.slow_ms * 1_000_000))
        del self.pending[:count]

    def flush(self):
        if self.settings.mode == "compact":
            if self.pending:
                self._compact(len(self.pending))
        elif self.ring:
            while self.pending:
                space = (self.quarter - self.file.tell() - 2 * BLOCK.size) // RECORD_BYTES
                if space < 1:
                    self._seal()
                    self.seq += 1
                    if self.seq >= 4:
                        (self.path / f"{self.seq-4:016d}.ccldt").unlink()
                    self._open()
                    continue
                self._write(b"".join(self.pending[:space]))
                del self.pending[:space]
        elif self.pending:
            self._write(b"".join(self.pending))
            self.pending.clear()
        self.file.flush()

    def alert(self, target, now_ns):
        if self.ring:
            self.flush()
            target = Path(target)
            target.mkdir(mode=0o700, parents=True, exist_ok=False)
            for f in sorted(self.path.glob("*.ccldt")):
                dest = target / f.name
                if f == Path(self.file.name):
                    shutil.copyfile(f, dest)
                    with dest.open("ab") as snapshot:
                        snapshot.write(EOF)
                else:
                    try:
                        os.link(f, dest)
                    except OSError:
                        shutil.copyfile(f, dest)
        elif self.settings.mode == "compact":
            self.pending = [(raw, True) for raw, _ in self.pending]
            self.protect_until = max(self.protect_until, now_ns + 250_000_000)
            self.flush()

    def close(self):
        if not self.file.closed:
            self.flush()
            self._seal()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def unpack_block(codec, encoded, size):
    if codec == 0:
        return encoded
    if codec == 1:
        decoder = zlib.decompressobj()
        data = decoder.decompress(encoded, size + 1)
        if not decoder.eof or decoder.unused_data:
            raise ValueError("broken zlib trace block")
        return data
    if codec != 2 or zstd is None:
        raise ValueError("unsupported trace codec or missing zstandard")
    if zstd.frame_content_size(encoded) != size:
        raise ValueError("zstd size mismatch")
    return zstd.ZstdDecompressor(max_window_size=8192).decompress(
        encoded, max_output_size=size, allow_extra_data=False
    )


def read_items(path):
    """Yield native bytes or a decoded summary in original per-rank order."""
    with Path(path).open("rb") as stream:
        header = stream.read(FILE.size)
        if header[:8] != MAGIC:
            stream.seek(0)
            while raw := stream.read(RECORD_BYTES):
                if len(raw) != RECORD_BYTES:
                    raise ValueError("incomplete native event")
                if raw[:4] != b"CCLD":
                    raise ValueError("bad or truncated native event")
                yield raw
            return
        if len(header) != FILE.size:
            raise ValueError("truncated CCL-D trace header")
        _, mode, generation = FILE.unpack(header)
        if mode >= len(MODES) or (mode != 0 and generation):
            raise ValueError("invalid trace header")
        while True:
            block = stream.read(BLOCK.size)
            if block == EOF:
                if stream.read(1):
                    raise ValueError("data after trace footer")
                return
            if len(block) != BLOCK.size:
                raise ValueError("missing trace footer or truncated block")
            codec, packed, size, crc = BLOCK.unpack(block)
            if not 0 < packed <= size <= MAX_BLOCK:
                raise ValueError("invalid trace block length")
            encoded = stream.read(packed)
            if len(encoded) != packed:
                raise ValueError("truncated trace block")
            try:
                data = unpack_block(codec, encoded, size)
                if len(data) != size or zlib.crc32(data) != crc:
                    raise ValueError("trace size or checksum mismatch")
                if mode == 1:
                    yield from expand(data)
                else:
                    if size % RECORD_BYTES:
                        raise ValueError("misaligned native block")
                    for offset in range(0, size, RECORD_BYTES):
                        yield data[offset : offset + RECORD_BYTES]
            except FORMAT_ERRORS as exc:
                raise ValueError("corrupt trace block") from exc


def sources(path):
    """Exclude independently frozen copies when reading a live set."""
    root = Path(path)
    if root.is_file():
        return [root]
    if root.parent.name == "snapshots" and not (root / "SEALED").exists():
        raise ValueError("incomplete trace snapshot")
    if (root / "active").is_dir():
        root = root / "active"
    found = sorted(
        f
        for f in root.rglob("*")
        if f.suffix in (".ccldt", ".ccldbin") and "snapshots" not in f.relative_to(root).parts
    )
    if not found:
        raise ValueError("trace directory contains no data")
    if len({f.suffix for f in found}) > 1:
        raise ValueError("select one of the original or archived streams")
    expected = {}
    for f in found:
        if f.suffix != ".ccldt":
            continue
        with f.open("rb") as stream:
            data = stream.read(FILE.size)
        if len(data) != FILE.size or data[:8] != MAGIC:
            raise ValueError("invalid archive header")
        _, mode, generation = FILE.unpack(data)
        if mode == 0:
            if generation != expected.get(f.parent, generation):
                raise ValueError("nonconsecutive ring segments")
            expected[f.parent] = generation + 1
    return found


def events(paths, decoder=None):
    if decoder is None:
        if __package__:
            from .decode_async_wait import WaitDecoder
        else:
            from decode_async_wait import WaitDecoder
        decoder = WaitDecoder()
    for path in paths:
        for item in read_items(path):
            record = item if isinstance(item, dict) else decoder.consume(item)
            if record is not None:
                yield record
    decoder.finish()
