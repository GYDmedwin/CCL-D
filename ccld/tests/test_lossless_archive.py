"""A local fast completion can be the late rank. Preserve every native bit."""
import asyncio
from functools import partial
from pathlib import Path
import tempfile
import unittest
import zlib

from ccld.analyzer.ccld_analyze import Config, analyze
from ccld.analyzer.dense_runtime import transport
from ccld.tools import trace_storage as storage
from ccld.tools.trace_agent import verify_archive
from ccld.tools.decode_ccld_binary import Event, TREE_WAIT_CHANNEL_FIELDS


def event(kind, rank=0, seq=1):
    return Event(magic=0x444C4343, version=1, type=kind, hash=42, seq=seq, rank=rank,
                 nranks=4, nowNs=10**9 + seq * 100_000_000, host=b"host")


def operation(rank, seq, algorithm, protocol, channels):
    late = seq in (8, 10)
    start = event(2, rank, seq)
    start.op, start.datatype = b"AllReduce", b"ncclFloat32"
    start.count, start.bytes = 131072, 524288
    when = start.nowNs
    if rank == 0 and late:
        start.nowNs += 57_000_000
    yield bytes(start)
    end = Event.from_buffer_copy(start)
    end.startNs, end.nChannels = start.nowNs, channels
    end.algorithm, end.protocol = algorithm, protocol
    for cid in range(channels):
        c = end.channels[cid]
        c.id = cid
        c.parent = ((-1, 2, 0, 1), (2, 3, 1, -1))[cid % 2][rank] if algorithm == b"Tree" else -1
        c.send, c.recv, c.sendChanges, c.recvChanges = 23, 25, 2, 3
        c.sendDelta, c.recvDelta = cid + 4, cid + 7
    if rank and late:
        end.type, end.nowNs, end.windowNs = 3, when + 20_000_000, 20_000_000
        yield bytes(end)
    end.type = 4
    end.nowNs = when + (58_000_000 if late else 1_000_000)
    end.windowNs = end.nowNs - end.startNs
    yield bytes(end)


class ArchiveTests(unittest.TestCase):
    def archive(self, rows, codec="zlib"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "archive"
        with storage.TraceWriter(path, storage.Settings("compact", codec=codec)) as writer:
            for raw in rows:
                writer.append(raw)
        files = storage.sources(path)
        self.assertEqual(list(storage.read_items(files[0])), rows)
        return files

    def test_late_rank_short_completion_is_not_discarded(self):
        for algo in (b"Tree", b"Ring"):
            for proto in (b"LL", b"LL128", b"Simple"):
                for channels in (1, 2, 32):
                    with self.subTest(algo=algo, proto=proto, channels=channels):
                        rows = []
                        for rank in range(4):
                            rows.append(bytes(event(1, rank, 0)))
                            for seq in range(1, 11):
                                rows.extend(operation(rank, seq, algo, proto, channels))
                        records = list(storage.events(self.archive(rows)))
                        final = next(e for e in records if e["rank"] == 0 and
                                     e["op_count"] == 10 and e["event"] == "complete")
                        self.assertEqual(len(final["channels"]), channels)
                        self.assertEqual(final["channels"][0]["tree_parent"], -1)
                        self.assertEqual(final["channels"][0]["send_rate"], 0.5)
                        cfg = Config(baseline_rounds=3, window_s=.02, repeats=2, flush_last_window=True)
                        decisions = analyze(records, cfg)
                        self.assertTrue(any(d.get("op_count") == 10 and d.get("roots") == [0]
                                            and d.get("kind") == "S1" for d in decisions))

    def test_directional_pair_across_blocks(self):
        for tree in (False, True):
            companion = event(10 if tree else 7)
            companion.reserved, companion.nChannels = 4, 1
            final = event(4)
            final.nChannels, final.windowNs, final.startNs = 1, 1000, final.nowNs - 1000
            final.channels[0].parent = -1
            final.protocol = b"Simple"
            if tree:
                final.algorithm, final.reason = b"Tree", b"tree_wait_v1"
                raw = bytearray(bytes(companion))
                TREE_WAIT_CHANNEL_FIELDS.pack_into(raw, Event.channels.offset, 0, -1, 1, 2, -1,
                                                   0, 0, 37, 50, 0, 0, 3, 4, 0)
            else:
                final.algorithm, final.reason = b"Ring", b"ring_wait_v1"
                c = companion.channels[0]
                c.parent, c.sendChanges, c.send, c.recv = 3, 1, 37, 3
                raw = bytes(companion)
            rows = [bytes(event(5))] * 511 + [bytes(raw), bytes(final)]
            for codec in ("none", "zlib", "zstd") if storage.zstd else ("none", "zlib"):
                c = list(storage.events(self.archive(rows, codec)))[-1]["channels"][0]
                if tree:
                    self.assertEqual(c["tree_wait_peers"][0], dict(rank=1, data_spins=37, credit_spins=3))
                else:
                    self.assertEqual((c["ring_prev"], c["ring_next"], c["wait_data_spins"],
                                      c["wait_credit_spins"]), (3, 1, 37, 3))

    def test_direct_edge_timestamp_keeps_legacy_layout(self):
        for tag, count, tail, valid in [(0, 80, 0, False), (0x31574452, 80, 0, True),
                                        (0x31574452, 80, 1, False), (0x31574452, 0, 0, False)]:
            final = event(4)
            final.nChannels, final.windowNs, final.startNs = 1, 1000, final.nowNs-1000
            final.algorithm, final.protocol, final.reason = b"Ring", b"Simple", b"ring_wait_v1"
            final.channels[0].parent = -1
            raw = event(7)
            raw.reserved, raw.nChannels = 4, 1
            c = raw.channels[0]
            c.parent, c.sendChanges, c.send, c.recv = 3, 1, count, 2
            c.recvChanges, c.sendDelta, c.recvDelta = final.nowNs-700, tag, tail
            self.assertEqual(len(bytes(raw)), 2088)
            pair = [bytes(raw), bytes(final)]
            e = list(storage.events(self.archive(pair)))[0]
            self.assertEqual(e["channels"][0].get("first_data_wait_observed_mono_ns"),
                             final.nowNs-700 if valid else None)

    def test_terminal_wait_cut_round_trip(self):
        final = event(4)
        final.nChannels, final.windowNs, final.startNs = 1, 1000, final.nowNs-1000
        final.algorithm, final.protocol, final.reason = b"Ring", b"Simple", b"ring_wait_v1"
        final.channels[0].parent = -1
        raw = event(7)
        raw.reserved, raw.nChannels = 4, 1
        c = raw.channels[0]
        c.parent, c.sendChanges, c.send, c.recv = 3, 1, 76543, 88888
        c.recvChanges = final.nowNs-700
        c.sendDelta = (0x32574452 << 32) | 625
        c.recvDelta = (22 << 32) | (1 << 31) | 11
        pair = [bytes(raw), bytes(final)]
        edge = list(storage.events(self.archive(pair)))[0]["channels"][0]
        self.assertEqual(edge['wait_cut_age_ns'], 625)
        self.assertEqual((edge['wait_cut_data'], edge['wait_cut_credit']), (11, 22))
        self.assertTrue(edge['wait_cut_recv_pending'])
        self.assertFalse(edge['wait_cut_send_pending'])
        self.assertEqual(edge['first_data_wait_observed_mono_ns'], final.nowNs-700)
        self.assertEqual((edge['wait_data_spins'], edge['wait_credit_spins']), (76543, 88888))

    def test_lossless_for_fragments_and_unknown_bytes(self):
        rows = []
        for i in range(4):
            e = event(4)
            e.version, e.reserved, e.nChannels = 2, (4 << 16) | (i << 8) | 4, 32
            e.algorithm, e.windowNs = b"Tree", 100
            for j in range(32):
                e.channels[j].id = 32 * i + j
                e.channels[j].recvDelta = 1 << 63
            rows.append(bytes(e))
        self.assertEqual(list(storage.events(self.archive(rows)))[0]["n_channels"], 128)
        self.assertEqual(list(storage.expand(storage.compact([(b, False) for b in rows], 0))), rows)

    def test_legacy_summary_is_readable_but_warns(self):
        block = storage.ENTER.pack(69, 42, 1, 100, 8, 32, 0, 4, 0, 2, 1)
        block += storage.DONE.pack(68, 0, 5, 1, 1, 1)
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "legacy.ccldt"
            header = storage.FILE.pack(storage.MAGIC, 1, 0)
            f.write_bytes(header + storage.BLOCK.pack(0, len(block), len(block), zlib.crc32(block))
                          + block + storage.EOF)
            with self.assertWarnsRegex(RuntimeWarning, "Legacy Compact"):
                records = list(storage.read_items(f))
            self.assertEqual(records[1]["trace_detail"], "summary")
            self.assertEqual(records[1]["channels"], [])

    def test_verify_compares_the_whole_stream(self):
        a, b = bytes(event(1)), bytes(event(5))
        f, = self.archive([a, b])
        src = f.parent.parent / "sample.ccldbin"
        src.write_bytes(a + b)
        self.assertEqual(verify_archive(src, f.parent), 2)
        for data in (a, a + b + b, b + a, a + b[:-1] + b"X"):
            src.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                verify_archive(src, f)
        empty, = self.archive([])
        src.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "empty"):
            verify_archive(src, empty)

    def test_corruption_or_incomplete_block_is_rejected(self):
        f, = self.archive([bytes(event(1))])
        data = f.read_bytes()
        for truncated in (data[:-1], data[:30], data[:-14] + bytes([data[-14] ^ 1]) + data[-13:]):
            f.write_bytes(truncated)
            with self.assertRaises(ValueError):
                list(storage.read_items(f))


class ArchiveAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_pull_and_clock_without_adaptive_policy(self):
        node = transport.NodeBuffer(32)
        token = b"t" * 32
        node.append(bytes(event(5)))
        async with await asyncio.start_server(
                partial(transport.serve_pull, buffer=node, token=token), "127.0.0.1", 0) as server:
            host, port = server.sockets[0].getsockname()
            sample = await transport.sample_clock(host, port, token, 2)
            self.assertEqual(sample.epoch, node.epoch)
            reply = await transport.pull(host, port, token, 0, 2)
            self.assertEqual(reply.records, bytes(event(5)))
