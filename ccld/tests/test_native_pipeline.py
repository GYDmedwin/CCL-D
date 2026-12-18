import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ccld.tools.decode_async_wait import WaitDecoder
from ccld.tools.decode_ccld_binary import Event
from ccld.tools.pathvector.evidence import Board, MS, Registry
from ccld.tools.pathvector.passive_decision import decide
from ccld.tools.pathvector.pp_attribution import PipelineLive
from ccld.tools.pathvector.protocol import Site


LAYOUT = {
    "hosts": {"0": "a", "1": "b", "2": "a", "3": "b"},
    "communicators": {
        "000000000000000a": {"ranks": [0, 1], "period": 1},
        "000000000000000b": {"ranks": [0, 2], "period": 1},
    },
}


def record(kind, comm, ordinal, rank, now):
    event = Event()
    event.magic, event.version, event.type = 0x444C4343, 1, kind
    event.hash, event.seq, event.rank, event.nranks = comm, ordinal, rank, 2
    event.nowNs = now
    return event


def endpoint(kind, position, other, op, pair, stamp):
    event = record(kind, 0xA, 1 << 63 | pair, position, stamp)
    event.startNs = stamp if kind == 2 else stamp - 20 * MS
    event.frameBytes, event.frameChannels, event.mode = other, pair, 1 << 29
    event.op, event.datatype, event.count, event.bytes = op, b"ncclFloat32", 4, 16
    return event


class NativePipeline(unittest.TestCase):
    def test_wait_on_exact_endpoint_and_shared_rank(self):
        decode = WaitDecoder(defer_channels=True).consume
        outputs = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scope-layout.json"
            path.write_text(json.dumps(LAYOUT))
            observer = PipelineLive(path, outputs.append, warmup_pairs=1)
        for position in range(2):
            observer.add(decode(bytes(record(1, 0xA, 0, position, 0))))
        send = endpoint(2, 0, 1, b"Send", 1, MS)
        recv = endpoint(2, 1, 0, b"Recv", 1, MS)
        late = endpoint(2, 0, 1, b"Send", 2, 2 * MS)
        with patch("ccld.tools.pathvector.pp_attribution.time.monotonic_ns", return_value=0):
            for event in (send, recv, late):
                observer.add(decode(bytes(event)))
        with patch("ccld.tools.pathvector.pp_attribution.time.monotonic_ns", return_value=501 * MS):
            observer.evaluate()
        root, = outputs
        self.assertEqual((root["roots"], root["direction"], root["ordinal"]), ([1], "recv", 2))
        done = endpoint(4, 0, 1, b"Send", 2, 550 * MS)
        self.assertEqual(decode(bytes(done))["completion_scope"], "plan_event")
        consumer = {"comm_hash": "000000000000000b", "op_count": 12}
        proof = record(9, 0xB, 12, 1, 600 * MS)
        proof.reserved, proof.startNs, proof.count, proof.bytes, proof.windowNs = 1, 0xA, late.seq, 0, 1
        observer.add(decode(bytes(proof)))
        observer.annotate(consumer)
        self.assertEqual(outputs[-1], consumer)
        proof.rank = 0
        observer.add(decode(bytes(proof)))
        observer.annotate(consumer)
        self.assertEqual(outputs[-1]["pp_root"]["source_rank"], 1)

    def test_endpoint_ordinal_never_changes_collective_board(self):
        board = Board(Registry(LAYOUT), "a")
        board.record(bytes(record(1, 0xA, 0, 0, 0)))
        board.record(bytes(endpoint(2, 0, 1, b"Send", 1, MS)))
        board.record(bytes(endpoint(4, 0, 1, b"Send", 1, 30 * MS)))
        self.assertEqual(board.specific_operation(Site(0xA, 1, 0)), ("not_entered", False))


class PrimitivePlateau(unittest.IsolatedAsyncioTestCase):
    async def test_positive_confirmation_requires_every_member(self):
        board = Board(Registry(LAYOUT), "a")
        ranks = [0, 2]
        for position in (0, 1):
            board.record(bytes(record(1, 0xB, 0, position, 0)))
            board.record(bytes(record(2, 0xB, 1, position, MS)))

        def snapshot(position, when, received):
            event = record(3, 0xB, 1, position, when * MS)
            event.startNs, event.windowNs, event.nChannels = MS, 100 * MS, 1
            event.channels[0].recv = received
            board.record(bytes(event))

        async def inspect(comm, ordinal, rank):
            return board.specific_operation(Site(comm, ordinal, rank))

        async def query(*args):
            self.fail("started primitives need the stationary-progress witness")

        now = 240 * MS

        async def stalled(members):
            await asyncio.sleep(0)
            return all(board.primitive_plateau(Site(0xB, 1, rank), now) for rank in members)

        for rank in (0, 1):
            snapshot(rank, 20, 1)
            snapshot(rank, 220, 1 if rank == 0 else 2)
        result = await decide(0xB, 1, ranks, query, inspect, progress_stalled=stalled)
        self.assertEqual(result["reason"], "progress_plateau_unconfirmed")
        for rank in (0, 1):
            snapshot(rank, 360, 1 if rank == 0 else 2)
        now = 361 * MS
        result = await decide(0xB, 1, ranks, query, inspect, progress_stalled=stalled)
        self.assertEqual(result["scope"], "in_collective_stall")
        now = 621 * MS
        result = await decide(0xB, 1, ranks, query, inspect, progress_stalled=stalled)
        self.assertEqual(result["reason"], "progress_plateau_unconfirmed")
