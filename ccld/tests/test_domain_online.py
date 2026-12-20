"""The ordinary domain owners must preserve a complete serial observation cut."""

import json
import unittest

from ccld.analyzer.ccld_analyze import Config
from ccld.analyzer.domain_online import DomainAnalysis
from ccld.analyzer.live import Endpoint, LiveAnalysis
from ccld.tests.test_live_pull import event
from ccld.tools.decode_async_wait import Event
from ccld.tools.wait_observation import evidence_record


def init(*comms, size=2):
    records = []
    for comm in comms:
        for rank in range(size):
            row = Event.from_buffer_copy(event(1, rank, 0, 1, comm=comm))
            row.nranks = size
            row.algorithm, row.protocol, row.datatype = b'rank_v1', str(8 + rank).encode(), b'32'
            records.append(bytes(row))
    return b''.join(records)


def stalled(comm, size=2):
    entry = Event.from_buffer_copy(event(2, 0, 1, 100, comm=comm))
    progress = Event.from_buffer_copy(event(3, 0, 1, 2_000_000_100, 2_000_000_000, comm=comm))
    entry.nranks = progress.nranks = size
    return bytes(entry) + bytes(progress)


def link(down, up, *, state=1, token=3, source=None, size=2):
    return evidence_record((down, 1, 1), (up, 1, 0), size, token, state,
                           observed=1800, source=source, began=1700 if source and state == 1 else None)


def normalize(rows):
    # Owners can emit independent domains in different order within one cut.
    # Keep all values and multiplicity, except measured classifier runtime.
    result = []
    for item in rows:
        row = dict(item)
        for field in ('detection_latency_ms', 'location_latency_ms'):
            if row.get(field) is not None:
                row[field] = 'runtime'
        result.append(json.dumps(row, sort_keys=True))
    return sorted(result)


class DomainCuts(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.expected, self.actual = [], []
        self.serial = LiveAnalysis(Config(hang_s=1., baseline_ms=1.), self.expected.append)
        self.owners = DomainAnalysis(Config(hang_s=1., baseline_ms=1.), self.actual.append, 2)
        self.addAsyncCleanup(self.owners.close)
        self.original = [Endpoint('node-a', 1), Endpoint('node-b', 2)]
        self.nodes = [Endpoint('node-a', 1), Endpoint('node-b', 2)]

    async def cut(self, *batches, partial=True):
        self.expected.clear()
        self.actual.clear()
        for i, data in batches:
            self.serial.receive(self.original[i], data)
            self.owners.receive(self.nodes[i], data)
        await self.serial.process(partial)
        await self.owners.process(allow_partial_hang=partial)
        self.assertEqual(normalize(self.expected), normalize(self.actual))
        self.assertEqual(self.serial.events, self.owners.events)
        self.assertEqual(self.serial.completed, self.owners.completed)
        return [row for row in self.actual if row['category'] == 'cross_domain']

    async def test_chain_released_then_producer_completes(self):
        start = init(42, 43, 44) + event(2, 0, 1, 100, comm=42) + event(2, 1, 1, 100, comm=42)
        self.assertFalse(await self.cut((0, start), (1, stalled(43) + link(43, 42)),
                                        (0, stalled(44) + link(44, 43)), partial=False))
        links = await self.cut()
        self.assertEqual(len(links), 2)
        self.assertTrue(all(x['upstream_candidates'] == [{'comm_hash': f'{42:016x}', 'op_count': 1}]
                            for x in links))
        self.assertEqual([x['global_roots'] for x in self.actual if x['kind'] == 'H1'], [[9], [9]])
        self.assertFalse(await self.cut())  # unchanged proofs must not re-alert
        self.assertFalse(await self.cut((1, link(43, 44, state=2))))  # stale close
        changed = await self.cut((1, link(43, 42, state=2)))
        self.assertEqual({x['kind'] for x in changed}, {'attribution_cleared', 'witnessed_wait'})
        ended = await self.cut((1, event(4, 0, 1, 2_000_000_200, 2_000_000_100, comm=43)))
        self.assertEqual([x['kind'] for x in ended], ['attribution_cleared'])
        await self.owners.finish(self.nodes)

    async def test_partial_coverage_multiple_candidates_and_cycle(self):
        inputs = init(42, 44) + init(43, size=3) + stalled(42) + stalled(43, 3) + stalled(44)
        links = await self.cut((0, inputs), (1, link(43, 42, size=3) + link(43, 44, token=4, size=3)))
        self.assertEqual(links[0]['unresolved_ranks'], [2])
        self.assertEqual(len(links[0]['upstream_candidates']), 2)
        cycle = await self.cut((0, link(42, 43)))
        self.assertTrue(cycle)
        self.assertTrue(all(x['reason'] == 'cyclic_wait_graph' and not x['upstream_candidates']
                            for x in cycle))

    async def test_transparent_records_are_not_direct_edges(self):
        data = init(42, 43) + stalled(43) + event(2, 0, 1, 100, comm=42)
        self.assertFalse(await self.cut((0, data), (1, link(43, 42, source=b'transparent_device'))))
        self.assertFalse(await self.cut((0, link(43, 42, source=b'transparent_host'))))
        self.assertEqual(self.owners.events['wait_observation'], 2)
        links = await self.cut((1, link(43, 42)))
        self.assertEqual([x['kind'] for x in links], ['witnessed_wait'])
        self.assertFalse(await self.cut((0, link(43, 42, state=2, source=b'transparent_host'))))
        self.assertEqual([x['kind'] for x in await self.cut((1, link(43, 42, state=2)))],
                         ['attribution_cleared'])

    async def test_split_wait_pair_and_clean_end(self):
        wait = Event.from_buffer_copy(event(7, 0, 1, 110))
        wait.reserved = 4
        wait.channels[0].parent = wait.channels[0].sendChanges = 1
        done = Event.from_buffer_copy(event(4, 0, 1, 110, 10))
        done.reason = b'ring_wait_v1'
        await self.cut((0, init(42, 43) + event(2, 0, 1, 100) + bytes(wait)), partial=False)
        await self.cut((1, event(2, 1, 1, 100) + event(4, 1, 1, 110, 10)), (0, bytes(done)))
        end = b''.join(event(8, r, op, 111, comm=c) for c, op in ((42, 2), (43, 1)) for r in range(2))
        await self.cut((0, end))
        await self.owners.finish(self.nodes)
        self.assertEqual(self.owners.completed, {'AllReduce': 2})
        self.assertIsNotNone(self.owners.first_complete_ns)
        self.assertEqual(self.owners.gaps, 0)
        self.assertFalse(self.actual)

    async def test_dangling_wait_fails_finish(self):
        wait = Event.from_buffer_copy(event(7, 0, 1, 110))
        wait.reserved = 4
        wait.channels[0].parent = wait.channels[0].sendChanges = 1
        await self.cut((0, init(42) + bytes(wait)), partial=False)
        with self.assertRaises((ValueError, RuntimeError)):
            await self.owners.finish(self.nodes)

    async def test_conflicting_wait_fails_closed(self):
        with self.assertRaises((ValueError, RuntimeError)):
            self.owners.receive(self.nodes[0], link(43, 42) + link(43, 44))
            await self.owners.process(True)

    async def test_invalid_header_cannot_be_silently_discarded(self):
        damaged = bytearray(event(2, 1, 1, 100))
        damaged[0] ^= 1
        with self.assertRaises((ValueError, RuntimeError)):
            self.owners.receive(self.nodes[0], init(42) + damaged)
            await self.owners.process(True)

    async def test_v2_progress_fragments_survive_an_empty_cut(self):
        rows = []
        for offset, width in ((0, 32), (1, 6)):
            done = Event.from_buffer_copy(event(4, 0, 1, 110, 10))
            done.version, done.reserved, done.nChannels = 2, (2 << 16) | (offset << 8) | 4, width
            done.reason = b'ring_wait_v1'
            for i in range(width):
                done.channels[i].id = 32 * offset + i
            wait = Event.from_buffer_copy(bytes(done))
            wait.type = 7
            for i in range(width):
                wait.channels[i].parent = wait.channels[i].sendChanges = 1
            rows.extend([bytes(wait), bytes(done)])
        await self.cut((0, init(42) + event(2, 0, 1, 100) + rows[0] + rows[1]))
        self.assertFalse(self.owners.completed)
        await self.cut()
        await self.cut((0, rows[2]), partial=False)
        await self.cut((0, rows[3]))
        self.assertEqual(self.owners.completed, {'AllReduce': 1})
        await self.owners.finish(self.nodes)

    async def test_native_p2p_completion_is_counted_without_collective_state(self):
        records = []
        for kind, when in ((2, 100), (4, 120)):
            row = Event.from_buffer_copy(event(kind, 0, (1 << 63) | 1, when))
            row.mode, row.op, row.startNs, row.nChannels = 1 << 29, b'Send', 100, 0
            row.frameBytes, row.frameChannels = 1, 1
            records.append(bytes(row))
        await self.cut((1, b''.join(records)))
        self.assertEqual(self.owners.completed, {'Send': 1})
        self.assertIsNone(self.owners.first_complete_ns)
        self.assertFalse(self.actual)
        await self.owners.finish(self.nodes)

    async def test_producer_stream_loss_clears_witnessed_wait(self):
        from ccld.tools.live_transport import rank_stream_lost_record

        data = init(42, 43) + stalled(43) + event(2, 0, 1, 100, comm=42)
        links = await self.cut((0, data), (1, link(43, 42)))
        self.assertEqual([x['kind'] for x in links], ['witnessed_wait'])
        lost = rank_stream_lost_record((42, 1, 2), 1, False)
        cleared = await self.cut((0, lost))
        self.assertEqual([x['kind'] for x in cleared], ['attribution_cleared'])
        self.assertTrue(any(x['category'] == 'coverage_gap' for x in self.actual))

    async def test_late_wait_close_does_not_pin_idle_domain(self):
        # Agent sampling can release a wait after the consumer stream ends.
        start = init(42, 43) + link(43, 42)
        await self.cut((0, start))
        end = b''.join(event(8, r, 1, 100, comm=c) for c in (42, 43) for r in range(2))
        await self.cut((0, end))
        self.assertFalse(self.owners.owners)
        await self.cut((1, link(43, 42, state=2)))
        self.assertFalse(self.owners.owners)
        self.assertFalse(self.owners.cross_domain.active)
        self.assertEqual(sum(self.owners.loads), 0)

    async def test_half_pair_before_registration_holds_its_decoder(self):
        wait = Event.from_buffer_copy(event(7, 0, 1, 110, comm=42))
        wait.reserved = 4
        wait.channels[0].parent = wait.channels[0].sendChanges = 1
        done = Event.from_buffer_copy(event(4, 0, 1, 110, 10, comm=42))
        done.reason = b'ring_wait_v1'
        await self.cut((0, bytes(wait)), partial=False)
        owner = self.owners.owners[42][0]
        await self.cut((1, init(43)), partial=False)
        self.assertEqual(self.owners.owners[42][0], owner)
        await self.cut((0, init(42) + bytes(done)))
        self.assertEqual(self.owners.completed, {'AllReduce': 1})
        await self.owners.finish(self.nodes)
