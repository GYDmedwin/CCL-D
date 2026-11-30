import asyncio
import os
import pickle
from pathlib import Path
import socket
import tempfile
import time
import unittest
from unittest.mock import patch

from common import CLOCK_PING, CLOCK_PONG, calibrate_clocks, read, serve_clock, write
from observer import classify, decode_traces, gpu_phase, matching_notice, observe, until
from progress import DUMP, NUMBER, Progress, connect, read_request, relay_snapshot


class RecorderTests(unittest.IsolatedAsyncioTestCase):
    def test_stream_controls_separate_visibility_from_attribution(self):
        onset, end = (10, 20), (80, 90)
        self.assertEqual([gpu_phase(t, onset, end) for t in (None, 5, 15, 30, 85, 95)],
                         ["no_answer", "before_onset", "boundary_uncertain", "during_delay",
                          "boundary_uncertain", "after_recovery"])
        self.assertEqual(gpu_phase(30, None, end), "clock_unknown")
        truth = dict(case="gpu_stream", step=19, rank=0)
        row = dict(step=19, phase="localization", comm=123, op=19, scope="host_heartbeat", target="node")
        self.assertFalse(matching_notice(row, truth, {}))
        row.update(scope="observed_late_ranks", target=[123, 19, [0]])
        self.assertTrue(matching_notice(row, truth, {}))

    def test_busy_collective_is_not_a_host_heartbeat_diagnosis(self):
        entry = dict(collective_seq_id=7, profiling_name="nccl:all_reduce", state="scheduled")
        both = [dict(entries=[entry]), dict(entries=[entry])]
        self.assertEqual(classify(both)["scope"], "collective_pending")
        self.assertEqual(classify([both[0], dict(entries=[])])["ranks"], [1])
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "trace-0").write_bytes(pickle.dumps(both[0]))
            (run / "trace-1").write_bytes(b"")
            self.assertIsNone(decode_traces(run, 2))

    async def test_wrong_round_cannot_publish_a_calibrated_clock(self):
        async def wrong_echo(reader, writer):
            token, rank, number = CLOCK_PING.unpack(await reader.readexactly(CLOCK_PING.size))
            writer.write(CLOCK_PONG.pack(token, rank, number + 1, time.monotonic_ns()))
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(wrong_echo, "127.0.0.1", 0)
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            write(run / "ready-0.json", dict(rank=0, host="127.0.0.1", clock_port=server.sockets[0].getsockname()[1]))
            async with server:
                with self.assertRaisesRegex(ValueError, "unexpected clock reply"):
                    await calibrate_clocks(run, 1, bytes(32), timeout=2)
            self.assertFalse((run / "clock-calibration.json").exists())

    async def test_independent_on_demand_monitor_trigger_read_decision(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, SLURMD_NODENAME="127.0.0.1",
                                                                    HPDC_FR_START_STATE_RULE="1"):
            run = Path(directory)
            token = bytes(32)
            (run / "token").write_text(token.hex())
            loop = asyncio.get_running_loop()
            servers = [loop.run_in_executor(None, serve_clock, run, rank, token, {"host": "127.0.0.1"}, 5)
                       for rank in range(2)]

            captures, requests_seen = [], []
            def node(rank):
                with connect(run, token, rank, b"F") as sock:
                    for n in (1, 2):
                        self.assertEqual(read_request(sock), n)
                        requests_seen.append((rank, n))
                        if n == 1:
                            time.sleep(.48)
                        entries = [] if rank or n == 1 else [dict(collective_seq_id=19, profiling_name="nccl:allreduce", state="started")]
                        payload = pickle.dumps(dict(entries=entries))
                        now = time.monotonic_ns()
                        sock.sendall(DUMP.pack(n, now, now, len(payload)) + payload)
                        captures.append((rank, n))

            async def sources():
                await until(lambda: (run / "progress-endpoint.json").exists(), 2)
                nodes = [loop.run_in_executor(None, node, r) for r in range(2)]
                await asyncio.gather(*servers)
                await until(lambda: (run / "go").exists(), 2)
                peers = [connect(run, token, r, b"P") for r in range(2)]
                peers[0].sendall(NUMBER.pack(0))
                await asyncio.sleep(.36)
                self.assertEqual(captures, [])
                peers[1].sendall(NUMBER.pack(0))
                for peer in peers:
                    peer.sendall(NUMBER.pack(1))
                await until(lambda: len(requests_seen) == 2, 2)
                for step in range(2, 19):
                    for peer in peers:
                        peer.sendall(NUMBER.pack(step))
                onset = time.monotonic_ns()
                await asyncio.wait_for(asyncio.gather(*nodes), 2)
                await asyncio.sleep(.04)
                write(run / "truth.json", dict(case="slow", step=19, rank=1, onset=onset, end=time.monotonic_ns()))
                for step in range(19, 27):
                    for peer in peers:
                        peer.sendall(NUMBER.pack(step))
                for rank, peer in enumerate(peers):
                    peer.close()
                    write(run / f"exit-{rank}.json", dict(code=0))
            await asyncio.gather(observe(run, "slow", "fr_request", 2), sources())
            result = read(run / "result.json")
            self.assertTrue(result["match"])
            # The supplementary arm cannot overwrite the frozen answer when start evidence is absent.
            self.assertEqual(read(run / "fr-start-state-2.json")["assessment"]["scope"], "inconclusive")
            self.assertGreaterEqual(result["stall_episodes"][1]["native_start_decision_ns"],
                                    result["stall_episodes"][1]["decision_ns"])
            self.assertEqual(result["request_provenance"], "on_demand")
            self.assertEqual([req["min_completed"] for req in result["stall_episodes"]], [1, 18])
            self.assertEqual(result["stall_episodes"][1]["answer"]["sequence"], 19)
            self.assertEqual(result["selected_request_id"], 2)
            first, second = result["stall_episodes"]
            self.assertLess(second["trigger_ns"], first["all_read_ns"])
            self.assertLess(first["all_read_ns"], second["request_ns"])
            self.assertLess(result["request_ms"][1], 0)
            self.assertGreater(result["selected_request_ms"][0], 0)
            self.assertEqual(result["final_progress"], [26, 26])
            times = result["observed_times_ns"]
            self.assertLessEqual(times["request_ns"], times["all_read_ns"])
            self.assertLessEqual(times["all_read_ns"], times["decision_ns"])
            calibration = read(run / "clock-calibration.json")
            self.assertEqual(set(calibration["ranks"]), {"0", "1"})
            for entry in calibration["ranks"].values():
                self.assertEqual([s["round"] for s in entry["samples"]], [0, 1, 2])
                self.assertLessEqual(entry["reference_observer_bounds_ns"][0], entry["reference_rank_ns"])
                self.assertLessEqual(entry["reference_rank_ns"], entry["reference_observer_bounds_ns"][1])
                for sample in entry["samples"]:
                    self.assertLessEqual(sample["observer_send_ns"], sample["rank_ns"])
                    self.assertLessEqual(sample["rank_ns"], sample["observer_recv_ns"])
                    self.assertEqual(sample["rtt_ns"], sample["observer_recv_ns"] - sample["observer_send_ns"])

    def test_cold_first_collective_and_later_independent_stalls(self):
        p = Progress(2, bytes(32))
        p.update(0, 0, 10)
        self.assertIsNone(p.stall(1_000_000_001, 2))
        p.update(1, 0, 1_000_000_010)
        self.assertIsNone(p.stall(1_200_000_010, 2))
        self.assertEqual(p.stall(1_300_000_011, 2)["min_completed"], 0)
        self.assertIsNone(p.stall(1_400_000_010, 2))
        for r in range(2):
            p.update(r, 1, 1_500_000_010)
        self.assertEqual(p.stall(1_800_000_011, 2)["min_completed"], 1)
        for r in range(2):
            p.update(r, 2, 1_900_000_010)
        self.assertIsNone(p.stall(2_500_000_010, 2))

    async def test_native_fifo_relay_forwards_a_fresh_dump_for_each_request(self):
        with tempfile.TemporaryDirectory() as directory:
            pipe, trace = Path(directory) / "fifo", Path(directory) / "trace"
            os.mkfifo(pipe)
            trace.write_bytes(pickle.dumps({"entries": ["stale"]}))
            a, b = socket.socketpair()
            loop = asyncio.get_running_loop()
            def writer(number):
                with pipe.open("rb") as reader:
                    self.assertEqual(reader.readline(), b"1\n")
                trace.write_bytes(pickle.dumps({"entries": [number]}))
            with a, b:
                for n in (1, 2):
                    await asyncio.gather(loop.run_in_executor(None, writer, n),
                                         loop.run_in_executor(None, relay_snapshot, a, pipe, trace, n))
                    echoed, served, read_at, size = DUMP.unpack(b.recv(DUMP.size))
                    self.assertEqual(echoed, n)
                    self.assertGreaterEqual(read_at, served)
                    self.assertEqual(pickle.loads(b.recv(size)), {"entries": [n]})
                self.assertFalse(await loop.run_in_executor(None, relay_snapshot, a, pipe, trace, 3))
                echoed, served, _, size = DUMP.unpack(b.recv(DUMP.size))
                self.assertEqual((echoed, served, size), (3, 0, 0))


if __name__ == "__main__":
    unittest.main()
