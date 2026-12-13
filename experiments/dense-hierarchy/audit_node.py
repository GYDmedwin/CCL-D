"""Write decoded CCL-D telemetry and independently sampled kind-9 transitions."""
import argparse
import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import stat
import struct
import time

from ccld.tools.decode_async_wait import WaitDecoder
from ccld.tools.decode_ccld_binary import CHANNEL_FIELDS, ChannelMetrics, decode_event, parse_event
from ccld.tools.live_transport import NodeBuffer, receive_rank
from ccld.tools.wait_observation import LIMIT, receive_wait, wait_socket


# The validated payload holds two counts followed by rate inputs. Local
# TP folding needs their sum only. Keep the raw directional pairs on disk.
_COUNTS = struct.Struct("<8xQQ32x")
assert _COUNTS.size == CHANNEL_FIELDS.size
_ENCODE = json.JSONEncoder(separators=(",", ":")).encode


def progress(channels):
    if isinstance(channels, ChannelMetrics):
        return sum(send + recv for send, recv in _COUNTS.iter_unpack(channels.payload))
    return sum(ch["send_count"] + ch["recv_count"] for ch in channels)


class ReceiptBuffer(NodeBuffer):
    def __init__(self, output, binary):
        super().__init__(8192, compress=False)
        self.output = output
        self.binary = binary
        self.ring = WaitDecoder(defer_channels=True)
        self.paired = 0
        self.dp_size = int(os.getenv("DENSE_RING_DP", "2"))

    def bind_rank(self, process, identity):
        super().bind_rank(process, identity)
        comm, local_rank, world = identity
        self.output.write(json.dumps(dict(event="registration", pid=process[0], comm_hash=f"{comm:016x}",
                                          rank=local_rank, world_size=world)) + "\n")

    def append(self, raw):
        super().append(raw)
        self.binary.write(raw)
        # Kind 7 encodes both directional data and historical coverage gaps.
        # Only a matching progress frame may consume a directional record.
        if len(raw) > 8 and raw[8] in (3, 4, 7, 10):
            row = self.ring.consume(raw)
            if row is None:
                return
            if row.get("wait_probe") and row["event"] == "complete":
                self.paired += 1
        else:
            row = decode_event(parse_event(raw), raw, allow_fragment=True)
        if "channels" in row:
            channels = row.pop("channels")
            if row.get("wait_probe") and row["world_size"] == self.dp_size:
                channels = tuple(channels)
                row["ring_channels"] = channels
            row["primitive_progress"] = progress(channels)
            row["part"], row["parts"] = 0, 1
        row["receipt_ns"] = time.monotonic_ns()
        self.output.write(_ENCODE(row) + "\n")


async def main_loop(socket_path, out):
    parent = socket_path.parent.stat()
    if parent.st_uid != os.getuid() or stat.S_IMODE(parent.st_mode) & 0o077:
        raise ValueError("CCL-D socket parent must be private and owned by the job user")
    control = Path(wait_socket(socket_path))
    if any(path.exists() or path.is_symlink() for path in (socket_path, control)):
        raise FileExistsError("CCL-D sockets already exist")
    stop = asyncio.Event()
    def request_stop():
        print("CCLD_STAGE",time.monotonic_ns(),"agent_stop",flush=True)
        stop.set()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, request_stop)
    with out.open("x", buffering=1) as output, out.with_suffix(".ccldbin").open("xb", buffering=256 * 1024) as binary:
        node = ReceiptBuffer(output, binary)
        server = await asyncio.start_unix_server(lambda reader, writer: receive_rank(reader, writer, node),
                                                str(socket_path))
        try:
            waits = await asyncio.start_unix_server(lambda reader, writer: receive_wait(reader, writer, node),
                                                   str(control), limit=LIMIT)
            try:
                out.with_suffix(".ready").touch(exist_ok=False)
                while not stop.is_set():
                    node.capture_waits()
                    await asyncio.sleep(.002)
                node.capture_waits()
            finally:
                print("CCLD_STAGE", time.monotonic_ns(), "drain_begin", flush=True)
                waits.close()
                await waits.wait_closed()
                print("CCLD_STAGE", time.monotonic_ns(), "wait_socket_closed", flush=True)
        finally:
            server.close()
            await server.wait_closed()
            print("CCLD_STAGE", time.monotonic_ns(), "rank_socket_closed", flush=True)
            with suppress(FileNotFoundError):
                socket_path.unlink()
            with suppress(FileNotFoundError):
                control.unlink()
        print("CCLD_STAGE", time.monotonic_ns(), "summary_begin", flush=True)
        node.ring.finish()
        out.with_suffix(".summary.json").write_text(json.dumps({
            "records": node.end, "ring_complete": node.paired, "stream_failures": node.failed, "connections_at_shutdown": node.active,
            "wait_count": node.next_wait_id,
        }) + "\n")
        print("CCLD_STAGE", time.monotonic_ns(), "summary_done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    asyncio.run(main_loop(args.socket, args.out))
    print("CCLD_STAGE", time.monotonic_ns(), "agent_done", flush=True)
