"""Write decoded CCL-D telemetry and independently sampled kind-9 transitions."""
import argparse
import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import stat
import time

from ccld.tools.decode_ccld_binary import decode_event, parse_event
from ccld.tools.live_transport import NodeBuffer, receive_rank
from ccld.tools.wait_observation import LIMIT, receive_wait, wait_socket


class ReceiptBuffer(NodeBuffer):
    def __init__(self, output, binary):
        super().__init__(8192, compress=False)
        self.output = output
        self.binary = binary

    def bind_rank(self, process, identity):
        super().bind_rank(process, identity)
        comm, local_rank, world = identity
        self.output.write(json.dumps(dict(event="registration", pid=process[0], comm_hash=f"{comm:016x}",
                                          rank=local_rank, world_size=world)) + "\n")

    def append(self, raw):
        super().append(raw)
        event = parse_event(raw)
        self.binary.write(raw)
        if event.type in {7, 10} and event.version != 1:
            return
        row = decode_event(event, raw, allow_fragment=True)
        if "channels" in row:
            channels = tuple(row.pop("channels"))
            row["primitive_progress"] = sum(channel["send_count"] + channel["recv_count"]
                                            for channel in channels)
            row["part"] = (event.reserved >> 8) & 0xFF if event.version == 2 else 0
            row["parts"] = (event.reserved >> 16) & 0xFFFF if event.version == 2 else 1
        row["receipt_ns"] = time.monotonic_ns()
        self.output.write(json.dumps(row, separators=(",", ":")) + "\n")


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
    with out.open("x", buffering=1) as output, out.with_suffix(".ccldbin").open("xb") as binary:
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
        out.with_suffix(".summary.json").write_text(json.dumps({
            "records": node.end, "stream_failures": node.failed, "connections_at_shutdown": node.active,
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
