"""An idle inherited writer must not delay an owner exit or truncate queued records."""
import asyncio
import contextlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import rolling
from test_follow import event
from ccld.tools import live_transport as live
from ccld.tools.decode_ccld_binary import decode_record

# Let test code retain a copy of the writer fd past the original process's
# death. Passing a socket through SCM_RIGHTS has the same EOF semantics as
# fork, without leaving an orphan behind in a container.
CLIENT = """
import socket, sys
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
    s.connect(sys.argv[1])
    with socket.socket(fileno=int(sys.argv[2])) as channel:
        socket.send_fds(channel, [b'x'], [s.fileno()])
    s.sendall(sys.stdin.buffer.read())
"""


@unittest.skipUnless(sys.platform == 'linux', 'requires Unix peer credentials and /proc')
class OwnerExit(unittest.TestCase):
    @contextlib.contextmanager
    def client(self, path, payload):
        import socket
        with contextlib.ExitStack() as stack:
            rx, tx = socket.socketpair()
            stack.enter_context(rx)
            stack.enter_context(tx)
            rx.settimeout(4)
            with subprocess.Popen([sys.executable, '-c', CLIENT, str(path), str(tx.fileno())],
                                  pass_fds=(tx.fileno(),), stdin=subprocess.PIPE) as p:
                _, fds, _, _ = socket.recv_fds(rx, 1, 1)
                stack.callback(os.close, fds[0])
                p.communicate(payload, timeout=6)
                self.assertEqual(p.returncode, 0)
                yield

    def verify(self, received, clean):
        self.assertEqual(len(received), 262)
        if clean:
            self.assertEqual(rolling.HEAD.unpack_from(received[-1])[2], 8)
        else:
            loss = decode_record(received[-1])
            self.assertTrue(loss['process_exited'])
            self.assertEqual(loss['op_count'], 260)
            self.assertEqual(loss['event'], 'rank_stream_lost')

    def payload(self, clean):
        return (rolling.PREFACE + event(1, 0, 0, 1)
                + b''.join(event(2, 0, i, i * 10) for i in range(1, 261))
                + (event(8, 0, 260, 3000) if clean else b''))

    def test_rolling_owner_exit(self):
        for clean, poll in ((False, False), (False, True), (True, False)):
            with self.subTest(clean=clean, poll=poll), tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as stack:
                if poll:
                    stack.enter_context(patch.object(os, 'pidfd_open', side_effect=PermissionError, create=True))
                path = Path(d) / 'agent'
                records, stop, done = [], threading.Event(), threading.Event()

                def emit(block):
                    if block:
                        records.extend(block[i:i+rolling.SIZE] for i in range(0, len(block), rolling.SIZE))
                        if len(records) >= 262:
                            done.set()

                thread = threading.Thread(target=rolling.receive_frames, args=(path,stop.is_set,emit),
                                          kwargs={'publish_ready':True}, daemon=True)
                thread.start()
                try:
                    until = time.monotonic()+4
                    while not path.exists() and time.monotonic()<until:
                        time.sleep(.005)
                    with self.client(path, self.payload(clean)):
                        self.assertTrue(done.wait(3), 'collector waited for inherited fd')
                        stop.set()
                        thread.join(3)
                        self.assertFalse(thread.is_alive())
                        self.verify(records, clean)
                finally:
                    stop.set()
                    thread.join(3)

    def test_online_owner_exit(self):
        async def run(path, clean):
            done = asyncio.Event()
            buf = live.NodeBuffer(512)
            async def receive(reader, writer):
                await live.receive_rank(reader, writer, buf)
                done.set()

            def client():
                with self.client(path, self.payload(clean)):
                    return finished.wait(5)

            finished = threading.Event()
            async with await asyncio.start_unix_server(receive, path):
                sender = asyncio.create_task(asyncio.to_thread(client))
                try:
                    await asyncio.wait_for(done.wait(), 4)
                    self.assertFalse(sender.done())
                    self.assertEqual(buf.failed, 0)
                    self.verify(buf.records[:buf.end], clean)
                finally:
                    finished.set()
                    await sender

        for clean in (False, True):
            with self.subTest(clean=clean), tempfile.TemporaryDirectory() as d:
                asyncio.run(run(Path(d) / 'agent', clean))
