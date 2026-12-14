"""Forward ordered per-node evidence bytes over authenticated experiment streams."""

import hmac
import json
import os
from pathlib import Path
from queue import Queue
import socket
import sys
import threading
import time

from fault_node import Journal
from tp_feed import TpFeed


def address():
    return os.environ["MASTER_ADDR"], int(os.environ["HPDC_FAULT_FEED_PORT"])


def credential():
    return os.environ["CCLD_PULL_TOKEN"].encode("ascii")


class Receiver:
    def __init__(self, nodes):
        self.rows = Queue()
        self.listener = socket.create_server(address(), backlog=nodes)
        self.nodes = nodes
        self.claimed = set()
        self.bounds = {0: (0, 0)}
        self.lock = threading.Lock()
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self):
        try:
            with self.listener:
                while True:
                    peer, _ = self.listener.accept()
                    threading.Thread(target=self.read, args=(peer,), daemon=True).start()
        except OSError as error:
            self.rows.put((-1, "error", str(error)))

    def read(self, peer):
        node = -1
        try:
            with peer, peer.makefile("rb") as stream:
                peer.settimeout(5)
                hello = stream.readline(128).strip().split()
                if len(hello) != 2 or not hmac.compare_digest(hello[0], credential()):
                    return
                node = int(hello[1])
                with self.lock:
                    if not 0 < node < self.nodes or node in self.claimed:
                        raise ValueError(f"unexpected node identifier {node}")
                    self.claimed.add(node)
                def measure():
                    bounds=[]
                    for _ in range(8):
                        t0=time.monotonic_ns()
                        peer.sendall(b"C\n")
                        a,b=map(int,stream.readline(80).split())
                        t1=time.monotonic_ns()
                        bounds.append((t0-a,t1-b))
                    return max(lo for lo,_ in bounds), min(hi for _,hi in bounds)
                low,high=measure()
                with self.lock:
                    self.bounds[node] = (low, high)
                    print(f"CLOCK_BOUND {node} {low} {high}",flush=True)
                peer.settimeout(None)
                for line in stream:
                    if line == b"A\n":
                        self.rows.put((node, "alive", None))
                    elif line[:1]==b"V":
                        if len(line)>16*1024*1024:raise ValueError("oversized relay frame")
                        native,phase=json.loads(line[1:])
                        self.rows.put((node,"vector",(native,phase,time.monotonic_ns())))
                    elif line == b"S\n":
                        peer.settimeout(5)
                        low,high=measure()
                        print(f"CLOCK_END {node} {low} {high}",flush=True)
                        self.rows.put((node, "sealed", None))
                        peer.sendall(b"ok\n")
                        return
                    elif line[:1] in (b"N", b"P"):
                        self.rows.put((node, "native" if line[0] == ord("N") else "phase", json.loads(line[1:])))
                    else:
                        raise ValueError("unexpected diagnostic evidence message")
                raise EOFError("diagnostic stream closed before its final receipt")
        except (OSError, ValueError, EOFError) as error:
            self.rows.put((node, "error", str(error)))


def send(run, stop, node):
    deadline = time.monotonic() + 25
    while True:
        try:
            peer = socket.create_connection(address(), timeout=1)
            break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(.1)
    streams = [(kind, Journal(Path(os.environ["DENSE_DIAG_DIR"]) / f"{stem}-{node}.jsonl"))
               for kind, stem in ((b"N", "node"), (b"P", "phase"))]
    fold = TpFeed()
    with peer, peer.makefile("rb") as replies:
        peer.settimeout(20)
        peer.sendall(credential() + f" {node}\n".encode("ascii"))
        def respond():
            for _ in range(8):
                if replies.readline(8)!=b"C\n":
                    raise RuntimeError("missing clock sample")
                a=time.monotonic_ns()
                peer.sendall(("%d %d\n"%(a,time.monotonic_ns())).encode())
        respond()
        next_beat=0
        while True:
            closing = stop.exists()
            if os.getenv('DENSE_RELAY_VECTOR')=='1':
                native=fold.update(streams[0][1].raw())
                phase=list(streams[1][1].raw())
                if native or phase or time.monotonic_ns()>=next_beat or closing:
                    # One ordered, complete cut per node read, no per-row queue locks.
                    msg=b'V['+json.dumps(native,separators=(',',':')).encode()+b',['+b','.join(x.rstrip() for x in phase)+b']]\n'
                    peer.sendall(msg)
                    next_beat=time.monotonic_ns()+30_000_000
            else:
                for kind, journal in streams:
                    if kind == b"N":
                        batch = b"".join(kind + json.dumps(row, separators=(",", ":")).encode() + b"\n"
                                         for row in fold.update(journal.raw()))
                    else:
                        batch = b"".join(kind + line for line in journal.raw())
                    if batch:
                        peer.sendall(batch)
                if not closing:peer.sendall(b"A\n")
            if closing:
                peer.sendall(b"S\n")
                respond()
                if replies.readline(20) != b"ok\n":
                    raise RuntimeError("observer did not acknowledge the final batch")
                print(json.dumps(fold.stats), flush=True)
                return
            time.sleep(.005 if fold.boundary else .02)


if __name__ == "__main__":
    send(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
