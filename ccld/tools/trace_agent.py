"""Optional archival sink for the node agent. No changes to the trainer ABI."""

import argparse
from itertools import zip_longest
from contextlib import ExitStack
import os
from pathlib import Path
from queue import Empty, Full, Queue
import subprocess
from tempfile import NamedTemporaryFile
import sys
from threading import Thread
import time

from .trace_storage import Event, Settings, TraceWriter, read_items, sources


def notify(reason, path=None):
    """An optional job-private marker can be shared by independent nodes."""
    dest = path or os.getenv("CCLD_TRACE_TRIGGER")
    if not dest:
        return
    try:
        with NamedTemporaryFile("w", dir=Path(dest).parent, delete=False) as marker:
            marker.write(f"{time.time_ns()} {reason}\n")
        try:
            os.replace(marker.name, dest)
        finally:
            Path(marker.name).unlink(missing_ok=True)
    except OSError as exc:
        print(f"CCL-D trace notification failed: {exc}", file=sys.stderr, flush=True)


class TraceSink:
    def __init__(self, root, settings=None, trigger=None):
        self.root = Path(root)
        self.settings = settings or Settings.env()
        self.trigger = Path(trigger) if trigger else None
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.bindings = {}
        self.slots = {}
        self.queue = Queue(maxsize=8192)
        self.error = None
        self.snapshots = 0
        self.written = 0
        self.thread = Thread(target=self._run, name="ccld-archive", daemon=True)
        self.thread.start()

    def bind(self, process, identity):
        # A communicator rank is not a world rank. All streams registered by
        # this peer process share one quota, even when the local indices differ.
        self.bindings[identity] = self.slots.setdefault(process, len(self.slots))

    def _send(self, item):
        while self.thread.is_alive():
            try:
                self.queue.put(item, timeout=0.1)
                return
            except Full:
                continue
        raise RuntimeError("CCL-D trace writer stopped") from self.error

    def append(self, raw):
        e = Event.from_buffer_copy(raw)
        slot = self.bindings.get((e.hash, e.rank, e.nranks))
        if slot is None:
            raise RuntimeError("trace record lacks a registered process")
        self._send((slot, raw, time.monotonic_ns()))

    def close(self):
        if self.thread.is_alive():
            self._send(None)
            self.thread.join()
        if self.error is not None:
            raise RuntimeError("trace persistence failed") from self.error

    def _run(self):
        try:
            with ExitStack() as stack:
                self._archive(stack)
        except Exception as exc:
            self.error = exc
            print(f"CCL-D trace persistence failed: {exc}", file=sys.stderr, flush=True)

    def _archive(self, stack):
        streams, active = {}, {}
        previous = next_check = 0
        marker = None
        barrier = None
        timeout = self.settings.timeout_ms * 1_000_000

        def trigger(reason, now):
            nonlocal previous
            if not streams or self.settings.mode == "full":
                return
            if (
                self.settings.mode == "ring"
                and previous
                and now - previous < 250_000_000
                and reason not in ("exit", "loss")
            ):
                return
            previous = now
            dest = self.root / "snapshots" / f"{now}-{reason}"
            for slot, writer in streams.items():
                writer.alert(dest / str(slot), now)
            if self.settings.mode == "ring":
                (dest / "SEALED").touch()
                self.snapshots += 1

        while True:
            try:
                item = self.queue.get(timeout=0.05)
            except Empty:
                item = ()
            now = time.monotonic_ns()
            if item:
                slot, raw, receipt = item
                if slot not in streams:
                    path = self.root / "active" / str(slot)
                    streams[slot] = stack.enter_context(TraceWriter(path, self.settings))
                streams[slot].append(raw)
                self.written += 1
                e = Event.from_buffer_copy(raw)
                key = e.hash, e.rank, e.seq
                if e.type == 2:
                    active[key] = receipt
                if e.type in (6, 11) or (e.type == 7 and not e.nChannels):
                    trigger("loss", now)
                elif e.type in (3, 4) and key in active and e.nowNs >= e.startNs + timeout:
                    active.pop(key)
                    trigger("timeout", now)
                if e.type in (4, 6):
                    active.pop(key, None)
            if now >= next_check or item is None:
                next_check = now + 50_000_000
                if self.trigger:
                    try:
                        stamp = self.trigger.stat().st_mtime_ns
                    except FileNotFoundError:
                        stamp = None
                    if stamp is not None and stamp != marker and streams:
                        marker = stamp
                        reason = self.trigger.read_text().strip().split()[-1:]
                        # Include the records already queued when the observer
                        # signaled, even on a continuously busy node.
                        end = self.written + self.queue.qsize()
                        if barrier is not None:
                            end = min(end, barrier[0])
                        barrier = end, "exit" if reason == ["exit"] else "observer"
                # Queue lag alone is not a trainer timeout.
                frontier = receipt if item else now
                expired = [key for key, began in active.items() if frontier - began >= timeout]
                if expired:
                    for key in expired:
                        del active[key]
                    trigger("timeout", now)
            if barrier is not None and (item is None or self.written >= barrier[0]):
                trigger(barrier[1], now)
                barrier = None
            if item is None:
                if active:
                    trigger("unfinished", now)
                return


def verify_archive(source, target):
    """Compare one sealed process stream in order, using bounded memory."""
    paths = sources(target)
    if any(path.suffix != ".ccldt" for path in paths):
        raise ValueError("expected a .ccldt archive")
    archived = (item for path in paths for item in read_items(path))
    count = 0
    for count, (raw, item) in enumerate(zip_longest(read_items(source), archived), 1):
        if raw is None or item is None:
            raise ValueError(f"record count mismatch at record {count}")
        if not isinstance(raw, bytes) or not isinstance(item, bytes):
            raise ValueError(f"legacy summary at record {count} cannot be verified as lossless")
        if raw != item:
            raise ValueError(f"byte mismatch at record {count}")
    if not count:
        raise ValueError("empty trace")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="action")
    run = sub.add_parser("run", help="wrap the training launcher and report a nonzero exit")
    run.add_argument("command", nargs=argparse.REMAINDER)
    pack = sub.add_parser("pack", help="convert one process stream after training")
    pack.add_argument("source", type=Path)
    pack.add_argument("target", type=Path)
    verify = sub.add_parser("verify", help="compare one original stream with its sealed archive")
    verify.add_argument("source", type=Path)
    verify.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        try:
            count = verify_archive(args.source, args.target)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(f"CCLD_TRACE_VERIFIED records={count}")
        return 0
    if args.action == "run":
        command = args.command
        if command[:1] == ["--"]:
            command = command[1:]
        if not command or not os.environ.get("CCLD_TRACE_TRIGGER"):
            parser.error("run requires CCLD_TRACE_TRIGGER and a training command")
        try:
            status = subprocess.call(command)
        except BaseException:
            notify("exit")
            raise
        if status:
            notify("exit")
        return status if status >= 0 else 128 - status
    with TraceWriter(args.target) as writer:
        for raw in read_items(args.source):
            if not isinstance(raw, bytes):
                parser.error("cannot restore missing channels from a compact summary")
            writer.append(raw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
