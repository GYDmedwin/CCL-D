"""Ordered, supervised local communication-domain owners.

Only trusted, private multiprocessing pipes carry Python objects. Node bytes
remain opaque until WaitDecoder. No user-supplied checkpoint paths.
"""

import gc
import hashlib
import multiprocessing
import pickle
import secrets
import tempfile
import socket
import struct
import os
import time
import threading
from collections import Counter
from pathlib import Path


def frame(value):
    return pickle.dumps(value, protocol=5)


def serve(pipe, nonce, index, factory, args, directory, checkpoint):
    try:
        if checkpoint:
            number, digest = checkpoint
            data = (Path(directory) / str(number)).read_bytes()
            if hashlib.sha256(data).digest() != digest:
                raise ValueError("owner checkpoint failed integrity check")
            # No live application threads in this dedicated interpreter.
            # Avoid repeated nursery scans of the same linked graph.
            enabled = gc.isenabled()
            try:
                gc.disable()
                owner = pickle.loads(data)
                del data
                gc.collect(0)
            finally:
                if enabled:
                    gc.enable()
        else:
            number = 0
            owner = factory(index, *args)
        last = None
        while True:
            packet = pipe.recv_bytes()
            if not packet:
                break
            token, ident, sequence, persist, payload = pickle.loads(packet)
            if (token, ident) != (nonce, index):
                raise ValueError("wrong owner or analysis generation")
            if sequence == number and last and last[0] == hashlib.sha256(packet).digest():
                pipe.send_bytes(last[1])
                continue
            if sequence != number + 1:
                raise ValueError("out-of-order owner epoch")
            answer = owner.apply(sequence, payload)
            digest = None
            size = 0
            if persist:
                data = frame(owner)
                size = len(data)
                digest = hashlib.sha256(data).digest()
                path = Path(directory) / str(sequence)
                tmp = path.with_suffix(".next")
                tmp.write_bytes(data)
                tmp.replace(path)
                del data
            number = sequence
            reply = frame((nonce, index, number, digest, size, answer))
            last = hashlib.sha256(packet).digest(), reply
            pipe.send_bytes(reply)
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        pipe.send_bytes(frame(("failed", type(exc).__name__, str(exc))))
    finally:
        pipe.close()


def wait_for_assignment(pipe, factory, preload):
    """Import the owner's dependencies once. Never touch a live shard before handoff."""
    try:
        if preload:
            from .dense_batch import native

            native()
        pipe.send_bytes(b"ready")
        setup = pipe.recv_bytes()
        if not setup:
            return
        nonce, index, directory, checkpoint = pickle.loads(setup)
        # Checkpoints include the entire region. Cold starts can request the
        # arguments separately instead of cloning the layout into every spare.
        args = () if checkpoint else pickle.loads(pipe.recv_bytes())
        serve(pipe, nonce, index, factory, args, directory, checkpoint)
    except (EOFError, OSError):
        pass
    finally:
        pipe.close()


def channel(context):
    pipe, other = context.Pipe()
    if os.name == "posix":
        with socket.fromfd(pipe.fileno(), socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            for opt in (socket.SO_SNDTIMEO, socket.SO_RCVTIMEO):
                sock.setsockopt(socket.SOL_SOCKET, opt, struct.pack("@ll", 30, 0))
    return pipe, other


def reap(pipe, child, broken=False):
    if not broken:
        try:
            pipe.send_bytes(b"")
        except OSError:
            pass
    pipe.close()
    child.join(0 if broken else 1)
    if child.is_alive():
        child.terminate()
        child.join(1)
        if child.is_alive():
            child.kill()
            child.join()
    child.close()


class Standby:
    """One optional, unassigned interpreter per fixed pool. No state replication."""

    def __init__(self, context, factory, args, stats):
        self.context, self.factory, self.args, self.stats = context, factory, args, stats
        self.slot = None
        self.creator = None
        self.ready = False
        self.fill()
        if self.slot and not self.check(15):
            self.close()
            self.stats["spare_unavailable"] += 1

    def fill(self):
        if self.slot:
            return
        try:
            pipe, peer = channel(self.context)
        except OSError:
            self.stats["spare_unavailable"] += 1
            return
        preload = bool(
            len(self.args) >= 3 and isinstance(self.args[2], dict) and self.args[2].get("dense_batch_v1")
        )
        proc = self.context.Process(target=wait_for_assignment, args=(peer, self.factory, preload))
        try:
            proc.start()
            self.slot = pipe, proc
            self.ready = False
            self.stats["spare_launches"] += 1
        except (OSError, RuntimeError):
            pipe.close()
            self.stats["spare_unavailable"] += 1
        finally:
            peer.close()

    def replenish(self):
        # Keep the replacement interpreter launch off the recovery barrier.
        if self.slot or (self.creator and self.creator.is_alive()):
            return
        self.creator = threading.Thread(target=self.fill, name="ccld-spare-launch", daemon=True)
        try:
            self.creator.start()
        except RuntimeError:
            self.creator = None
            self.stats["spare_unavailable"] += 1

    def check(self, timeout=0):
        if self.creator and self.creator.is_alive():
            return False
        if self.slot:
            pipe, proc = self.slot
            try:
                if not proc.is_alive():
                    self.close()
                elif self.ready:
                    return True
                elif pipe.poll(timeout):
                    self.ready = pipe.recv_bytes() == b"ready"
                    return self.ready
            except (OSError, EOFError):
                self.close()
        return False

    def take(self, owner):
        if not self.check():
            self.stats["spare_misses"] += 1
            return False
        pipe, proc = self.slot
        try:
            pipe.send_bytes(frame((owner.generation, owner.index, owner.directory, owner.checkpoint)))
            if not owner.checkpoint:
                pipe.send_bytes(frame(owner.args))
        except OSError:
            self.close()
            self.stats["spare_misses"] += 1
            return False
        self.slot = None
        self.ready = False
        owner.pipe, owner.child = pipe, proc
        self.stats["spare_hits"] += 1
        return True

    def close(self):
        if self.creator:
            self.creator.join()
            self.creator = None
        if self.slot:
            reap(*self.slot)
            self.slot = None
        self.ready = False


class Replica:
    """Restart just the affected owner and replay acknowledged commands."""

    def __init__(self, context, index, factory, args, directory, stats):
        self.context, self.index = context, index
        self.factory, self.args, self.stats = factory, args, stats
        self.directory = directory / str(index)
        self.directory.mkdir(mode=0o700)
        self.generation = secrets.token_bytes(16)
        self.notice = None
        self.spare = None
        self.checkpoint = None
        self.suffix = []
        self.size = 0
        self.start()

    def start(self):
        self.pipe, other = channel(self.context)
        self.child = self.context.Process(
            target=serve,
            args=(
                other,
                self.generation,
                self.index,
                self.factory,
                self.args,
                self.directory,
                self.checkpoint,
            ),
        )
        self.child.start()
        other.close()

    def stop(self, broken=False):
        reap(self.pipe, self.child, broken)

    def read(self, sequence):
        if not self.pipe.poll(30):
            raise TimeoutError("owner response timeout")
        data = self.pipe.recv_bytes()
        self.stats["summary_bytes"] += len(data)
        reply = pickle.loads(data)
        if reply[0] == "failed":
            raise ValueError(f"owner {self.index} rejected input {reply[1:]}")
        if reply[:3] != (self.generation, self.index, sequence):
            raise ValueError("owner reply outside requested cut")
        return reply[3:]

    def send(self, sequence, payload):
        persist = sequence % 2 == 0 and (sequence % 32 == 0 or self.size >= 8 * 1024**2)
        self.packet = frame((self.generation, self.index, sequence, persist, payload))
        self.stats["dispatch_bytes"] += len(self.packet)
        self.failed = False
        try:
            self.pipe.send_bytes(self.packet)
        except OSError:
            self.failed = True

    def receive(self, sequence):
        try:
            if self.failed:
                raise EOFError()
            digest, size, value = self.read(sequence)
        except (OSError, EOFError):
            if self.notice:
                self.notice(self.index, sequence)
            start = time.perf_counter_ns()
            self.stop(broken=True)
            if not self.spare or not self.spare.take(self):
                self.start()
            assigned = time.perf_counter_ns()
            self.stats["reassign_us"] += (assigned - start) // 1000
            self.stats["restarts"] += 1
            try:
                for old_number, old in self.suffix:
                    self.pipe.send_bytes(old)
                    self.read(old_number)
                    self.stats["replayed_commands"] += 1
                self.pipe.send_bytes(self.packet)
                digest, size, value = self.read(sequence)
                self.stats["restore_replay_us"] += (time.perf_counter_ns() - assigned) // 1000
            except (OSError, EOFError) as exc:
                raise ValueError("could not restore exact owner cut") from exc
        if digest is not None:
            if self.checkpoint:
                (self.directory / str(self.checkpoint[0])).unlink()
            self.checkpoint = sequence, digest
            self.stats["checkpoint_bytes"] += size
            self.suffix.clear()
            self.size = 0
        else:
            self.suffix.append((sequence, self.packet))
            self.size += len(self.packet)
            self.stats["max_owner_journal_bytes"] = max(self.stats["max_owner_journal_bytes"], self.size)
        self.packet = None
        return value


class Pool:
    def __init__(self, count, factory, *args, prewarm=False):
        self.spare = None
        self.stats = Counter()
        self.temp = tempfile.TemporaryDirectory(prefix="ccld-owners-")
        self.owners = []
        self.sequence = 0
        self.failed = False
        ctx = multiprocessing.get_context("spawn")
        try:
            for index in range(count):
                self.owners.append(Replica(ctx, index, factory, args, Path(self.temp.name), self.stats))
            if prewarm:
                self.spare = Standby(ctx, factory, args, self.stats)
                for replica in self.owners:
                    replica.spare = self.spare
        except BaseException:
            self.close()
            raise

    def exchange(self, payloads):
        if self.failed or len(payloads) != len(self.owners):
            raise ValueError("incomplete owner round")
        self.sequence += 1
        self.failed = True
        for owner, payload in zip(self.owners, payloads):
            owner.send(self.sequence, payload)
        values = [owner.receive(self.sequence) for owner in self.owners]
        self.failed = False
        if self.spare and not self.spare.slot:
            self.spare.replenish()
        return values

    def close(self):
        if self.spare:
            self.spare.close()
        for owner in self.owners:
            owner.stop()
        self.owners.clear()
        self.temp.cleanup()


class InlinePool:
    """Run the same phases without worker processes or serialization."""

    def __init__(self, count, factory, *args):
        if count != 1:
            raise ValueError("inline mode needs one owner")
        self.owners = [factory(0, *args)]
        self.stats = Counter()
        self.sequence = 0

    def exchange(self, payloads):
        if len(payloads) != 1:
            raise ValueError("incomplete inline round")
        self.sequence += 1
        return [self.owners[0].apply(self.sequence, payloads[0])]

    def close(self):
        self.owners.clear()
