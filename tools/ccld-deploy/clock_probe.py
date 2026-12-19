"""Optional job-local clock observations, independent of the rolling data path.

One selector on node 0 serves all nodes. A sensor only issues a single
authenticated request at a time. Neither side adjusts a system clock.
"""

from collections import deque
import hmac
import ipaddress
import secrets
import selectors
import socket
import struct
import threading
import time

_PERIOD = 0.2
_MAX_RTT_NS = 200_000_000
_MAX_PEERS = 2048
_TAG = 32
_QUERY = struct.Struct("!8s16s16sQ")
_REPLY = struct.Struct("!8s16s16sQQQ")
_REQ, _RES = b"CCLDTQ01", b"CCLDTR01"


def _host(value):
    ip = ipaddress.IPv4Address(value)
    if ip.is_unspecified or ip.is_multicast or int(ip) == 0xffffffff:
        raise ValueError("Expected a single job IPv4 address")
    return str(ip)


def _signed(key, body):
    return body + hmac.digest(key, body, "sha256")


def _verified(key, message):
    body = message[:-_TAG]
    return hmac.compare_digest(message[-_TAG:], hmac.digest(key, body, "sha256"))


class _Server:
    def __init__(self, bind):
        host = _host(bind)
        self.stop = threading.Event()
        self._key = secrets.token_bytes(32)
        self._session = secrets.token_bytes(16)
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            srv.bind((host, 0))
            srv.listen(256)
            srv.setblocking(False)
            self.config = dict(host=host, port=srv.getsockname()[1],
                               token=self._key.hex(), session=self._session.hex())
            self.thread = threading.Thread(target=self._run, args=(srv,),
                                           daemon=True, name="ccld-clock-server")
            self.thread.start()
        except BaseException:
            srv.close()
            raise

    def _run(self, srv):
        peers = {}
        with srv, selectors.DefaultSelector() as sel:
            def drop(conn):
                peers.pop(conn, None)
                sel.unregister(conn)
                conn.close()

            sel.register(srv, selectors.EVENT_READ)
            sweep = time.monotonic() + 1
            try:
                while not self.stop.is_set():
                    for key, _ in sel.select(.1):
                        conn = key.fileobj
                        if conn is srv:
                            try:
                                client, _ = srv.accept()
                            except OSError:
                                continue
                            if len(peers) >= _MAX_PEERS:
                                client.close()
                                continue
                            try:
                                client.setblocking(False)
                                sel.register(client, selectors.EVENT_READ)
                            except OSError:
                                client.close()
                                continue
                            peers[client] = (bytearray(), time.monotonic(), 0)
                            continue
                        buf, _, last_s = peers[conn]
                        try:
                            chunk = conn.recv(_QUERY.size + _TAG - len(buf))
                            a = time.monotonic_ns()
                            if not chunk:
                                drop(conn)
                                continue
                            buf.extend(chunk)
                            if len(buf) < _QUERY.size + _TAG:
                                continue
                            magic, epoch, nonce, s = _QUERY.unpack_from(buf)
                            if (magic != _REQ or epoch != self._session or s <= last_s
                                    or not _verified(self._key, buf)):
                                drop(conn)
                                continue
                            body = _REPLY.pack(_RES, epoch, nonce, s, a, time.monotonic_ns())
                            reply = _signed(self._key, body)
                            # No buffering for stalled readers. A partial response
                            # cannot authenticate and the sensor will retry later.
                            if conn.send(reply) != len(reply):
                                drop(conn)
                                continue
                            buf.clear()
                            peers[conn] = (buf, time.monotonic(), s)
                        except OSError:
                            drop(conn)
                    now = time.monotonic()
                    if now >= sweep:
                        for conn, (_, active, _) in list(peers.items()):
                            if now - active > 3:
                                drop(conn)
                        sweep = now + 1
            finally:
                for conn in peers:
                    conn.close()

    def close(self):
        self.stop.set()
        self.thread.join(.5)


def make_server(bind):
    """Start on a private job address. Share .config only with the collectors."""
    return _Server(bind)


def _sample(conn, key, session):
    nonce = secrets.token_bytes(16)
    s = time.monotonic_ns()
    packet = _signed(key, _QUERY.pack(_REQ, session, nonce, s))
    conn.sendall(packet)
    buf = bytearray()
    while len(buf) < _REPLY.size + _TAG:
        left = _MAX_RTT_NS - (time.monotonic_ns() - s)
        if left <= 0:
            raise TimeoutError("Expired clock observation")
        conn.settimeout(left / 1e9)
        chunk = conn.recv(_REPLY.size + _TAG - len(buf))
        if not chunk:
            raise ConnectionError("Incomplete clock observation")
        buf.extend(chunk)
    r = time.monotonic_ns()
    magic, epoch, echo, sent, a, b = _REPLY.unpack_from(buf)
    if ((magic, epoch, echo, sent) != (_RES, session, nonce, s)
            or not _verified(key, buf) or not 0 < a <= b < 2**63
            or not 0 <= b - a <= r - s <= _MAX_RTT_NS):
        raise ValueError("Invalid clock observation")
    return s, a, b, r


class Sensor:
    """A bounded queue of local-send, reference-receive, reference-send, local-receive."""

    def __init__(self, config):
        host = _host(config["host"])
        port = config["port"]
        self._key = bytes.fromhex(config["token"])
        self._session = bytes.fromhex(config["session"])
        if (type(port) is not int or not 0 < port <= 65535 or
                len(self._key) != 32 or len(self._session) != 16):
            raise ValueError("Invalid job clock configuration")
        self._addr = host, port
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._queue = deque(maxlen=128)
        self._thread = threading.Thread(target=self._run, daemon=True, name="ccld-clock-sensor")
        self._thread.start()

    def _run(self):
        conn = None
        try:
            while not self._stop.is_set():
                start = time.monotonic()
                try:
                    if conn is None:
                        conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        conn.settimeout(_PERIOD)
                        conn.connect(self._addr)
                    sample = _sample(conn, self._key, self._session)
                    with self._lock:
                        # Time of authenticated admission to this node, independent
                        # of how much later the next SQLite transaction may be.
                        self._queue.append((*sample, time.monotonic_ns()))
                except (OSError, ValueError):
                    if conn is not None:
                        conn.close()
                        conn = None
                self._stop.wait(max(0., _PERIOD - (time.monotonic() - start)))
        finally:
            if conn is not None:
                conn.close()

    def take(self):
        return [row[:4] for row in self.take_verified()]

    def take_verified(self):
        with self._lock:
            result = list(self._queue)
            self._queue.clear()
        return result

    def close(self):
        self._stop.set()
        self._thread.join(.5)
