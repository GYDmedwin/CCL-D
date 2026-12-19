"""Loopback checks of the optional rolling clock channel."""

import json
import socket
import time
import unittest
from unittest.mock import patch

import clock_probe as cp


class StubPeer:
    """Return a signed response with exactly one intentionally faulty field."""

    def __init__(self, defect):
        self.defect = defect

    def sendall(self, packet):
        _, epoch, nonce, send = cp._QUERY.unpack_from(packet)
        if self.defect == "session":
            epoch = bytes([epoch[0] ^ 1]) + epoch[1:]
        if self.defect == "replay":
            nonce = bytes([nonce[0] ^ 1]) + nonce[1:]
        if self.defect == "send":
            send += 1
        a, b = 1001, 1002
        if self.defect == "reverse":
            a, b = b, a
        if self.defect == "impossible":
            b += 2000
        body = cp._REPLY.pack(cp._RES, epoch, nonce, send, a, b)
        self.reply = cp._signed(b"x" * 32, body)
        if self.defect == "auth":
            self.reply = self.reply[:-1] + bytes([self.reply[-1] ^ 1])
        elif self.defect == "partial":
            self.reply = self.reply[:2]

    def settimeout(self, timeout):
        pass

    def recv(self, n):
        chunk, self.reply = self.reply[:n], self.reply[n:]
        return chunk


class TestProbe(unittest.TestCase):
    def server(self):
        srv = cp.make_server("127.0.0.1")
        self.addCleanup(srv.close)
        return srv

    def test_round_trip_multinode_and_disconnect(self):
        srv = self.server()
        conf = json.loads(json.dumps(srv.config))
        clients = []
        for _ in range(8):
            c = cp.Sensor(conf)
            self.addCleanup(c.close)
            clients.append(c)
        archive = [[] for _ in clients]
        until = time.monotonic() + 4
        while time.monotonic() < until and any(len(a) < 2 for a in archive):
            for c, a in zip(clients, archive):
                a.extend(c.take())
            time.sleep(.02)
        srv.close()
        for c, a in zip(clients, archive):
            c.close()
            a.extend(c.take())
            self.assertEqual(c.take(), [])
            self.assertGreaterEqual(len(a), 2)
            for s, rx, tx, r in a:
                self.assertTrue(s <= rx <= tx <= r)
            self.assertTrue(all(left[-1] < right[0] for left, right in zip(a, a[1:])))

    def test_bad_credentials_and_wrong_session_never_generate_samples(self):
        srv = self.server()
        for key in ("session", "token"):
            conf = dict(srv.config)
            conf[key] = ("0" if conf[key][0] != "0" else "1") + conf[key][1:]
            c = cp.Sensor(conf)
            self.addCleanup(c.close)
            time.sleep(.25)
            c.close()
            self.assertEqual(c.take(), [])

    def test_server_rejects_duplicate_request_on_connection(self):
        conf = self.server().config
        payload = cp._QUERY.pack(cp._REQ, bytes.fromhex(conf["session"]), bytes(16), 999)
        msg = cp._signed(bytes.fromhex(conf["token"]), payload)
        with socket.create_connection((conf["host"], conf["port"]), timeout=2) as c:
            c.sendall(msg)
            reply = c.makefile("rb")
            with reply:
                self.assertEqual(len(reply.read(cp._REPLY.size + cp._TAG)),
                                 cp._REPLY.size + cp._TAG)
                c.sendall(msg)
                self.assertEqual(reply.read(1), b"")

    def test_sensor_fails_closed(self):
        for defect in ("auth", "session", "replay", "send", "partial", "reverse",
                       "impossible", "expired"):
            with self.subTest(defect=defect):
                end = cp._MAX_RTT_NS + 21 if defect == "expired" else 30
                with patch.object(cp.time, "monotonic_ns", side_effect=[20, 21, end, end]):
                    with self.assertRaises((OSError, ValueError)):
                        cp._sample(StubPeer(defect), b"x"*32, b"z"*16)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            cp.make_server("0.0.0.0")
        cfg = self.server().config
        for item in (dict(port=False), dict(port=65536), dict(token=""), dict(session="zz"),
                     dict(host="239.1.1.1")):
            with self.assertRaises(ValueError):
                cp.Sensor({**cfg, **item})


if __name__ == "__main__":
    unittest.main()
