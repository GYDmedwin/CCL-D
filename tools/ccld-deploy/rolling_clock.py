"""Causal, bounded clock evidence for managed multi-node rolling capture.

All timestamps are monotonic nanoseconds. A four-timestamp observation gives
[b-r, a-s] for reference minus local without an RTT symmetry assumption.
The writer publishes a cut in the same transaction as a batch of evidence.
"""
from bisect import bisect_left
import json
import re
import socket
import sqlite3

MAX_ROWS = 8192


class Log:
    def __init__(self, store, index, config, sensor):
        self.sensor = sensor
        self.host = socket.gethostname()[:63]
        self.mismatch = self.quarantined = False
        self.capacity = min(MAX_ROWS, max(16, store.limit * 4096 // 12800),
                            int(store.ttl // 200_000_000 + 16) if store.ttl else MAX_ROWS)
        self.total = 0
        self.seq = 0
        db = store.db
        with db:
            db.execute("CREATE TABLE clock_meta(node INTEGER,host TEXT,epoch TEXT,session TEXT,capacity INTEGER)")
            db.execute("CREATE TABLE clock_samples(seq INTEGER PRIMARY KEY,part INTEGER,s INTEGER,"
                       "a INTEGER,b INTEGER,r INTEGER,published INTEGER)")
            db.execute("CREATE INDEX clock_part ON clock_samples(part)")
            db.execute("INSERT INTO clock_meta VALUES(?,?,?,?,?)",
                       (index, self.host, store.epoch, config['session'], self.capacity))

    def observe_init(self, raw):
        if raw[104:168].split(b"\x00", 1)[0] != self.host.encode():
            self.mismatch = True

    def collect(self, part):
        samples = self.sensor.take_verified()
        if self.mismatch:
            if self.quarantined:
                return ()
            self.quarantined = True
            # Invalidate before this cut is consumed, including live readers
            # which already accepted an earlier binding.
            self.seq += 1
            return [(self.seq, part, 0, 0, 0, 0, 0)]
        if not samples:
            return ()
        self.total += len(samples)
        self.seq += len(samples)
        return [(i, part, *sample) for i, sample in
                enumerate(samples[-self.capacity:], self.seq - min(len(samples), self.capacity) + 1)]

    def write(self, db, rows):
        if rows:
            if self.mismatch:
                db.execute("UPDATE clock_meta SET host=''")
            db.execute("DELETE FROM clock_samples WHERE seq<=?", (self.seq - self.capacity,))
            db.executemany("INSERT INTO clock_samples VALUES(?,?,?,?,?,?,?)", rows)


def attach(store, index, raw_config, session):
    from clock_probe import Sensor
    sensor = None
    try:
        config = json.loads(raw_config)
        if not session or config['session'] != session:
            return None
        sensor = Sensor(config)
        return Log(store, index, config, sensor)
    except (KeyError, ValueError, TypeError, OSError, RuntimeError, sqlite3.Error):
        if sensor is not None:
            sensor.close()
        return None


def binding(db):
    try:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='clock_meta'").fetchone():
            return None
        rows = db.execute("SELECT c.node,c.host,c.epoch,c.session,c.capacity,p.epoch "
                          "FROM clock_meta c CROSS JOIN pulse p LIMIT 2").fetchall()
        if len(rows) == 1:
            node, host, epoch, session, cap, current = rows[0]
            if (type(node) is int and node >= 0 and isinstance(host, str) and 0 < len(host) <= 63
                    and epoch == current and all(re.fullmatch('[a-f0-9]{32}', x) for x in (epoch, session))
                    and type(cap) is int and 16 <= cap <= MAX_ROWS):
                return node, host, epoch, session, cap
    except (sqlite3.Error, TypeError, ValueError):
        pass
    return None


def read_delta(db, start_part, end_part):
    if start_part >= end_part:
        return ()
    try:
        return tuple(db.execute("SELECT seq,s,a,b,r,published FROM clock_samples "
                                "WHERE part>? AND part<=? ORDER BY part,seq LIMIT ?",
                                (start_part, end_part, MAX_ROWS + 1)))
    except sqlite3.Error:
        return (None,)  # quarantine this optional evidence, keep the operation records


class History:
    """Bound by the same retention as the writer. Stale/ambiguous input gives no offset."""
    def __init__(self, bindings):
        self.bindings = tuple(bindings)
        self.samples = {}
        self._last = {}
        self.ambiguous = False
        self.rejected = set()
        self.hits = self.misses = self.conflicts = 0
        objs = [x for x in self.bindings if x is not None]
        if (len({x[3] for x in objs}) > 1 or len({x[1] for x in objs}) != len(objs)
                or any(x and i != x[0] for i, x in enumerate(self.bindings))):
            self.ambiguous = True

    @property
    def invalid(self):
        return self.ambiguous or bool(self.rejected)

    def local_host(self, source, host):
        # A repeated name (containers, truncation) never implies a shared clock.
        # A mismatched source must not query some other node's observations.
        if not host:
            return None
        info = self.bindings[source] if 0 <= source < len(self.bindings) else None
        if not info or info[1] != host or self.ambiguous or host in self.rejected:
            return f"/rolling/{source}/{host}"
        return host

    def extend(self, deltas):
        if self.ambiguous:
            return
        if len(deltas) != len(self.bindings):
            self.ambiguous = True
            return
        for info, delta in zip(self.bindings, deltas):
            if not info or not delta:
                continue
            _, host, _, _, cap = info
            if host in self.rejected:
                continue
            hist = self.samples.setdefault(host, [])
            seq0, cut0, r0 = self._last.get(host, (0, 0, 0))
            for row in delta:
                if not row or len(row) != 6 or not all(type(x) is int for x in row):
                    self.rejected.add(host)
                    self.samples.pop(host, None)
                    break
                seq, s, a, b, r, cut = row
                if not (seq > seq0 and cut >= cut0 and r0 < s <= r <= cut and 0 < a <= b
                        and 0 <= b-a <= r-s <= 200_000_000):
                    self.rejected.add(host)
                    self.samples.pop(host, None)
                    break
                hist.append((cut, s, b-r, a-s))
                seq0, cut0, r0 = seq, cut, r
            self._last[host] = seq0, cut0, r0
            if len(hist) > cap:
                del hist[:-cap]

    def offset(self, host, start, end):
        from ccld.analyzer.clock_bounds import ClockBounds
        hist = self.samples.get(host)
        if self.ambiguous or host in self.rejected or not hist or not 0 < start <= end:
            self.misses += 1
            return None
        # Exclude observations collected with or after this operation, even
        # when a slow reader already has the full database at its disposal.
        pos = bisect_left(hist, (start,))
        div = ClockBounds.DRIFT_DIVISOR
        lower = upper = None
        for i in range(pos - 1, max(-1, pos - 17), -1):
            _, s, lo, hi = hist[i]
            age = end - s
            if age > ClockBounds.MAX_AGE_NS:
                break
            pad = (age + div - 1) // div
            lower = lo - pad if lower is None else max(lower, lo - pad)
            upper = hi + pad if upper is None else min(upper, hi + pad)
        if lower is None:
            self.misses += 1
            return None
        if lower > upper:
            self.conflicts += 1
            return None
        self.hits += 1
        return lower, upper

    def status(self):
        return dict(nodes=len(self.bindings), reporting=len(self.samples), invalid=self.invalid, quarantined=len(self.rejected),
                    retained=sum(map(len, self.samples.values())), hits=self.hits,
                    misses=self.misses, conflicts=self.conflicts)


def load_history(dbs):
    bindings = tuple(binding(db) for db in dbs)
    if not any(bindings):
        return None
    history = History(bindings)
    history.extend(tuple(read_delta(db, 0, db.execute('SELECT head FROM pulse').fetchone()[0])
                         if info else () for db, info in zip(dbs, bindings)))
    return history
