"""Infer host clock bounds from native dependencies and step barriers."""

from pathlib import Path
import json
from project import project
from collections import defaultdict


def read(sample, archive):
    groups = json.loads((Path(sample) / "groups.json").read_bytes())
    windows = json.loads((Path(sample) / "windows.json").read_bytes())
    pp = defaultdict(dict)
    dp = defaultdict(dict)
    tp = defaultdict(dict)
    snapshots = defaultdict(list)
    for kind, row in project(archive, groups):
        if kind == "row":
            comm = row["comm_hash"]
            op = row["op_count"]
            g = groups[comm]
            r = g["members"][row["rank"]]
            if row["event"] == "complete":
                if g["axis"] == "pp":
                    peer = g["members"][row["peer"]]
                    src, dst = (r, peer) if row["op"] == "Send" else (peer, r)
                    pp[comm, src, dst, row["peer_ordinal"]][r] = row
                else:
                    dp[comm, op][r] = (row["start_mono_ns"], row["mono_ns"])
            if row["event"] == "snapshot":
                snapshots[comm, op].append((r, row))
        elif kind == "tp":
            c, o, r, t, u = row
            tp[c, o][r] = (t, u)
        elif kind == "audit":
            audit = row
        elif kind == "edges":
            edges = row
    return groups, windows, pp, dp, tp, snapshots, audit, edges


def bounds(pp, dp, n, windows):
    # If a peer entered on host A, its local timestamp plus A's offset is
    # no later than a plan completing on host B at its timestamp plus B's offset.
    b = [[0 if i == j else 10**18 for j in range(n)] for i in range(n)]

    def use(rows):
        for a, (start, _) in rows.items():
            for c, (_, end) in rows.items():
                b[c // 8][a // 8] = min(b[c // 8][a // 8], end - start)

    for key, pair in pp.items():
        if len(pair) != 2:
            raise ValueError("missing PP endpoint")
        use({r: (row["start_mono_ns"], row["mono_ns"]) for r, row in pair.items()})
    for key, rows in dp.items():
        use(rows)
    for step in range(1, 16):
        for l, win in windows.items():
            for r, v in windows.items():
                a, c = int(l) // 8, int(r) // 8
                b[c][a] = min(b[c][a], v[str(step)][0] - win[str(step - 1)][1])
    for k in range(n):
        for i in range(n):
            for j in range(n):
                b[i][j] = min(b[i][j], b[i][k] + b[k][j])
    limits = [(-b[i][0], b[0][i]) for i in range(n)]
    if not all(lo <= hi and hi - lo < 100_000_000 for lo, hi in limits):
        raise ValueError("clock bounds too loose for this fixture")
    return limits
