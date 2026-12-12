"""CPU-only regression over completed streams and independent DP samples."""

from collections import defaultdict
from pathlib import Path
from align import read, bounds
import sys
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parent / "relay"))
from fault_observer import Observer, Operation, WAIT_NS
from ccld.tools.pathvector.pp_attribution import PpPairs
import json, asyncio


def step_of(w, r, t):
    return next((int(i) for i, (lo, hi) in w[str(r)].items() if lo <= t <= hi), -1)


async def run(sample, archive):
    groups, w, pp, dp, tp, s, a, edges = read(sample, archive)
    n = len(w) // 8
    if (
        len(w) != 96
        or len(pp) != 9216
        or len(dp) != 128
        or len(list(Path(sample).glob("phase-*.jsonl"))) != n
    ):
        raise ValueError("expected a complete R3 96-rank capture with DP phase samples")
    lim = bounds(pp, dp, n, w)
    phase = defaultdict(list)
    for f in sorted(Path(sample).glob("phase-*.jsonl")):
        for line in f.read_text().splitlines():
            row = json.loads(line)
            comm, op, local = row["key"]
            rank = groups[comm]["members"][local]
            phase[comm, op].append((rank, row))
    results = []
    for frac in (0, 0.5, 1):
        offset = [int(lo + (hi - lo) * frac) for lo, hi in lim]

        def clock(r, t):
            return t + offset[r // 8]

        decisions = set()
        for axis, table in (("tp", tp), ("dp", dp)):
            for (comm, op), rows in table.items():
                order = sorted((clock(r, lo), r) for r, (lo, hi) in rows.items())
                start, first = order[0]
                end = min(clock(r, hi) for r, (_, hi) in rows.items())
                step = step_of(w, first, rows[first][0])
                if step < 4 or end - start < WAIT_NS:
                    continue
                members = groups[comm]["members"]
                if set(rows) != set(members):
                    raise ValueError("incomplete collective")
                state = Operation(start, axis, 0, members)
                obs = Observer.__new__(Observer)
                obs.operations = {(comm, op): state}
                obs.latest = defaultdict(lambda: -1)
                for r in members:
                    if (
                        r in table.get((comm, op - 1), {})
                        and clock(r, table[comm, op - 1][r][0]) <= start + WAIT_NS
                    ):
                        obs.latest[comm, r] = op - 1
                evidence = [(clock(r, row["mono_ns"]), r, "snapshot", row) for r, row in s[comm, op]]
                evidence.extend((clock(r, row["ns"]), r, "phase", row) for r, row in phase[comm, op])
                evidence.sort(key=lambda x: x[0])
                pos = 0
                for now in range(start + WAIT_NS, end, 30_000_000):
                    state.entered.update(r for t, r in order if t <= now)
                    while pos < len(evidence) and evidence[pos][0] <= now:
                        t, r, typ, row = evidence[pos]
                        pos += 1
                        if typ == "phase":
                            obs.probe(row, t)
                        else:
                            if row["primitive_progress"] > 0:
                                state.progressed.add(r)
                            state.progress.ingest(r, row["primitive_progress"], row["mono_ns"], t)
                    answer = await obs.classify(comm, op, state, now)
                    if answer["scope"]:
                        decisions.add(
                            (step, axis, comm, op, tuple(answer["ranks"]), answer["scope"], "")
                        )
        # Replay matching and direction using the prefix before the first late admission.
        for (comm, src, dst, ordinal), pair in pp.items():
            (lo, r), (hi, late) = sorted((clock(r, row["start_mono_ns"]), r) for r, row in pair.items())
            step = step_of(w, r, pair[r]["start_mono_ns"])
            if step < 4 or hi - lo < WAIT_NS or clock(r, pair[r]["mono_ns"]) <= lo + WAIT_NS:
                continue
            tracker = PpPairs()
            if ordinal > 1:
                previous = pp[comm, src, dst, ordinal - 1]
                for member, row in previous.items():
                    t = clock(member, row["start_mono_ns"])
                    if t <= lo + WAIT_NS:
                        tracker.add(dict(row, event="entered"), t, groups[comm]["members"])
            tracker.add(dict(pair[r], event="entered"), lo, groups[comm]["members"])
            for root in tracker.candidates(lo + WAIT_NS, lambda member: member in pair):
                if root["ordinal"] == ordinal:
                    decisions.add(
                        (
                            step,
                            "pp",
                            comm,
                            ordinal,
                            tuple(root["ranks"]),
                            root["scope"],
                            root["direction"],
                        )
                    )
        results.append(sorted(decisions))
    return dict(
        audit=a,
        width_ms=max(hi - lo for lo, hi in lim) / 1e6,
        pp_pairs=len(pp),
        waits=len(edges),
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sample", type=Path, help="directory with groups.json, windows.json and phase-*.jsonl"
    )
    parser.add_argument("archive", type=Path, help="native or archived 96-rank directory")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args.sample, args.archive)), sort_keys=True))
