"""Bounded DP2 review using two ready inputs and two disjoint Ring windows."""
from ccld.analyzer.dp_proof import direction_proof
from ccld.analyzer.ring_wait import _pair_row

MS = 1_000_000
FRESH = 180 * MS
MAX_UNCERTAINTY = 25 * MS


def stamp(model, row):
    """Translate once, at receipt. Never extrapolate an expired clock sample."""
    if row.get("event") != "ready_input":
        return
    row.pop("checked_bounds", None)
    c, _, r = row["dst"]
    if model.hosts.get((c, r)) != row["node"]:
        return
    bound = model.time(c, r, row["checked"])
    if bound and 0 <= bound[1] - bound[0] <= MAX_UNCERTAINTY:
        row["checked_bounds"] = bound


def _collect(model, graph, now, c, n, x, r, b):
    g = model.members[c][r]
    layout = graph.layout.get(g)
    if not layout or layout["nb"] != 1 or not graph.match(model, c, layout["dp"]):
        return
    src = b.get("precursor")
    if (not src or len(src) != 3 or src[1] < 1 or not graph.match(model, src[0], layout["tp"])
            or model.members[src[0]].get(src[2]) != g):
        return
    entry = x.entered[r]
    if (b["rank"] != g or list(b["dst"]) != [c, n, r]
            or b["entry"] != entry["mono_ns"] or b["generation"] <= 0
            or not b["begin"] <= b["wait"] <= b["entry"] <= b["checked"] <= b["at"]
            or entry.get("op") != "AllReduce" or entry.get("count") != layout["first"]):
        return
    # The receipt belongs to this still-open operation. ClockBounds invalidates
    # live samples on epoch conflicts, even when the saved timestamp was valid.
    bound = b.get("checked_bounds")
    end = x.last[r]
    host = model.hosts[c, r]
    live = model.time(c, r, end["mono_ns"])
    if (not live or not bound or bound[1] > now or not 0 <= now - live[0] < FRESH
            or end["event"] != "snapshot" or not 0 <= now - model.watermarks.get(host, 0) < FRESH):
        return
    error = max(live[1] - live[0], bound[1] - bound[0])
    selected = []
    for sample in reversed(x.history.get(r, ())):
        t = sample["mono_ns"]
        if selected and selected[-1][0] - t < 55 * MS:
            continue
        counters = _pair_row(sample, r, end)
        it = model.time(c, r, t)
        if not counters or not it or t <= b["checked"]:
            return
        selected.append((t, it[0], counters))
        error = max(error, it[1] - it[0])
        if len(selected) == 6:
            return list(reversed(selected)), bound[1], error


def review(model, arbiter, graph, now, emit):
    for c, members in model.members.items():
        if len(members) != 2 or c in model.invalid or set(members) != {0, 1}:
            continue
        n = model.done.get(c, 0) + 1
        x = model.rounds.get((c, n))
        if (not x or x.bad or x.closed or x.posted or x.queued or not x.first
                or now - x.first < model.hang or set(x.last) != {0, 1} or set(x.entered) != {0, 1}):
            continue
        rows = [arbiter.ready.get((c, n, r)) for r in (0, 1)]
        if not all(rows):
            continue
        pair = [_collect(model, graph, now, c, n, x, r, b) for r, b in enumerate(rows)]
        if not all(pair):
            continue
        both, cutoffs, errors = zip(*pair)
        cutoff, error = max(cutoffs), max(errors)
        if error > MAX_UNCERTAINTY:
            continue
        for r in (0, 1):
            first = direction_proof([a[:3] for a in both], r, True, cutoff, error)
            if not first:
                continue
            second = direction_proof([a[3:] for a in both], r, True, first[1], error)
            if not second:
                continue
            x.posted.add("H3")
            emit(dict(event="source", comm_hash=c, op_count=n, kind="H3", stage="dp2_ready_direction",
                      axis="dp", roots=[members[r]], device=[members[r]], admission=[], observed_ns=now,
                      ready_rows=rows, windows=[first, second], clock_error_ns=error, samples=both))
            break
