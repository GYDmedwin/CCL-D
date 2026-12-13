"""Additional, independent evidence needed to turn a DP2 observation into a source.

The caller has already validated Ring topology, clocks and operation identity.
The two proofs must use disjoint samples. Empty sends are NOT a slow-send vote.
"""

MS = 1_000_000


def positive(value):
    return type(value) is int and value > 0


def bind(d, row, local):
    # A batch-wide event alone cannot tell us which bucket was ready.
    if (
        row.get("coalesced") is not True
        or row.get("batch_size") != 1
        or type(row.get("batch_size")) is not int
        or row.get("batch_index") != 0
        or type(row.get("batch_index")) is not int
        or not all(positive(row.get(k)) for k in ("entry_ns", "ready_ns", "call_id", "batch_gen"))
    ):
        d["conflict"] = True
        return
    fields = (
        "entry_ns",
        "ready_ns",
        "call_id",
        "batch_gen",
        "enqueue_started_ns",
        "enqueue_returned_ns",
    )
    key = tuple(row.get(k) for k in fields)
    if d.setdefault("fences", {}).setdefault(local, key) != key:
        d["conflict"] = True


def shadow(d, row, local):
    begin, end, gen = (row.get(k) for k in ("query_begin_ns", "ns", "generation"))
    if not all(map(positive, (begin, end, gen))) or not 0 <= end - begin <= 75 * MS:
        d["conflict"] = True
        return
    table = d.setdefault("shadows", {})
    previous = table.get(local)
    if previous and (
        gen != previous[0] or end < previous[1] or (previous[2] and row["state"] != "ready")
    ):
        d["conflict"] = True
        return
    first = previous[2] if previous else None
    table[local] = gen, end, first or (end if row["state"] == "ready" else None)


def ready_after(d, offsets):
    """Return the latest qualified input time on the common clock."""
    if d.get("conflict") or d.get("entered") != {0, 1}:
        return
    cutoff = 0
    for i in (0, 1):
        fence = d.get("fences", {}).get(i)
        phase = d.get("shadows", {}).get(i)
        entry = d.get("entries", {}).get(i)
        if not fence or not phase or not phase[2] or not entry or not d["samples"][i]:
            return
        if (
            entry != (fence[0], d["sig"][1])
            or fence[0] != d["rows"][i]["start_mono_ns"]
            or phase[2] < fence[0]
            or not positive(d["sig"][1])
        ):
            return
        cutoff = max(cutoff, max(fence[0], fence[1], phase[2]) + offsets[i])
    return cutoff


def direction_proof(samples, sender, zero, cutoff, error):
    """Require every channel of the receiver to wait, with no credit blockage."""
    a, b = samples[sender], samples[1 - sender]
    if len(a) < 3 or len(b) < 3:
        return
    pairs = list(zip(list(a)[-3:], list(b)[-3:]))
    first = min(x[1] for x in pairs[0])
    if first <= cutoff + error:
        return
    for tx, rx in pairs:
        if tx[2].keys() != rx[2].keys() or len(tx[2]) < 2:
            return
        if zero and (
            any(any(v) for v in tx[2].values())
            or any(not s or r or not w or c for s, r, w, c in rx[2].values())
        ):
            return
    for old, new in zip(pairs, pairs[1:]):
        if max(x[1] for x in old) + error >= min(x[1] for x in new) or any(
            v[1] - u[1] < 50 * MS for u, v in zip(old, new)
        ):
            return
        for i in old[0][2]:
            s, t = old[0][2][i], new[0][2][i]
            u, v = old[1][2][i], new[1][2][i]
            # A reverse wait, frozen sender, credit pressure or a single
            # inactive channel is insufficient for a primary S2/S3.
            if v[2] - u[2] < 1024 or t[3] != s[3] or v[3] != u[3] or v[2] - u[2] <= 4 * (t[2] - s[2]):
                return
            if not zero and (t[0] <= s[0] or v[1] <= u[1]):
                return
    return first, max(x[1] for x in pairs[-1])
