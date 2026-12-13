"""Bounded recovery for explicitly located *frame* losses in Dense AllReduce.

Transport gaps, unknown writers, missing admission and P2P are never healed
by this protocol. A loss invalidates live attribution, not the raw journal.
"""
from collections import Counter

REASONS = frozenset(("frame_slot_busy", "frame_segment_allocation_failed",
                     "frame_budget_exhausted"))
HARD = frozenset(("coverage_gap", "rank_stream_lost", "dropped", "comm_end"))


def located(row, groups, boundary):
    if (row.get("event") != "dropped" or row.get("reason") not in REASONS
            or row.get("dropped_records") or boundary is None):
        return False
    c, n, i = row["comm_hash"], row.get("op_count"), row.get("rank")
    axis, ranks = groups.get(c, (None, ()))
    if (axis not in ("tp", "dp") or type(n) is not int or n <= 0
            or type(i) is not int or not 0 <= i < len(ranks)
            or row.get("world_size") != len(ranks) or ranks[i] // 8 != boundary.node
            or c in boundary.gaps or c in boundary.closed):
        return False
    return bool(boundary.frame_entries and n in boundary.frame_entries.get((c, i), ()))


class Rejoin:
    """Two consecutive, all-member, matching entry/terminal cuts.

    Keep two ordinals, no channel arrays. Never heal permanent gap flags.
    The entire prefix through the witness remains unusable, including late
    evidence. This is a seal on the *past*, never a synthetic completion.
    """
    def __init__(self):
        self.pending, self.floor, self.blocked = {}, {}, set()
        self.stats = Counter()

    def pause(self, row, group):
        c, n, i = row["comm_hash"], row.get("op_count"), row.get("rank")
        axis, ranks = group or (None, ())
        if (not ranks or axis not in ("tp", "dp") or c in self.blocked
                or row.get("reason") not in REASONS or row.get("world_size") != len(ranks)
                or type(n) is not int or n <= self.floor.get(c, 0)
                or type(i) is not int or not 0 <= i < len(ranks)
                or row.get("_origin", 0) != ranks[i] // 8):
            return False
        prior = self.pending.get(c)
        # Repeated loss restarts the certificate. Do not reuse a partial cut.
        self.pending[c] = dict(size=len(ranks), loss=max(n, prior["high"] if prior else 0),
                               high=max(n, prior["high"] if prior else 0), ops={})
        self.stats["losses"] += 1
        if not prior:
            self.stats["episodes"] += 1
        return True

    def permanent(self, c):
        self.blocked.add(c)
        if self.pending.pop(c, None) is not None:
            self.stats["unrecoverable"] += 1

    def stale(self, c, n):
        return c in self.pending or (c in self.floor and
                                    (type(n) is not int or n <= self.floor[c]))

    def observe(self, row, ranks):
        c, kind = row["comm_hash"], row["event"]
        if kind in HARD:
            self.permanent(c)
            return
        state = self.pending.get(c)
        if state is None or kind not in ("entered", "complete", "snapshot"):
            return
        n, i = row.get("op_count"), row.get("rank")
        if (type(n) is not int or n <= 0 or type(i) is not int or not 0 <= i < len(ranks)
                or len(ranks) != state["size"] or row.get("world_size") != len(ranks)
                or row.get("_origin", 0) != ranks[i] // 8):
            self.permanent(c)
            return
        if n <= state["loss"] or n < state["high"] - 1:
            return
        state["high"] = max(state["high"], n)
        ops = state["ops"]
        for old in tuple(ops):
            if old < state["high"] - 1:
                del ops[old]
        if kind == "snapshot":
            return
        sig = (row.get("op"), row.get("count"), row.get("datatype"))
        op = ops.setdefault(n, dict(sig=sig, entered={}, done=set(), bad=False))
        start = row.get("mono_ns")
        if (sig != op["sig"] or sig[0] != "AllReduce" or type(sig[1]) is not int or sig[1] <= 0
                or not sig[2] or type(start) is not int or start <= 0):
            op["bad"] = True
        elif kind == "entered" and i not in op["entered"]:
            op["entered"][i] = start
        elif (kind == "complete" and i not in op["done"] and i in op["entered"]
              and row.get("start_mono_ns") == op["entered"][i] <= start):
            op["done"].add(i)
        else:
            op["bad"] = True

    def seal(self, complete):
        if not complete:
            return []
        sealed = []
        for c, state in list(self.pending.items()):
            high, ops = state["high"], state["ops"]
            if all(n in ops and not ops[n]["bad"] and len(ops[n]["done"]) == state["size"]
                   for n in (high-1, high)):
                self.floor[c] = high
                del self.pending[c]
                self.stats["restored"] += 1
                sealed.append((c, high))
        return sealed
