"""Join a real Work.wait, a same-stream bucket and concurrent endpoint state."""

from collections import OrderedDict

MS = 10**6


class StreamChain:
    def __init__(self, limit=4096):
        self.limit = limit
        self.links = OrderedDict()
        self.pre = OrderedDict()
        self.queues = OrderedDict()
        self.pp = OrderedDict()
        self.seen = OrderedDict()
        self.source = OrderedDict()
        self.anchors = OrderedDict()
        self.dwell = {}
        self.overflow = 0

    def store(self, table, k, value):
        table[k] = value
        table.move_to_end(k)
        if len(table) > self.limit:
            table.popitem(last=False)
            self.overflow += 1

    def invalidate(self, comm):
        # Other concurrent paths must survive an unrelated sampling loss.
        for table in (self.source, self.pre, self.queues, self.pp, self.links):
            for key, (_, row) in tuple(table.items()):
                if key[0] == comm or any(row.get(field) and row[field][0] == comm
                                         for field in ("src", "dst", "queue")):
                    del table[key]
        for key, (_, endpoints) in tuple(self.anchors.items()):
            if key[0] == comm or any(k[0] == comm for k in endpoints):
                del self.anchors[key]
                self.source.pop(key, None)
        self.dwell = {k:v for k,v in self.dwell.items() if k[0] != comm}

    def ingest(self, row, now):
        e = row["event"]
        if e == "work_link":
            k = (*row["src"], row["rank"])
            self.store(self.links, k, (now, row))
        elif e == "queue_receipt":
            self.store(self.queues, (*row["src"], row["rank"]), (now, row))
        elif e == "tail_fence":
            self.store(self.pre, (*row["src"], row["rank"]), (now, row))
        elif e == "pp_sync":
            self.store(self.pp, tuple(row["key"]), (now, row))
        else:
            return False
        return True

    def note(self, row, now):
        if row["event"] == "boundary_evidence":
            key = row["comm_hash"], row.get("op_count", row.get("ordinal")), row["rank"]
            if row.get("axis") == "pp":
                key += tuple(row["witness"]), row["peer"]
            self.store(self.source, key, (now, row))

    def once(self, key, item, now, publish):
        if key not in self.seen:
            self.store(self.seen, key, (now, None))
            publish(dict(item, observed_ns=now, roots=[]))

    def resolve(self, reports, gaps, now, publish, pp_active=None):
        for table in (self.source, self.pre, self.queues, self.pp, self.links, self.seen, self.anchors):
            while table and now - next(iter(table.values()))[0] > 5_000 * MS:
                table.popitem(last=False)
        if self.overflow:
            publish(
                dict(
                    event="coverage_gap",
                    kind="stream_chain_capacity",
                    roots=[],
                    count=self.overflow,
                    observed_ns=now,
                )
            )
            self.overflow = 0
        active = {
            tuple(r["key"]): r for part in reports for r in part.get("live", ()) if r["key"][0] not in gaps
        }
        current = {}
        for key, state in active.items():
            if state["axis"] != "tp" or state["scope"] not in (
                "gpu_start_not_observed",
                "compute_input_pending",
            ):
                continue
            if len(state["ranks"]) != 1:
                continue
            rank = state["ranks"][0]
            k = (*key, rank)
            pre = self.pre.get(k)
            if not pre or state["entries"].get(rank) != pre[1]["entry_ns"]:
                continue
            # A single primitive-lag snapshot is insufficient. Require a stable
            # endpoint and peer progress on two distinct complete cuts.
            first, previous = self.dwell.get(k, (now, now))
            if now - previous > 180 * MS:
                first = now
            current[k] = first, now
            if now - first >= 120 * MS:
                self.once(
                    ("tail", k),
                    dict(
                        event="boundary_evidence",
                        kind="tp_tail_pending",
                        axis="tp",
                        comm_hash=key[0],
                        op_count=key[1],
                        rank=rank,
                        ranks=[rank],
                        category="rank_evidence",
                        basis=state["scope"],
                        call_id=pre[1]["serial"],
                        ready_ns=pre[1]["ready_ns"],
                    ),
                    now,
                    publish,
                )
        self.dwell = current
        for k, (when, src) in list(self.source.items()):
            if k[0] in gaps:
                continue
            if src["axis"] == "tp":
                op = k[:2]
                tp = active.get(op)
                if not tp or tp["ranks"] != [k[2]]:
                    continue
                if src["kind"] == "upstream_admission" and tp["scope"] != "host_pre_enqueue_late":
                    continue
                if src["kind"] == "tp_tail_pending" and (*op, k[2]) not in current:
                    continue
                for rank, entry in tp["entries"].items():
                    pair = self.links.get((*op, rank))
                    if not pair:
                        continue
                    link = pair[1]
                    dst = tuple(link["dst"])
                    dp = active.get(dst)
                    if (
                        not dp
                        or dp["axis"] != "dp"
                        or dp["scope"] != "compute_input_pending"
                        or dp["ranks"] != [rank]
                        or dp["entries"].get(rank) != link["dst_ns"]
                        or entry != link["entry_ns"]
                        or not entry <= link["wait_ns"] <= link["dst_ns"]
                    ):
                        continue
                    self.once(
                        ("stream", k, dst, rank),
                        dict(
                            event="chain_evidence",
                            kind="tp_dp_stream",
                            rank=k[2],
                            axis="tp",
                            comm_hash=k[0],
                            op_count=k[1],
                            waiter=rank,
                            consumer=dst,
                            native=link.get("native", False),
                            evidence="work_wait_same_stream_and_pending_bucket",
                            wait_ns=link["wait_ns"],
                            tp_ns=entry,
                            dp_ns=link["dst_ns"],
                        ),
                        now,
                        publish,
                    )
            if src["axis"] == "pp":
                witness = tuple(src["witness"])
                # A cached synchronize pulse must never outlive the endpoint.
                if pp_active is not None and not pp_active(witness):
                    continue
                sync = self.pp.get(witness)
                if not sync or now - sync[0] > 140 * MS:
                    continue
                pulse = sync[1]
                peer = src["peer"]
                if pulse["global_rank"] != peer or pulse["sampled_ns"] - pulse["since"] < 200 * MS:
                    continue
                missing = [
                    (op, s["axis"])
                    for op, s in active.items()
                    if s["ranks"] == [peer] and s["scope"] == "host_pre_enqueue_late"
                ]
                tp = [op for op, axis in missing if axis == "tp"]
                dp = [op for op, axis in missing if axis == "dp"]
                if len(tp) != 1 or len(dp) != 1:
                    continue
                # The first missing ingress is immutable. During recovery
                # the TP queue drains in order and the gap advances. A new
                # gap on that member is not a second effect of the old PP.
                pair = (tp[0], dp[0])
                if k not in self.anchors:
                    self.store(self.anchors, k, (now, pair))
                if self.anchors[k][1] != pair:
                    continue
                self.once(
                    ("barrier", k),
                    dict(
                        event="chain_evidence",
                        kind="pp_blocked_admission",
                        rank=k[2],
                        axis="pp",
                        comm_hash=k[0],
                        ordinal=k[1],
                        waiter=peer,
                        witness=src["witness"],
                        missing_tp=tp[0],
                        missing_dp=dp[0],
                        evidence="pending_pp_device_barrier_and_two_missing_admissions",
                    ),
                    now,
                    publish,
                )
                # The stalled PP peer cannot have submitted its own missing
                # TP/DP. Follow only *other* members with actual receipts.
                comm, first = tp[0]
                for (c, n, r), (_, link) in self.links.items():
                    if c != comm or r == peer or not first <= n < first + 512:
                        continue
                    q = link.get("queue")
                    if link.get("native"):
                        pre = self.queues.get((c, n, r))
                        if not pre or pre[1]["entry_ns"] != link["entry_ns"]:
                            continue
                        q = pre[1].get("queue")
                    if not q or q[:2] != [c, n] or q[3] > first or not q[4]:
                        continue
                    dst = tuple(link["dst"])
                    bucket = active.get(dst)
                    if (
                        not bucket
                        or bucket["axis"] != "dp"
                        or bucket["scope"] != "compute_input_pending"
                        or bucket["ranks"] != [r]
                        or bucket["entries"].get(r) != link["dst_ns"]
                    ):
                        continue
                    entries = [
                        active.get((comm, j), {}).get("entries", {}).get(r) for j in range(first, n + 1)
                    ]
                    if (
                        None in entries
                        or any(a >= b for a, b in zip(entries, entries[1:]))
                        or entries[-1] != link["entry_ns"]
                        or not entries[-1] <= link["wait_ns"] <= link["dst_ns"]
                    ):
                        continue
                    self.once(
                        ("queue", k, dst, r),
                        dict(
                            event="chain_evidence",
                            kind="pp_tp_dp_queue",
                            rank=k[2],
                            axis="pp",
                            comm_hash=k[0],
                            ordinal=k[1],
                            waiter=peer,
                            relay_rank=r,
                            witness=src["witness"],
                            missing_tp=tp[0],
                            missing_dp=dp[0],
                            tail=[c, n],
                            consumer=dst,
                            queue=q,
                            native=link.get("native", False),
                            first_ns=entries[0],
                            tp_ns=entries[-1],
                            wait_ns=link["wait_ns"],
                            dp_ns=link["dst_ns"],
                            evidence="pp_sync_contiguous_native_tp_queue_and_pending_bucket",
                        ),
                        now,
                        publish,
                    )
