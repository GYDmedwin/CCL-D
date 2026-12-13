"""Corroborate a missing native endpoint using a current, local framework call.

This evidence identifies the late admission boundary. It never adds an
unobserved cross-domain wait to the causal graph.
"""

import json
from collections import Counter, deque
from pathlib import Path

MS = 1_000_000
LIVE_NS = 250 * MS
# Reconciliation uses the existing 16-bucket journal and 3 s retention.
# It never extends the lifetime of evidence submitted to the owner.
RECONCILE_NS = 3000 * MS


class LocalBoundary:
    def __init__(self, path, node):
        self.path, self.node, self.offset = Path(path), node, 0
        self.groups, self.last, self.active = {}, {}, {}
        self.gaps, self.published = set(), set()
        self.recent, self.fences, self.bucket = {}, {}, {}
        self.cold = set()
        self.finished_batch = {}
        self.finished_bucket = {}
        self.closed = set()
        self.tp = {}
        self.links = {}
        self.native = {}
        self.ends = {}
        self.need_end = {}
        self.stats = Counter()

    def register(self, c, axis, members):
        for rank in members:
            if rank // 8 != self.node:
                continue
            key = rank, axis
            previous = self.groups.setdefault(key, (c, tuple(members)))
            if previous != (c, tuple(members)):
                self.gaps.update((previous[0], c))

    def observe(self, row, groups):
        c, kind = row["comm_hash"], row["event"]
        if kind == "comm_end":
            self.closed.add(c)
        if kind in ("dropped", "rank_stream_lost", "coverage_gap"):
            self.gaps.add(c)
        if kind == "complete" and c in groups and groups[c][0] == "tp" and row.get("start_mono_ns"):
            k = c, row["rank"]
            self.ends.setdefault(k, deque(maxlen=32)).append(
                (row["op_count"], row["start_mono_ns"], row["mono_ns"])
            )
        if (
            kind == "wait_observation"
            and row.get("active")
            and row.get("wait_source") == "transparent_device"
        ):
            # Only the data-plane generation-checked wait, never a host
            # timestamp or a coincident pair of submissions, links the domains.
            src = row["producer_comm"]
            if c not in groups or src not in groups or groups[c][0] != "dp" or groups[src][0] != "tp":
                return
            if not (0 <= row["rank"] < len(groups[c][1]) and 0 <= row["producer_rank"] < len(groups[src][1])):
                return
            r = groups[c][1][row["rank"]]
            if r // 8 != self.node or r != groups[src][1][row["producer_rank"]]:
                return
            key = (r, c, row["op_count"])
            if len(self.need_end) < 256:
                self.need_end[src, row["producer_op"], row["producer_rank"]] = (
                    row["mono_ns"],
                    row.get("wait_began_ns", 0),
                )
            else:
                self.stats["terminal_request_capacity"] += 1
            proof = (src, row["producer_op"], row.get("wait_began_ns", 0), row["mono_ns"])
            if key in self.native and proof != self.native[key]:
                self.gaps.add(c)
            elif len(self.native) < 256:
                self.native[key] = proof
            else:
                self.gaps.add(c)
                self.stats["native_link_capacity"] += 1
            return
        if kind != "entered" or c not in groups:
            return
        axis, members = groups[c]
        rank = members[row["rank"]]
        if (rank, axis) not in self.groups:
            self.register(c, axis, members)
        if axis == "pp":
            if not row.get("native_p2p"):
                return
            key = rank, c, row["op"].lower(), members[row["peer"]]
            ordinal = row["peer_ordinal"]
        else:
            key = rank, c, "allreduce", -1
            ordinal = row["op_count"]
        prior = self.last.get(key)
        if prior and ordinal != prior[0] + 1:
            self.gaps.add(c)
        self.last[key] = (ordinal, row["mono_ns"])
        if axis == "tp" and row.get("op") == "AllReduce":
            self.tp.setdefault(rank, deque(maxlen=32)).append((c, ordinal, row["count"], row["mono_ns"]))
        if axis == "dp" and row.get("op") == "AllReduce" and row["count"] > 1_000_000:
            # Permit startup skew only for the immediate successor of the
            # registration entry. Later buckets retain the short guard.
            if rank not in self.bucket and prior and ordinal == prior[0] + 1 and c not in self.gaps:
                self.cold.add((rank, c, ordinal))
            self.bucket[rank] = self.bucket.get(rank, 0) + 1
            self.recent.setdefault(rank, deque(maxlen=16)).append(
                (c, ordinal, row["count"], row["mono_ns"], self.bucket[rank], row.get("datatype"))
            )

    def records(self):
        try:
            fd = self.path.open("rb")
        except FileNotFoundError:
            return
        with fd:
            fd.seek(self.offset)
            for line in fd:
                if not line.endswith(b"\n"):
                    return
                self.offset += len(line)
                yield json.loads(line)

    def _receipt(self, row):
        # Optional thread-local tail captured across one native dispatch.
        # A changed key identifies the submission, never a wait or a cause.
        q = row.get("dp_native")
        if (row.get("batch_size") != 1 or row.get("batch_index") != 0
                or not isinstance(q, list) or len(q) != 5
                or not all(type(x) is int for x in q[1:])):
            return False
        c, op, local, first, epoch = q
        rank = row["global_rank"]
        group = self.groups.get((rank, "dp"))
        return bool(group and group[0] == c and c not in self.closed and c not in self.gaps
                    and 0 <= local < len(group[1]) and group[1][local] == rank
                    and 0 < first <= op and epoch > 0)

    def _await_native(self, row, now):
        # Keep only unambiguous, next-in-order singleton identities, including
        # older traces without a tail. Bound skew by time AND native history.
        rank, ordinal = row["global_rank"], row.get("bucket")
        group = self.groups.get((rank, "dp"))
        return (group and group[0] not in self.closed and group[0] not in self.gaps
                and row.get("batch_size") == 1 and row.get("batch_index") == 0
                and type(ordinal) is int and 0 < ordinal - self.bucket.get(rank, 0) <= 16
                and ("dp_native" not in row or self._receipt(row))
                and now - row["ready_ns"] <= RECONCILE_NS)

    def _batch_inputs(self, rows, now):
        # Check the whole batch before yielding a single fence. An identical
        # size is not a unique key. The registered DP ordinal must agree too.
        rank = rows[0]["global_rank"]
        first = rows[0]
        gen, size = first.get("batch_gen"), first.get("batch_size")
        fields = ("batch_gen", "batch_size", "batch_index", "started_ns",
                  "returned_ns", "ready_ns", "count", "bucket", "serial")
        if (not all(type(r.get(k)) is int for r in rows for k in fields)
                or not 1 <= size <= 16 or gen <= self.finished_batch.get(rank, 0)
                or len(rows) != size or len({r["serial"] for r in rows}) != size):
            return
        rows.sort(key=lambda r: r["batch_index"])
        begin, end = first["started_ns"], first["returned_ns"]
        start_bucket = rows[0]["bucket"]
        if start_bucket <= self.finished_bucket.get(rank, 0) or end < begin:
            return
        dtype = {"torch.float32": "ncclFloat32", "torch.bfloat16": "ncclBfloat16",
                 "torch.float16": "ncclFloat16", "torch.float64": "ncclFloat64"}
        recent = self.recent.get(rank, ())
        entries = []
        for i, row in enumerate(rows):
            if (row["batch_index"] != i or row["batch_size"] != size or row["axis"] != "dp"
                    or row["bucket"] != start_bucket + i or row["started_ns"] != begin
                    or row["returned_ns"] != end or not 0 <= now - row["ready_ns"] <= RECONCILE_NS
                    or (i and row["serial"] <= rows[i - 1]["serial"])):
                return
            matches = [v for v in recent if v[4] == row["bucket"]]
            if len(matches) != 1:
                return
            c, n, count, entered, _, native_type = matches[0]
            if "dp_native" in row and (not self._receipt(row) or row["dp_native"][:2] != [c, n]):
                return
            guard = 25 if (rank, c, n) in self.cold else 5
            if (c in self.gaps or c in self.closed or count != row["count"]
                    or not native_type or native_type != dtype.get(row.get("dtype_name"))
                    or not begin <= entered <= end + guard * MS
                    or (i and (entries[-1][0] != c or entries[-1][1] + 1 != n
                               or entries[-1][3] > entered))):
                return
            entries.append(matches[0])
        # Do not hide an extra native submission inside the same batch.
        if any(v[0] == c and begin <= v[3] <= max(end, entries[-1][3])
               and v not in entries for v in recent):
            return
        self.finished_batch[rank] = gen
        self.finished_bucket[rank] = start_bucket + size - 1
        return entries

    def _poll_batches(self, now):
        batches = {}
        for key, r in self.fences.items():
            if r.get("coalesced"):
                batches.setdefault((key[0], r.get("batch_gen")), []).append(r)
        for rows in batches.values():
            entries = self._batch_inputs(rows, now)
            if not entries:
                if any(now - r["ready_ns"] > LIVE_NS for r in rows):
                    if len(rows) == 1 and self._await_native(rows[0], now):
                        continue
                    for r in rows:
                        del self.fences[r["global_rank"], r["serial"]]
                    self.stats["dp_inputs_expired_unbound"] += len(rows)
                continue
            late = any(now - r["ready_ns"] > LIVE_NS for r in rows)
            for r, (c, n, _, entered, _, _) in zip(rows, entries):
                rank, serial = r["global_rank"], r["serial"]
                del self.fences[rank, serial]
                if "dp_native" in r:
                    self.stats["dp_receipts_verified"] += 1
                if late:
                    self.stats["dp_inputs_late_match"] += 1
                    continue
                self.stats["coalesced_dp_inputs_bound"] += 1
                # A one-item batch has an unambiguous framework enqueue interval.
                # Never transfer a shared batch delay to an individual bucket.
                proof = {}
                if r["batch_size"] == 1:
                    start = r.get("enqueue_started_ns")
                    end = r.get("enqueue_returned_ns")
                    if (type(start) is int and type(end) is int
                            and 0 < start <= end - MS and end <= r["started_ns"] <= entered):
                        proof = dict(enqueue_started_ns=start, enqueue_returned_ns=end)
                yield dict(event="input_fence", comm_hash=c, op_count=n, global_rank=rank,
                           call_id=serial, ready_ns=r["ready_ns"], entry_ns=entered,
                           batch_gen=r["batch_gen"], batch_index=r["batch_index"],
                           batch_size=r["batch_size"], coalesced=True, **proof)

    def poll(self, now):
        for row in self.records():
            rank = row["global_rank"]
            if rank // 8 != self.node:
                continue
            if row.get("pp_sync"):
                c, n, i = row["key"]
                group = self.groups.get((rank, "pp"))
                if (
                    group
                    and group[0] == c
                    and c not in self.gaps
                    and c not in self.closed
                    and 0 <= i < len(group[1])
                    and group[1][i] == rank
                ):
                    yield dict(row, event="pp_sync")
                continue
            if row.get("queue_issued"):
                self.links[rank, row["serial"], "queue"] = row
                continue
            if row.get("work_link") or row.get("axis") == "tp" and row.get("pre_ready"):
                self.links[rank, row["serial"], bool(row.get("work_link"))] = row
                continue
            if row.get("pre_ready"):
                key = rank, row["serial"]
                if key in self.fences and (row.get("coalesced") or self.fences[key].get("coalesced")):
                    self.fences[key]["batch_size"] = 0
                    self.stats["duplicate_batch_record"] += 1
                    continue
                if row.get("coalesced") and self._receipt(row):
                    self.stats["dp_receipts_registered"] += 1
                    if row["bucket"] > self.bucket.get(rank, 0):
                        self.stats["dp_receipts_before_journal"] += 1
                self.fences[key] = row
                self.stats["dp_inputs_seen"] += 1
                continue
            if row["active"]:
                self.active[rank] = row
            elif self.active.get(rank, {}).get("serial") == row["serial"]:
                del self.active[rank]
        # TP folding is lossless for the frontier but erases the terminal
        # interval a later DP admission may need. Export only linked sources.
        for key, (stamp, waited) in list(self.need_end.items()):
            c, n, r = key
            if c in self.gaps or c in self.closed or now - stamp > 3000 * MS:
                del self.need_end[key]
                self.stats["terminal_unavailable"] += 1
                continue
            found = [(start, end) for op, start, end in self.ends.get((c, r), ()) if op == n]
            if len(found) != 1:
                continue
            del self.need_end[key]
            start, end = found[0]
            if 0 < start <= waited < end:
                yield dict(
                    event="linked_terminal", comm_hash=c, op_count=n, rank=r, start_mono_ns=start, mono_ns=end
                )
        for key, (src, n, waited, stamp) in list(self.native.items()):
            rank, c, op = key
            if (
                now - stamp > 350 * MS
                or c in self.gaps
                or src in self.gaps
                or c in self.closed
                or src in self.closed
            ):
                self.stats["native_link_ineligible"] += 1
                del self.native[key]
                continue
            begin = [v[3] for v in self.tp.get(rank, ()) if v[:2] == (src, n)]
            bucket = [v[3] for v in self.recent.get(rank, ()) if v[:2] == (c, op)]
            if len(begin) != 1 or len(bucket) != 1:
                continue
            del self.native[key]
            if not begin[0] <= waited <= bucket[0] <= stamp:
                self.stats["native_link_unordered"] += 1
                continue
            yield dict(
                event="work_link",
                native=True,
                src=[src, n],
                dst=[c, op],
                rank=rank,
                entry_ns=begin[0],
                dst_ns=bucket[0],
                wait_ns=waited,
            )
        for code, link in list(self.links.items()):
            rank, serial, work = code
            issued = work == "queue"
            work = work is True
            timestamp = link["returned_ns"] if issued else (link["dst_end"] if work else link["ready_ns"])
            if now - timestamp > 350 * MS:
                del self.links[code]
                continue
            begin, end, count = (
                (link["src_begin"], link["src_end"], link["src_size"])
                if work
                else (link["started_ns"], link["returned_ns"], link["count"])
            )
            src = [
                v
                for v in self.tp.get(rank, ())
                if v[0] not in self.gaps
                and v[0] not in self.closed
                and v[2] == count
                and begin <= v[3] <= end
            ]
            if len(src) != 1:
                continue
            c, n, _, entered = src[0]
            queue = link.get("queue")
            if queue and (
                len(queue) != 5
                or queue[:2] != [c, n]
                or not 0 <= queue[2] < len(self.groups[rank, "tp"][1])
                or self.groups[rank, "tp"][1][queue[2]] != rank
                or not queue[4]
            ):
                queue = None
            if issued:
                if queue:
                    yield dict(
                        event="queue_receipt",
                        queue=queue,
                        src=[c, n],
                        rank=rank,
                        entry_ns=entered,
                        serial=serial,
                    )
            elif work:
                dst = [
                    v
                    for v in self.recent.get(rank, ())
                    if v[0] not in self.gaps
                    and v[0] not in self.closed
                    and v[2] == link["dst_size"]
                    and v[4] == link["bucket"]
                    and link["dst_begin"] <= v[3] <= link["dst_end"] + 5 * MS
                ]
                if len(dst) != 1:
                    continue
                if not entered <= link["wait_started"] <= link["wait_ended"] <= link["dst_begin"]:
                    continue
                yield dict(
                    event="work_link",
                    queue=queue,
                    src=[c, n],
                    dst=list(dst[0][:2]),
                    rank=rank,
                    entry_ns=entered,
                    dst_ns=dst[0][3],
                    wait_ns=link["wait_started"],
                    serial=serial,
                )
            else:
                yield dict(
                    event="tail_fence",
                    queue=queue,
                    src=[c, n],
                    rank=rank,
                    entry_ns=entered,
                    serial=serial,
                    ready_ns=link["ready_ns"],
                )
            del self.links[code]
        if self.fences:
            yield from self._poll_batches(now)
        for code, fence in list(self.fences.items()):
            if fence.get("coalesced"):
                continue
            rank, serial = code
            known = [
                v
                for v in self.recent.get(rank, ())
                if v[4] == fence["bucket"]
                and fence["started_ns"]
                <= v[3]
                <= fence["returned_ns"] + (25 if (rank, v[0], v[1]) in self.cold else 5) * MS
                and v[2] == fence["count"]
                and v[0] not in self.gaps
            ]
            if now - fence["ready_ns"] > LIVE_NS:
                # Count late matches separately. Never feed stale observations
                # back into a live decision, even when identity is recoverable.
                label = "dp_inputs_late_match" if len(known) == 1 else "dp_inputs_expired_unbound"
                self.stats[label] += 1
                del self.fences[code]
                continue
            if len(known) == 1:
                c, n, _, entered = known[0][:4]
                del self.fences[code]
                if c in self.closed:
                    self.stats["dp_inputs_terminal_match"] += 1
                    continue
                yield dict(
                    event="input_fence",
                    comm_hash=c,
                    op_count=n,
                    global_rank=rank,
                    call_id=serial,
                    ready_ns=fence["ready_ns"],
                    entry_ns=entered,
                )
        current = set()
        for rank, x in self.active.items():
            if not 0 <= now - x["sampled_ns"] <= 125 * MS or x["sampled_ns"] - x["started_ns"] < 120 * MS:
                continue
            axis = x["axis"]
            pair = self.groups.get((rank, axis))
            if not pair or pair[0] in self.gaps or pair[0] in self.closed:
                continue
            c, members = pair
            for direction, peer, count in x["entries"]:
                if (axis == "pp" and peer not in members) or count <= 0:
                    continue
                prev = self.last.get((rank, c, direction, peer))
                if not prev or prev[1] >= x["started_ns"]:
                    continue
                key = (rank, x["serial"], axis, c, direction, peer, prev[0] + 1, count)
                current.add(key)
                yield dict(
                    event="call_boundary",
                    key=key,
                    active=True,
                    sampled_ns=x["sampled_ns"],
                    started_ns=x["started_ns"],
                )
        for key in self.published - current:
            yield dict(event="call_boundary", key=key, active=False)
        self.published = current


class BoundaryJoin:
    def __init__(self):
        self.pending = {}
        self.high_water = {}

    def update(self, row, now):
        k = tuple(row["key"])
        if not row["active"]:
            self.pending.pop(k, None)
            return
        if k not in self.pending and len(self.pending) >= 4096:
            return
        old = self.pending.get(k)
        stamp = row["sampled_ns"]
        if old and stamp <= old[1]:
            return
        first = old[0] if old and now - old[2] <= 150 * MS else stamp
        self.pending[k] = (first, stamp, now, row["started_ns"])

    def resolve(self, pipeline, now, emit):
        peers = {}
        if not self.pending:
            return
        e = pipeline.evidence
        for src, root in pipeline.roots.items():
            if src in e.root_deadlines:
                continue
            key = (root["source_rank"], root["comm"], root["direction"], root["peer"], root["ordinal"])
            peers[key] = root
        matches = {}
        for key, (first, last, arrival, began) in list(self.pending.items()):
            r, serial, axis, c, direction, peer, n, count = key
            if c in pipeline.gapped or now - arrival > 150 * MS:
                del self.pending[key]
                continue
            if last - first < 20 * MS or last - began < 200 * MS:
                continue
            if axis == "pp":
                root = peers.get((r, c, direction, peer, n))
                if not root or root.get("endpoint_count") != count:
                    continue
                fields = dict(peer=peer, direction=direction, ordinal=n, witness=root["witness"])
            else:
                p = e.pending.get((c, n))
                if (
                    not p
                    or p.rank != r
                    or (c, n) in e.pending_deadlines
                    or p.count != count
                    or e.live_sources((c, n))
                ):
                    continue
                fields = dict(op_count=n)
            matches.setdefault(r, []).append((key, fields, began, last))
        for rank, choices in matches.items():
            if len(choices) != 1:
                continue
            key, fields, began, last = choices[0]
            # Serial is monotone for the lifetime of this rank's wrapper.
            # A stale sample or a brief feed gap cannot reopen a closed alert.
            stream = (rank, key[3])
            if key[1] <= self.high_water.get(stream, -1):
                continue
            self.high_water[stream] = key[1]
            emit(
                dict(
                    event="boundary_evidence",
                    kind="upstream_admission",
                    category="rank_evidence",
                    rank=rank,
                    ranks=[rank],
                    roots=[],
                    axis=key[2],
                    comm_hash=key[3],
                    call_id=key[1],
                    call_started_ns=began,
                    sampled_ns=last,
                    observed_ns=now,
                    basis="open_framework_call_and_missing_native_endpoint",
                    **fields,
                )
            )
