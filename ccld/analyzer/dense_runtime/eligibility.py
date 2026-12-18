"""Check that a replica could have reached its first DP bucket before voting H1.

This is a scheduling veto, never a producer binding. It uses only completed
native PP receives and DP entries reported by the very same rank.
"""
from collections import deque


class PipelineAdmission:
    def __init__(self):
        self.receive = {}
        self.entries = {}
        self.pending = {}

    def observe(self, graph, model, event):
        tag = event["event"]
        if tag not in ("entered", "complete"):
            return
        c, r = event["comm_hash"], event["rank"]
        if c in model.invalid:
            return
        members = model.members.get(c, {})
        g = members.get(r)
        z = graph.layout.get(g)
        if not z or len(z["pp"]) < 2:
            return
        if event.get("native_p2p"):
            if tag != "complete":
                return
            endpoint = graph.live.get((c, event["op_count"], r))
            if not endpoint or endpoint[0] != "Recv":
                return
            lane = z["pp"]
            index = lane.index(g)
            neighbor = lane[index + 1] if index + 1 < len(lane) else lane[index - 1]
            if members.get(endpoint[1]) != neighbor or not graph.match(model, c, lane):
                return
            current = (c, endpoint[1], endpoint[3], endpoint[2], event["mono_ns"])
            old = self.receive.get(g)
            if old and (old[:3] != current[:3] or current[3] != old[3]+1 or current[4] < old[4]):
                self.entries.pop(g, None)
            self.receive[g] = current
            return
        if (tag != "entered" or event.get("op") != "AllReduce" or
                event.get("count") != z["first"]):
            return
        n = event["op_count"]
        if not graph.match(model, c, z["dp"]):
            # The first rank can enter before the other agents register the
            # communicator. Save a local sample, never use a partial world
            # for a decision. first_bucket revalidates the complete map.
            if (n != 1 or model.worlds.get(c) != len(z["dp"])
                    or not set(members.values()).issubset(z["dp"])):
                return
        if n < 1 or (n - 1) % z["nb"]:
            return
        record = self.receive.get(g)
        if not record or record[0] in model.invalid or record[4] > event["mono_ns"]:
            self.entries.pop(g, None)
            return
        step = 1 + (n-1)//z["nb"]
        buf = self.entries.setdefault(g, deque(maxlen=2))
        buf.append((c, step, record[3], event["mono_ns"]))

    def hold(self, graph, m, row, now):
        c, n = key = row["comm_hash"], row["op_count"]
        g, = row["roots"]
        z = graph.layout.get(g)
        buf = self.entries.get(g)
        rec = self.receive.get(g)
        if (not z or not buf or not rec or rec[0] in m.invalid
                or key in self.pending or len(self.pending) >= m.limit):
            return False
        step = graph.back.first_bucket(graph, m, c, n, g, {g})
        if not step or step < 2:
            return False
        last = buf[-1]
        stride, remainder = divmod(last[2], step-1)
        if last[:2] != (c, step-1) or stride < 1 or remainder:
            return False
        span = 0
        if len(buf) == 2:
            prev = buf[0]
            if prev[:3] != (c, step-2, last[2]-stride) or prev[3] >= last[3]:
                return False
            span = last[3]-prev[3]
        goal = stride*step
        if not last[2] <= rec[3] < goal:
            return False
        # Demand independent confirmation from every admitted replica.
        for r in m.rounds[key].entered:
            peer = m.members[c][r]
            other = self.entries.get(peer)
            lane = self.receive.get(peer)
            layout = graph.layout.get(peer)
            if (not other or other[-1][:3] != (c, step, goal) or not lane
                    or lane[0] in m.invalid or lane[2] != rec[2] or not layout
                    or layout["nb"] != z["nb"] or layout["first"] != z["first"]
                    or layout["pp"].index(peer) != z["pp"].index(g)):
                return False
            # A single local checkpoint is useful only with an independently
            # observed full stride at a peer and the same prior ordinal.
            if len(buf) == 1:
                if (len(other) < 2 or other[0][:3] != last[:3]
                        or other[1][3] <= other[0][3]):
                    return False
                span = max(span, other[1][3] - other[0][3])
        self.pending[key] = dict(row=row, rank=g, pp=rec[:3], goal=goal, ordinal=rec[3],
                                 since=now, progress=now, ready=None,
                                 silence=max(m.startup_ns, span))
        graph.audit("pipeline_hold", dest=key, g=g, received=rec[3], required=goal)
        return True

    def tick(self, graph, m, now, write):
        for key, item in list(self.pending.items()):
            c, _ = key
            x = m.rounds.get(key)
            g = item["rank"]
            rec = self.receive.get(g)
            reason = None
            if not x or x.bad or c in m.invalid or item["pp"][0] in m.invalid:
                reason = "pipeline_coverage_gap"
            elif x.closed or len(x.entered) == len(m.members[c]):
                # A provisional absence must not mask a later device stall.
                x.posted.discard("H1")
                graph.audit("pipeline_arrived", dest=key, g=g, held_ns=now-item["since"])
                del self.pending[key]
                continue
            elif not rec or rec[:3] != item["pp"] or rec[3] < item["ordinal"] or rec[3] > item["goal"]:
                reason = "pipeline_schedule_changed"
            elif rec[3] < item["goal"]:
                if rec[3] > item["ordinal"]:
                    item.update(progress=now, ordinal=rec[3])
                if now-item["progress"] < item["silence"]:
                    continue
                reason = "pipeline_progress_missing"
            elif item["ready"] is None:
                item["ready"] = now
                continue
            elif now-item["ready"] < m.hang:
                continue
            elif any(m.watermarks.get(m.hosts[c, r], 0) < item["ready"]+m.hang
                     for r in m.members[c]):
                continue
            if reason:
                write(dict(item["row"], event="unresolved", reason=reason,
                           required_receive=item["goal"], received=item["ordinal"]))
                graph.audit("pipeline_uncertain", dest=key, g=g)
            else:
                write(dict(item["row"], stage="after_pipeline_input", observed_ns=now,
                           first_candidate_ns=item["since"], required_receive=item["goal"]))
                graph.audit("pipeline_rearmed", dest=key, g=g)
            del self.pending[key]
