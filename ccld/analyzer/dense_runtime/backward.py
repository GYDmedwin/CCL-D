"""Trace a missing backward send through a TP queue without timestamp matching."""
from collections import OrderedDict, deque

MS = 10**6
FRESH = 180 * MS


def retain(cache, key, value, limit):
    cache[key] = value
    cache.move_to_end(key)
    if len(cache) > limit:
        cache.popitem(last=False)


def pending(samples, now):
    if len(samples) < 2:
        return False
    a, b = samples[-2:]
    return (a[2] == b[2] == 'pending' and a[3] == b[3] > 0
            and a[1] < b[0] and 0 <= now - b[1] < FRESH)


def send_queue(links, now):
    """Only examine a local queue with a sustained, single admission gap."""
    agent = links.agent
    m = agent.live
    for c, done in m.done.items():
        n = done + 1
        first = m.rounds.get((c, n))
        if (not first or first.closed or first.bad or not first.first
                or now - first.first < m.hang // 3 or c in m.invalid):
            continue
        peers = set(first.entered)
        missing = set(m.members[c]) - peers
        if len(missing) != 1 or len(peers) < 2:
            continue
        absent, = missing
        end = n
        # Require every operation to be outstanding with the same absent member.
        while end < n + 256:
            x = m.rounds.get((c, end))
            if (not x or x.bad or x.closed or set(x.entered) != peers
                    or any(e['event'] == 'complete' for e in x.last.values())):
                break
            end += 1
        sent = 0
        for (p, q), entry in reversed(links.direct.items()):
            if p[0] != c or not n <= p[1] < end or p[2] not in peers:
                continue
            g, _, _, b, t, host, producer, consumer, samples = entry
            if (host or producer[1] or consumer[1]
                    or producer[0] != m.rounds[p[:2]].entered[p[2]]['mono_ns']):
                continue
            if q[1] >> 63:
                spec = agent.pp_keys.get(q)
                if not spec or spec[0] != 'Send':
                    continue
                proof = None
            elif pending(samples, now):
                proof = samples[-2:]
            else:
                continue
            links.send(dict(event='tp_queue', gap=[c, n, absent], via=g,
                            src=p, dst=q, begin=producer[0], wait=b, entry=consumer[0],
                            observed=t, at=now, probes=proof))
            sent += 1
            if sent == 64:
                break


class Backward:
    """Retain bounded native order and validate paths at the time of a vote."""
    def __init__(self):
        self.sends = OrderedDict()
        self.queues = OrderedDict()
        self.roots = OrderedDict()

    def observe(self, key, record):
        if record[0] != 'Send':
            return
        lane = key[0], key[2], record[1]
        history = self.sends.get(lane)
        if history is None:
            history = deque(maxlen=128)
            retain(self.sends, lane, history, 8192)
        history.append((record[2], record[3], record[4]))

    def queue(self, a, m, now):
        p, q, gap = map(tuple, (a['src'], a['dst'], a['gap']))
        if (gap[0] != p[0] or not gap[1] <= p[1] < gap[1]+256 or gap[2] == p[2]
                or not a['begin'] <= a['wait'] <= a['entry'] <= a['observed'] <= a['at']):
            return
        for c, _, r in (p, q, gap):
            if c in m.invalid or m.hosts.get((c, r)) != a['node']:
                return
        if any(m.members[c][r] != a['via'] for c, _, r in (p, q)):
            return
        if not q[1] >> 63 and not pending(a['probes'] or [], a['at']):
            return
        retain(self.queues, (p, q), (now, a), 2048)

    def remember(self, row):
        if (row['event'] == 'source' or row.get('relation') == 'dp_pp_tp') and row.get('kind') == 'H1' and len(row['roots']) == 1:
            key = row['comm_hash'], row['op_count']
            retain(self.roots, key, row['roots'][0], 512)

    @staticmethod
    def first_bucket(graph, m, c, n, g, missing):
        z = graph.layout.get(g)
        x = m.rounds.get((c, n))
        if (not z or not x or x.closed or x.bad or not x.entered or n < 1
                or m.done.get(c, 0) != n - 1 or (n - 1) % z['nb']
                or not graph.match(m, c, z['dp'])):
            return
        if set(z['dp']) - {m.members[c][r] for r in x.entered} != missing:
            return
        if any(e['op'] != 'AllReduce' or e['count'] != z['first'] for e in x.entered.values()):
            return
        return (n - 1) // z['nb'] + 1

    def lane(self, graph, m, target, now):
        """A pulse must still describe an active Recv with the expected peer."""
        z = graph.layout.get(target)
        if not z or target == z['pp'][-1]:
            return
        sender = z['pp'][z['pp'].index(target)+1]
        hits = []
        for k, (at, a) in graph.pulses.items():
            if a['g'] != target or not 0 <= now-at < FRESH:
                continue
            c, _, r = k
            iv = m.time(c, r, a['t'])
            v = graph.live.get(k)
            if (not v or v[0] != 'Recv' or not graph.match(m, c, z['pp'])
                    or m.members[c].get(v[1]) != sender or not iv
                    or not 0 <= now-iv[0] < FRESH):
                continue
            send = [s for s, t in graph.live.items() if s[0] == c and s[2] == v[1]
                    and t[:4] == ('Send', r, v[2], v[3])]
            if len(send) > 1:
                return
            hits.append(dict(recv=k, sender=sender, receiver=target, ordinal=v[2],
                             count=v[3], pulse=[a['b'], a['f'], a['t']],
                             send=send[0] if send else None, peer=v[1]))
        if len(hits) == 1:
            return hits[0]

    def gate(self, graph, m, c, n, g, lane):
        """Learn the backward send ordinal from the last three DP submissions."""
        z = graph.layout.get(g)
        if (not z or z['pp'][-1] != g or z['nb'] != 1 or n < 4 or lane['sender'] != g
                or lane['send'] or self.first_bucket(graph, m, c, n, g, {g}) != n):
            return
        pc, _, receiver = lane['recv']
        history = self.sends.get((pc, lane['peer'], receiver))
        if not history or history[-1][0] != lane['ordinal'] - 1:
            return
        r, = [r for r, member in m.members[c].items() if member == g]
        if m.hosts[c, r] != m.hosts[pc, lane['peer']]:
            return
        prior = []
        for i in range(n-3, n):
            x = m.rounds.get((c, i))
            if not x or x.bad or not x.closed or r not in x.entered:
                return
            dp = x.entered[r]
            if dp['op'] != 'AllReduce' or dp['count'] != z['first']:
                return
            order = next(((o, size, t) for o, size, t in history if t >= dp['mono_ns']), None)
            if not order or order[1] != lane['count']:
                return
            prior.append((i, dp['mono_ns'], order[0], order[2]))
        delta = prior[1][2] - prior[0][2]
        if delta > 0 and prior[2][2]-prior[1][2] == delta == lane['ordinal']-prior[2][2]:
            return prior

    def origins(self, graph, m, now):
        for (c, n), g in reversed(self.roots.items()):
            z = graph.layout.get(g)
            if not z or len(z['pp']) < 2 or z['pp'][-1] != g or c in m.invalid:
                continue
            x = m.rounds.get((c, n))
            if not x or x.bad or x.closed:
                continue
            lane = self.lane(graph, m, z['pp'][-2], now)
            prior = lane and self.gate(graph, m, c, n, g, lane)
            if prior:
                yield (c, n), g, prior, lane

    def path(self, graph, m, row, now, ready):
        if (row.get('event') != 'source' or row.get('kind') not in ('H1','H3')
                or row.get('stage') != 'prefix' or len(row['roots']) != 1):
            return
        c, n = row['comm_hash'], row['op_count']
        g, = row['roots']
        z = graph.layout.get(g)
        if not z or c in m.invalid:
            return
        local = bool(row.get('node'))
        if local:
            if (row['kind'] != 'H1' or row['node'] != z['node']
                    or not graph.match(m, c, z.get('tp', []))):
                return
        else:
            step = self.first_bucket(graph, m, c, n, g, {g} if row['kind']=='H1' else set())
            if not step:
                return
        possible = []
        for root, origin, prior, seed in self.origins(graph, m, now):
            parent = seed['receiver']
            if not local and root[1] != step:
                continue
            if local:
                if g == parent:
                    possible.append((root, origin, prior, [seed], None))
                continue
            trail = []
            cur = g
            for _ in range(min(16, len(z['pp']))):
                edge = self.lane(graph, m, cur, now)
                if not edge or (edge['ordinal'], edge['count']) != (seed['ordinal'], seed['count']):
                    break
                trail.append(edge)
                if edge['send'] or edge['sender'] == origin:
                    break
                cur = edge['sender']
            if row['kind'] == 'H1' and trail and trail[-1] == seed:
                possible.append((root, origin, prior, trail[::-1], None))
                continue
            for (p, q), (seen, a) in reversed(self.queues.items()):
                if now-seen > FRESH:
                    break
                gap = a['gap']
                iv = m.time(p[0], p[2], a['at'])
                if (not iv or not 0 <= now-iv[0] < FRESH or p[0] in m.invalid
                        or self.roots.get(tuple(gap[:2])) != parent
                        or not graph.match(m, p[0], graph.layout[parent].get('tp', []))
                        or m.members[p[0]].get(gap[2]) != parent):
                    continue
                if row['kind'] == 'H3':
                    x = m.rounds[c, n]
                    if (q[:2] != (c, n) or a['via'] != g or q in ready
                            or x.entered[q[2]]['mono_ns'] != a['entry']):
                        continue
                    route = [seed]
                else:
                    if (not trail or trail[-1]['send'] != q or a['via'] != trail[-1]['sender']
                            or graph.live[q][4] != a['entry']):
                        continue
                    route = [seed] + trail[::-1]
                possible.append((root, origin, prior, route, a))
        if len(possible) == 1:
            root, origin, prior, route, queue = possible[0]
            return dict(row, event='affected', root_rank=origin, frontier=[root],
                        relation='dp_pp_tp' if local else 'dp_pp_tp_dp' if queue else 'dp_pp_dp',
                        witness=dict(history=prior, chain=route, queue=queue))
