"""Attach a completed Ring symptom to a proven live dependency, never to a time neighbor.

One instance per job and registered layout generation. Callers stamp the same
generation at ingress, including buffered slow windows. A closed communicator
cannot be reopened in this instance. Only the coordinator calls these methods.
Times are local coordinator monotonic nanoseconds.
"""
from collections import OrderedDict
from copy import deepcopy

MS = 1_000_000


def integer(v):
    return type(v) is int and v >= 0


def pair(x):
    return isinstance(x, (list, tuple)) and len(x) == 2 and isinstance(x[0], str) and integer(x[1])


class JointDecision:
    def __init__(self, epoch, groups, revision_ms=2500, retention_ms=65000, limit=4096):
        if not epoch or not 0 < revision_ms <= retention_ms or limit < 1:
            raise ValueError("invalid epoch or evidence bounds")
        self.epoch = epoch
        self.groups = groups
        self.ttl = retention_ms * MS
        self.grace = revision_ms * MS
        self.limit = limit
        self.invalid = set()
        self.sources = OrderedDict()
        self.edges = OrderedDict()
        self.pending = OrderedDict()
        self.serial = self.evictions = 0
        self.now = -1

    def _advance(self, now):
        if now < self.now:
            raise ValueError("coordinator clock regressed")
        self.now = now
        for table in (self.sources, self.edges, self.pending):
            while table and next(iter(table.values()))[0] < now:
                table.popitem(last=False)

    def _put(self, table, key, value, ttl):
        if key in table:
            return
        if len(table) == self.limit:
            table.popitem(last=False)
            self.evictions += 1
        table[key] = (self.now + ttl, value)

    def _active(self, c, axis=None, rank=None):
        if not isinstance(c, str) or c not in self.groups or c in self.invalid:
            return False
        family, members = self.groups[c]
        return ((axis is None or family == axis) and
                (rank is None or integer(rank) and rank in members))

    def _source(self, row):
        c, axis, r = row.get('comm_hash'), row.get('axis'), row.get('rank')
        if (axis not in ('tp','dp','pp') or not integer(r) or row.get('roots') != [r]
                or not self._active(c, axis, r)):
            return
        if axis == 'pp':
            w, peer, n = row.get('witness'), row.get('peer'), row.get('ordinal')
            if (row.get('direction') not in ('send','recv') or not integer(n) or not n or
                    not integer(peer) or peer == r or not self._active(c, axis, peer) or
                    not isinstance(w, (list,tuple)) or len(w)!=3 or w[0]!=c or
                    not integer(w[1]) or not integer(w[2]) or
                    self.groups[c][1].index(peer)!=w[2]):
                return
            key = (c, n, r, peer, row['direction'], tuple(w))
        else:
            if not integer(row.get('op_count')):
                return
            key = (c, row['op_count'], r)
        self._put(self.sources, key, {k:deepcopy(row[k]) for k in
                  ('axis','comm_hash','op_count','rank','peer','direction','ordinal','witness','kind')
                  if k in row}, self.ttl)

    def _verified(self, row):
        """Accept only positive, independently keyed output of StreamChain."""
        c, r, w = row.get('comm_hash'), row.get('rank'), row.get('waiter')
        target = row.get('consumer')
        if not pair(target) or row.get('native') is not True or not integer(r) or not integer(w):
            return
        dst = tuple(target)
        kind = row.get('kind')
        stamps = [row.get(k) for k in ('tp_ns','wait_ns','dp_ns')]
        if not all(map(integer, stamps)) or stamps != sorted(stamps):
            return
        if kind == 'tp_dp_stream':
            if not self._active(c,'tp',w) or not integer(row.get('op_count')) or w == r:
                return
            key = (c,row['op_count'],r)
            path = (c,dst[0])
            relay = w
        elif kind == 'pp_tp_dp_queue':
            relay = row.get('relay_rank')
            tail, head, missing = row.get('tail'), row.get('missing_tp'), row.get('missing_dp')
            q, witness = row.get('queue'), row.get('witness')
            if (not all(map(pair,(tail,head,missing))) or tail[0]!=head[0] or head[1]>tail[1]
                    or not integer(relay) or not self._active(head[0],'tp',w)
                    or not self._active(head[0],'tp',relay) or not self._active(missing[0],'dp',w)
                    or not isinstance(q,(list,tuple)) or len(q)!=5 or not all(map(integer,q[1:]))
                    or tuple(q[:3])!=(*tail,relay) or not integer(row.get('first_ns'))
                    or row['first_ns']>stamps[0] or not integer(row.get('ordinal'))
                    or not isinstance(witness,(tuple,list)) or len(witness)!=3
                    or witness[0]!=c or not all(map(integer,witness[1:]))):
                return
            key = (c,row['ordinal'],r,w,'send',tuple(witness))
            path = (c,tail[0],missing[0],dst[0])
        else:
            return
        if key not in self.sources or not self._active(dst[0],'dp',relay):
            return
        src = self.sources[key][1]
        if row.get('axis') != src['axis'] or not all(self._active(k) for k in path):
            return
        link = dict(src, relation=kind, waiter=w, relay_rank=relay, consumer=list(dst))
        if kind == 'pp_tp_dp_queue':
            link.update(missing_tp=list(head), tail=list(tail), queue=list(q))
        return dst, key, path, link

    def _links(self, target):
        if target in self.edges:
            return [deepcopy(link) for path,link in self.edges[target][1].values()
                    if not self.invalid.intersection(path)]
        return []

    def _attach(self, row, links):
        out = dict(row, local_kind=row['kind'], presentation='downstream',
                   upstream_links=links)
        for name in ('roots','communication_roots','compute_roots'):
            if name in out:
                out['local_'+name] = list(out[name])
                out[name] = []
        return out

    def _revise(self, dst):
        changes=[]
        for uid,(_,record) in list(self.pending.items()):
            if record['target']!=dst:
                continue
            links=self._links(dst)
            if links==record['links']:
                continue
            record['links']=links
            original=record['original']
            out=self._attach(original,links) if links else dict(original,upstream_links=[])
            out.update(event='ring_downstream_attached' if links else 'ring_attachment_withdrawn',
                       supersedes=uid, revised_ns=self.now)
            changes.append(out)
        return changes

    def ingest(self, row, now, epoch):
        """Return separate source/edge events and a Ring verdict or explicit revisions."""
        self._advance(now)
        if epoch!=self.epoch:
            return []
        event=row.get('event')
        kind=row.get('kind')
        c,n=row.get('comm_hash'),row.get('op_count')
        if event in ('comm_end','coverage_gap','rank_stream_lost') or row.get('category')=='coverage_gap':
            if c in self.groups:
                self.invalid.add(c)
            elif not c:
                self.invalid.update(self.groups)
            if event=='comm_end':
                # The close watermark seals earlier decisions, including their revisions.
                for uid, (_, record) in list(self.pending.items()):
                    if record['target'][0]==c:
                        del self.pending[uid]
                return [row]
            return [row]+[x for dst in list(self.edges) for x in self._revise(dst)]
        if event=='source_decision':
            self._source(row)
            return [row]
        if event=='chain_evidence':
            joined=self._verified(row)
            if joined is None:
                return [row]
            dst,key,path,link=joined
            self._put(self.edges,dst,{},self.ttl)
            links=self.edges[dst][1]
            if len(links)<16:
                links.setdefault((key,link['relay_rank']),(path,link))
            return [row]+self._revise(dst)
        if (row.get('category')!='slow' or kind not in ('S1','S2','S3','detected')
                or row.get('group') not in ('ring','ring-wait','ring-mixed')
                or not self._active(c) or not integer(n)):
            return [row]
        dst=(c,n)
        self.serial+=1
        uid=f'{self.epoch}:{self.serial}'
        original=dict(row, verdict_id=uid, presentation=row.get('presentation','independent'))
        links=self._links(dst)
        self._put(self.pending,uid,dict(original=deepcopy(original),target=dst,links=links),self.grace)
        return [self._attach(original,links) if links else original]
