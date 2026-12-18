"""Optional single-thread CP host scope joined to actual native admissions.

A missing rank alone remains an advisory. A source is the delayed host
admission, not a claimed underlying compute, fabric, or hardware failure.
No asynchronous Work.wait is interpreted as a host wait.
"""
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

from .adaptive_wait import MS


@contextmanager
def cp_forward(rank, members, serial, op, ordinal, count, dtype, peer=None, pp_tail=None):
    """Wrap a non-interleaved attention call before its first KV exchange.

    The PP tail, if declared, means that the indicated same-thread send
    and reverse receive cannot be issued before returning from this call.
    Only one writer and one live forward per rank are supported.
    """
    if os.getenv('DENSE_CP_CALLS') != '1':
        yield
        return
    directory = Path(os.environ['NCCL_CCLD_NODE_SOCKET']).parent
    path = directory / ('cp-%d.live' % rank)
    rec = dict(global_rank=rank, members=list(members), pid=os.getpid(),
               serial=serial, operation=op, ordinal=ordinal, peer=peer,
               pp_tail=pp_tail, count=count, dtype=dtype, start=time.monotonic_ns())
    # Single writer, private node tmpfs. O_EXCL prevents overlap; a racing
    # reader sees an empty/invalid record and cannot claim a live call.
    data=json.dumps(rec,separators=(',',':')).encode()
    fd=os.open(path,os.O_CREAT|os.O_WRONLY|os.O_EXCL,0o600)
    try:
        try:
            if os.write(fd,data)!=len(data):
                raise OSError('incomplete CP scope')
        finally:
            os.close(fd)
        yield
    finally:
        path.unlink()


class LongScope:
    """One non-interleaved call. Expose a file only after a worker sees it live.

    Never publish after return. The worker acquires the lock and checks identity
    before writing. Short calls need no file, timer, callback or HIP event.
    """
    def __init__(self, rank):
        import threading
        self.lock=threading.Lock()
        self.active=self.published=None
        self.path=Path(os.environ['NCCL_CCLD_NODE_SOCKET']).parent/('cp-%d.live'%rank)
        self.rank=rank
        self.counters=[0,0,0]
        self.broken=False

    def poll(self):
        entry=self.active
        if entry is None or self.published is not None or self.broken:return
        if time.monotonic_ns()-entry[0] < 25*MS:return
        start,serial,ordinal,count,members,pp_tail=entry
        rec=dict(global_rank=self.rank,members=list(members),pid=os.getpid(),serial=serial,
                 operation='AllGather',ordinal=ordinal,peer=None,pp_tail=pp_tail,
                 count=count,dtype='ncclBfloat16',start=start)
        payload=json.dumps(rec,separators=(',',':')).encode()
        with self.lock:
            if self.active is not entry or self.broken or self.published is not None:return
            try:
                with self.path.open('xb',buffering=0) as f:
                    if f.write(payload)!=len(payload):raise OSError('short scope')
                self.published=entry
                self.counters[1]+=1
            except OSError:
                self.broken=True
                self.counters[2]+=1

    def invoke(self,fn,serial,ordinal,count,members,pp_tail=None):
        with self.lock:
            if self.active is not None:
                raise RuntimeError('non-interleaved scope violation')
            self.active=(time.monotonic_ns(),serial,ordinal,count,members,pp_tail)
            self.counters[0]+=1
        try:
            return fn()
        finally:
            with self.lock:
                self.active=None
                if self.published is not None:
                    self.path.unlink()
                    self.published=None


class ScopeSampler:
    def __init__(self, directory, node):
        self.paths = {r: Path(directory)/('cp-%d.live'%r) for r in range(8*node,8*node+8)}
        self.active = set()
        self.due = 0

    def poll(self, now):
        if now < self.due:
            return
        self.due = now + 20*MS
        for r, path in self.paths.items():
            try:
                with path.open('rb') as f:
                    sample = json.loads(f.read(2048))
                    if sample.get('global_rank') != r or os.fstat(f.fileno()).st_nlink == 0:
                        raise ValueError
                self.active.add(r)
            except (OSError, ValueError, AttributeError):
                if r not in self.active:
                    continue
                self.active.remove(r)
                sample = {}
            yield dict(event='cp_call_sample',global_rank=r,call=sample,sampled=time.monotonic_ns())


class ContextAdmissions:
    """One incident per (communicator, rank) while missing endpoints overlap."""
    def __init__(self, groups, bindings, clocks, publish, limit=4096):
        self.groups, self.bindings, self.clocks, self.publish = groups, bindings, clocks, publish
        self.limit = limit
        self.enabled = os.getenv('DENSE_CP_CALLS')=='1'
        self.incidents, self.prefix, self.samples, self.used = {}, {}, {}, {}
        self.stats = Counter()
        self.disabled = set()
        self.unbound = defaultdict(list)
        self.waiting = 0
        self.pp_seen = {}
        self.pp_pending = {}

    def sample(self, row):
        r, stamp, a = row.get('global_rank'),row.get('sampled'),row.get('call')
        node = row.get('_origin',0)
        if type(r) is not int or r < 0 or r//8 != node or type(stamp) is not int:
            return
        prior = self.samples.pop(r,None)
        if not a or not isinstance(a,dict) or a.get('global_rank') != r or type(a.get('global_rank')) is not int:
            return
        if any(type(a.get(k)) is not int or a[k] <= 0 for k in
               ('pid','serial','ordinal','count','start')) or stamp < a['start']:
            return
        if len(self.samples)>=self.limit or (prior and stamp <= prior[2]):
            return
        since = prior[1] if prior and prior[0]==a and stamp-prior[2]<=150*MS else stamp
        self.samples[r] = a,since,stamp

    def bind(self, additions):
        # PP registration from a remote peer can arrive one or more cuts
        # after this rank's first send. Replay only original ordered entries.
        for c in additions:
            pending = self.unbound.pop(c, ())
            self.waiting -= len(pending)
            for row in pending:
                self.native(row)
                self.stats['bound_early_entries'] += 1

    def native(self, row):
        c = row.get('comm_hash')
        axis,m = self.groups.get(c,(None,()))
        if axis is None and c and c not in self.disabled:
            if row['event'] in ('dropped','frame_loss','coverage_gap','rank_stream_lost','comm_end'):
                self.disabled.add(c)
                self.waiting -= len(self.unbound.pop(c,()))
            elif row.get('native_p2p') and row['event']=='entered':
                if self.waiting>=self.limit or len(self.unbound.get(c,()))>=100:
                    self.stats['pending_overflow']+=1
                    self.disabled.add(c)
                    self.waiting -= len(self.unbound.pop(c,()))
                else:
                    self.unbound[c].append(row)
                    self.waiting += 1
            return
        if axis not in ('cp','pp') or c in self.disabled:
            return
        if row['event'] in ('dropped','frame_loss','coverage_gap','rank_stream_lost','comm_end'):
            self.disabled.add(c)
            return
        if row['event'] != 'entered':
            return
        i = row.get('rank')
        if type(i) is not int or not 0 <= i < len(m) or row.get('_origin',0) != m[i]//8:
            self.disabled.add(c)
            return
        if row.get('native_p2p'):
            j = row.get('peer')
            if type(j) is not int or not 0<=j<len(m) or i==j:
                self.disabled.add(c)
                return
            lane,n = (c,m[i],row['op'],m[j]),row.get('peer_ordinal')
        else:
            lane,n = (c,m[i]),row.get('op_count')
        if (type(n) is not int or n!=self.prefix.get(lane,0)+1 or
                (len(self.prefix)>=self.limit*8 and lane not in self.prefix)):
            self.disabled.add(c)
            self.stats['prefix_gap']+=1
            return
        self.prefix[lane]=n
        if axis=='pp' and row.get('native_p2p'):
            self.pp_seen[lane]=(n,row.get('count'),row.get('datatype'),row.get('op_count'))

    def live_call(self,c,r,now):
        if c in self.disabled or c in self.bindings.invalid or r not in self.samples:
            return
        a,first,last = self.samples[r]
        m = self.groups[c][1]
        i = m.index(r)
        reg = self.bindings.reg.get((c,i))
        bounds = self.clocks.get(r//8)
        if (not bounds or not 0<=bounds[1]-bounds[0]<=10*MS or not 0<=now-(last+bounds[0])<=150*MS
                or last-first<20*MS or last-a['start']<200*MS or a.get('members')!=list(m)
                or reg!=(len(m),(r//8,a['pid'])) or self.bindings.actor.get(reg[1])!=r
                or a['serial']<=self.used.get((c,r),0)):
            return
        return a,last

    def match(self,c,r,ops,now):
        live=self.live_call(c,r,now)
        if not live:
            return
        a,last=live
        m=self.groups[c][1]
        i=m.index(r)
        n = a['ordinal']
        if a.get('operation')=='SendRecv' and type(a.get('peer')) is int and len(m)>1 and a.get('peer')==m[(i+1)%len(m)]:
            prev,nxt=m[i-1],m[(i+1)%len(m)]
            if (self.prefix.get((c,r,'Send',nxt),0)!=n-1 or self.prefix.get((c,r,'Recv',prev),0)!=n-1):
                return
            witnesses=[(c,'SendRecv',r,nxt,n),(c,'SendRecv',prev,r,n)]
        elif a.get('operation')=='AllGather' and self.prefix.get((c,r))==n-1 and a.get('peer') is None:
            witnesses=[(c,'AllGather',n)]
        else:
            return
        for k in witnesses:
            if k in ops and ops[k]==(a['count'],a.get('dtype')):
                return a,k,last

    def pp_admission(self, parts, now):
        # A send still inside its framework call can explain later CP
        # backward absences. No reverse edge is inferred from timestamps.
        active={tuple(w) for p in parts for w in p.get('pp_open',())}
        for w in tuple(self.pp_pending):
            if w not in active:
                del self.pp_pending[w]
        for p in parts:
            for row in p['roots']:
                w=tuple(row.get('witness',()))
                if (row['direction']=='send' and len(w)==3 and w in active
                        and len(self.pp_pending)<self.limit):
                    self.pp_pending[w]=dict(row)
        for w,row in tuple(self.pp_pending.items()):
            c,r,peer=row['comm'],row['source_rank'],row['peer']
            m=self.groups[c][1]
            n=row['ordinal']
            live=self.live_call(c,r,now)
            if not live:
                continue
            a,last=live
            if (a.get('operation')!='PpSend' or type(a.get('peer')) is not int
                    or a.get('peer')!=peer or a['ordinal']!=n or peer not in m
                    or self.prefix.get((c,r,'Send',peer),0)!=n-1
                    or row.get('endpoint_count')!=a['count']
                    or self.pp_seen.get((c,peer,'Recv',r))!=(n,a['count'],a.get('dtype'),row['witness'][1])
                    or tuple(row['witness'])!=(c,row['witness'][1],m.index(peer))):
                continue
            self.pp_pending.pop(w,None)
            self.used[c,r]=a['serial']
            self.stats['pp_confirmed']+=1
            self.publish(dict(event='boundary_evidence',kind='upstream_admission',category='rank_evidence',
                              basis='open_framework_call_and_missing_native_endpoint',axis='pp',
                              scope='host_pre_enqueue_late',comm_hash=c,direction='send',peer=peer,
                              ordinal=n,witness=row['witness'],rank=r,ranks=[r],roots=[],
                              call_id=a['serial'],call_started_ns=a['start'],sampled_ns=last,
                              observed_ns=now))

    def review(self,parts,now,complete,deferred=()):
        if not complete:
            self.samples.clear()
            return
        self.pp_admission(parts,now)
        current=defaultdict(dict)
        blocked=set(deferred)
        for p in parts:
            for k,ranks,sig in p.get('cp_reviewed',()):
                for r in ranks:
                    if (k,r) not in blocked:
                        current[k[0],r][k]=sig
        for key in list(self.incidents):
            # A new set with no shared operation is an independent episode.
            if key not in current or self.incidents[key]['active'].isdisjoint(current[key]):
                old=self.incidents.pop(key)
                self.publish(dict(event='cp_incident_closed',comm_hash=key[0],rank=key[1],
                                  axis='cp',incident=old['id'],roots=[],advisory=True,observed_ns=now))
                self.stats['closed']+=1
        for (c,r),ops in current.items():
            key = (c,r)
            if key not in self.incidents:
                if len(self.incidents)>=self.limit:
                    self.stats['capacity']+=1
                    continue
                uid = f'{c}:{r}:{now}'
                self.incidents[key]=dict(id=uid,source=None)
                self.stats['incidents']+=1
                self.publish(dict(event='cp_incident',axis='cp',comm_hash=c,rank=r,roots=[],
                                  candidate_global_ranks=[r],incident=uid,advisory=True,observed_ns=now))
            incident=self.incidents[key]
            incident['active']=set(ops)
            match=self.match(c,r,ops,now)
            if match:
                a,k,stamp=match
                self.used[key]=a['serial']
                incident['source']=a,k
                self.stats['confirmed']+=1
                self.publish(dict(event='boundary_evidence',kind='upstream_admission',category='rank_evidence',
                                  basis='open_framework_call_and_missing_native_endpoint',axis='cp',
                                  scope='host_pre_enqueue_late',comm_hash=c,op_count=k[-1],
                                  cp_operation=k[1],endpoint=list(k[2:-1]),rank=r,ranks=[r],roots=[],
                                  call_id=a['serial'],call_started_ns=a['start'],sampled_ns=stamp,
                                  observed_ns=now,incident=incident['id']))
            if not incident['source'] or r not in self.samples:
                continue
            a,k=incident['source']
            sample,_,stamp=self.samples[r]
            bounds=self.clocks.get(r//8)
            tail=a.get('pp_tail')
            if (sample!=a or k not in ops or c in self.disabled or c in self.bindings.invalid
                    or not bounds or not 0<=now-stamp-bounds[0]<=150*MS
                    or not isinstance(tail,list) or len(tail)!=3 or not all(type(x) is int for x in tail)):
                continue
            peer,send,recv=tail
            for p in parts:
                for row in p['roots']:
                    pc=row['comm']
                    direction=row['direction']
                    n=send if direction=='send' else recv
                    if (pc not in self.disabled and pc not in self.bindings.invalid
                            and (row['source_rank'],row['peer'],row['ordinal'])==(r,peer,n)
                            and self.prefix.get((pc,r,direction.title(),peer))==n-1):
                        row.update(cp_predecessor=incident['id'],presentation='downstream',
                                   dependency_basis='declared_same_thread_forward_tail')
                        self.stats['pp_local_only']+=1
