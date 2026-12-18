"""Compact local ingress and indexed PP state, opt-in for fixed Dense layouts.

Raw node records are still 2088 bytes. Compact rows never cross an agent
authentication boundary. All eligible roots use the ordinary Python gate.
"""
from ctypes import CDLL, c_int, c_uint32, c_uint64, c_void_p, create_string_buffer, string_at, byref
from functools import lru_cache
from pathlib import Path
import struct
import sys

from ..tools.pathvector.pp_attribution import EndpointPair

ROW = struct.Struct('<6Q4I')
ENDPOINT = struct.Struct('<6Q4IQIIQ')
CHANGE = struct.Struct('<QQIIQQQ')
WAIT = struct.Struct('<5QII')
U, I, P = c_uint64, c_uint32, c_void_p


@lru_cache(maxsize=1)
def native():
    if sys.byteorder != 'little':
        raise ValueError('Dense batches require the little-endian telemetry layout')
    lib = CDLL(str(Path(__file__).with_name('_dense_batch.so')))
    if not hasattr(lib, 'dense_endpoint_bytes_v2') or lib.dense_endpoint_bytes_v2() != ENDPOINT.size:
        raise RuntimeError('rebuild the compact Dense extension for this analyzer')
    for key, result, args in (
            ('create_ledger',P,[U]), ('destroy_ledger',None,[P]),
            ('register_domain',c_int,[P,U,I,I]), ('contents',P,[P,I,P]),
            ('restore_state',c_int,[P,P,U]), ('start_batch',c_int,[P,P,U]),
            ('ingest_block',c_int,[P,P,U,U,U,U]), ('finish_batch',c_int,[P,U,U,P,U,P]),
            ('mark_notified',c_int,[P,P,U]),
            ('select_proof',c_int,[P,P,U,U,U,I,U,P,U,P]),
            ('dispatch',c_int,[P,U,I,I,P,P])):
        fn = getattr(lib,key)
        fn.restype = result
        fn.argtypes = args
    return lib


class Router:
    def __init__(self, count):
        self.count = count
        self.lib = native()
        self.offsets = (U*(count*2+1))()
        self.scratch = create_string_buffer(1)

    def split(self, raw, stride):
        if stride not in (64,2088) or len(raw)%stride:
            raise ValueError('unaligned batch')
        if not isinstance(raw,bytes):
            raw = bytes(raw)
        if len(raw)>len(self.scratch):
            self.scratch = create_string_buffer(len(raw))
        offsets = self.offsets
        if self.lib.dispatch(raw,len(raw)//stride,stride,self.count,self.scratch,offsets):
            raise ValueError('native ingress cannot route a complete batch')
        view = memoryview(self.scratch).cast('B')
        for i in range(self.count):
            yield i,view[offsets[2*i]:offsets[2*i+1]],view[offsets[2*i+1]:offsets[2*i+2]]


def pack_keys(keys):
    return b''.join(struct.pack('<QQ',int(c,16),op) for c,op in keys)


class Ledger:
    def __init__(self, config, capacity):
        self.config, self.capacity = config,capacity
        self.lib = native()
        self.ptr = self.lib.create_ledger(capacity)
        if not self.ptr:
            raise ValueError('could not allocate owner ledger')
        self.families = {}
        for c,(family,world) in config.items():
            identifier = self.families.setdefault(family,len(self.families))
            if self.lib.register_domain(self.ptr,c,identifier,world):
                raise ValueError('could not register native owner')
        self.families = list(self.families)
        self.indices = {name:i for i,name in enumerate(self.families)}

    def __del__(self):
        if getattr(self,'ptr',None):
            self.lib.destroy_ledger(self.ptr)

    def get(self, idx):
        n = U()
        ptr = self.lib.contents(self.ptr,idx,byref(n))
        if not ptr and n.value:
            raise ValueError('batch extraction failed')
        return string_at(ptr,n.value) if n.value else b''

    def __getstate__(self):
        return self.config,self.capacity,self.get(4)

    def __setstate__(self, state):
        config,cap,data=state
        self.__init__(config,cap)
        if self.lib.restore_state(self.ptr,data,len(data)):
            raise ValueError('invalid local checkpoint')

    def start(self, tracked, data, now, index, size):
        if self.lib.start_batch(self.ptr, pack_keys(tracked), len(tracked)):
            raise ValueError('cannot start batch')
        if data and (len(data)%ROW.size or self.lib.ingest_block(
                self.ptr,bytes(data),len(data)//ROW.size,now,index,size)):
            raise ValueError('invalid Dense batch or capacity loss, refusing partial attribution')

    def finish(self, region, needed):
        pairs = region.pairs
        counts = (U*8)()
        if self.lib.finish_batch(self.ptr,region.now,pairs.minimum_age_ns,
                                 pack_keys(needed),len(needed),counts):
            raise ValueError('cannot seal batch')
        region.expired = counts[7]
        for row in ROW.iter_unpack(self.get(6)):
            pairs.released.add((f'{row[0]:016x}', row[1], row[6]))
        for row in ROW.iter_unpack(self.get(7)):
            pairs.ends[f'{row[0]:016x}', row[1], row[6]] = row[5]
        local = region.local
        for kind,n in [('entered',counts[0]+counts[1]),('complete',counts[2]+counts[3]),
                       ('wait_observation',counts[4]+counts[5])]:
            if n:
                local.events[kind] += n
        if counts[2]:
            local.completed['Send'] += counts[2]
        if counts[3]:
            local.completed['Recv'] += counts[3]
        region.open_peak = max(region.open_peak,counts[6])
        for family,ordinal,src,dst,_,seen,matched in CHANGE.iter_unpack(self.get(0)):
            pairs.phases.update((self.families[family],src,dst,ordinal),seen,matched,region.now)
        region.pipeline.edges.clear()
        for idx in (2,3):
            for c,n,wid,u,op,r,pos in WAIT.iter_unpack(self.get(idx)):
                comm,up = f'{c:016x}',f'{u:016x}'
                if not region.pipeline.same_rank(comm,r,up,pos):
                    continue
                if idx==2:
                    waiter = region.pipeline.registry.domains[c].ranks[r]
                    token = waiter,wid,(up,op,pos)
                    bucket = region.pipeline.edges.setdefault((comm,n),{})
                    if len(bucket)>=256 and token not in bucket:
                        raise ValueError('excessive fan-in')
                    bucket[token]=region.now
                else:
                    if len(region.pulses)>=pairs.capacity:
                        raise ValueError('pulse capacity exceeded')
                    region.pulses.append(dict(event='wait_observation',comm_hash=comm,op_count=n,
                                  rank=r,world_size=self.config[c][1],wait_id=wid,active=True,
                                  producer_comm=up,producer_op=op,producer_rank=pos))

    def queries(self):
        return {(self.families[f],src,dst,n):first for f,n,src,dst,_,first,_ in
                CHANGE.iter_unpack(self.get(5))}

    def demand(self):
        return {(self.families[f],src,dst,n):count for f,n,src,dst,_,_,count in
                CHANGE.iter_unpack(self.get(5))}

    def mark_notified(self, region, roots):
        # Send and Recv witnesses share a directional (source, target) key.
        keys = bytearray()
        for root in roots:
            c,_,here = root['witness']
            group = region.pipeline.registry.domains[int(c,16)].ranks
            opposite = group.index(root['source_rank'])
            src,dst = (opposite,here) if root['direction']=='send' else (here,opposite)
            keys.extend(struct.pack('<QQIIQ',int(c,16),root['ordinal'],src,dst,0))
        if self.lib.mark_notified(self.ptr,bytes(keys),len(roots)):
            raise ValueError('cannot acknowledge a reported PP endpoint')

    def materialize(self, region, priority, quota):
        pairs = region.pairs
        # Only materialize endpoints old enough to affect the ordinary guard.
        # Keep reported, concurrent and quiet-period state on a surviving key.
        granted = [struct.pack('<QQIIQ',self.indices[f],n,src,dst,0)
                   for f,src,dst,n in region.grants]
        hot = b''.join(struct.pack('<QQIIQ',int(c,16),op,pos,0,0) for c,op,pos in priority)
        counts = (U*8)()
        if self.lib.select_proof(self.ptr,b''.join(granted),len(granted),
                                 region.now,pairs.minimum_age_ns,region.fold_busy,quota,
                                 hot,len(priority),counts):
            raise ValueError('cannot reconstruct registered PP evidence')
        region.review = dict(zip(('aged_context','eligible','busy','quiet','expanded',
                                  'priority','deferred','max_extra_ns'),counts))
        previous = pairs.open
        pending = self.queries()
        pairs.open = {k:p for k,p in previous.items() if p.phase not in region.grants and p.phase in pending}
        pairs.latest, pairs.inflight = {}, {}
        for c,op,n,count,length,first,r,world,peer,side,opposite,both,done,began in ENDPOINT.iter_unpack(self.get(1)):
            members = region.pipeline.registry.domains[c].ranks
            comm = f'{c:016x}'
            here,other = members[r],members[peer]
            ident = comm,op,r
            src,dst = (peer,r) if side else (r,peer)
            key = comm,members[src],members[dst],n
            pairs.inflight.setdefault((comm,here),{})[key]=(first,other,ident)
            if both or done:
                continue
            pair = previous.get(key)
            if pair is None:
                pair = EndpointPair((members[src],members[dst]),first,count,length)
                pair.matched[here] = ident
                pair.local_start_ns = began
                pair.phase = self.config[c][0],src,dst,n
            pairs.open[key] = pair
            pairs.latest[comm,other,here,'Send' if side else 'Recv']=opposite
