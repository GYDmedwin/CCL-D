"""Replay a private native pull prefix against a CPU-constrained set of plans."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import math
import struct
import time

from .capacity import budget, identity, choose
from .ccld_analyze import add_decision_arguments, decision_config
from .live import Endpoint
from ..tools.decode_async_wait import RECORD_BYTES

HEADER=struct.Struct('<QQI')
BLOCK=struct.Struct('<II')
MAGIC=b'CCLDCP01'


class Capture:
    """Optional raw telemetry capture. Never stores endpoint credentials."""
    def __init__(self, path, layout, period_ms, limit=512*1024**2):
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        self.file=os.fdopen(fd,'wb')
        self.limit=limit
        self.file.write(MAGIC+bytes.fromhex(identity(layout)['layout'])+struct.pack('<d',period_ms))

    def record(self, results, caught_up):
        if self.file.closed:
            return
        items=[(i,r.records) for i,r in enumerate(results) if not isinstance(r,BaseException) and r.records]
        size=HEADER.size+sum(BLOCK.size+len(b) for _,b in items)
        if self.file.tell()+size>self.limit:
            self.file.close()
            return
        self.file.write(HEADER.pack(time.monotonic_ns(),int(caught_up),len(items)))
        for i,data in items:
            self.file.write(BLOCK.pack(i,len(data)))
            self.file.write(data)

    def close(self):
        self.file.close()


def read_sample(path,layout):
    rows=[]
    def read(n):
        data=f.read(n)
        if len(data)!=n:
            raise ValueError('incomplete calibration cut')
        return data
    with path.open('rb') as f:
        if read(40)!=MAGIC+bytes.fromhex(identity(layout)['layout']):
            raise ValueError('unexpected capture layout')
        period,=struct.unpack('<d',read(8))
        if not math.isfinite(period) or period<=0:
            raise ValueError('invalid calibration period')
        while f.peek(1):
            t,ready,count=HEADER.unpack(read(HEADER.size))
            if count>65536 or ready not in (0,1) or (rows and rows[-1][0]>t):
                raise ValueError('invalid calibration cut')
            blocks=[]
            for _ in range(count):
                agent,n=BLOCK.unpack(read(BLOCK.size))
                if n>RECORD_BYTES*4096 or n%RECORD_BYTES:
                    raise ValueError('invalid calibration block')
                blocks.append((agent,read(n)))
            rows.append((t,bool(ready),blocks))
    if len(rows)<16 or not any(r[2] for r in rows):
        raise ValueError('need at least 16 cuts with telemetry')
    if not all(ready for _,ready,_ in rows):
        raise ValueError('partial pull in calibration, use a complete representative prefix')
    return period,rows


def trial(rows,layout,k,cfg,warmup=0):
    from .hierarchy import HierarchicalAnalysis
    messages=[]
    a=HierarchicalAnalysis(cfg,lambda row:messages.append(dict(row)),k,layout,warmup)
    samples=[]
    try:
        a.tick(rows[0][0])
        hot=0
        for pos,(stamp,complete,blocks) in enumerate(rows):
            first=len(messages)
            start=time.perf_counter_ns()
            for agent,data in blocks:
                a.receive(Endpoint('capture',agent),data)
            sizes=[sum(map(len,owner.values())) for owner in a.blocks]
            hot=max(hot,max(sizes))
            a.tick(stamp,complete)
            samples.append((time.perf_counter_ns()-start)/1e6)
            for row in messages[first:]:
                row["_cut"]=pos
        # Cut prefixes may legitimately end with buffered fragments.
        def signature(row):
            return (row.get('_cut'),row.get('category'),row.get('kind'),
                    json.dumps(row.get('links',[]),sort_keys=True),row.get('presentation'),
                    row.get('direction'), row.get('ordinal'),row.get('comm_hash'),row.get('op_count'),
                    tuple(row.get('roots',())),tuple(row.get('pp_source_ranks',())))
        # Per-owner status aggregation varies with partition count.
        # Compare every diagnosis, witnessed edge, and its logical cut.
        decisions=sorted((signature(r) for r in messages if r.get('category')
                          not in ('pipeline_status','telemetry_status')),key=repr)
        return dict(workers=k,service_ms=samples,peak_owner_bytes=hot,counts=dict(a.events),
                    gaps=a.gaps+sum(r.get('category')=='coverage_gap' for r in messages),
                    signature=hashlib.sha256(repr(decisions).encode()).hexdigest())
    finally:
        a.pool.close()


def calibrate(capture,layout,counts,cores,cfg,warmup=0):
    period,rows=read_sample(capture,layout)
    trials=[]
    valid=sorted({1,*[k for k in counts if k>1 and k+1<=cores and k<=layout.get("elastic_v1",{}).get("shards",k) and (not layout.get("pp_review_total") or k<=layout["pp_review_total"])]})
    for order in (valid,valid[::-1]):
        for k in order:
            sample=trial(rows,layout,k,cfg,warmup)
            ref=trials[0] if trials else sample
            sample['correct']=all(sample[f]==ref[f] for f in ('counts','signature'))
            trials.append(sample)
    return dict(identity=identity(layout),decision=dict(config=vars(cfg),warmup=warmup),stream='native2088',period_ms=period,trials=trials,
                plan=choose(trials,period,cores))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('layout',type=Path)
    p.add_argument('capture',type=Path)
    p.add_argument('profile',type=Path)
    p.add_argument('--counts',nargs='+',type=int,default=[1,2,3,4,6,8])
    p.add_argument('--analysis-cores',type=int,required=True)
    add_decision_arguments(p)
    p.add_argument('--pipeline-warmup-pairs',type=int,default=0)
    p.add_argument('--tree-cross-host-phases',action='store_true')
    args=p.parse_args()
    if args.pipeline_warmup_pairs<0 or min(args.counts)<1:
        p.error('invalid warmup or count')
    doc=calibrate(args.capture,json.loads(args.layout.read_text()),args.counts,
                  budget(args.analysis_cores),decision_config(p,args),args.pipeline_warmup_pairs)
    with args.profile.open('x') as out:
        json.dump(doc,out,indent=2)
    print(json.dumps(doc['plan']))

if __name__=='__main__':
    main()
