"""Reconfigure local CPU workers only at a committed observation boundary."""
from collections import Counter
import hashlib
import math
import pickle
import time

from .capacity import assess
from .owner_pool import InlinePool, Pool, frame


class Controller:
    """Asymmetric hysteresis. Never downsize on a gap or a partial pull."""
    def __init__(self, counts, current, period_ms, window=32, costs=None):
        self.counts=sorted(set(counts))
        self.costs=costs or {}
        if (current not in self.counts or type(window) is not int or window<4 or
                not math.isfinite(period_ms) or period_ms<=0):
            raise ValueError('invalid elastic configuration')
        self.current=current
        self.window=window
        self.period=period_ms
        self.samples=[]
        self.warm=None
        self.up=self.down=self.cool=0
        self.cost_ms=0.
        self.warned=False

    def sample(self, duration_ms, complete, unresolved=False):
        if not complete:
            self.warm=None
            self.samples.clear()
            self.up=self.down=0
            return
        self.samples.append((duration_ms,unresolved))
        if len(self.samples)<self.window:
            return
        rows,self.samples=self.samples,[]
        score=assess([t for t,_ in rows],self.period)
        risk=score['risk']
        i=self.counts.index(self.current)
        if self.cool:
            self.cool-=1
            return
        # A lone tail spike need not recruit another process. Choose a
        # calibrated faster tier directly, avoiding multiple stop-and-copy steps.
        pressure=risk>1 and (score['mean_utilization']>.75 or score['late']*4>=self.window)
        self.up=self.up+1 if pressure else 0
        reserve=self.cost_ms/(4*self.window*self.period)
        cheaper=[k for k in self.counts[:i]
                 if score['mean_utilization']*(self.current/k)/.75 + reserve < .75]
        cheap=bool(cheaper) and risk < .70 and not any(p for _,p in rows)
        self.down=self.down+1 if cheap else 0
        faster=[k for k in self.counts[i+1:] if not self.costs or
                self.costs[k] < .95*self.costs[self.current]]
        target=(min(faster,key=lambda k:self.costs[k]) if self.costs else max(faster)) if faster else None
        self.warm=target if self.up else (min(cheaper) if self.down>=3 else None)
        if not pressure:
            self.warned=False
        if self.up>=2 and not target:
            if not self.warned:
                self.warned=True
                return dict(target=self.current,reason='capacity_exhausted',**score)
        elif self.up>=2:
            return dict(target=target,reason='sustained_pressure',**score)
        elif self.down>=4:
            return dict(target=min(cheaper),reason='sustained_slack',**score)

    def acknowledge(self, actual, pause_ms):
        self.up=self.down=0
        self.warm=None
        self.current=actual
        self.cost_ms=max(self.cost_ms,pause_ms)
        self.cool=max(2,math.ceil(self.cost_ms/(self.window*self.period)))
        self.samples.clear()


class Bundle:
    """Private transport only. Never deserialize agent bytes as Python state."""
    def __init__(self,index):
        self.index=index
        self.parts={}

    def apply(self,sequence,payload):
        cmd=payload[0]
        if cmd=='create':
            _,ids,factory,args=payload
            self.parts={i:factory(i,*args) for i in ids}
            return sorted(self.parts)
        if cmd=='install':
            _,size,items=payload
            for ident,(digest,data) in items.items():
                if hashlib.sha256(data).digest()!=digest:
                    raise ValueError('shard digest mismatch')
                obj=pickle.loads(data)
                if (obj.index,obj.size)!=(ident,size):
                    raise ValueError('incorrect shard identity')
                self.parts[ident]=obj
            return sorted(self.parts)
        if cmd=='export':
            result={}
            for ident,obj in self.parts.items():
                data=frame(obj)
                result[ident]=(hashlib.sha256(data).digest(),data)
            return result
        if cmd=='barrier':
            return sorted(self.parts)
        if cmd!='work' or self.parts.keys()!=payload[2].keys():
            raise ValueError('incomplete shard command')
        return {i:obj.apply(payload[1],payload[2][i]) for i,obj in self.parts.items()}


class ElasticPool:
    """Stable communicator shards over a changing, local process pool."""
    def __init__(self,shards,count,factory,args,notice,max_bytes=128*1024**2):
        if (type(shards) is not int or not 1<=count<=shards<=64 or
                type(max_bytes) is not int or max_bytes<=0):
            raise ValueError('invalid shard or migration budget')
        self.size,self.count=shards,count
        self.notice=notice
        self.max_bytes=max_bytes
        self.sequence=0
        self.past=Counter()
        self.spare=None
        self.inner=self.stage(count,factory,args,None)

    @property
    def stats(self):
        return self.past + self.inner.stats

    def prepare(self,count):
        if self.spare is not None and len(self.spare.owners)!=count:
            self.spare.close()
            self.spare=None
        if count and count>1 and self.spare is None:
            self.spare=Pool(count,Bundle)
            self.past['prewarms']+=1

    def stage(self,count,factory,args,snapshots):
        if self.spare is not None and len(self.spare.owners)==count:
            pool,self.spare=self.spare,None
        else:
            pool=(InlinePool if count==1 else Pool)(count,Bundle)
        try:
            if count>1:
                for replica in pool.owners:
                    replica.notice=self.notice
            ids=[list(range(j,self.size,count)) for j in range(count)]
            messages=[('create',group,factory,args) if snapshots is None else
                      ('install',self.size,{i:snapshots[i] for i in group}) for group in ids]
            if pool.exchange(messages)!=ids or pool.exchange([('barrier',)]*count)!=ids:
                raise ValueError('target rejected shard set')
            return pool
        except BaseException:
            pool.close()
            raise

    def unpack(self,answers):
        results={}
        for j,answer in enumerate(answers):
            if set(answer)!=set(range(j,self.size,self.count)):
                raise ValueError('shard reply outside assigned range')
            results.update(answer)
        return results

    def exchange(self,payloads):
        if len(payloads)!=self.size:
            raise ValueError('incomplete elastic cut')
        self.sequence+=1
        commands=[('work',self.sequence,{i:payloads[i] for i in range(j,self.size,self.count)})
                  for j in range(self.count)]
        results=self.unpack(self.inner.exchange(commands))
        return [results[i] for i in range(self.size)]

    def resize(self,count):
        if self.sequence%2 or not 1<=count<=self.size:
            raise ValueError('resize outside complete cut or shard budget')
        if count==self.count:
            return 0
        # Source state remains authoritative until all target workers ack.
        snapshots=self.unpack(self.inner.exchange([('export',)]*self.count))
        self.inner.exchange([('barrier',)]*self.count)
        size=sum(len(data) for _,data in snapshots.values())
        if size>self.max_bytes:
            raise TransferRejected('state exceeds migration budget')
        try:
            staged=self.stage(count,None,None,snapshots)
        except (ValueError,RuntimeError,OSError,EOFError,MemoryError) as exc:
            raise TransferRejected('target installation failed') from exc
        old,self.inner=self.inner,staged
        self.count=count
        self.past.update(old.stats)
        self.past.update(migrations=1,migrated_bytes=size)
        old.close()
        return size

    def close(self):
        self.prepare(None)
        self.inner.close()


class TransferRejected(Exception):
    """Rejected staging is recoverable. Source failure still fails closed."""


def control(analysis, service_ms, complete, unresolved):
    controller=analysis.controller
    decision=controller.sample(service_ms,complete,unresolved)
    pool=analysis.pool
    if not decision:
        if not controller.samples:
            try:
                pool.prepare(controller.warm)
            except (OSError,RuntimeError,MemoryError):
                pool.past['prewarm_failures']+=1
        return
    before=pool.count
    item=dict(category='telemetry_status',roots=[],previous=before,
              epoch=analysis.epoch,**decision)
    if decision['target']==before:
        analysis.emit(dict(item,kind='owner_overload'))
        return
    start=time.perf_counter_ns()
    try:
        item['bytes']=pool.resize(decision['target'])
        item['kind']='owner_resized'
    except TransferRejected as exc:
        item.update(kind='resize_rejected',reason=str(exc))
    pool.prepare(None)
    pause=(time.perf_counter_ns()-start)/1e6
    controller.acknowledge(pool.count,pause)
    analysis.emit(dict(item,workers=pool.count,pause_ms=pause))
