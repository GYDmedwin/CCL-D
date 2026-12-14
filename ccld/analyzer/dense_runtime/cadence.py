"""Bounded feed-forward rate selection for node-to-coordinator snapshots."""
import os,time,ctypes as C,mmap,math,json
from pathlib import Path
NS=1000000
class Rate:
    def __init__(self,nodes,cap=12000,fresh=180,min_ms=4,max_ms=32,safe=16):
        if not (1<=nodes<=4096 and 100<=cap<=10000000 and 1<=min_ms<=safe<=max_ms<=64 and fresh>=3*max_ms):
            raise ValueError('invalid scale or snapshot budget')
        self.nodes,self.cap,self.fresh,self.safe=nodes,cap,fresh,safe
        self.levels=sorted(set([min_ms,safe,max_ms]+[a for a in (2,4,8,16,32) if min_ms<a<max_ms]))
        self.level=self.ceil(max(safe,self.demand(16)))
        # Model a finite burst allowance relative to the fast tier, even
        # after throttling. Resume only if the fast tier is sustainable.
        self.fast=self.ceil(self.demand(8))
        self.tokens_ms=self.full_ms=fresh*2/3
        self.prev_ms=None;self.peak_debt=0;self.episodes=0
        self.pressure=False
        self.until=0;self.born=None;self.last=None;self.strikes=0;self.bad=0
        self.events=[];self.saturated=0;self.calls=0;self.active_max=0;self.limit_count=0
    def demand(self,active):
        return max(1,math.ceil(1000*self.nodes*active/self.cap))
    def ceil(self,ms):
        return next((k for k in self.levels if k>=ms),self.levels[-1])
    def sync(self,ms):
        if self.last is not None:
            self.strikes=self.strikes+1 if ms-self.last>=self.fresh else 0
            if self.strikes>=2:self.bad=ms+2*self.fresh
        self.last=ms
    def choose(self,ms,active,age,lag,records):
        if self.born is None:self.born=ms
        self.calls+=1;self.active_max=max(self.active_max,active)
        missed=ms-self.last if self.last is not None else ms-self.born
        # Estimate the cost of all remote ranks *before* the next dump.
        # Each agent spends only its own 1/N share of residual capacity.
        dt=0 if self.prev_ms is None else max(0,ms-self.prev_ms)
        self.prev_ms=ms
        slope=1000*self.nodes*active/(self.cap*self.fast)-1
        self.tokens_ms=min(self.full_ms,max(0,self.tokens_ms-slope*dt))
        self.peak_debt=max(self.peak_debt,self.full_ms-self.tokens_ms)
        # Reserve time for a control tick and a lease read before expiry.
        if self.tokens_ms<=max(0,slope)*min(30,self.fresh/6) and slope>0:
            if not self.pressure:self.episodes+=1
            self.pressure=True
        elif self.tokens_ms>=self.full_ms*.8:self.pressure=False
        need=self.fast
        if self.pressure:need=max(self.safe,self.demand(active))
        if self.demand(active)>self.levels[-1]:need=self.demand(active)
        reason='predicted_burst' if self.pressure else 'within_budget'
        if ms-self.born<750:
            need=max(need,self.safe);reason='start'
        if age>=self.fresh*2:
            need=max(need,self.safe);reason='inflight_age'
        if self.bad>ms or (self.strikes and missed>=self.fresh) or missed>=2*self.fresh:
            reason='sync_timeout';need=max(need,self.levels[-1])
        elif lag>=self.fresh//2 or 1000*records*self.nodes>=self.fresh*self.cap:
            reason='drain_pressure';need=max(need,self.levels[-1])
        if need>self.levels[-1]:self.saturated+=1
        target=self.ceil(need)
        prev=self.level
        if target>=self.level:
            self.level=target;self.until=ms+3*self.fresh
        elif ms>=self.until:
            self.level=self.levels[self.levels.index(prev)-1]
            self.until=ms+3*self.fresh;reason='recovery'
        if prev!=self.level or self.calls==1:
            if len(self.events)<4096:self.events.append([ms,prev,self.level,reason,active,age,lag,records,missed])
            else:self.limit_count+=1
        return self.level

class Published:
    def __init__(self,file,nodes):
        self.path=Path(file)
        self.live={};self.slots={};self.since={};self.scopes={}
        self.rate=Rate(nodes,*[int(os.environ.get(k,v)) for k,v in (
            ('CCLD_CENTER_BUDGET',12000),('CCLD_FRESH_MS',180),('CCLD_MIN_MS',4),
            ('CCLD_MAX_MS',32),('CCLD_SAFE_MS',16))])
        self.native=C.CDLL(os.environ.get('CCLD_DENSE_PUBLISHER',str(Path(__file__).with_name('publisher.so')))).ccld19_publish
        self.native.argtypes=[C.c_void_p,C.c_uint,C.c_uint64,C.c_uint,C.c_uint64]
        self.native.restype=C.c_int
        with self.path.open('xb+')as f:
            os.fchmod(f.fileno(),0o600)
            f.truncate(4096);self.page=mmap.mmap(f.fileno(),4096)
        self.addr=C.addressof(C.c_char.from_buffer(self.page))
        self.pending=0;self.last_pull=0;self.peak=0;self.last_publish=0
        self.stamp=0;self.oldest=0;self.missed=0;self.errors=0;self.applied=None
    def sync(self,ns):self.rate.sync(ns//NS)
    def pull(self,ns,num):
        self.pending=max(0,num);self.peak=max(self.peak,self.pending);self.last_pull=ns//NS
    def enter(self,c,n,r,w,is_local,started):
        if n>>63 or w<3 or not c:return
        if c not in self.slots:
            if len(self.slots)>=256:self.missed+=1;return
            self.slots[c]=len(self.slots);self.scopes[c]='local'if is_local else 'remote'
            if is_local:
                self.publish(c,self.rate.levels[0],time.monotonic_ns()//NS)
            else:self.last_publish=0
        if not is_local:
            if len(self.live)<4096:self.live[c,n,r]=started//NS
            else:self.errors+=1
    def finish(self,c,n,r):self.live.pop((c,n,r),None)
    def publish(self,c,level,ms):
        if not self.native(self.addr,self.slots[c],c,level,ms):self.errors+=1
    def tick(self,ns):
        ms=ns//NS
        if ms<self.stamp+5:return
        self.stamp=ms
        age=max(0,ms-min(self.live.values(),default=ms))
        lag=max(0,ms-self.last_pull) if self.last_pull else 0
        if self.live or self.rate.born is not None:
            level=self.rate.choose(ms,len(self.live),age,lag,self.pending)
        else:level=self.rate.level
        if self.applied!=level or ms-self.last_publish>=50:
            for c,scope in self.scopes.items():
                self.publish(c,level if scope=='remote' else self.rate.levels[0],ms)
            self.applied=level;self.last_publish=ms
    def finish_page(self,where):
        q=self.rate
        where.write_text(json.dumps(dict(decisions=q.events,ticks=q.calls,saturated=q.saturated,peak_active=q.active_max,
          unserved=self.missed,invalid=self.errors,omitted=q.limit_count,left=len(self.live),pull_peak=self.peak,
          peak_debt=q.peak_debt,episodes=q.episodes,fast=q.fast,cap=q.cap,nodes=q.nodes,levels=q.levels,scope={f'{k:016x}':v for k,v in self.scopes.items()})))
        self.page.close();self.path.unlink()
