"""Select a static, job-scoped owner plan by replaying measured service times."""
import hashlib
import json
import math
import os
import platform
from statistics import mean


def budget(ceiling=None):
    limits = [os.cpu_count() or 1]
    if hasattr(os, 'sched_getaffinity'):
        limits.append(len(os.sched_getaffinity(0)))
    if os.getenv('SLURM_CPUS_PER_TASK'):
        limits.append(int(os.environ['SLURM_CPUS_PER_TASK']))
    if ceiling is not None:
        limits.append(ceiling)
    if min(limits)<1:
        raise ValueError('analysis requires a positive CPU budget')
    return min(limits)


def percentile(values, level=.95):
    return sorted(values)[math.ceil(len(values)*level)-1]


def assess(samples, period_ms, headroom=0.25, tail_ticks=2.0):
    """Simulate one FIFO with fixed interarrival time, preserving burst order."""
    if not samples or not math.isfinite(period_ms) or period_ms <= 0:
        raise ValueError('empty sample or invalid period')
    if not (0<=headroom<1 and 1<=tail_ticks<math.inf):
        raise ValueError('invalid owner budget')
    queue = 0.
    lag = []
    for duration in samples:
        if not math.isfinite(duration) or duration < 0:
            raise ValueError('invalid service time')
        lag.append(queue+duration)
        queue = max(0.,lag[-1]-period_ms)
    utilization = mean(samples)/period_ms
    risk = max(utilization/(1-headroom), percentile(lag)/period_ms,
               max(lag)/(tail_ticks*period_ms), queue/period_ms)
    return dict(risk=risk, meets=risk<=1, mean_utilization=utilization,
                queue_p95_ms=percentile(lag), max_lag_ms=max(lag), end_backlog_ms=queue,
                late=sum(v>period_ms for v in lag))


def choose(trials, period_ms, cores, headroom=.25, tail_ticks=2.):
    """Optimize CPU reservation subject to the worst calibration trial.

    Correctness and completeness are hard constraints even in overload.
    k=1 is inline. k>1 accounts for the additional job coordinator.
    """
    by_count = {}
    for row in trials:
        k = row['workers']
        if type(k) is not int or k < 1:
            raise ValueError('invalid owner count')
        cost = k + int(k>1)
        if cost > cores:
            continue
        entry = by_count.setdefault(k,dict(workers=k,cores=cost,valid=True,risk=0.,trials=0,service_p95_ms=0.))
        entry['trials']+=1
        if row.get('correct') is not True or row.get('gaps',0):
            entry['valid']=False
            continue
        score = assess(row['service_ms'],period_ms,headroom,tail_ticks)
        entry['service_p95_ms']=max(entry['service_p95_ms'],percentile(row['service_ms']))
        entry['risk']=max(score['risk'],entry['risk'])
    choices = [x for x in by_count.values() if x['valid']]
    if not choices:
        raise ValueError('no correct calibrated configuration within CPU budget')
    feasible = [x for x in choices if x['risk']<=1.]
    if feasible:
        selected = min(feasible,key=lambda x:x['cores'])
    else:
        selected = min(choices,key=lambda x:(x['risk'],x['cores']))
    return dict(selected,reason='lowest_cpu_within_budget' if feasible else 'overload_best_effort',
                feasible=bool(feasible),candidates=sorted(by_count.values(),key=lambda x:x['workers']))


def identity(layout):
    return dict(format=2, machine=platform.machine(), host=hashlib.sha256(platform.node().encode()).hexdigest(),
                python=platform.python_version(), system=platform.system(),
                layout=hashlib.sha256(json.dumps(layout, sort_keys=True,
                              separators=(',',':')).encode()).hexdigest())


def select_profile(profile, layout, period_ms, cores, cfg=None, warmup=0):
    if not isinstance(profile,dict) or not isinstance(profile.get('trials'),list):
        raise ValueError('invalid owner profile')
    if cfg is not None and profile.get('decision') != dict(config=vars(cfg),warmup=warmup):
        raise ValueError('owner decision settings mismatch')
    if profile.get('identity') != identity(layout) or profile.get('stream') != 'native2088':
        raise ValueError('owner profile does not match the host, runtime or registered native layout')
    if not isinstance(profile.get('period_ms'),(int,float)) or not math.isclose(period_ms,profile['period_ms'],rel_tol=1e-6):
        raise ValueError('owner calibration period mismatch')
    try:
        return choose(profile['trials'],period_ms,cores)
    except (AttributeError,KeyError,TypeError) as exc:
        raise ValueError('malformed calibration trial') from exc


class PressureWatch:
    """Warn on sustained overload. No unsafe migration of pending operations."""
    def __init__(self, period_ms, emit, window=32):
        self.period_ms, self.emit, self.window = period_ms, emit, window
        self.samples = []
        self.high = self.low = 0
        self.warning = False

    def add(self, duration_ms, complete):
        self.samples.append((duration_ms, complete))
        if len(self.samples)<self.window:
            return
        score = assess([x[0] for x in self.samples],self.period_ms)
        missing = sum(not ready for _,ready in self.samples)
        self.samples.clear()
        self.high = self.high+1 if score['risk']>1 or missing else 0
        self.low = self.low+1 if score['risk']<.7 and not missing else 0
        change = (not self.warning and self.high>=2) or (self.warning and self.low>=3)
        if change:
            self.warning = not self.warning
            self.emit(dict(category='telemetry_status',kind='recalibrate' if self.warning else 'pressure_cleared',
                           roots=[], partial_cuts=missing, **score))


def apportion(total, demand):
    """One place per active owner, then proportional by residual live demand.

    The sum never exceeds total. A zero share implies no eligible work.
    """
    if total < len(demand) or any(type(n) is not int or n<0 for n in demand):
        raise ValueError('total below owner count or invalid review demand')
    seats = [int(n>0) for n in demand]
    pool = total-sum(seats)
    residual = [max(n-1,0) for n in demand]
    available = sum(residual)
    if pool >= available:
        return list(demand)
    tails = []
    for i,n in enumerate(residual):
        count, rem = divmod(n*pool,available)
        seats[i] += count
        tails.append((-rem,i))
    for _,i in sorted(tails)[:total-sum(seats)]:
        seats[i] += 1
    return seats
