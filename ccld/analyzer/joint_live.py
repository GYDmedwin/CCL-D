"""Live per-communicator Ring windows over registered Dense DP completions."""
import os
import time
from collections import Counter, deque
from .ccld_analyze import Config, SlowWindows, slow_settings
from .joint import JointDecision
from .dp_phase import DpPhaseView
from .dp_prefix import DpPrefix


class LiveJoint:
    def __init__(self, epoch, groups, output, *, dp_phase=False):
        self.groups = groups
        self.policy = JointDecision(epoch, groups)
        self.output = output
        self.windows = {}
        self.active = {}
        self.samples = {}
        self.hosts = {}
        self.phase = DpPhaseView(self.policy, self.hosts, output) if dp_phase else None
        self.prefix = DpPrefix(self.policy, self.hosts, output, publish=self.publish) if dp_phase else None
        self.stats = Counter()
        threshold, repeats = slow_settings()
        self.cfg = Config(slow_threshold=threshold, repeats=repeats,
                          window_s=1., baseline_rounds=4, baseline_scope='signature',
                          ring_wait_phases=True, auto_pair_window=True, flush_last_window=True,
                          rolling_baseline=os.environ.get("DENSE_ROLLING_BASELINE", "1") == "1")

    def publish(self, row):
        # The Ring result remains an independent local classifier output.
        # Only a separately verified source can create a Dense primary alert.
        if row.get('event')=='source_decision' and row.get('basis')=='open_framework_call_and_missing_native_endpoint':
            row = dict(row, admission_component='S1')
            if self.prefix and row.get('axis')=='dp' and 'comm_hash' in row and 'op_count' in row:
                row['source_id'] = f"{self.policy.epoch}:dp:{row['comm_hash']}:{row['op_count']}:admission"
        if (self.prefix and row.get('event')=='source_decision' and row.get('axis')=='dp'
                and row.get('phase')!='in_flight'):
            self.prefix.admission_source(row)
        for item in self.policy.ingest(row, time.monotonic_ns(), self.policy.epoch):
            self.output(item)
            if self.phase:
                self.phase.observe(item, self.policy.now)

    def slow(self, row):
        c = row['comm_hash']
        members = self.groups[c][1]
        self.publish(dict(row, event='ring_verdict', observed_ns=time.monotonic_ns(),
                          root_space='communicator', members=list(members),
                          scope='dp_completion_window'))

    def native(self, row):
        c = row['comm_hash']
        if c not in self.groups or self.groups[c][0]!='dp':
            return
        if row.get('event') == 'input_fence':
            if self.phase and 'enqueue_started_ns' in row:
                self.phase.fence(row, time.monotonic_ns())
            return
        r = row['rank']
        size = len(self.groups[c][1])
        if row.get('event') == 'comm_init':
            # Actual comm_init host names are the clock-domain identity. A gap
            # or conflicting registration must not manufacture a common clock.
            host = row.get('host')
            if c in self.policy.invalid:
                return
            by_rank = self.hosts.setdefault(c, {})
            if (type(r) is not int or not 0 <= r < size or size != row['world_size']
                    or not isinstance(host, str) or not host or by_rank.get(r, host) != host):
                self.publish(dict(event='coverage_gap', comm_hash=c))
            else:
                by_rank[r] = host
            return
        if row.get('event') not in ('snapshot','complete'):
            return
        n = row['op_count']
        if (c in self.policy.invalid or row.get('algorithm')!='Ring' or
                not row.get('wait_probe') or size!=row['world_size'] or not 0<=r<size):
            self.stats['unavailable']+=1
            return
        key = c,n
        if key not in self.active and len(self.active)>=4096:
            self.stats['capacity']+=1
            self.publish(dict(event='coverage_gap', comm_hash=c,op_count=n))
            return
        if row['event']=='snapshot':
            if key in self.samples or len(self.samples)<256:
                series = self.samples.setdefault(key,{}).setdefault(r,deque(maxlen=128))
                if size == 2 and len(series) == series.maxlen:
                    del series[8]
                series.append(row.copy())
            self.stats['snapshots']+=1
            return
        states=self.active.setdefault(key,{})
        if r in states:
            self.stats['duplicates']+=1
            self.publish(dict(event='coverage_gap', comm_hash=c,op_count=n))
            return
        states[r]=dict(row)
        self.stats['wait_records']+=1
        if len(states)<size:
            return
        del self.active[key]
        if c not in self.windows:
            self.windows[c]=SlowWindows(c,self.cfg,self.slow)
        hosts = self.hosts.get(c, {})
        self.windows[c].add(n,states,size, rank_hosts=hosts if len(hosts) == size else None,
                            snapshots=self.samples.pop(key,None))
        self.stats['operations']+=1

    def close(self, c):
        self.hosts.pop(c, None)
        if c in self.windows:
            self.windows.pop(c).flush()
        for change in self.policy.ingest(dict(event='comm_end',comm_hash=c),
                                         time.monotonic_ns(), self.policy.epoch)[1:]:
            self.output(change)

    def finish(self):
        for window in self.windows.values():
            window.flush()
        return dict(self.stats, partial=len(self.active), evicted=self.policy.evictions)
