from collections import OrderedDict,deque
from statistics import median
from ccld.analyzer.multiring import MultiRing

def excess(history,current):
    if not history or len(history)<8:return False
    m=median(history)
    return current > m+6*1.4826*median(abs(t-m) for t in history)

class ImpactRing(MultiRing):
    """A late entrant hidden inside ordinary collective latency is not actionable."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.spans=OrderedDict()
    def learn(self,k,x):
        super().learn(k,x)
        key=k[0],x.sig
        if x.cutoff is None:return
        if key not in self.spans and len(self.spans)>=2048:self.spans.popitem(last=False)
        self.spans.setdefault(key,deque(maxlen=41)).append(max(v['duration_ns']for v in x.last.values()))
        self.spans.move_to_end(key)
    def confirm(self,k,x,vote,stage,now):
        if vote[0]=='S1' and stage=='complete' and not x.queued:
            if not excess(self.spans.get((k[0],x.sig)),max(v['duration_ns'] for v in x.last.values())):
                self.stats['late_without_excess']+=1
                return
        return super().confirm(k,x,vote,stage,now)
