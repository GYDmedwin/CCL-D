"""A stale but once-proven link warrants a bounded recheck, never a new root."""
from .residual import Review
from .fanout import Join,MS,OrderedDict

class Renew(Review):
    def __init__(self):
        super().__init__()
        self.pending=OrderedDict()
        self.stats={'rechecked':0,'recovered':0,'expired':0}
    def accept(self,row,now,model):
        new=super().accept(row,now,model)
        if (not new or new.get('node') or new.get('event')!='source' or len(new.get('roots',[]))!=1
            or new['kind'] not in ('H1','H3')):return new
        r,=new['roots'];k=new['comm_hash'],new['op_count']
        for (p,q,g),(when,b) in reversed(self.paths.items()):
            if now-when>model.hang:break
            if r!=g or now-when<=180*MS or p[0] in model.invalid:continue
            if new['kind']=='H3':
                if b['edge']!='dp' or q[:2]!=k:continue
            elif b['edge']!='pp' or q[0]==k[0] or model.done.get(k[0])!=k[1]-1:continue
            if len(self.pending)>=128:return dict(new,event='unresolved',reason='review_capacity')
            self.pending[k]=(now,new,p,q)
            self.stats['rechecked']+=1
            return None
        return new
    def renew(self,model,now,write):
        for k,(start,row,p,q) in list(self.pending.items()):
            x=model.rounds.get(k)
            expired=not x or x.closed or x.bad or now-start>=model.hang//2
            retry=None if expired else Join.accept(self,row,now,model)
            if (retry and retry['event']=='affected' and tuple(retry['witness']['src'])==p
                and tuple(retry['witness']['dst'])==q):
                self.stats['recovered']+=1
                write(dict(retry,recheck_ns=now-start))
            elif expired:
                self.stats['expired']+=1
                write(dict(row,event='unresolved',reason='stale_cross_domain_evidence',recheck_ns=now-start))
            else:continue
            del self.pending[k]
