"""Bounded startup grace for local TP before its member finishes DP initialization."""
from collections import Counter
def with_bootstrap(base):
    class StartupAware(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.layout={}
            self.dp_complete=set()
            self.cold=Counter()

        def observe_layout(self,row):
            g=row.get("g")
            if type(g) != int or not isinstance(row.get('tp'),list) or not isinstance(row.get('dp'),list):
                return
            if g not in row['tp'] or g not in row['dp'] or len(row['dp'])<2:
                return
            self.layout[g]=row if self.layout.get(g,row)==row else None

        def observe_remote(self,g,world,count):
            layout=self.layout.get(g)
            if layout and len(layout['dp'])==world and layout['first']==count:
                self.dp_complete.add(g)

        def report(self,k,x,kind,admission,device,stage,now):
            if kind=='H1' and stage=='prefix' and admission:
                members=self.members[k[0]]
                waiting=getattr(x,'boot_wait',False)
                deadline=getattr(x,'boot_until',x.first+self.startup_ns)
                # Only a verified local TP group may use the startup window.
                # Evidence from one cold peer must never shield a warm peer.
                expected=sorted(members.values())
                for r in admission:
                    g=members.get(r)
                    lay=self.layout.get(g)
                    if (not lay or sorted(lay['tp'])!=expected or
                            (g in self.dp_complete and not waiting)):
                        break
                else:
                    if now<deadline:
                        if not waiting:
                            x.boot_wait=True
                            x.boot_until=deadline
                            self.cold['deferred']+=1
                        return
                if waiting:
                    self.cold['expired']+=1
                    x.boot_wait=False
            return super().report(k,x,kind,admission,device,stage,now)

        def ingest(self,e,now):
            if e['event']=='entered':
                x=self.rounds.get((e['comm_hash'],e['op_count']))
                if x and getattr(x,'boot_wait',False) and e['rank'] not in x.entered:
                    result=super().ingest(e,now)
                    if x.entered.get(e['rank']) is e and not x.bad:
                        if len(x.entered)==e['world_size']:
                            self.cold['arrived']+=1
                            x.boot_wait=False
                        elif now<x.boot_until:
                            # One additional quiet window per distinct arrival
                            # at most. Polls and duplicate entries cannot renew it.
                            x.boot_until=max(x.boot_until,now+self.hang)
                            self.cold['partial']+=1
                    return result
            return super().ingest(e,now)
    return StartupAware
