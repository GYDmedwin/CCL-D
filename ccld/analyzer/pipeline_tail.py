"""Only declare a same-thread successor under the serial MCore contract."""
import threading

class PipelineTail:
    def __init__(self,rank):
        self.rank=rank
        self.owner=None
        self.enabled=False
        self.broken=False
        self.peer=None
        self.submitted_sends=0

    def begin(self,fn,members):
        actor=threading.get_ident()
        if (self.enabled or fn.__name__!='forward_backward_pipelining_without_interleaving'
            or self.owner not in (None,actor) or self.rank not in members):
            self.broken=True
            return
        self.owner=actor
        i=members.index(self.rank)
        dst=members[i+1] if i+1<len(members) else None
        if self.peer is not None and self.peer!=dst:self.broken=True
        self.peer=dst
        self.enabled=True

    def end(self):
        self.enabled=False

    def submitted(self,endpoints):
        if not self.enabled or self.owner!=threading.get_ident():self.broken=True
        if not self.broken:
            self.submitted_sends+=sum(x['direction']=='send' and x['peer']==self.peer for x in endpoints)

    def next_send(self):
        if self.broken or not self.enabled or self.peer is None or self.owner!=threading.get_ident():
            return None
        # Zero disables reverse-receive inference. The analyzer also requires
        # the precise native (source,destination,ordinal-1) prefix.
        return (self.peer,self.submitted_sends+1,0)
