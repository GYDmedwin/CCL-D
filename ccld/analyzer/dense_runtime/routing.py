"""Cope with rank registration arriving out of order; never split a domain."""
class Registration:
    def __init__(self,loop,routes,consume,delay=.020,domains=16,cap=64):
        self.loop=loop
        self.routes=routes
        self.consume=consume
        self.delay=delay
        self.domains=domains
        self.cap=cap
        self.pending={}
        self.local=self.center=0
    def resolve(self,c,eligible=False):
        if c not in self.pending:return
        timer,rows=self.pending.pop(c)
        timer.cancel()
        self.routes[c]=bool(eligible)
        if eligible:self.local+=1
        else:self.center+=1
        for raw,kind,key in rows:self.consume(raw,c,kind,key)
    def offer(self,c,raw,kind,key,w,members):
        if c in self.routes:return False
        if w<3 or w>8 or members>=w:
            eligible=3<=w<=8 and members==w
            self.resolve(c,eligible)
            self.routes[c]=eligible
            return False
        if c not in self.pending:
            if len(self.pending)>=self.domains:
                self.routes[c]=False
                return False
            self.pending[c]=self.loop.call_later(self.delay,self.resolve,c),[]
        rows=self.pending[c][1]
        if len(rows)>=self.cap:
            self.resolve(c)
            return False
        rows.append((raw,kind,key))
        return True
    def flush(self):
        for c in list(self.pending):self.resolve(c)
