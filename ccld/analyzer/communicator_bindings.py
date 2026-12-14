"""Bind a lazy two-rank PP communicator through node-attested process identity.

Calibration is the only source of global rank. Native registration identifies
the publishing process. Equal sizes, endpoint times and op numbers are never
used to identify the actor. Unknown or conflicting identities stay unresolved.
"""
from collections import defaultdict,Counter


class CommunicatorBindings:
    def __init__(self,primes,capacity=16384):
        self.primes=primes
        self.capacity=capacity
        self.reg={}
        self.actor={}
        self.by_actor=defaultdict(set)
        self.pairs=set()
        self.invalid=set()
        self.bound={}
        self.seeded=set()
        self.stats=Counter()
        for axis,members in primes.values():
            if axis=='pp':
                self.pairs.update(frozenset((a,b)) for a,b in zip(members,members[1:]))

    def feed(self,rows):
        dirty=set()
        for channel,row in rows:
            if channel!='native':continue
            c=row.get('comm_hash');e=row.get('event')
            if not c or c in self.invalid:continue
            if e=='registration':
                i,n,pid=row.get('rank'),row.get('world_size'),row.get('pid')
                origin=row.get('_origin',0)
                if (not all(type(x) is int for x in (i,n,pid,origin)) or
                        not 0<=i<n or pid<=0 or origin<0):
                    self.invalid.add(c);self.stats['invalid_registration']+=1;continue
                value=(n,(origin,pid))
                if (c,i) not in self.reg and len(self.reg)>=self.capacity:
                    self.invalid.add(c);self.stats['capacity']+=1;continue
                if self.reg.setdefault((c,i),value)!=value:
                    self.invalid.add(c);self.stats['conflict']+=1;continue
                self.by_actor[value[1]].add(c)
                dirty.add(c)
            elif (e=='entered' and row.get('op')=='AllReduce' and row.get('datatype')=='ncclFloat32'
                  and row.get('count') in self.primes):
                axis,members=self.primes[row['count']]
                i,n=row.get('rank'),row.get('world_size')
                if type(i) is not int or not 0<=i<len(members) or n!=len(members):continue
                if (c,i) in self.seeded:continue
                witness=self.reg.get((c,i))
                if (not witness or witness[0]!=n or witness[1][0]!=members[i]//8
                        or row.get('_origin',0)!=witness[1][0]):continue
                self.seeded.add((c,i))
                who=witness[1]
                if who not in self.actor and len(self.actor)>=self.capacity:
                    self.invalid.add(c);self.stats['capacity']+=1;continue
                if self.actor.setdefault(who,members[i])!=members[i]:
                    self.invalid.update(self.by_actor[who]);self.stats['conflict']+=1;continue
                dirty.update(self.by_actor[who])
        additions={}
        for c in dirty:
            if c in self.bound or c in self.invalid:continue
            regs=[self.reg.get((c,i))for i in (0,1)]
            if any(not r or r[0]!=2 or r[1] not in self.actor for r in regs):continue
            members=tuple(self.actor[r[1]]for r in regs)
            if frozenset(members) not in self.pairs:continue
            self.bound[c]=members
            additions[c]=('pp',members,0)
            self.stats['bound']+=1
        return additions
