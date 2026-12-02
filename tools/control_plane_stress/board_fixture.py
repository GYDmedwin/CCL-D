import asyncio,collections,time
from contextlib import suppress
from types import SimpleNamespace
from common import *
from ccld.tools.pathvector import passive_relay as relay
from ccld.tools.pathvector.evidence import Registry
from ccld.tools.numeric_tcp import close_tcp,resolve_tcp
def layout():
    return {'hosts':{str(r):host(r//RANKS) for r in range(WORLD)},'communicators':{f'{COMM:016x}':{'first':1,'period':HZ,'ranks':list(range(WORLD))}}}
def value(rank,op):
    return ('not_entered', False) if rank==op%WORLD else ('active', rank%2==0)
async def endpoint(d,n,token,stats):
    reg=Registry(layout())
    agent=SimpleNamespace(host=host(n),board=SimpleNamespace(registry=reg),counters=collections.Counter(),
                          local_operation=lambda site,stamp:value(site.rank,site.op))
    async def refresh():
        stats['board_refresh']+=1;return True
    async def receive(r,w):
        try:
            header=await r.readexactly(relay.HEADER.size)
            if relay.authenticated(header,token):
                stats['board_rpc']+=1
                await relay.serve(header,r,w,agent,refresh)
        except (OSError,asyncio.IncompleteReadError):
            pass
        finally:
            with suppress(OSError):await close_tcp(w)
    s=await asyncio.start_server(receive,LOOP,0)
    return s,s.sockets[0].getsockname()[1]
async def sweep(d,token,done):
    client=relay.TrainingRelay(d,token);entries={}
    for n in range(NODES):
        meta=get(d/f'pv-endpoint-{n}.json');key=(meta['bind'],meta['port'])
        entries[key]=resolve_tcp(LOOP,meta['port'])
    client.pre_resolve(entries)
    rankset=tuple(range(WORLD));cycles=0;known=0;unknown=0;wrong=0
    while not done.is_set():
        op=1+cycles*HZ
        result=await client.evidence_many(COMM,op,rankset)
        if set(result)!=set(rankset):raise ValueError('incomplete rank board result')
        for r,state in result.items():
            if state==('unknown',False):unknown+=1
            elif state==value(r,op):known+=1
            else:wrong+=1
        cycles+=1
        try:await asyncio.wait_for(done.wait(),1.25)
        except TimeoutError:pass
    return dict(sweeps=cycles,known=known,unknown=unknown,wrong=wrong)
