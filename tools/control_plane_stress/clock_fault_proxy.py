"""Inject a truncated real clock reply once per planned window, forwarding all other bytes."""
import asyncio,time
from contextlib import suppress
from common import *
from ccld.tools.node_heartbeat import REQUEST,HEADER
async def link(d,index,port,stats):
    fired=set()
    async def relay(r,w):
        back=None
        try:
            src,back=await asyncio.open_connection(LOOP,port)
            while True:
                request=await r.readexactly(REQUEST.size)
                back.write(request);await back.drain()
                header=await src.readexactly(HEADER.size)
                if d.joinpath('begin.json').exists():
                    elapsed=time.monotonic()-get(d/'begin.json')['start']; cyc=int(elapsed//47)
                    if elapsed>0 and 4<elapsed%47<6 and index//8==cyc%8 and cyc not in fired:
                        fired.add(cyc);stats['short_clock_header']+=1;w.write(header[:9]);await w.drain();return
                w.write(header);await w.drain()
        except (OSError,asyncio.IncompleteReadError):
            pass
        finally:
            w.close()
            if back:back.close()
            with suppress(OSError):await w.wait_closed()
            if back:
                with suppress(OSError):await back.wait_closed()
    return await asyncio.start_server(relay,LOOP,0)
