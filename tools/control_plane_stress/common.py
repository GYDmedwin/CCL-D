import asyncio, hashlib, json, os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
LOOP='127.0.0.1'; WORLD=512; NODES=64; RANKS=8; HZ=16; RECORDS_PER_NODE_OP=22; COMM=0x43434c4453545253
def host(n):return f"vnode{n:02d}"
def epoch(token,n):return hashlib.blake2s(host(n).encode(),key=token,digest_size=16).digest()
def put(p,v):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,separators=(',',':'))+'\n');tmp.replace(p)
def get(p):return json.loads(p.read_text())
async def wait(p,seconds=40):
    for _ in range(int(seconds*20)):
        if p.is_file():return get(p)
        await asyncio.sleep(.05)
    raise TimeoutError(p)
