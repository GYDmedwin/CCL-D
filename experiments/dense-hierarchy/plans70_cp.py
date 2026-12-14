import json,sys,hashlib
from pathlib import Path
p=Path(sys.argv[1]);rows=[]
def add(step,axis,rank,ordinal=1,delay=1800,**kw):
    rows.append(dict(step=step,axis=axis,rank=rank,kind="host",delay_ms=delay,ordinal=ordinal,**kw))
if p.name.startswith("fault"):
    add(5,'cp',1)
    add(7,'pp',33,4,peer=1,direction='send')
    add(9,'cp',9,7)
    add(11,'tp',1,-1)
    add(13,'dp',9)
    add(15,'cp',1)
    add(15,'cp',2)
t=p/'truth/plans.json';t.write_text(json.dumps(rows,indent=2))
(p/'plan.sha256').write_text(hashlib.sha256(t.read_bytes()).hexdigest()+'  truth/plans.json\n')
