"""Sampling sensitivity on the same CPU event streams, not new independent trials."""
import json, sys
from pathlib import Path
from cp_score import run
def sweep(root,cases):
    data=[]
    for case in cases:
        for ms in (5,10,25,50):
            for phase in (0,.25,.5,.75):
                for flag in (False,True):
                    result=run(root/case,flag,ms,ms*phase,save=False)
                    result.update(phase=phase,period_ms=ms)
                    data.append(result)
    (root/'cpu-sweep.json').write_text(json.dumps(data,indent=2)+'\n')
    for flag in (False,True):
        rows=[r for r in data if r['blocking_evidence']==flag]
        print('witness',flag,'matched',sum(r['exact'] for r in rows),'/',len(rows),'outside',
              sum(r['outside']for r in rows),'misses',sorted(set(r['mode']for r in rows if not r['exact'])))
if __name__=='__main__':sweep(Path(sys.argv[1]),sys.argv[2:])
