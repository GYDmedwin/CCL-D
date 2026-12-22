"""Optional, paired, visible-topology CPU placement for EP workloads."""
import os,json
def groups(cores,devices,width):
    if not devices or width<3:raise ValueError("invalid dimensions")
    filled={k:0 for k in cores}
    flat=[v for values in cores.values() for v in values]
    if len(set(flat))!=len(flat) or any(v<0 or v>=1024 for v in flat):raise ValueError("bad CPUs")
    split=[]
    for node in devices:
        if node not in cores:raise ValueError("no local allowed cores")
        at=filled[node]
        slot=sorted(cores[node])[at:at+width]
        if len(slot)!=width:raise ValueError("too few allowed cores per device")
        split.append([slot[:-1],slot[-1]])
        filled[node]+=width
    return split

def layout(count):
    from ccld.tools.affinity import physical,visible_nodes
    allowed=os.sched_getaffinity(0)
    return groups(physical(allowed),visible_nodes(count),int(os.environ.get('CCLD_EP_CORES_PER_RANK','5')))

def sidecar(role,count):
    if role not in ('agent','center'):return
    plan=json.loads(os.environ['CCLD_EP_CPU_PLAN'])
    if count!=len(plan):raise ValueError('inconsistent plan')
    seats={int(z[1]) for z in plan}
    if len(seats)!=count or not seats<=os.sched_getaffinity(0):raise ValueError("unsafe placement")
    os.sched_setaffinity(0,seats)
    if set(os.sched_getaffinity(0))!=seats:raise RuntimeError("could not verify reporter CPUs")
    print('CCLD_AUX_PLACEMENT',role,sorted(seats),flush=True)
