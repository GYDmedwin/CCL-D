"""Registered Dense layout. Keep 3D marker IDs stable for CP=1."""
import os


def layout(world, tp, pp, cp=1, inter=False):
    if min(tp, pp)<2 or cp<1 or world<tp*pp*cp or world%(tp*pp*cp):
        raise ValueError('invalid Dense registration geometry')
    dp=world//(tp*pp*cp)
    if cp==1 and dp<2:
        raise ValueError('invalid Dense registration geometry')
    def rank(t,c,d,p):
        return t+tp*(c+cp*(p+pp*d if inter else d+dp*p))
    lanes=range(tp); contexts=range(cp); replicas=range(dp); stages=range(pp)
    result={'tp':[tuple(range(s,s+tp)) for s in range(0,world,tp)],
            'dp':[tuple(rank(t,c,d,p) for d in replicas for c in contexts) for p in stages for t in lanes],
            'pp':[tuple(rank(t,c,d,p) for p in stages) for d in replicas for c in contexts for t in lanes]}
    if cp>1:
        result['cp']=[tuple(rank(t,c,d,p) for c in contexts) for p in stages for d in replicas for t in lanes]
        if dp>1:
            result['dp_only']=[tuple(rank(t,c,d,p) for d in replicas) for p in stages for c in contexts for t in lanes]
    return {k:sorted(v)for k,v in result.items()}


def ranked_groups(placement):
    if placement!='cross':
        raise ValueError('invalid Dense registration geometry')
    return layout(int(os.environ['WORLD_SIZE']),int(os.getenv('DENSE_TP',4)),
                  int(os.getenv('DENSE_PP',2)),int(os.getenv('DENSE_CP',1)),
                  os.getenv('DENSE_DP_PLACEMENT')=='inter')


def tag(axis,members):
    # Distinct namespace for CP markers, including identical ordered membership.
    if axis in ('cp','dp_only'):
        return 61442 + 4*min(members)+2*(axis=='dp_only')
    return 61441 + 2*(3*min(members)+('tp','dp','pp').index(axis))


def armed_placement():
    return os.environ.get('HPDC_PP_PLACEMENT','cross')
