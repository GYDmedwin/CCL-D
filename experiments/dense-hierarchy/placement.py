"""Non-interleaved Dense layout with TP lanes adjacent and PP as the outer axis."""
import os

def ranked_groups(placement):
    world = int(os.environ["WORLD_SIZE"])
    t = int(os.environ.get("DENSE_TP", 4))
    p = int(os.environ.get("DENSE_PP", 2))
    if placement != "cross" or min(t,p)<2 or world%(t*p) or world//(t*p)<2:
        raise ValueError("invalid Dense registration geometry")
    stride = world // p
    return {
        "tp": [tuple(range(i, i+t)) for i in range(0,world,t)],
        "dp": [tuple(range(i+l,i+stride,t)) for i in range(0,world,stride) for l in range(t)],
        "pp": [tuple(range(i,world,stride)) for i in range(stride)]}

def tag(axis,members):
    # Injective across axes and minimum rank even when DP is expanded.
    return 61441 + 2 * (3 * min(members) + ('tp','dp','pp').index(axis))

def armed_placement():
    return os.environ.get("HPDC_PP_PLACEMENT", "cross")
