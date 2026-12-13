"""Non-interleaved Dense layout with adjacent TP lanes and selectable PP or DP outer axis."""
import os

def ranked_groups(placement):
    world = int(os.environ["WORLD_SIZE"])
    t = int(os.environ.get("DENSE_TP", 4))
    p = int(os.environ.get("DENSE_PP", 2))
    if placement != "cross" or min(t,p)<2 or world%(t*p) or world//(t*p)<2:
        raise ValueError("invalid Dense registration geometry")
    if os.getenv("DENSE_DP_PLACEMENT") == "inter":
        # Megatron tp-cp-ep-pp-dp: each consecutive slab is one DP replica.
        width = t * p
        return {
            "tp": [tuple(range(i, i+t)) for i in range(0, world, t)],
            "dp": [tuple(range(i, world, width)) for i in range(width)],
            "pp": [tuple(range(s+l, s+width, t))
                   for s in range(0, world, width) for l in range(t)]}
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
