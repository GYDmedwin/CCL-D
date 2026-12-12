"""Megatron TP4 × PP2 × DP-N membership for cross-host PP."""

import os


def ranked_groups(placement):
    world = int(os.environ["WORLD_SIZE"])
    if placement != "cross" or world not in (64, 96):
        raise ValueError(f"unexpected cross-host placement for {world} ranks")
    half = world // 2
    return {
        "tp": [tuple(range(rank, rank + 4)) for rank in range(0, world, 4)],
        "dp": [tuple(range(stage + lane, stage + half, 4))
               for stage in (0, half) for lane in range(4)],
        "pp": [(rank, rank + half) for rank in range(half)],
    }


def tag(axis, members):
    base = {"tp": 61441, "dp": 61697, "pp": 61953}[axis]
    return base + 2 * min(members)


def armed_placement():
    return os.environ.get("HPDC_PP_PLACEMENT", "cross")
