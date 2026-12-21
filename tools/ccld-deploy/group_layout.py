#!/usr/bin/env python3
"""Describe a regular Megatron rank layout. Order is fastest to slowest.

Only a layout hint for display. For arbitrary groups prefer a registry with
the actual communicator hashes and ordered global ranks for this run.
"""
import argparse
from collections import defaultdict
import json
from math import prod


def describe(world, order, tp=1, pp=1, cp=1, ep=1, expert_tp=None):
    order = order.lower().split('-')
    if sorted(order) != ['cp', 'dp', 'ep', 'pp', 'tp']:
        raise ValueError('Specify all five axes exactly once')
    etp = tp if expert_tp is None else expert_tp
    if any(type(n) is not int or n <= 0 for n in (world, tp, pp, cp, ep, etp)):
        raise ValueError('Parallel sizes must be positive integers')
    if world % (tp*pp*cp) or world % (etp*pp*ep):
        raise ValueError('Inconsistent parallel sizes')
    dense = dict(tp=tp, pp=pp, cp=cp, ep=1, dp=world//(tp*pp*cp))
    expert = dict(tp=etp, pp=pp, cp=1, ep=ep, dp=world//(etp*pp*ep))

    def memberships(dims, varying):
        groups = defaultdict(list)
        # A group varies only along its own axes. EP is not another
        # factor in the dense world size. Its grid has a separate DP.
        for r in range(world):
            v, key = r, []
            for a in order:
                v, i = divmod(v, dims[a])
                if a not in varying:
                    key.append(i)
            groups[tuple(key)].append(r)
        return list(groups.values())

    if ep > 1 and memberships(expert, ['pp']) != memberships(dense, ['pp']):
        raise ValueError('Expert and dense pipeline stages disagree')
    groups = []
    def add(axis, dims, *varying):
        if prod(dims[a] for a in varying) > 1:
            groups.extend(dict(axis=axis, ranks=ranks) for ranks in memberships(dims, varying))
    for a in ('tp', 'pp', 'dp', 'cp'):
        add(a.upper(), dense, a)
    if cp > 1 and dense['dp'] > 1:
        add('DP_CP', dense, 'dp', 'cp')
    if ep > 1:
        add('EP', expert, 'ep')
        if etp != tp:
            add('ETP', expert, 'tp')
        add('EDP', expert, 'dp')
    return dict(world_size=world, groups=groups)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--world', type=int, required=True)
    p.add_argument('--order', required=True)
    for axis in ('tp', 'pp', 'cp', 'ep'):
        p.add_argument('--'+axis, type=int, default=1)
    p.add_argument('--expert-tp', type=int)
    try:
        print(json.dumps(describe(**vars(p.parse_args())), separators=(',', ':')))
    except ValueError as exc:
        p.error(str(exc))
