"""Explicit opt-in placement for torchrun + CCL-D on Linux.

Call node before launching the local job, then rank once inside each torchrun
worker, before importing the training stack. No process outside this job changes.
"""
import argparse
import json
import os
from . import seats


def validate(plan, size, allowed):
    if not isinstance(plan, list) or not size or len(plan) != size:
        raise ValueError("inconsistent plan size")
    seen = set()
    for train, spare in plan:
        if not isinstance(train, list) or len(train) < 2:
            raise ValueError("a rank needs at least two training cores")
        for cpu in train + [spare]:
            if type(cpu) is not int or cpu in seen or cpu not in allowed:
                raise ValueError("overlap or CPU outside inherited mask")
            seen.add(cpu)


def node(size, online):
    if size <= 0 or any(k in os.environ for k in
                        ('CCLD_PERCENT_WORKER_CPU', 'CCLD_EP_CPU_PLAN', 'CCLD_OBSERVER_PLACEMENT')):
        raise ValueError("invalid size or conflicting CPU settings")
    plan = seats.layout(size)
    validate(plan, size, os.sched_getaffinity(0))
    chosen = {cpu for train, helper in plan for cpu in train + [helper]}
    os.sched_setaffinity(0, chosen)
    if os.sched_getaffinity(0) != chosen:
        raise RuntimeError("node mask not applied")
    os.environ['CCLD_EP_CPU_PLAN'] = json.dumps(plan, separators=(',', ':'))
    os.environ['CCLD_TRAIN_RANKS_PER_NODE'] = str(size)
    if online:
        os.environ['CCLD_OBSERVER_PLACEMENT'] = '1'


def rank():
    local = int(os.environ['LOCAL_RANK'])
    size = int(os.environ['LOCAL_WORLD_SIZE'])
    if not 0 <= local < size or int(os.environ['CCLD_TRAIN_RANKS_PER_NODE']) != size:
        raise ValueError("inconsistent local rank or local world size")
    if 'CCLD_PERCENT_WORKER_CPU' in os.environ:
        raise ValueError("conflicting worker placement")
    plan = json.loads(os.environ['CCLD_EP_CPU_PLAN'])
    validate(plan, size, os.sched_getaffinity(0))
    # The device list must be common and ordered identically on all workers.
    if plan != seats.layout(size):
        raise ValueError("changed CPU layout or visible devices")
    train, spare = plan[local]
    if os.environ.get('CCLD_OBSERVER_PLACEMENT') == '1':
        os.environ['CCLD_PERCENT_WORKER_CPU'] = str(spare)
    os.sched_setaffinity(0, set(train))
    if os.sched_getaffinity(0) != set(train):
        raise RuntimeError("training mask not applied")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='role', required=True)
    top = subs.add_parser('node')
    top.add_argument('--nproc', type=int, required=True)
    top.add_argument('--online', action='store_true')
    for command in (top, subs.add_parser('rank')):
        command.add_argument('argv', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.argv[1:] if args.argv[:1] == ['--'] else args.argv
    if not cmd:
        parser.error("supply a command after --")
    if args.role == 'node':
        node(args.nproc, args.online)
    else:
        rank()
    os.execvp(cmd[0], cmd)


if __name__ == '__main__':
    main()
