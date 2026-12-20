"""An optional, bounded operator view. The primary event log stays lossless."""
from collections import Counter, OrderedDict
import json
import os
import sys


def open_new(path):
    return open(path, 'x', encoding='utf-8', opener=lambda p,f: os.open(p,f,0o600))


class IncidentFeed:
    def __init__(self, handle, limit=4096):
        self.handle = handle
        self.limit = limit
        self.live = OrderedDict()
        self.stats = Counter()

    def write(self, data):
        try:
            self.handle.write(json.dumps(data, separators=(',',':')) + '\n')
            self.handle.flush()
            self.stats['written'] += 1
        except OSError as exc:
            print('CCLD_INCIDENT_OUTPUT_ERROR', str(exc), file=sys.stderr, flush=True)
            self.handle = None

    def __call__(self, item):
        if self.handle is None:
            return
        kind, cat = item.get('kind'), item.get('category')
        if cat == 'summary':
            self.write(dict(category='incident_summary', open_count=len(self.live), **self.stats))
            return
        key = item.get('comm_hash'), item.get('op_count')
        if cat != 'hang' or None in key:
            if cat == 'coverage_gap':
                self.live.clear()
                self.stats['resets'] += 1
            self.write(item)
            return
        provisional = (kind == 'undetermined' and not item.get('roots') and
                       not item.get('global_roots') and not item.get('confirmed_kind') and
                       not item.get('verified_condition'))
        if provisional:
            # One outstanding notice, with no stale rank hypothesis. The
            # raw stream retains every candidate set and progress update.
            if key in self.live:
                self.live[key] += 1
                self.stats['coalesced'] += 1
                return
            if len(self.live) >= self.limit:
                self.live.popitem(last=False)
                self.stats['evictions'] += 1
            self.live[key] = 1
            self.write(dict(category='hang', kind='undetermined', roots=[],
                            comm_hash=key[0], op_count=key[1], state='pending',
                            evidence='analysis.jsonl'))
            return
        count = self.live.pop(key,0)
        if kind == 'resolved' and not item.get('roots') and not item.get('confirmed_kind'):
            self.write(dict(category='hang', kind=kind, comm_hash=key[0],
                            op_count=key[1], roots=[], pending_updates=count))
        else:
            # Never defer, edit, or coalesce an actual decision.
            self.write(item)
