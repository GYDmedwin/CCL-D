"""Check a completed GPT-70B case independently of the live observer."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean

from ccld.analyzer.clock_bounds import ClockBounds
from ccld.tools.live_transport import ClockSample


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def training(root):
    layout, steps, numeric, late, native = [], [], [], [], []
    for g in range(64):
        log = (root / f'rank{g}.log').read_text()
        meta = json.loads(re.search(r'^model-layout (.+)$', log, re.M)[1])
        meta.pop('pid', None)
        require(meta['rank'] == g and (meta['layers'], meta['width']) == (88,8192)
                and re.search(rf'^model-end {g}$', log, re.M), f'incomplete rank {g}')
        layout.append(meta)
        samples = re.findall(rf'^model-step (\d+) {g} (\S+) (\S+)$', log, re.M)
        require([int(i) for i, _, _ in samples] == list(range(12)), 'unexpected schedule')
        times = [float(ms) for _, ms, _ in samples]
        require(all(math.isfinite(t) and t > 0 for t in times), 'invalid step time')
        steps.append(times)
        probes = re.findall(r'^model-probe (before|after) ([0-9a-f]{64})$', log, re.M)
        require([k for k, _ in probes] == ['before','after'], 'missing parameter probes')
        losses = [float(x) for _, _, x in samples if x != 'None']
        require(all(math.isfinite(x) for x in losses), 'nonfinite loss')
        numeric.append((losses, probes))
        for v in re.findall(r'^FRAMEWORK_LATE (.+)$', log, re.M):
            entry = json.loads(v)
            require(entry['rank'] == g, 'wrong delay owner')
            late.append(entry)
        err = (root / f'rank{g}.err').read_text()
        for line in re.findall(r'^TESTONLY_RCCL_INJECT (.+)$', err, re.M):
            native.append((g, dict(x.split('=', 1) for x in line.split())))
    require(sum(len(x[0]) for x in numeric) == 16*12, 'unexpected loss count')
    return layout, numeric, mean(max(x) for x in list(zip(*steps))[4:]), late, native


def observer(root):
    m = json.loads((root / 'monitor.json').read_text())
    require(not m['partial'] and not m['pending'] and m['stats']['entered'] == m['stats']['complete'],
            'unfinished rounds')
    for i in range(8):
        node = rows(root / f'node{i}.log')[-1]
        require(node['frames'] == m['cursors'][i] and not any(node[k] for k in ('lost','unpaired','failed'))
                and node['local_stats']['entered'] == node['local_stats']['complete'], 'node coverage gap')
    for g in range(64):
        receipt, = (root / 'stats').glob(f'rank-{g}-*.stats.details.json')
        stats = json.loads(receipt.read_text())
        require(not any(stats[k] for k in ('pool_failed','pool_full','shadow_unavailable',
                                           'wait_edges_dropped')), f'capacity pressure on rank {g}')
    return m, rows(root / 'alerts.jsonl')


def health(root):
    data = {}
    for name in ('B1','A1','A2','B2'):
        d = root / name
        layout, numeric, data[name], late, native = training(d)
        require(not late and not native, 'fault receipt in a healthy run')
        if name == 'B1':
            expected = layout, numeric
        require((layout, numeric) == expected, 'layout, loss or parameter probe drift')
        if name.startswith('B'):
            _, alerts = observer(d)
            require(not alerts, 'unexpected healthy alert')
    pairs = [100 * (data['B'+i] / data['A'+i] - 1) for i in ('1','2')]
    on, off = [mean(data[k+i] for i in ('1','2')) for k in 'BA']
    return dict(on_ms=on, off_ms=off, pair_pct=pairs, pooled_pct=100*(on/off-1))


def faults(root, case):
    layout, _, _, late, native = training(root)
    m, alerts = observer(root)
    clock = rows(root / 'clock.jsonl')

    def bounds(g, t):
        h = layout[g]['host']
        co = ClockBounds()
        for i, hh, s, u, v in sorted([r for r in clock if r[1] == h], key=lambda r: abs(r[2]-t))[:16]:
            co.add(i, ClockSample(hh, b'run', s, u, v))
        lower, upper = co.offset(h, t, t)
        return t+lower, t+upper

    expected = {}
    if case == 'late':
        event, = late
        g = event['rank']
        require(not native and g == 14 and event['group'] == layout[g]['groups']['dp']
                and event['ordinal'] == 10, 'unexpected framework receipt')
        c, = [k for k, group in m['members'].items() if sorted(group.values()) == sorted(event['group'])]
        expected[g,c,10,'H1'] = (event['begin'], event['end'])
    else:
        require(not late and len(native) == 2, 'expected two native receipts')
        for g, rec in native:
            c, n = rec['comm'], int(rec['op'])
            axis, op = {14: ('dp',10), 63: ('tp',3680)}[g]
            require(n == op and rec['kind'] == '1' and int(rec['cycles']) > 0
                    and m['members'][c][rec['rank']] == g
                    and sorted(m['members'][c].values()) == sorted(layout[g]['groups'][axis]),
                    'incorrect RCCL injection location')
            expected[g,c,n,'H3'] = (int(rec['ns']), None)
        require({k[0] for k in expected} == {14,63}, 'independent roots required')
    hits, secondary = [], 0
    for row in alerts:
        if row['event'] == 'affected':
            require(any(row['root_rank'] == g and [c,n] in row['frontier'] for g,c,n,_ in expected),
                    'affected record has the wrong origin')
            secondary += 1
            continue
        require(row['event'] == 'source', 'unresolved verdict')
        g, = row['roots']
        key = (g, row['comm_hash'], row['op_count'], row['kind'])
        require(key in expected and key not in hits, 'wrong or duplicate source')
        hits.append(key)
        start, end = expected[key]
        lo, hi = bounds(g, start)
        require(hi < row['emitted_ns'], 'alarm predates injection')
        if end:
            require(row['emitted_ns'] < bounds(g,end)[0], 'delay already ended')
    require(set(hits) == set(expected), 'missed injection')
    return dict(sources=hits, affected=secondary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['health','dual','late'])
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    result = health(args.root) if args.case == 'health' else faults(args.root, args.case)
    print(json.dumps(result, indent=2))
