#!/usr/bin/env python3
"""checks.py <window>/timed: the facts of the README from the single values, with code that shares nothing with scripts/repetitions_tables.py. Same file for both cards."""
import collections, csv, glob, os, statistics as st, sys
v = collections.defaultdict(lambda: collections.defaultdict(list)); n = 0; single = []
for p in sorted(glob.glob(sys.argv[1] + '/*/run[1-5]/**/*_repetitions.csv', recursive=True)):
    run = next(x for x in p.split(os.sep)[::-1] if x[:3] == 'run' and x[3:].isdigit())
    for r in csv.DictReader(l for l in open(p) if l[0] != '#'):
        x = float(r['time_ms']); v[r['experiment'], r['point'], r['pair'], r['version']][run].append(x); n += 1
        if r['calls'] == '1': single.append((r['experiment'], x * 1e3))
allv = lambda d: [x for l in d.values() for x in l]
print(f'{n} values, {len(v)} series; not 5 x 20: {sum(len(d) != 5 or any(len(l) != 20 for l in d.values()) for d in v.values())}')
print(f'over 1.25 x the median of their series: {sum(x > 1.25 * st.median(allv(d)) for d in v.values() for x in allv(d))}; repetition 0 over the mean, median of the series: '
      f'{st.median(st.fmean(l[0] for l in d.values()) / st.fmean(allv(d)) for d in v.values()):.4f}')
print('\nmeans of the five starts, max/min - 1 in %: experiment, series, median, largest (where)')
g = collections.defaultdict(list)
for k, d in v.items(): m = [st.fmean(l) for l in d.values()]; g[k[0]].append(((max(m) / min(m) - 1) * 100, ' '.join(k[1:])))
for e, l in sorted(g.items()): print(f'  {e:10s} {len(l):4d} {st.median(x for x, _ in l):6.2f} {max(l)[0]:6.2f} ({max(l)[1]})')
print('\nstart 1 against the mean of starts 2 to 5 in %, attention, by row: median of the points (min to max)')
g = collections.defaultdict(list)
for k, d in v.items():
    if k[0] == 'attention': g[k[3]].append((st.fmean(d['run1']) / st.fmean(x for r in d if r != 'run1' for x in d[r]) - 1) * 100)
for w, l in sorted(g.items()): print(f'  {w:32s} {st.median(l):+.2f} ({min(l):+.2f} to {max(l):+.2f})')
P = 'hand_roi_once|fkl_fused_once'; pts = sorted({int(k[1]) for k in v if k[2] == P})
if pts:
    print('\nFKL over the hand-written kernel (time of fkl_fused_once / hand_roi_once, repetition by repetition): crops, mean of the 100 ratios, standard error, ratio of the means, means of the five starts')
    for p in pts:
        a, b = v['pipeline', str(p), P, 'hand_roi_once'], v['pipeline', str(p), P, 'fkl_fused_once']; r = {s: [y / x for x, y in zip(a[s], b[s])] for s in sorted(a)}; q = allv(r)
        print(f'  {p:4d} {st.fmean(q):.4f} {st.stdev(q) / 10:.4f} {st.fmean(allv(b)) / st.fmean(allv(a)):.4f}  ' + ' '.join(f'{st.fmean(l):.3f}' for l in r.values()))
if any(x < 12 for _, x in single):
    print('\nintervals with one call: values under 12 us, and how many are exact multiples of 1.024 us')
    g = collections.defaultdict(list)
    for e, x in single:
        if x < 12: g[e].append(abs(x / 1.024 - round(x / 1.024)) < 1e-3)
    for e, l in sorted(g.items()): print(f'  {e:10s} {len(l):5d} {100 * sum(l) / len(l):5.1f} %')
    d = sorted({round(x, 4) for e, x in single if x < 12}); print(f'  smallest distance of two different values under 12 us: {min(b - a for a, b in zip(d, d[1:])):.3f} us')
