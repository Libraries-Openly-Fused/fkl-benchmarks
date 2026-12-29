#!/usr/bin/env python3
"""checks.py <window of the whole calls> <window of the GPU times>: the facts of the README from the raw files, with code that shares nothing with gpu_table.py. Same file for both cards."""
import bisect, collections, csv, datetime as D, glob, os, statistics as st, sys
old, new = sys.argv[1:3]
rd = lambda p: list(csv.DictReader(l for l in open(p) if l[0] != '#'))
def clocks(w):
    c = []
    for l in open(f'{w}/gpu_clocks.csv'):
        x = [y.strip() for y in l.split(',')]
        try: c.append((D.datetime.strptime(x[0], '%Y/%m/%d %H:%M:%S.%f').timestamp() * 1e3, int(x[1].split()[0]), int(x[6].split()[0]), float(x[5].split()[0])))
        except (ValueError, IndexError): pass
    return c
def load(w, ending):
    c = clocks(w); t = [y[0] for y in c]; v = collections.defaultdict(lambda: collections.defaultdict(list)); facts = {}
    for p in sorted(glob.glob(f'{w}/timed/e16-*/run[1-5]/e16_*.csv')):
        prog, run = p.split(os.sep)[-3:-1]
        if p.endswith('_repetitions.csv'):
            if p.endswith(ending) and (ending != '_repetitions.csv' or not p.endswith('_gpu_repetitions.csv')):
                for r in rd(p): v[prog, r['version'], r['point']][run].append(1e3 * float(r['time_ms']))
            continue
        for r in rd(p):
            k = (prog, r['variant'], f"d{r['d']}_c{int(r['causal'].lower() in ('1', 'true'))}_s{r['seq']}")
            if not r['time_ms_median'] or float(r['time_ms_median']) <= 0: facts['check', *k, run] = r; continue
            s = c[bisect.bisect_left(t, float(r['t_start_ms'])):bisect.bisect_right(t, float(r['t_end_ms']))]
            facts[(*k, run)] = dict(r, clock=st.median(y[1] for y in s) if s else None, temp=st.median(y[2] for y in s) if s else None, watt=st.median(y[3] for y in s) if s else None)
    return v, facts
(a, fa), (b, fb) = load(old, '_repetitions.csv'), load(new, '_gpu_repetitions.csv')
allv = lambda d: [x for l in d.values() for x in l]; mean = lambda d: st.fmean(allv(d)); starts = lambda d: [st.fmean(d[r]) for r in sorted(d)]
spread = lambda d: (max(starts(d)) / min(starts(d)) - 1) * 100
print(f'GPU times: {sum(len(allv(d)) for d in b.values())} values, {len(b)} series; not 5 x 20: {sum(len(d) != 5 or any(len(l) != 20 for l in d.values()) for d in b.values())}; the same series as the whole calls: {a.keys() == b.keys()}')
T = [k for k in fb if k[0] != 'check']; print(f'rows of the programs: {len(T)}; without a time: {sum("NO GPU TIME" in fb[k]["note"] for k in fb)}; with a second or third attempt: {sum("GPU time from attempt" in fb[k]["note"] for k in fb)}; with operations that overlap: {sum("overlap" in fb[k]["note"] for k in T)}')
ov = collections.Counter((k[0], k[1]) for k in T if 'overlap' in fb[k]['note'])
for k, n in ov.items(): print(f'  overlap: {" ".join(k)}: {n} rows in 5 starts; notes: {sorted({fb[x]["note"][-330:] for x in T if x[:2] == k and "overlap" in fb[x]["note"]})[:1]}')
E = [k for k in fb if k in fa and fa[k].get('max_abs_err') != fb[k].get('max_abs_err')]; print(f'errors against the reference that differ from the whole-call record: {len(E)} of {len(fb)} rows: {collections.Counter(" ".join(k[-4:-2]) for k in E).most_common(12)}; only in one record: {len(fa.keys() ^ fb.keys())}')
print('GPU operations per call, rows: ' + '; '.join(f'{n}: {" ".join(sorted(r))}' for n, r in sorted((lambda g: g)({n: {k[1] for k in T if fb[k]['kernels'] == n} for n in {fb[k]['kernels'] for k in T}}).items())))
print('\nmeans of the five starts, max/min - 1 in %: ' + '; '.join(f'{n}: median {st.median(map(spread, v.values())):.2f}, largest {max(map(spread, v.values())):.2f}' for n, v in (('whole calls', a), ('GPU times', b))))
print('\nstart 1 against the mean of starts 2 to 5 in %, GPU times, by row: median of the points (min to max)')
g = collections.defaultdict(list)
for k, d in b.items(): s = starts(d); g[k[1]].append((s[0] / st.fmean(s[1:]) - 1) * 100)
for w, l in sorted(g.items()): print(f'  {w:32s} {st.median(l):+.2f} ({min(l):+.2f} to {max(l):+.2f})')
print('\ncard during the timed blocks, by program: C at the first row of start 1 | C, smallest to largest | core clock MHz, median (smallest to largest of the rows); whole calls, then GPU times')
for p in sorted({k[0] for k in T}):
    o = []
    for f in (fa, fb):
        r = [k for k in f if k[0] == p and f[k].get('clock')]; o.append(f'{f[r[0]]["temp"]:.0f} | {min(f[k]["temp"] for k in r):.0f} to {max(f[k]["temp"] for k in r):.0f} | {st.median(f[k]["clock"] for k in r):.0f} ({min(f[k]["clock"] for k in r):.0f} to {max(f[k]["clock"] for k in r):.0f})')
    print(f'  {p:22s} ' + '   ||   '.join(o))
q = {k: mean(b[k]) / mean(a[k]) for k in b}; print(f'\nGPU time / whole call of the other record: {min(q.values()):.4f} to {max(q.values()):.4f}, median {st.median(q.values()):.4f}; longer {sum(x > 1 for x in q.values())} of {len(q)}, by more than 1 %: {sum(x > 1.01 for x in q.values())}')
print('GPU time minus whole call by row, us: median of the points (min to max); in %: median (min to max)')
g = collections.defaultdict(list)
for k in b: g[k[1]].append((mean(b[k]) - mean(a[k]), 100 * (q[k] - 1)))
for w, l in sorted(g.items(), key=lambda t: -st.median(x for x, _ in t[1])): u, r = zip(*l); print(f'  {w:32s} {st.median(u):+8.2f} ({min(u):+.2f} to {max(u):+.2f}); {st.median(r):+.2f} ({min(r):+.2f} to {max(r):+.2f})')
print('\nrows longer by more than 1 %: whole call us, GPU time us, difference; core clock MHz of the five starts in both records; C')
for k in sorted((k for k in q if q[k] > 1.01), key=lambda k: -q[k]):
    z = lambda f, n: '/'.join(f'{f[(*k, r)][n]:.0f}' if f[(*k, r)][n] else '-' for r in sorted(b[k])); print(f'  {k[1]:30s} {k[2]:12s} {mean(a[k]):8.2f} {mean(b[k]):8.2f} {mean(b[k]) - mean(a[k]):+6.2f} ({100 * (q[k] - 1):+.2f} %) | {z(fa, "clock")} | {z(fb, "clock")} | {z(fa, "temp")} | {z(fb, "temp")}')
