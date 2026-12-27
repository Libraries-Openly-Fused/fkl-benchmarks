#!/usr/bin/env python3
"""after.py <window folder>: from window-console.txt the runs, their exit and their minutes with and without the waits, by group; from both/ the mean of each printed row alone (100 calls) and in turn (20)."""
import csv, datetime as d, glob, re, statistics as st, sys
O = sys.argv[1]; t = open(O + '/window-console.txt').read(); T = d.datetime.fromisoformat
G = {'e16': 'attention', 'e21': 'Table III'}
runs = {}
for m in re.finditer(r'^# (\S+) ((?:timed|both|heat-up)/\S+) (exit (\d+) after \d+ s; (.*)|/.*)$', t, re.M):
    if m[4] is None: runs[m[2]] = [T(m[1]), None, None, None]
    else: runs[m[2]][1:] = [T(m[1]), m[4], m[5]]
s, e = T(re.search(r'^# (\S+) GPU window \S+ starts', t, re.M)[1]), T(re.search(r'^# (\S+) GPU window \S+ (ended|STOPPED)', t, re.M)[1])
print(f'window {s:%H:%M:%S} to {e:%H:%M:%S}, {(e - s).total_seconds() / 60:.1f} min; runs {len(runs)}, exit 0 {sum(r[2] == "0" for r in runs.values())}, complete {sum("complete: " in (r[3] or "") and "NOT" not in r[3] for r in runs.values())}, '
      f'monitor lines {sum(int(re.search(r"monitor lines (\d+)", r[3])[1]) for r in runs.values() if r[3])}')
g, last = {}, s
for n, r in runs.items():
    k = 'both ways' if n.startswith('both') else 'heat-up' if n.startswith('heat-up') else G.get(n.split('/')[1][:3], 'others'); x = g.setdefault(k, [0, 0, 0]); x[0] += 1; x[1] += (r[1] - r[0]).total_seconds(); x[2] += (r[0] - last).total_seconds(); last = r[1]
for k, x in g.items(): print(f'  {k}: {x[0]} runs, {x[1] / 60:.1f} min running, {x[2] / 60:.1f} min before them (waits, checks), together {(x[1] + x[2]) / 60:.1f}')
rd = lambda p: list(csv.DictReader(l for l in open(p) if l[0] != '#'))
B = O + '/both/'
def table(title, alone, reps):
    turn = {}
    for x in reps: turn.setdefault((int(x['point']), x['pair'], x['version']), []).append(float(x['time_ms']))
    print(f'{title}\n| crops | pair | A alone | A in turn | % | B alone | B in turn | % | A/B alone | A/B in turn | % |\n|---|---|---|---|---|---|---|---|---|---|---|')
    dev = {}
    for p, pair in sorted({k[:2] for k in turn}, key=lambda k: (k[1], k[0])):
        a, b = pair.split('|'); A, C = turn[p, pair, a], turn[p, pair, b]; x, y = alone[p, a], alone[p, b]; r = st.mean(i / j for i, j in zip(A, C))
        c = [100 * (st.mean(A) / x - 1), 100 * (st.mean(C) / y - 1), 100 * (r / (x / y) - 1)]; [dev.setdefault((pair, n), []).append((v, p)) for n, v in zip((a, b, 'A/B'), c)]
        print(f'| {p} | {pair} | {x * 1e3:.2f} | {st.mean(A) * 1e3:.2f} | {c[0]:+.1f} | {y * 1e3:.2f} | {st.mean(C) * 1e3:.2f} | {c[1]:+.1f} | {x / y:.3f} | {r:.3f} | {c[2]:+.1f} |')
    for (pair, n), v in dev.items(): print(f'  {pair}, {n}: {min(v)[0]:+.1f} % (at {min(v)[1]}) to {max(v)[0]:+.1f} % (at {max(v)[1]}), median {st.median(i for i, _ in v):+.1f} %')
if glob.glob(B + '*'):
    table('E4, us', {(int(x['batch']), x['version']): float(x['gpu_mean_ms']) for x in rd(B + 'e4-preprocessing/both/e4_preprocessing.csv')}, rd(B + 'e4-preprocessing/both/e4_preprocessing_repetitions.csv'))
    a, r = {}, []
    for f in sorted(glob.glob(B + 'e19-crop-sweep/both/N*')):
        a.update({(int(x['crops']), x['version']): float(x['mean_ms']) for x in rd(f + '/e19_batched_box.csv') if x['interval'] == 'whole_call'}); r += rd(f + '/e19_crop_sweep_repetitions.csv')
    table('E19, us', a, r)
    table('E20, us', {(int(x['crops']), x['version']): float(x['mean_ms']) for x in rd(B + 'e20-reductions/both/e20_reductions.csv') if x['interval'] == 'whole_call'}, rd(B + 'e20-reductions/both/e20_reductions_repetitions.csv'))
