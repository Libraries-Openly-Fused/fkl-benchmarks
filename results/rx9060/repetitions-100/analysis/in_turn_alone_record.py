#!/usr/bin/env python3
"""Every pair in turn (the five starts of the window: the mean of 100 values) against the same rows alone (rehearsal/alone, ONE process, the timing of
the earlier records) and against the records that the paper printed before (the median of their three runs). CPU only.

  python3 -I results/rx9060/repetitions-100/analysis/in_turn_alone_record.py results/rx9060/repetitions-100
"""
import csv, statistics as st, sys, pathlib
H = pathlib.Path(sys.argv[1]); REC = H.parent
def table(p): return list(csv.DictReader(l for l in open(p) if not l.startswith('#')))
def reps(p):
    g = {}
    for r in table(p): g.setdefault((r['pair'], r['version'], r['point']), []).append(float(r['time_ms']))
    return g
P, L = H/'window', H/'rehearsal/alone'
turn = {}
for f in sorted(P.glob('run[1-5]/*/*_repetitions.csv')):
    exp = f.parent.name if not f.parent.name.startswith('n') else 'stencil'
    for k, v in reps(f).items(): turn.setdefault((exp,) + k, []).extend(v)
def whole(rows): return {(r['version'], r['crops']): float(r['mean_ms']) for r in rows if r['interval'] == 'whole_call'}
alone, rec = {}, {}
for r in table(next((L/'pipeline').glob('*_a_GPU_AMD.csv'))): alone[('pipeline', r['variant'], r['batch'])] = (float(r['mean_ms']), float(r['median_ms']))
for d in L.glob('n*'):
    for (v, n), m in whole(table(next(d.glob('e19_batched_box_GPU_AMD.csv')))).items(): alone[('stencil', v, n)] = (m, m)
for (v, n), m in whole(table(L/'reduction/e20_reductions_GPU_AMD.csv')).items(): alone[('reduction', v, n)] = (m, m)
def add(exp, runs):   # the median of the three runs
    for k in runs[0]: rec[(exp,) + k] = [r[k] for r in runs if k in r]
for name, vs in (('rpp-preprocessing-fastrpp', ('rpp_crop_batch_unsplit', 'fastrpp_shared_once')), ('rpp-preprocessing-built-once', ('hand_roi_halfpixel_once', 'fkl_fused_halfpixel_once'))):
    add('pipeline', [{(r['variant'], r['batch']): float(r['median_ms']) for r in table(REC/name/f'noise/run{i}/benchmark_rpp_preprocessing_a_GPU_AMD.csv') if r['variant'] in vs} for i in (0, 1, 2)])
runs = []
for i in (1, 2, 3):
    m = {}
    for f in (REC/'e19-crop-sweep-retime-94fd215/window').glob(f'**/quiet-run{i}/n*/e19_batched_box_GPU_AMD.csv'): m.update(whole(table(f)))
    runs.append(m)
add('stencil', runs)
add('reduction', [whole(table(next((REC/'e20-reductions/window').glob(f'**/quiet-run{i}/**/e20_reductions_GPU_AMD.csv')))) for i in (1, 2, 3)])
pairs = [('pipeline', 'rpp_crop_batch_unsplit', 'fastrpp_shared_once'), ('pipeline', 'hand_roi_halfpixel_once', 'fkl_fused_halfpixel_once'), ('stencil', 'rpp', 'fkl_batch'), ('reduction', 'rpp', 'fkl')]
for e, a, b in pairs:
    print(f"\n{e}: A = {a}, B = {b}\n   N |  A turn us  /alone  /record |  B turn us  /alone  /record | A/B turn  alone  record | turn/alone  turn/record | rsd A  B %")
    pts = sorted({int(k[3]) for k in turn if k[0] == e and k[1] == f'{a}|{b}'})
    acc = {}
    for n in map(str, pts):
        ta, tb = turn[(e, f'{a}|{b}', a, n)], turn[(e, f'{a}|{b}', b, n)]
        A, B = st.mean(ta), st.mean(tb); al, bl = alone[(e, a, n)][0], alone[(e, b, n)][0]
        ra, rb = rec[(e, a, n)], rec[(e, b, n)]; RA, RB = st.median(ra), st.median(rb); RS = st.median(x / y for x, y in zip(ra, rb))
        s = st.mean(x / y for x, y in zip(ta, tb))
        row = [A/al, A/RA, B/bl, B/RB, s, al/bl, RS, s/(al/bl), s/RS]
        for i, x in enumerate(row): acc.setdefault(i, []).append(x)
        print(f"{n:>4} | {A*1e3:9.1f} {row[0]:7.3f} {row[1]:8.3f} | {B*1e3:9.1f} {row[2]:7.3f} {row[3]:8.3f} | {s:7.3f} {al/bl:7.3f} {RS:7.3f} | {row[7]:8.3f} {row[8]:10.3f} | {100*st.stdev(ta)/A:5.1f} {100*st.stdev(tb)/B:5.1f}")
    names = ['A/alone', 'A/record', 'B/alone', 'B/record', 'S turn', 'S alone', 'S record', 'S t/a', 'S t/r']
    print('  smallest..largest: ' + '; '.join(f"{names[i]} {min(v):.3f}..{max(v):.3f}" for i, v in acc.items()))
print("\ntable3, N = 150 (us)")
t = {k[2]: v for k, v in turn.items() if k[0] == 'table3'}
r3 = [{r['row']: float(r['mean_us']) for r in table(REC/f'e21-cross-library-rpp/window/runs/quiet-run{i}/e21_rpp_timing.csv') if r['n'] == '150'} if (REC/f'e21-cross-library-rpp/window/runs/quiet-run{i}/e21_rpp_timing.csv').exists() else
      {r['row']: float(r['mean_us']) for r in table(next((REC/'e21-cross-library-rpp/window').glob(f'**/quiet-run{i}/**/e21_rpp_timing.csv'))) if r['n'] == '150'} for i in (1, 2, 3)]
for v in ('fkl', 'fkl_half_pixel', 'rpp'):
    m = st.mean(t[v]) * 1e3; o = st.median(x[v] for x in r3)
    print(f"  {v}: {m:.1f}, record {o:.1f}, ratio {m/o:.3f}; even {st.mean(t[v][0::2])*1e3:.1f}, odd {st.mean(t[v][1::2])*1e3:.1f}")
print(f"  rpp/fkl_half_pixel: {st.mean(x/y for x, y in zip(t['rpp'], t['fkl_half_pixel'])):.3f}, record {st.median(x['rpp']/x['fkl_half_pixel'] for x in r3):.3f}")
f = [v[20 * r] / st.median(v[20 * r:20 * r + 20]) for v in turn.values() for r in range(5)]
print(f"\nfirst repetition / median of its start: {min(f):.3f}..{max(f):.3f} over {len(f)} series of 20, median {st.median(f):.3f}")
