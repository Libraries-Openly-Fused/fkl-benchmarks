"""oldnew.py <window folder>: every timed row of a window (median over its rounds) against the newest earlier measurement: number of rows, time new / old (smallest, median, largest), errors, kernels per call"""
import collections, csv, glob, statistics as st, sys
O = '/home/oscar/tfkl-bench/scratch/blackwell/official-4090/'; W = sys.argv[1].rstrip('/'); R = O + 'run-cd1780de/main/results/rtx4090/'
rd = lambda p: [r for r in csv.DictReader(l for l in open(p) if not l.startswith('#')) if float(r['time_ms_median'] or 0) > 0]
OLD = {'e16-attention': (O + '../bw1a/rehearsal3/window/timed/e16-attention/run?/e16_attention.csv', 'BW-1a rehearsal 3'), 'e16-cudnn': (O + '../bw1a/rehearsal5/window/timed/e16-cudnn/run?/e16_cudnn.csv', 'BW-1a rehearsal 5'),
       'e16-cutlass': (O + '../bw1a/rehearsal3/window/timed/e16-cutlass/run?/e16_cutlass.csv', 'BW-1a rehearsal 3'), 'e16-fp8': (O + 'rows/fp8-5050/e16_fp8.csv', "today's test, 3 blocks"), 'e16-fp8-cutlass': (O + 'rows/fp8cutlass-5050/e16_fp8_cutlass.csv', "today's test, 3 blocks"),
       'e16-fp8-baselines': (O + 'rows/py8-own-5050/e.csv', "today's test, 2 blocks"), 'e16-baselines': (O + '../bw1a/rehearsal5/window/timed/e16-baselines-rows4/run?/e16_baselines_rows4.csv', 'BW-1a rehearsal 5'),
       'e16-flashinfer': (O + 'test-133/three-5050/e16_flashinfer.csv', "today's test, 1 round")}
RENAMED = {'mma_fp8kv_separate': 'mma_fp8kv_unfused', 'mma_int8kv_separate': 'mma_int8kv_unfused'}
key = lambda r: (r['variant'], int(r['d']), int(r['causal']), int(r['seq']))
def load(ps):
    t, x = collections.defaultdict(list), {}
    for p in ps:
        for r in rd(p): t[key(r)].append(float(r['time_ms_median'])); x[key(r)] = r
    return {k: st.median(v) for k, v in t.items()}, x, t
print('| program | row | configurations | new/old: smallest | median | largest | mean error new (old) | kernels new (old) | old |\n|---|---|---|---|---|---|---|---|---|')
for prog, (g, name) in OLD.items():
    new, nx, nt = load(sorted(glob.glob(f'{W}/timed/{prog}/run?/{prog.replace('-', '_')}.csv'))); old, ox, _ = load(sorted(glob.glob(g))); assert old, g
    if not new: print(f'| {prog} | no timed run yet |'); continue
    for v in dict.fromkeys(k[0] for k in new):
        K = [k for k in new if k[0] == v]; o = lambda k: (v,) + k[1:] if (v,) + k[1:] in old else (RENAMED.get(v, v),) + k[1:]
        q = sorted(new[k] / old[o(k)] for k in K if o(k) in old); e = lambda X, ks: st.mean(float(X[k]['mean_abs_err']) for k in ks) if ks else float('nan'); ok = [o(k) for k in K if o(k) in old]
        ks = lambda X, k: '/'.join(sorted({X[i]['kernels'] for i in k})) or '-'
        print(f"| {prog} | {v} | {len(K)} | " + (f'{q[0]:.3f} | {st.median(q):.3f} | {q[-1]:.3f}' if q else '- | - | -') + f" | {e(nx, K):.2e} ({e(ox, ok):.2e}) | {ks(nx, K)} ({ks(ox, ok)}) | {name if q else 'none'}{' as ' + RENAMED[v] if q and v in RENAMED else ''} |")
    print(f"<!-- {prog}: spread of the rounds, largest {max(max(x) / min(x) - 1 for x in nt.values()):.3f} -->")
