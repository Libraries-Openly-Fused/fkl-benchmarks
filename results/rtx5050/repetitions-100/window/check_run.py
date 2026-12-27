#!/usr/bin/env python3
"""check_run.py <program> <folder of the run> <gpu 4090|5050> <mode pairs|both> <fkl-benchmarks commit> <FKL commit>: is this run complete? Prints one line, exit 1 if not.
Every CSV of the run: no INCOMPLETE line, no nan field, and where a header names a commit, the given one without -dirty. <program>_repetitions.csv: the expected points and rows, repetitions 0-19 of each in
order, finite positive times, the two rows of a pair strictly in turn. Attention: as many rows and timed rows as the official record, and a series of 20 for each timed row that holds its smallest and largest
time and its calls_per_block. E9: the outputs of M1 and R1 identical. E4: ok_own = 1 in every row. Mode both: E4, E19 and E20 also time every row alone."""
import csv, glob, itertools, math, os, re, sys
prog, d, gpu, mode, MAIN, FKL = sys.argv[1:7]; bad = []; N = 20
CROPS = [str(n) for n in range(10, 151, 10)]
PAIRS = {'e4': ('e4_preprocessing', 'pipeline', CROPS, ['opencv_percrop|cvgs_fused_once', 'hand_roi_once|fkl_fused_once']),
         'npp': ('benchmark_npp_batchresize_x_split3D', 'npp', CROPS, ['npp|fastnpp', 'npp|fastnpp_every_call']),
         'e20': ('e20_reductions', 'reduction', ['1'] + CROPS, ['opencv_cuda|fkl', 'npp|fkl_half_pixel', 'thrust|fkl']),
         'e9': ('e9_cross_library', 'crosslib', ['50'], ['R1|M1']),
         'cpp': ('e21_cross_library', 'table3', ['150'], ['fkl', 'fkl_half_pixel', 'hand_cuda', 'thrust_per_crop', 'thrust_batch', 'thrust_batch_table', 'opencv_percrop', 'npp']),
         'torch': ('e21_torch', 'table3', ['150'], ['torch_slices', 'torch_gather', 'compile_slices', 'compile_gather']),
         'jax': ('e21_jax', 'table3', ['150'], ['jax']), 'tvm': ('e21_tvm', 'table3', ['150'], ['tvm']), 'triton': ('e21_triton', 'table3', ['150'], ['triton']), 'halide': ('e21_halide', 'table3', ['150'], ['halide'])}
E19 = ('e19_crop_sweep', 'stencil', None, ['opencv_cuda|fkl_batch', 'npp|fkl_batch'])
ATT = {('4090', 'fkl'): ('e16_attention', 140, 140), ('4090', 'cudnn'): ('e16_cudnn', 120, 120), ('4090', 'cutlass'): ('e16_cutlass', 60, 60), ('4090', 'fp8'): ('e16_fp8', 61, 60), ('4090', 'fi'): ('e16_flashinfer', 80, 80),
       ('4090', 'py'): ('e16_baselines', 80, 80), ('5050', 'fp8'): ('e16_fp8', 61, 60), ('5050', 'fp8cutlass'): ('e16_fp8_cutlass', 21, 20), ('5050', 'fp8py'): ('e16_fp8_baselines', 83, 80),
       ('5050', 'prims'): ('e16_flashinfer_prims', 84, 80)}
def rd(p): return list(csv.DictReader(l for l in open(p) if not l.startswith('#')))
def positive(v):
    try: return math.isfinite(float(v)) and float(v) > 0
    except (TypeError, ValueError): return False
def commits(p):
    for l in open(p):
        if not l.startswith('#'): break
        m = re.match(r'# (repo: fkl-benchmarks|fkl:) ?(\S+)', l)
        if m and m.group(2) != (MAIN if 'repo' in m.group(1) else FKL): bad.append(f'{os.path.basename(p)}: {l.strip()}')
def general(folder):
    files = glob.glob(folder + '/*.csv')
    if not files: bad.append(f'no CSV in {folder}')
    for p in files:
        t = open(p).read()
        if not t.endswith('\n') or '# INCOMPLETE' in t: bad.append(f'{os.path.basename(p)} is not complete')
        if any(re.search(r'(^|,)\s*[+-]?nan\s*(,|$)', l, re.I) for l in t.split('\n') if not l.startswith('#')): bad.append(f'nan in {os.path.basename(p)}')
        commits(p)
def series(p, experiment):
    if not os.path.exists(p): bad.append(f'no {os.path.basename(p)}'); return []
    r = rd(p)
    for x in r:
        if x['experiment'] != experiment or not positive(x['time_ms']) or not x['calls'].isdigit() or int(x['calls']) < 1: bad.append(f'{os.path.basename(p)}: {list(x.values())}'); break
    return r
def expected(folder, name, experiment, points, what):
    r = series(f'{folder}/{name}_repetitions.csv', experiment)
    want = {(p, w if '|' in w else '', v, str(i)) for p in points for w in what for i in range(N) for v in w.split('|')}
    got = [(x['point'], x['pair'], x['version'], x['repetition']) for x in r]
    if len(got) != len(want) or set(got) != want: bad.append(f'{name}_repetitions.csv: {len(got)} values, wanted {len(want)}, missing {len(want - set(got))}')
    for (p, pair), g in itertools.groupby(r, key=lambda x: (x['point'], x['pair'])):
        s = [(x['version'], int(x['repetition'])) for x in g]
        if pair and s != [(v, i) for i in range(N) for v in pair.split('|')]: bad.append(f'{name} {p} {pair}: not in turn')
    return len(got)
def attention(folder, name, rows, timed):
    p = f'{folder}/{name}.csv'
    if not os.path.exists(p): bad.append(f'no {name}.csv'); return 0
    r = rd(p); t = [x for x in r if positive(x['time_ms_median'])]
    if (len(r), len(t)) != (rows, timed): bad.append(f'{name}.csv: rows, timed {len(r)} {len(t)}, wanted {rows} {timed}')
    s = {}
    for x in series(f'{folder}/{name}_repetitions.csv', 'attention'):
        if x['pair']: bad.append(f'{name}: a pair in the attention'); break
        s.setdefault((x['point'], x['version']), []).append((int(x['repetition']), float(x['time_ms']), x['calls']))
    near = lambda text, a: abs(float(text) - a) <= max(6e-9 * a, 0.5000001 * 10.0 ** -len(text.partition('.')[2]) if 'e' not in text else 0)
    for x in t:
        k = (f"d{x['d']}_c{ {'0': 0, '1': 1, 'false': 0, 'true': 1}[x['causal'].lower()] }_s{x['seq']}", x['variant']); v = s.pop(k, [])
        if [i for i, _, _ in v] != list(range(N)) or not near(x['time_ms_min'], min(a for _, a, _ in v)) or not near(x['time_ms_max'], max(a for _, a, _ in v)) or {c for _, _, c in v} != {x['calls_per_block']}:
            bad.append(f'{name}: the repetitions of {k} do not fit its row')
    if s: bad.append(f'{name}: series without a row {list(s)[:3]}')
    return len(t) * N
def alone(folder, name, rows):   # the rows timed alone: only in mode both
    p = f'{folder}/{name}.csv'; n = len(rd(p)) if os.path.exists(p) else 0
    if n != (rows if mode == 'both' else 0): bad.append(f'{name}.csv: {n} rows')
if prog == 'e19':
    n = 0
    for c in ['1'] + CROPS:
        f = f'{d}/N{int(c):03d}'; general(f); n += expected(f, E19[0], E19[1], [c], E19[3]); alone(f, 'e19_batched_box', 8)
elif (gpu, prog) in ATT: general(d); n = attention(d, *ATT[gpu, prog])
elif prog in PAIRS:
    general(d); n = expected(d, *PAIRS[prog])
    if prog == 'e4':
        alone(d, 'e4_preprocessing', 225); a = rd(f'{d}/e4_preprocessing_agreement.csv') if os.path.exists(f'{d}/e4_preprocessing_agreement.csv') else []
        if len(a) != 225 or any(x['ok_own'] != '1' for x in a): bad.append(f'e4_preprocessing_agreement.csv: {len(a)} rows, ok_own = 1 in {sum(x["ok_own"] == "1" for x in a)}')
    if prog == 'e20': alone(d, 'e20_reductions', 160)
    if prog == 'e9':
        a = {(x['seed'], x['comparison']): x['identical'] for x in rd(f'{d}/e9_agreement.csv')} if os.path.exists(f'{d}/e9_agreement.csv') else {}
        if any(a.get((s, 'M1_vs_R1')) != '1' for s in '012'): bad.append('e9: M1 and R1 are not identical')
else: bad.append(f'unknown program {prog} on {gpu}'); n = 0
print(f'complete: {n} values' if not bad else 'NOT COMPLETE: ' + '; '.join(bad[:6]))
sys.exit(bool(bad))
