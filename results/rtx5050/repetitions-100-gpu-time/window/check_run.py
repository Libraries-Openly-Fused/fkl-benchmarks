#!/usr/bin/env python3
"""check_run.py <program> <folder of the run> <gpu 4090|5050> <fkl-benchmarks commit> <FKL commit>: is this GPU-time run complete? Prints one line, exit 1 if not. From the check of the official windows (2026-12-27), for the files
of a start with E16_GPU_TIME. Every CSV: no INCOMPLETE line, no nan field, and where a header names a commit, the given one without -dirty. <program>.csv: its header says GPU TIME, the version of CUPTI and the concurrent way; as
many rows and timed rows as the official record; a timed row has 20 blocks, at least one GPU operation per call, and no time of a single call or of the start of a call; no row says NO GPU TIME.
<program>_gpu_repetitions.csv: a series of 20 for each timed row that holds its smallest and largest time and its calls_per_block. No <program>_repetitions.csv and no <program>_start_repetitions.csv."""
import csv, glob, math, os, re, sys
prog, d, gpu, MAIN, FKL = sys.argv[1:6]; bad = []; N = 20; WAY = 'GPU TIME (CUPTI 130401, concurrent)'
ATT = {('4090', 'fkl'): ('e16_attention', 140, 140), ('4090', 'cudnn'): ('e16_cudnn', 120, 120), ('4090', 'cutlass'): ('e16_cutlass', 60, 60), ('4090', 'fp8'): ('e16_fp8', 61, 60), ('4090', 'fi'): ('e16_flashinfer', 80, 80),
       ('4090', 'py'): ('e16_baselines', 80, 80), ('5050', 'fp8'): ('e16_fp8', 61, 60), ('5050', 'fp8cutlass'): ('e16_fp8_cutlass', 21, 20), ('5050', 'fp8py'): ('e16_fp8_baselines', 83, 80),
       ('5050', 'prims'): ('e16_flashinfer_prims', 84, 80)}
def rd(p): return list(csv.DictReader(l for l in open(p) if not l.startswith('#')))
def positive(v):
    try: return math.isfinite(float(v)) and float(v) > 0
    except (TypeError, ValueError): return False
for p in glob.glob(d + '/*.csv'):
    t = open(p).read()
    if os.path.basename(p) == 'gpu-at-end.csv': continue
    if not t.endswith('\n') or '# INCOMPLETE' in t: bad.append(f'{os.path.basename(p)} is not complete')
    if any(re.search(r'(^|,)\s*[+-]?nan\s*(,|$)', l, re.I) for l in t.split('\n') if not l.startswith('#')): bad.append(f'nan in {os.path.basename(p)}')
    for l in t.split('\n'):
        if not l.startswith('#'): break
        m = re.match(r'# (repo: fkl-benchmarks|fkl:) ?(\S+)', l)
        if m and m.group(2) != (MAIN if 'repo' in m.group(1) else FKL): bad.append(f'{os.path.basename(p)}: {l.strip()}')
values = again = late = overlap = 0
if (gpu, prog) not in ATT: bad.append(f'unknown program {prog} on {gpu}')
else:
    name, rows, timed = ATT[gpu, prog]; p = f'{d}/{name}.csv'
    for x in ('_repetitions.csv', '_start_repetitions.csv'):
        if os.path.exists(f'{d}/{name}{x}'): bad.append(f'{name}{x} is there: this was not a start for the GPU time')
    if not os.path.exists(p): bad.append(f'no {name}.csv')
    elif not os.path.exists(f'{d}/{name}_gpu_repetitions.csv'): bad.append(f'no {name}_gpu_repetitions.csv')
    else:
        if WAY not in ''.join(l for l in open(p) if l.startswith('#')): bad.append(f'{name}.csv: its header does not say {WAY}')
        r = rd(p); t = [x for x in r if positive(x['time_ms_median'])]; none = [x for x in r if 'NO GPU TIME' in x['note']]
        if none: bad.append(f'{len(none)} rows without a GPU time: ' + ', '.join(f"{x['variant']} D {x['d']} S {x['seq']} causal {x['causal']}" for x in none[:3]))
        if (len(r), len(t)) != (rows, timed): bad.append(f'{name}.csv: rows, timed {len(r)} {len(t)}, wanted {rows} {timed}')
        again, late, overlap = (sum(w in x['note'] for x in t) for w in ('GPU time from attempt', 'the last records came with flush', 'the GPU operations overlap'))
        s = {}
        for x in rd(f'{d}/{name}_gpu_repetitions.csv'):
            if x['experiment'] != 'attention-gpu' or x['pair'] or not positive(x['time_ms']) or not x['calls'].isdigit() or int(x['calls']) < 1: bad.append(f'{name}_gpu_repetitions.csv: {list(x.values())}'); break
            s.setdefault((x['point'], x['version']), []).append((int(x['repetition']), float(x['time_ms']), x['calls']))
        near = lambda text, a: abs(float(text) - a) <= max(6e-9 * a, 0.5000001 * 10.0 ** -len(text.partition('.')[2]) if 'e' not in text else 0)
        for x in t:
            k = (f"d{x['d']}_c{ {'0': 0, '1': 1, 'false': 0, 'true': 1}[x['causal'].lower()] }_s{x['seq']}", x['variant']); v = s.pop(k, [])
            if [i for i, _, _ in v] != list(range(N)) or not near(x['time_ms_min'], min(a for _, a, _ in v)) or not near(x['time_ms_max'], max(a for _, a, _ in v)) or {c for _, _, c in v} != {x['calls_per_block']}:
                bad.append(f'{name}: the repetitions of {k} do not fit its row')
            if x['blocks'] != str(N) or not x['kernels'].isdigit() or int(x['kernels']) < 1 or x['single_ms_median'] or x['start_us_per_call']: bad.append(f'{name}: {k} is not a row of a GPU-time start')
        if s: bad.append(f'{name}: series without a row {list(s)[:3]}')
        values = len(t) * N
print(f'complete: {values} values; rows measured again {again}, with late records {late}, with overlap {overlap}' if not bad else 'NOT COMPLETE: ' + '; '.join(bad[:6]))
sys.exit(bool(bad))
