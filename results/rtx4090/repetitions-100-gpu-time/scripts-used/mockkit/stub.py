#!/usr/bin/env python3
"""stub.py <program name> [arguments]: writes the files that a real program of the window writes, in the current folder, without a GPU. The scenario (one key=value per line) is in <mock>/scenario."""
import csv, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); prog, args = sys.argv[1], sys.argv[2:]
sc = dict(l.strip().split('=', 1) for l in open(HERE + '/scenario') if '=' in l)
script = next((os.path.basename(x) for x in args if x.endswith('.py')), '')
if script: prog = script[:-3]
H = f"# experiment: GPU TIME (CUPTI 130401, {'serial' if sc.get('serial') else 'concurrent'}): mock\n# repo: fkl-benchmarks {sc['MAIN']}\n# fkl: {sc['FKL']}\n# gpu: mock\n"
N = 20
run = os.path.basename(os.getcwd())
assert os.environ['E16_GPU_TIME'].endswith('/libe16_gpu_time.so') and os.path.exists(os.environ['E16_GPU_TIME']) and 'E16_GPU_TIME_MODE' not in os.environ
hit = lambda key: sc.get(key) in (prog, f'{prog}:{run}')
if hit('fail'): print('mock failure', file=sys.stderr); sys.exit(1)
if hit('foreign'): open(HERE + '/flag-foreign', 'w').close(); time.sleep(4)
if hit('rdp'): open(HERE + '/flag-rdp', 'w').close(); time.sleep(4)
if hit('killsampler'):
    import signal; os.kill(int(open(HERE + '/sampler.pid').read()), signal.SIGTERM); time.sleep(0.3)
def write(name, columns, rows):
    lines = [','.join(map(str, r)) for r in rows]
    if hit('short') and name.endswith('_repetitions.csv'): lines = lines[:-1]
    if hit('nan'): lines[0] = lines[0].rsplit(',', 1)[0] + ',nan'
    h = H.replace(sc['MAIN'], sc['MAIN'] + '-dirty') if hit('dirty') else H
    open(name, 'w').write(h + columns + '\n' + '\n'.join(lines) + '\n' + ('# INCOMPLETE: mock\n' if hit('incomplete') else ''))
def attention(name, record):
    lines = [l for l in open(record) if not l.startswith('#')]; r = list(csv.reader(lines)); c = {n: i for i, n in enumerate(r[0])}; keep, s = [], []
    for x in r[1:]:
        if x[c['variant']] == 'simt_raw': continue
        keep.append(x); x[c['single_ms_median']] = ''; x.append('')
        try: lo, hi = float(x[c['time_ms_min']]), float(x[c['time_ms_max']])
        except ValueError: continue
        if lo <= 0: continue
        if hit('none') and not s: x[c['time_ms_median']] = x[c['time_ms_min']] = x[c['time_ms_max']] = ''; x[c['blocks']] = '0'; x[c['note']] = 'NO GPU TIME in 3 attempts (mock)'; hit_none = True; s.append(None); continue
        if hit('again') and len(s) == 0: x[c['note']] = 'GPU time from attempt 2 (attempt 1: mock)'
        x[c['blocks']] = str(N)
        for i in range(N): s.append(('attention-gpu', f"d{x[c['d']]}_c{ {'0': 0, '1': 1, 'false': 0, 'true': 1}[x[c['causal']].lower()] }_s{x[c['seq']]}", '', x[c['variant']], i, [lo, hi][i % 2] if i < 2 else (lo + hi) / 2, x[c['calls_per_block']]))
    with open(name + '.csv', 'w', newline='') as f: f.write(H); w = csv.writer(f, lineterminator='\n'); w.writerow(r[0] + ['start_us_per_call']); w.writerows(keep)
    write(name + ('_repetitions.csv' if hit('whole') else '_gpu_repetitions.csv'), 'experiment,point,pair,version,repetition,time_ms,calls', [x for x in s if x])
R = '/home/oscar/tfkl-bench/scratch/blackwell/official-4090/'; T4, T5 = R + 'run-cd1780de/window/timed/', R + 'run5050fp8-d3eee6a9/window/timed/'
big = sc['CARD'] == '4090'
if prog == 'e16_attention_cu': assert os.environ['E16_VARIANTS'] == 'mma_raw,mma_int8kv,mma_fp8kv,mma_epilogue'; attention('e16_attention', T4 + 'e16-attention/run1/e16_attention.csv')
elif prog == 'e16_cudnn_cu': attention('e16_cudnn', T4 + 'e16-cudnn/run1/e16_cudnn.csv')
elif prog == 'e16_cutlass_cu': attention('e16_cutlass', T4 + 'e16-cutlass/run1/e16_cutlass.csv')
elif prog == 'e16_fp8_cu': attention('e16_fp8', (T4 if big else T5) + 'e16-fp8/run1/e16_fp8.csv')
elif prog == 'e16_fp8_cutlass_cu': attention('e16_fp8_cutlass', T5 + 'e16-fp8-cutlass/run1/e16_fp8_cutlass.csv')
elif prog == 'e16_baselines': attention('e16_baselines', T4 + 'e16-baselines/run1/e16_baselines.csv')
elif prog == 'e16_flashinfer': attention('e16_flashinfer', T4 + 'e16-flashinfer/run1/e16_flashinfer.csv')
elif prog == 'e16_fp8_baselines': assert os.path.exists(args[args.index('--plan-choices') + 1]); attention('e16_fp8_baselines', T5 + 'e16-fp8-baselines/run1/e16_fp8_baselines.csv')
elif prog == 'e16_flashinfer_prims': attention('e16_flashinfer_prims', T5 + 'e16-flashinfer-prims/run1/e16_flashinfer_prims.csv')
else: sys.exit('unknown program ' + prog)
