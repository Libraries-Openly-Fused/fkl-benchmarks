#!/usr/bin/env python3
"""stub.py <program name> [arguments]: writes the files that a real program of the window writes, in the current folder, without a GPU. The scenario (one key=value per line) is in <mock>/scenario."""
import csv, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); prog, args = sys.argv[1], sys.argv[2:]
sc = dict(l.strip().split('=', 1) for l in open(HERE + '/scenario') if '=' in l)
script = next((os.path.basename(x) for x in args if x.endswith('.py')), '')
if script: prog = script[:-3]
H = f"# experiment: mock\n# repo: fkl-benchmarks {sc['MAIN']}\n# fkl: {sc['FKL']}\n# gpu: mock\n"
CROPS = [str(n) for n in range(10, 151, 10)]; N = 20
run = os.path.basename(os.getcwd()) if prog != 'e19_crop_sweep_cu' else os.path.basename(os.path.dirname(os.getcwd()))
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
def reps(name, experiment, points, what):
    rows = []
    for p in points:
        for w in what:
            for i in range(N):
                for v in w.split('|'): rows.append((experiment, p, w if '|' in w else '', v, i, 0.0123456789012345 + i * 1e-5, 1))
    if hit('order'): rows[0], rows[1] = rows[1], rows[0]
    write(name + '_repetitions.csv', 'experiment,point,pair,version,repetition,time_ms,calls', rows)
def attention(name, record):
    lines = [l for l in open(record) if not l.startswith('#')]; r = list(csv.reader(lines)); c = {n: i for i, n in enumerate(r[0])}; keep, s = [], []
    for x in r[1:]:
        if x[c['variant']] == 'simt_raw': continue
        keep.append(x)
        try: lo, hi = float(x[c['time_ms_min']]), float(x[c['time_ms_max']])
        except ValueError: continue
        if lo <= 0: continue
        for i in range(N): s.append(('attention', f"d{x[c['d']]}_c{ {'0': 0, '1': 1, 'false': 0, 'true': 1}[x[c['causal']].lower()] }_s{x[c['seq']]}", '', x[c['variant']], i, [lo, hi][i % 2] if i < 2 else (lo + hi) / 2, x[c['calls_per_block']]))
    with open(name + '.csv', 'w', newline='') as f: f.write(H); w = csv.writer(f, lineterminator='\n'); w.writerow(r[0]); w.writerows(keep)
    write(name + '_repetitions.csv', 'experiment,point,pair,version,repetition,time_ms,calls', s)
R = '/home/oscar/tfkl-bench/scratch/blackwell/official-4090/'; T4, T5 = R + 'run-cd1780de/window/timed/', R + 'run5050fp8-d3eee6a9/window/timed/'
both = lambda v: os.environ.get(v) == '0'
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
elif prog == 'e4_preprocessing_cu':
    assert os.environ['E4_BATCHES_ONLY'] == ','.join(CROPS) and os.environ['E4_EXPERIMENTS'] == 'E4a'
    reps('e4_preprocessing', 'pipeline', CROPS, ['opencv_percrop|cvgs_fused_once', 'hand_roi_once|fkl_fused_once'])
    write('e4_preprocessing_agreement.csv', 'experiment,batch,version,ok_own', [('E4a', c, f'v{k}', 0 if hit('notok') and k == 3 else 1) for c in CROPS for k in range(15)])
    write('e4_preprocessing.csv', 'experiment,batch,version,gpu_mean_ms', [('E4a', c, f'v{k}', 1.5) for c in CROPS for k in range(15)] if both('E4_PAIRS_ONLY') else []) if both('E4_PAIRS_ONLY') else open('e4_preprocessing.csv', 'w').write(H + 'experiment,batch,version,gpu_mean_ms\n')
elif prog == 'benchmark_npp_batchresize_x_split3D_cu': reps('benchmark_npp_batchresize_x_split3D', 'npp', CROPS, ['npp|fastnpp_every_call', 'npp|fastnpp'])
elif prog == 'e19_crop_sweep_cu':
    reps('e19_crop_sweep', 'stencil', [os.environ['E19_CROPS']], ['opencv_cuda|fkl_batch', 'npp|fkl_batch'])
    if both('E19_PAIRS_ONLY'): write('e19_batched_box.csv', 'crops,version', [(1, k) for k in range(8)])
elif prog == 'e20_reductions_cu':
    reps('e20_reductions', 'reduction', os.environ['E20_CROPS'].split(','), ['opencv_cuda|fkl', 'npp|fkl_half_pixel', 'thrust|fkl'])
    if both('E20_PAIRS_ONLY'): write('e20_reductions.csv', 'crops,version', [(1, k) for k in range(160)])
elif prog == 'e9_cross_library_cu':
    assert os.environ['E9_SEEDS'] == '3'; reps('e9_cross_library', 'crosslib', ['50'], ['R1|M1']); write('e9_agreement.csv', 'seed,comparison,n,identical', [(s, 'M1_vs_R1', 5, 0 if hit('notok') else 1) for s in range(3)])
else:
    V = {'e21_cross_library_cu': ('e21_cross_library', ['fkl', 'fkl_half_pixel', 'hand_cuda', 'thrust_per_crop', 'thrust_batch', 'thrust_batch_table', 'opencv_percrop', 'npp']), 'e21_halide_cpp': ('e21_halide', ['halide']),
         'e21_torch': ('e21_torch', ['torch_slices', 'torch_gather', 'compile_slices', 'compile_gather']), 'e21_jax': ('e21_jax', ['jax']), 'e21_tvm': ('e21_tvm', ['tvm']), 'e21_triton': ('e21_triton', ['triton'])}[prog]
    assert os.environ['E21_CROPS'] == '150' and os.environ['E21_FRAME'] and os.environ['E21_FRAME_SHA256'] and os.path.isdir(os.environ['CUDA_CACHE_PATH']); reps(V[0], 'table3', ['150'], V[1])
