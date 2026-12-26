"""make_tables.py <4090 | 5050 | 5050fp8> <window folder> <analysis folder> <output folder>: the tables of the record's README (tables.md) and kernels.csv, from the evaluation (tables.py: rows.csv) and the ncu exports.
CPU only. Ratios: time of the other row / time of FKL's row, so above 1 FKL is faster; median over the three rounds of each round's median"""
import collections, csv, io, os, re, statistics as st, sys
KIND, W, A, OUT = sys.argv[1:5]; GPU = 'RTX 4090' if KIND == '4090' else 'RTX 5050'
R = list(csv.DictReader(open(f'{A}/tables/rows.csv'))); T = {(r['variant'], int(r['d']), int(r['causal']), int(r['seq'])): r for r in R}; C = [(d, c, s) for d in (64, 128) for c in (0, 1) for s in (512, 1024, 2048, 4096, 8192)]
us = lambda v, c, col='whole_ms': (float(T[(v,) + c][col]) * (1000 if col == 'whole_ms' else 1)) if (v,) + c in T else None
LIB = {'mma_raw': 'FKL', 'mma_epilogue_fused': 'FKL', 'mma_fp8kv_fused': 'FKL', 'fkl_fp8': 'FKL, FP8 products', 'fkl_bf16': 'FKL, bf16', 'fkl_fp16': 'FKL, fp16', 'mma_epilogue_separate': 'FKL, separate step', 'mma_fp8kv_separate': 'FKL, separate step',
       'cudnn_sdpa': 'cuDNN, own choice', 'cudnn_sdpa_autotune': 'cuDNN, autotune()', 'cudnn_epilogue': 'cuDNN, own choice', 'cudnn_epilogue_autotune': 'cuDNN, autotune()', 'cudnn_fp8dequant': 'cuDNN, own choice', 'cudnn_fp8dequant_autotune': 'cuDNN, autotune()',
       'cutlass_fmha': 'CUTLASS', 'cutlass_epilogue': 'CUTLASS', 'cutlass_fp8dequant': 'CUTLASS', 'cutlass_fp8in': 'CUTLASS after a conversion', 'flashinfer': 'FlashInfer', 'flashinfer_epilogue_fused': 'FlashInfer', 'flashinfer_fp8kv': 'FlashInfer', 'flashinfer_fp16': 'FlashInfer',
       'flash': 'PyTorch, FlashAttention', 'cudnn': 'PyTorch, cuDNN', 'flash_attn': 'flash-attn', 'triton': 'Triton', 'cudnn_python': 'cuDNN from Python, own choice', 'cudnn_python+': 'cuDNN from Python, fastest plan', 'flash_attn4': 'flash-attention 4, own choice', 'flash_attn4+': 'flash-attention 4, fastest tile',
       'cudnn_fp8_python': "cuDNN's FP8 engine, own choice", 'cudnn_fp8_python+': "cuDNN's FP8 engine, fastest plan", 'flashattn4_fp8in': 'flash-attention 4 after an eager conversion', 'flashattn4_fp8in_compiled': 'flash-attention 4 after a compiled conversion', 'flashattn4_fp8in_compiled+': 'the same, fastest tile',
       'flashinfer_prims_fp8': "FlashInfer's FP8 back-end, own tile", 'flashinfer_prims_fp8+': "FlashInfer's FP8 back-end, fastest tile"}
def t(v, c, col='whole_ms'):   # a name with + is the faster one of the row and its other plans, tiles or *_alt row
    if not v.endswith('+'): return us(v, c, col)
    b = v[:-1]; x = [(us(w, c), us(w, c, col)) for w in {r['variant'] for r in R} if w in (b, b + '_alt') or w.startswith(b + '@')]; x = [y for y in x if y[0]]; return min(x)[1] if x else None
CASES = [('Attention alone (bf16)', 'mma_raw', ['cudnn_sdpa', 'cudnn_sdpa_autotune', 'cutlass_fmha', 'flashinfer'] + (['flash', 'cudnn', 'flash_attn', 'triton'] if KIND == '4090' else ['cudnn_python', 'cudnn_python+', 'flash_attn4', 'flash_attn4+'])),
         ('Attention, then o * a + b (affine step)', 'mma_epilogue_fused', ['mma_epilogue_separate', 'cudnn_epilogue', 'cudnn_epilogue_autotune', 'cutlass_epilogue', 'flashinfer_epilogue_fused']),
         ('K and V stored in FP8, converted to bf16', 'mma_fp8kv_fused', ['mma_fp8kv_separate', 'cudnn_fp8dequant', 'cudnn_fp8dequant_autotune', 'cutlass_fp8dequant', 'flashinfer_fp8kv'])]
FP8 = [('Q, K and V in FP8', 'fkl_fp8', ['cudnn_fp8_python', 'cudnn_fp8_python+'] + (['flashinfer_prims_fp8', 'flashinfer_prims_fp8+'] if KIND == '5050fp8' else []) + ['flashattn4_fp8in_compiled', 'flashattn4_fp8in_compiled+', 'cutlass_fp8in'])]
FORMATS = [('The formats of the products in FKL', 'fkl_bf16', ['fkl_fp16', 'fkl_fp8'])]
cases = CASES + FORMATS if KIND == '4090' else CASES if KIND == '5050' else FP8 + FORMATS
o = [f'## Summary: time of the other row / time of FKL (above 1: FKL is faster), {GPU}', '', 'Whole call and kernels only; smallest / median / largest over the 20 configurations, and the number of configurations in which FKL is faster.', '',
     '| case | row | whole call | FKL faster | kernels only | FKL faster |', '|---|---|---|---|---|---|']
for name, f, V in cases:
    for v in V:
        w = [t(v, c) / t(f, c) for c in C]; k = [t(v, c, 'kernel_us') / t(f, c, 'kernel_us') for c in C]; q = lambda x: f'{min(x):.3f} / {st.median(x):.3f} / {max(x):.3f}'
        o.append(f'| {name} | {LIB[v]} (`{v}`) | {q(w)} | {sum(x > 1 for x in w)} of 20 | {q(k)} | {sum(x > 1 for x in k)} of 20 |')
for name, f, V in cases:
    if f == 'fkl_bf16': continue
    L = [v for v in V if not v.startswith('mma_')]; q = [min(t(v, c) for v in L) / t(f, c) for c in C]; w = [min(L, key=lambda v: t(v, c)) for c in C]; lost = collections.Counter(LIB[v].split(',')[0] for v, x in zip(w, q) if x < 1)
    o += ['' if name == cases[0][0] else None, f"- **{name}:** FKL is the fastest of all rows in {sum(x > 1 for x in q)} of 20 configurations" + (f"; in the others the fastest one is {', '.join(f'{a} ({n})' for a, n in lost.most_common())}, and it takes at least {min(q):.3f} of FKL's time." if lost else '.')]
o = [x for x in o if x is not None]
o += ['', 'A name with `+` is not a row of the CSV files: it is the faster one, in each configuration, of the package\'s own choice and its other plan or tile (rows `*_alt`' + (', `@q..kv..`' if KIND == '5050fp8' else '') + ').' if any(v.endswith('+') for _, _, V in cases for v in V) else '', '', '## Per configuration', '']
for name, f, V in cases:
    V = [v for v in V if not v.endswith('+')]; cols = [f] + V
    o += [f'### {name}', '', 'Whole call in microseconds: the median over the three rounds of each round\'s median, in brackets the spread over the rounds in % (largest / smallest - 1). In the second line of each configuration: kernels only, from the Nsight Systems run.', '',
          '| D | mask | S | | ' + ' | '.join(f'{LIB[v]}' for v in cols) + ' |', '|---|---|---|---|' + '---|' * len(cols)]
    for c in C:
        o.append(f"| {c[0]} | {'causal' if c[1] else 'none'} | {c[2]} | call | " + ' | '.join(f"{us(v, c):.1f} ({T[(v,) + c]['whole_spread_pct']} %)" for v in cols) + ' |')
        o.append('| | | | kernels | ' + ' | '.join(f"{us(v, c, 'kernel_us'):.1f}" for v in cols) + ' |')
    o.append('')
alt = [r for r in R if r['variant'].endswith('_alt')]
if alt:
    o += ['### The other plans and tiles (`*_alt`)', '', 'Only in the configurations in which a check before the rounds found one that is faster than the package\'s own choice (`window/plan-choices*.tsv`).', '', '| row | D | mask | S | own choice, us | `*_alt`, us | ratio |', '|---|---|---|---|---|---|---|']
    for r in alt: b = us(r['variant'][:-4], (int(r['d']), int(r['causal']), int(r['seq']))); x = 1000 * float(r['whole_ms']); o.append(f"| `{r['variant']}` | {r['d']} | {'causal' if r['causal'] == '1' else 'none'} | {r['seq']} | {b:.1f} | {x:.1f} | {x / b:.3f} |")
    o.append('')
o += ['## Registers, occupancy and precision (D 64, no mask, S 512)', '', 'Nsight Compute, one untimed call per row; for a call with several kernels, the attention kernel. Kernels per call from the timed runs.', '', '| row | kernels per call | registers | achieved occupancy, % | products computed in |', '|---|---|---|---|---|']
for r in R:
    if (r['d'], r['causal'], r['seq']) == ('64', '0', '512'): o.append(f"| `{r['variant']}` | {r['kernels']} | {r['registers']} | {r['occupancy_pct']} | {r['precision']} |")
sp = [float(r['whole_spread_pct']) for r in R]; big = collections.Counter(r['variant'] for r in R if float(r['whole_spread_pct']) > 3)
o += ['', '## Spread, clocks, errors', '', f'- {len(R)} rows, each timed in three rounds. Largest spread of the rounds {max(sp):.1f} %; {sum(big.values())} rows above 3 %' + (': ' + ', '.join(f'`{v}` {n}' for v, n in big.most_common()) if big else '') + '.',
      f"- SM clock, median of the rows {st.median(float(r['sm_mhz']) for r in R):.0f} MHz (lowest row {min(float(r['sm_mhz']) for r in R):.0f}); highest temperature {max(int(r['temp_c']) for r in R)} C; {sum(r['clock_flag'] == 'yes' for r in R)} rows with a run more than 5 % below the window's median clock (`analysis/row-clock.csv`).",
      '- Error of the output against an fp32 attention of the row\'s own inputs, first and last head: `max_abs_err` and `mean_abs_err` in `analysis/rows.csv`, equal in the three rounds' + (" (Triton's alternates between values that differ by less than 1 %, as in the older records)." if KIND == '4090' else '.')]
os.makedirs(OUT, exist_ok=True); open(f'{OUT}/tables.md', 'w').write('\n'.join(o) + '\n')
# every profiled kernel, without the column that names the machine
K = ['Kernel Name', 'launch__registers_per_thread', 'launch__block_size', 'launch__grid_size', 'launch__shared_mem_per_block_dynamic', 'launch__shared_mem_per_block_static', 'sm__maximum_warps_per_active_cycle_pct', 'sm__warps_active.avg.pct_of_peak_sustained_active',
     'smsp__inst_executed.sum', 'sass__inst_executed_per_opcode_with_modifier_all', 'dram__bytes_read.sum', 'dram__bytes_write.sum']
n = 0; csv.field_size_limit(1 << 30)
with open(f'{OUT}/kernels.csv', 'w', newline='') as g:
    w = csv.writer(g); w.writerow(['run', 'order', *K])
    for p in sorted(os.listdir(f'{W}/ncu')):
        f = f'{W}/ncu/{p}/raw.csv'
        if not os.path.exists(f): raise SystemExit(f'no {f}: export it first')
        x = list(csv.reader(open(f))); h = x[0]
        for i, r in enumerate(x[2:], 1): w.writerow([p, i, *(r[h.index(k)] if k in h else '' for k in K)]); n += 1
print(KIND, len(R), 'rows,', n, 'kernels,', len(o), 'lines')
