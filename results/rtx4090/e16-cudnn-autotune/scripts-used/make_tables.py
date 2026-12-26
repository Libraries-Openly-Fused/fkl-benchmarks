#!/usr/bin/env python3
"""The tables of results/rtx4090/e16-cudnn-autotune: make_tables.py <rows.csv> <the record e16-compose> <output folder>
Writes cases.md (one table per printed case), errors.md, old-new.csv and old-new.md. Every number is read from CSV files; nothing is typed in."""
import collections, csv, statistics as st, sys
ROWS, OLD, OUT = sys.argv[1:4]
CFG = [(d, c, s) for d in (64, 128) for c in (0, 1) for s in (512, 1024, 2048, 4096, 8192)]
CASES = [('Attention alone (bf16)', 'mma_raw', 'cudnn_sdpa'), ('Attention, then o * a + b (affine step)', 'mma_epilogue_fused', 'cudnn_epilogue'),
         ('K and V stored in FP8 (e4m3), converted to bf16', 'mma_fp8kv_fused', 'cudnn_fp8dequant')]
def read(p): return list(csv.DictReader((l for l in open(p) if not l.startswith('#')), skipinitialspace=True))
new = {(x['variant'], int(x['d']), int(x['causal']), int(x['seq'])): x for x in read(ROWS)}
ms = lambda v, c: float(new[(v,) + c]['whole_ms']); us = lambda v, c: float(new[(v,) + c]['kernel_us']); sp = lambda v, c: float(new[(v,) + c]['whole_spread_pct'])
yes = lambda c: 'yes' if c else 'no'
o = open(OUT + '/cases.md', 'w')
o.write('### Summary: time of cuDNN / time of FKL (above 1: FKL is faster)\n\nRange over the 20 configurations; in brackets, the number of configurations in which cuDNN is faster than FKL.\n\n'
        '| case | whole call, own choice | whole call, after autotune() | kernels only, own choice | kernels only, after autotune() |\n|---|---|---|---|---|\n')
for title, f, l in CASES:
    cells = []
    for t in (ms, us):
        for v in (l, l + '_autotune'):
            q = [t(v, c) / t(f, c) for c in CFG]; cells.append(f'{min(q):.3f} to {max(q):.3f} ({sum(x < 1 for x in q)})')
    o.write(f'| {title} | ' + ' | '.join(cells) + ' |\n')
for title, f, l in CASES:
    a = l + '_autotune'
    o.write(f'\n### {title}\n\nFKL `{f}`, cuDNN `{l}` (own choice) and `{a}`. Whole call in microseconds: the median over the three rounds of each round\'s median, with the spread over the rounds in % '
            '(largest / smallest - 1). Kernels only: from the nsys run.\n\n'
            '| D | causal | S | FKL | own choice | autotune() | own / FKL | autotune() / FKL | kernels only: FKL | own choice | autotune() | own / FKL | autotune() / FKL |\n' + '|---' * 13 + '|\n')
    for c in CFG:
        w = [f'{ms(v, c) * 1000:.1f} ({sp(v, c):.1f} %)' for v in (f, l, a)]; k = [f'{us(v, c):.1f}' for v in (f, l, a)]
        o.write(f'| {c[0]} | {yes(c[1])} | {c[2]} | ' + ' | '.join(w) + f' | {ms(l, c) / ms(f, c):.3f} | {ms(a, c) / ms(f, c):.3f} | ' + ' | '.join(k) + f' | {us(l, c) / us(f, c):.3f} | {us(a, c) / us(f, c):.3f} |\n')
o.close()
# errors: every row of the window
variants = list(dict.fromkeys(k[0] for k in new)); e = open(OUT + '/errors.md', 'w')
e.write('| row | program | largest absolute error, over the 20 configurations | mean absolute error, largest over the configurations | configurations |\n|---|---|---|---|---|\n')
for v in variants:
    x = [new[(v,) + c] for c in CFG if (v,) + c in new]
    e.write(f"| `{v}` | {x[0]['program']} | {min(float(y['max_abs_err']) for y in x):.3g} to {max(float(y['max_abs_err']) for y in x):.3g} | {max(float(y['mean_abs_err']) for y in x):.3g} | {len(x)} |\n")
e.write('\nPer configuration, largest absolute error (the columns are FKL / cuDNN\'s own choice / after autotune()):\n\n| D | causal | S | ' + ' | '.join(t for t, _, _ in CASES) + ' |\n' + '|---' * 6 + '|\n')
for c in CFG:
    e.write(f'| {c[0]} | {yes(c[1])} | {c[2]} | ' + ' | '.join(' / '.join(f"{float(new[(v,) + c]['max_abs_err']):.3g}" for v in (f, l, l + '_autotune')) for _, f, l in CASES) + ' |\n')
e.close()
# old and new: the timed rounds of the printed record and of this window
def old(program, name, v):
    r = collections.defaultdict(list)
    for i in (1, 2, 3):
        for x in read(f'{OLD}/window/timed/{program}/run{i}/{name}'):
            if x['variant'] == v: r[int(x['d']), int(x['causal']), int(x['seq'])].append(float(x['time_ms_median']))
    return r
w = csv.writer(open(OUT + '/old-new.csv', 'w', newline='')); w.writerow(['row', 'd', 'causal', 'seq', 'old_ms', 'old_spread_pct', 'new_ms', 'new_spread_pct', 'change_pct', 'flag_above_3_pct'])
m = open(OUT + '/old-new.md', 'w'); m.write('| row | change, smallest to largest | median change | above 3 % | larger than both spreads |\n|---|---|---|---|---|\n'); flagged = []
for program, name, vs in (('e16-attention', 'e16_attention.csv', [f for _, f, _ in CASES]), ('e16-cudnn', 'e16_cudnn.csv', [l for _, _, l in CASES])):
    for v in vs:
        r = old(program, name, v); ch = []
        for c in CFG:
            assert len(r[c]) == 3, (v, c, r[c])
            a, b = st.median(r[c]), ms(v, c); sa = (max(r[c]) / min(r[c]) - 1) * 100; d = (b / a - 1) * 100; ch.append((d, max(sa, sp(v, c)), c, a, b, sa))
            w.writerow([v, *c, f'{a:.6f}', f'{sa:.2f}', f'{b:.6f}', f"{sp(v, c):.2f}", f'{d:.2f}', 'FLAG' if abs(d) > 3 else ''])
            if abs(d) > 3: flagged.append((v, c, a, sa, b, sp(v, c), d))
        m.write(f'| `{v}` | {min(x[0] for x in ch):+.2f} % to {max(x[0] for x in ch):+.2f} % | {st.median(x[0] for x in ch):+.2f} % | {sum(abs(x[0]) > 3 for x in ch)} of 20 | {sum(abs(x[0]) > x[1] for x in ch)} of 20 |\n')
if flagged:
    m.write('\nThe flagged configurations (more than 3 %):\n\n| row | D | causal | S | old, us | spread | new, us | spread | change |\n' + '|---' * 9 + '|\n')
    for v, c, a, sa, b, sb, d in flagged: m.write(f'| `{v}` | {c[0]} | {yes(c[1])} | {c[2]} | {a * 1000:.1f} | {sa:.1f} % | {b * 1000:.1f} | {sb:.1f} % | {d:+.1f} % |\n')
m.close(); print('flagged', len(flagged))
