#!/usr/bin/env python3
"""gpu_table.py <repository> <rtx4090|rtx5050> <window/timed of the whole calls> <window/timed of the GPU times> <new output folder>: the GPU times next to the whole calls of the older record, both as the mean of 100 repetitions.

  gpu-times.csv     per row and point:
                    whole_call_ms, gpu_time_ms, gpu_over_whole: the whole call (the older record), the GPU time, and their quotient. The two are of different starts: the quotient is a remark, not a result
                    gpu_time_longer      1: the measured GPU time is longer than the whole call of the other record. Alone this means nothing, because the starts are not the same
                    named_before_the_window  1: a row of NAMED below. There the whole call counts as the GPU time where it is shorter
                    look_for_the_reason  1: another row that is longer by more than 1 % and by more than the starts of either record differ among themselves
                    gpu_operations_per_call; starts_measured_again (of five); operations_overlap; and for both times the largest over the smallest mean of the five starts, minus 1, in %
                    The measured number always stays in the table
  gpu-speedups.csv  per comparison of the paper (the attention lines of scripts/repetitions_printed.csv) and point: the mean of the 100 ratios of the GPU times (the same start and repetition), made by
                    scripts/repetitions_tables.py, and next to it the mean of the 100 ratios of the whole calls
  gpu-list.csv      those lines with the experiment attention-gpu
It stops if a series does not have five starts with 20 repetitions, if a row is only in one of the two records, or if the starts do not agree on the operations per call."""
import collections, csv, glob, os, re, shutil, statistics as st, subprocess, sys
repo, gpu, old, new, out = sys.argv[1:6]; os.makedirs(out); N, S = 20, 5
# named before the measurement (2026-12-29): FKL's separate affine kernel, and PyTorch's eager conversion from e4m3; never a row with the compiled conversion. _alt: the same row with another choice of tiles.
# The reason given then, a cost of CUPTI in each of their many small blocks, was not confirmed by a test after the window: the README of the RTX 5050
NAMED = re.compile(r'^(mma_epilogue_separate|fkl_tmem_.*_epilogue_separate|(flashattn4_fp8in|flashattn_fp8in|fp8dequant_flashattn4|fp8dequant_flashattn|fp8dequant_flash)(_alt)?)$')
def rd(p): return list(csv.DictReader(l for l in open(p) if not l.startswith('#')))
def series(top, ending, experiment):
    v, where = collections.defaultdict(lambda: collections.defaultdict(list)), {}
    for p in sorted(glob.glob(f'{top}/e16-*/run[1-5]/*{ending}')):
        if ending == '_repetitions.csv' and re.search(r'_(gpu|start)_repetitions\.csv$', p): continue
        prog, run = p.split('/')[-3:-1]
        for x in rd(p):
            if x['experiment'] != experiment: sys.exit(f'{p}: experiment {x["experiment"]}')
            v[prog, x['version'], x['point']][run].append((int(x['repetition']), float(x['time_ms'])))
    for k, d in v.items():
        if len(d) != S or any([i for i, _ in l] != list(range(N)) for l in d.values()): sys.exit(f'{k}: not {S} starts with {N} repetitions')
    return v
whole, times = series(old, '_repetitions.csv', 'attention'), series(new, '_gpu_repetitions.csv', 'attention-gpu')
if whole.keys() != times.keys(): sys.exit(f'rows only in one record: {sorted(whole.keys() ^ times.keys())[:5]}')
ops, notes = collections.defaultdict(set), collections.defaultdict(list)
for p in sorted(glob.glob(f'{new}/e16-*/run[1-5]/e16_*.csv')):
    if p.endswith('_repetitions.csv'): continue
    for x in rd(p):
        if x['time_ms_median'] and float(x['time_ms_median']) > 0:
            k = (p.split('/')[-3], x['variant'], f"d{x['d']}_c{ {'0': 0, '1': 1, 'false': 0, 'true': 1}[x['causal'].lower()] }_s{x['seq']}"); ops[k].add(x['kernels']); notes[k].append(x['note'])
if any(len(ops[k]) != 1 for k in times): sys.exit(f'operations per call differ between the starts: {[(k, ops[k]) for k in times if len(ops[k]) != 1][:5]}')
mean = lambda d: st.fmean(t for l in d.values() for _, t in l)
spread = lambda d: (lambda m: (max(m) / min(m) - 1) * 100)([st.fmean(t for _, t in l) for l in d.values()])
reason = {}
order = lambda k: (k[0], k[1], [int(x) for x in re.findall(r'\d+', k[2])])
with open(f'{out}/gpu-times.csv', 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n'); short = lambda x: re.sub(r'^(.*/)?(?=results/)', '', x); f.write(f'# {gpu}: mean of 100 repetitions (5 starts with 20). whole_call_ms: {short(old)}; gpu_time_ms: {short(new)}. The two are of different starts\n')
    w.writerow(['gpu', 'program', 'row', 'point', 'whole_call_ms', 'gpu_time_ms', 'gpu_over_whole', 'gpu_time_longer', 'named_before_the_window', 'look_for_the_reason', 'gpu_operations_per_call', 'starts_measured_again', 'operations_overlap', 'whole_call_starts_spread_pct', 'gpu_time_starts_spread_pct'])
    for k in sorted(times, key=order):
        a, b = mean(whole[k]), mean(times[k]); n = notes[k]; named = bool(NAMED.match(k[1])); reason[k] = not named and (b / a - 1) * 100 > max(1, spread(whole[k]), spread(times[k]))
        w.writerow([gpu, *k, repr(a), repr(b), f'{b / a:.4f}', int(b > a), int(named), int(reason[k]), *ops[k], sum('from attempt' in x for x in n), int(any('overlap' in x for x in n)), f'{spread(whole[k]):.2f}', f'{spread(times[k]):.2f}'])
lines = [l for l in open(f'{repo}/scripts/repetitions_printed.csv') if not l.startswith('#')]; L = [x for x in csv.DictReader(lines) if x['experiment'] == 'attention' and x['gpu'] == gpu]; F = list(L[0])
for x in L: x.update(experiment='attention-gpu', old_record='', old_a='', old_b='')
with open(f'{out}/gpu-list.csv', 'w', newline='') as f: w = csv.DictWriter(f, F, lineterminator='\n'); w.writeheader(); w.writerows(L)
def ratios(timed, listed, folder):
    r = subprocess.run([sys.executable, '-I', f'{repo}/scripts/repetitions_tables.py', '--out', folder, '--list', listed, '--records', f'{repo}/results', *sorted(glob.glob(f'{timed}/e16-*'))], capture_output=True, text=True)
    if not os.path.exists(f'{folder}/speedups.csv'): sys.exit(r.stdout[-2000:] + r.stderr[-2000:])
    return {(x['point'], x['a'], x['b']): x for x in rd(f'{folder}/speedups.csv')}
g = ratios(new, f'{out}/gpu-list.csv', f'{out}/tables-gpu-time')
for x in L: x['experiment'] = 'attention'
with open(f'{out}/whole-list.csv', 'w', newline='') as f: w = csv.DictWriter(f, F, lineterminator='\n'); w.writeheader(); w.writerows(L)
h = ratios(old, f'{out}/whole-list.csv', f'{out}/tables-whole-call'); os.remove(f'{out}/whole-list.csv'); shutil.rmtree(f'{out}/tables-whole-call')   # the older record has them
if g.keys() != h.keys(): sys.exit(f'comparisons only in one record: {sorted(g.keys() ^ h.keys())[:5]}')
with open(f'{out}/gpu-speedups.csv', 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n'); f.write(f'# {gpu}: time of a / time of b (above 1: b is faster), the mean of the 100 ratios of the same start and repetition\n')
    w.writerow(['gpu', 'point', 'a', 'b', 'gpu_time_a_row', 'gpu_time_a_over_b', 'gpu_time_sd', 'whole_call_a_row', 'whole_call_a_over_b', 'difference_pct'])
    for k in sorted(g, key=lambda k: (k[1], k[2], [int(x) for x in re.findall(r'\d+', k[0])])):
        x, y = g[k], h[k]; p, q = float(x['mean_of_a_over_b']), float(y['mean_of_a_over_b'])
        w.writerow([gpu, *k, x['a_row'], repr(p), x['sd_of_a_over_b'], y['a_row'], repr(q), f'{(p / q - 1) * 100:+.2f}'])
q = [mean(times[k]) / mean(whole[k]) for k in times]
print(f'{gpu}: {len(times)} rows and points; GPU time / whole call {min(q):.4f} to {max(q):.4f}, median {st.median(q):.4f}; longer than the whole call: {sum(x > 1 for x in q)}, look for the reason: {[(k[1], k[2]) for k in times if reason[k]]}; '
      f'series measured again: {sum(any("from attempt" in x for x in notes[k]) for k in times)}; comparisons {len(g)}, GPU time against whole call {min((float(g[k]["mean_of_a_over_b"]) / float(h[k]["mean_of_a_over_b"]) - 1) * 100 for k in g):+.2f} to {max((float(g[k]["mean_of_a_over_b"]) / float(h[k]["mean_of_a_over_b"]) - 1) * 100 for k in g):+.2f} %')
