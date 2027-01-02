#!/usr/bin/env python3
"""The affine rows of one start for the whole call and one for the GPU time, at every configuration. No times are read.

  check_rows.py <folder with call/run1 and gpu/run1>

Per configuration: the mean and the largest error against an fp32 attention with the same affine step, the GPU operations per call (counted by the profiler in the start for the GPU time), and the tile of ck_epilogue_fused
beside the one that ck_epilogue uses. Exit 0: one GPU operation per call, the same tile, the same mean error in both starts, everywhere, and no NaN in any row."""
import csv, sys

def rows(kind):
    return {(r['variant'], int(r['d']), int(r['causal']), int(r['seq'])): r for r in csv.DictReader(l for l in open(f'{sys.argv[1]}/{kind}/run1/e16_attention_rocm.csv') if not l.startswith('#'))}

call, gpu = rows('call'), rows('gpu'); points = sorted({k[1:] for k in call}); names = ['mma_epilogue_fused', 'mma_epilogue_separate', 'ck_epilogue', 'ck_epilogue_fused']; bad = 0
started = {}
for k in call: started[k[0]] = started.get(k[0], 0) + 1
print(f'rows: {len(call)} in the start for the whole call, {len(gpu)} in the one for the GPU time, the same: {"yes" if call.keys() == gpu.keys() else "NO"}'); bad += call.keys() != gpu.keys()
print('  ' + ', '.join(f'{n} {c}' for n, c in started.items()))
print('columns with four values: ' + ', '.join(names) + '\n')
ratio, separate, largest = [], [], []
for p in points:
    c, g = [call[(n,) + p] for n in names], [gpu[(n,) + p] for n in names]; mean, high = [float(r['mean_abs_err']) for r in c], [float(r['max_abs_err']) for r in c]
    first = c[2]['schedule'].split(';')[0]; own = '(bf16' not in first
    if own:   # CK's own choice: the tile is in the name of its kernel, _batch_b<M0>x<N0>x<K0>x<D>x<K1>x<D>_r<wavefronts>x..._o<occupancy>
        name = call[('ck_fmha',) + p]['schedule']; size = name.split('_batch_b')[1].split('_')[0].split('x'); w = name.split('_batch_b')[1].split('_r')[1].split('x')[0]
        o = name.split('x16_o')[1].split('_')[0] if 'x16_o' in name else 'n1'; tile = f'_d{p[0]}_c{p[1]}_m{size[0]}_n{size[1]}_k{size[2]}_{size[4]}_w{w}_o{o}'
    else: tile = first[first.index('(bf16') + 5:first.index(')')]
    fused = c[3]['schedule'].split(': ')[1]; good = fused == 'bf16affine' + tile and g[3]['kernels'] == '1' and all(x['mean_abs_err'] == y['mean_abs_err'] for x, y in zip(c, g)); bad += not good
    print(f'D {p[0]:3} {"causal " if p[1] else "no mask"} S {p[2]:4} | mean error {" ".join(f"{e:.3e}" for e in mean)} | largest {" ".join(f"{e:.2e}" for e in high)} | GPU operations {" ".join(r["kernels"] for r in g)} | {fused}; ck_epilogue: '
          f'{"CK" + chr(39) + "s own choice" if own else "chosen tile"}, {"the same tile" if fused == "bf16affine" + tile else "ANOTHER TILE " + tile}{"" if good else " | NOT OK"}')
    ratio.append(mean[3] / mean[0]); separate.append(mean[3] / mean[2]); largest.append(high[3] / high[0])
nan = sum(r[c] in ('nan', '-nan') for r in list(call.values()) + list(gpu.values()) for c in ('mean_abs_err', 'max_abs_err')); bad += nan
print(f'\nck_epilogue_fused over mma_epilogue_fused: mean error {min(ratio):.3f} to {max(ratio):.3f}, largest error {min(largest):.3f} to {max(largest):.3f}; over ck_epilogue: mean error {min(separate):.3f} to {max(separate):.3f}')
print(f'NaN {nan}; configurations {len(points)}; ' + ('all checks hold' if not bad else f'{bad} PROBLEMS')); sys.exit(1 if bad else 0)
