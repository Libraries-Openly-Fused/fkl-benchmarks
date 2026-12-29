#!/usr/bin/env python3
"""tables.py: the tables of README.md from block-sizes.csv and rows.csv, printed. longer = GPU time minus whole call, both as the mean of their starts; spread = largest minus smallest value of a kind. All in us."""
import collections, csv, os, statistics as st
here = os.path.dirname(os.path.abspath(__file__)); rd = lambda f: list(csv.DictReader(l for l in open(f'{here}/{f}') if l[0] != '#')); D = lambda: collections.defaultdict(lambda: collections.defaultdict(list))
def line(*x): print('| ' + ' | '.join(map(str, x)) + ' |')
def both(v): w, g = st.fmean(v['whole']), st.fmean(v['gpu']); return f'{w:.2f}', f'{g:.2f}', f'{g - w:+.2f}', f'{100 * (g / w - 1):+.2f} %', f"{max(v['whole']) - min(v['whole']):.2f} / {max(v['gpu']) - min(v['gpu']):.2f}"
one = D()
for x in rd('block-sizes.csv'): one[int(x['threads_per_block']), int(x['thread_blocks'])][x['kind']].append(float(x['time_us']))
print('Table 1'); line('threads per block', 'thread blocks', 'whole call', 'GPU time', 'longer', 'longer', 'spread', 'values')
for (t, b), v in sorted(one.items()): line(t, f'{b:,}', *both(v), f"{len(v['whole'])} + {len(v['gpu'])}")
for part, title in (('A', 'Table 2'), ('B', 'Table 3')):
    v, blocks, span = D(), {}, collections.defaultdict(list)
    for x in rd('rows.csv'):
        if x['part'] != part: continue
        k = (x['row'], int(x['affine_threads_per_block'] or 0), int(x['d']), int(x['causal']), int(x['seq'])); v[k][x['kind']].append(float(x['time_us']))
        if x['kind'] == 'gpu': assert blocks.setdefault(k, x['thread_blocks']) == x['thread_blocks']; span[k].append(float(x['span_us']))
    print(f'\n{title}'); line('row', 'affineBf16', 'D', 'causal', 'S', 'thread blocks', 'whole call', 'GPU time', 'longer', 'longer', 'spread', 'span', 'starts')
    for k in sorted(v): line(k[0], k[1] or '', *k[2:], blocks[k].replace('+', ' + '), *both(v[k]), f'{st.fmean(span[k]):.2f}', f"{len(v[k]['whole'])} + {len(v[k]['gpu'])}")
