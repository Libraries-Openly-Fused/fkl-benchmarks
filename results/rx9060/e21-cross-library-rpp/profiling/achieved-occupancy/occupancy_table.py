#!/usr/bin/env python3
"""E21-OCC: the achieved-occupancy table. Run in this folder: python3 -I occupancy_table.py (writes occupancy.csv, prints the table).
achieved % = 100 * sum(SQ_WAVE_CYCLES) / sum(GRBM_GUI_ACTIVE) / 896, over the kernel's dispatches in the P0 call; 896 = 56 SIMDs x 16 waves.
Factor 1 and the denominator: calibration3/. Waves of the grid, theoretical value: ../profiling.csv. Printed runs' clocks: ../../analysis/clocks.csv."""
import csv, os, statistics as S
os.chdir(os.path.dirname(os.path.abspath(__file__)))
rd = lambda p: list(csv.DictReader(l for l in open(p) if not l.startswith('#')))
C = ('SQ_WAVES', 'SQ_WAVE_CYCLES', 'SQ_BUSY_CYCLES', 'GRBM_GUI_ACTIVE', 'GRBM_COUNT')
runs = []
for k in (1, 2, 3):
    d = {}
    for r in rd(f'program{k}/counters.csv'): d.setdefault((r['call'], r['Kernel_Name']), {}).setdefault(r['Dispatch_Id'], {})[r['Counter_Name']] = float(r['Counter_Value'])
    runs.append(d)
clk = [r for r in rd('../../analysis/clocks.csv') if not r['run'].startswith('check')]
smp = [r for k in (1, 2, 3) for r in csv.DictReader(open(f'program{k}/sampler.csv'))]
busy = [int(r['sclk_hz']) / 1e6 for r in smp]; mem = [int(r['mclk_hz']) / 1e6 for r in smp]
rows = []
for p in rd('../profiling.csv'):
    key = (p['call'], p['kernel_full']); w = int(p['waves_in_grid']); g = [r[key] for r in runs]
    assert all(len(x) == int(p['dispatches_in_call']) for x in g), key
    foreign = sum(c['SQ_WAVES'] != w for x in g for c in x.values())
    t = [{n: sum(c[n] for c in x.values()) for n in C} for x in g]
    a = [100 * x['SQ_WAVE_CYCLES'] / x['GRBM_GUI_ACTIVE'] / 896 for x in t]
    lim = min(100.0, 100 * w / 896); theo = float(p['theoretical_pct']); assert max(a) <= min(lim, theo), key
    c = [r for r in clk if r['n'] == p['n'] and r['row'] == p['row']]
    rows.append({'n': p['n'], 'row': p['row'], 'kernel': p['kernel'], 'dispatches': p['dispatches_in_call'], 'waves_per_dispatch': w,
        'achieved_pct_run1': round(a[0], 3), 'achieved_pct_run2': round(a[1], 3), 'achieved_pct_run3': round(a[2], 3), 'achieved_pct_median': round(S.median(a), 3), 'spread_points': round(max(a) - min(a), 3),
        'achieved_waves_per_simd_median': round(S.median(a) * .16, 3), 'theoretical_pct': theo, 'grid_limit_pct': round(lim, 3), 'dispatches_with_foreign_waves': foreign,
        **{f'{n}_run{i + 1}': int(x[n]) for n in C for i, x in enumerate(t)},
        'sclk_mhz_median_here': S.median(busy), 'sclk_mhz_median_printed': S.median(float(r['median']) for r in c),
        'mclk_mhz_median_here': S.median(mem), 'mclk_mhz_after_printed': '/'.join(sorted({r['mclk_mhz_after'] for r in c}))})
with open('occupancy.csv', 'w', newline='') as f: o = csv.DictWriter(f, rows[0], lineterminator='\n'); o.writeheader(); o.writerows(rows)
for r in rows: print(' | '.join(str(r[k]) for k in ('n', 'row', 'kernel', 'dispatches', 'achieved_pct_run1', 'achieved_pct_run2', 'achieved_pct_run3', 'achieved_pct_median', 'spread_points', 'grid_limit_pct', 'dispatches_with_foreign_waves', 'sclk_mhz_median_here', 'sclk_mhz_median_printed', 'mclk_mhz_median_here', 'mclk_mhz_after_printed')))
print('here: sclk MHz min/median/max', min(busy), S.median(busy), max(busy), '; mclk', min(mem), S.median(mem), max(mem), '; levels', {r['level'] for r in smp}, '; runner max', max(int(r['runner']) for r in smp))
