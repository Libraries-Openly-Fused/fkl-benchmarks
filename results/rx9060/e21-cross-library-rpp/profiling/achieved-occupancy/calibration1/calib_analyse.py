#!/usr/bin/env python3
"""Calibration of the occupancy counters: calib_analyse.py <trace dir> <out csv>. Per configuration the 5 launches after the warm-up.
fraction of the 896 wave slots = f * SQ_WAVE_CYCLES / (denominator), f = 1 or 4, denominators:
  gui  = GRBM_GUI_ACTIVE * 896                (all slots over the GPU's active cycles)
  busy = SQ_BUSY_CYCLES / 14 WGPs * 896       (all slots over the busy cycles, if SQ_BUSY_CYCLES sums over the 14 WGPs)
Accepted when one f is within 3 % (relative) of 100, 50, 25 and 0.8929 % at all four wave counts, for spinTime."""
import csv, collections, statistics, sys
T, out = sys.argv[1:]
c = collections.OrderedDict()
for r in csv.DictReader(open(f'{T}/e21rpp_counter_collection.csv')):
    d = c.setdefault(int(r['Dispatch_Id']), {'kernel': r['Kernel_Name'].split('(')[0], 'grid': int(r['Grid_Size']), 'us': (int(r['End_Timestamp']) - int(r['Start_Timestamp'])) / 1000})
    d[r['Counter_Name']] = float(r['Counter_Value'])
g = collections.OrderedDict()
for k in sorted(c): g.setdefault((c[k]['kernel'], c[k]['grid'] // 32), []).append(c[k])
rows, ok = [], {}
for (kern, waves), l in g.items():
    assert len(l) == 6, (kern, waves, len(l)); l = l[1:]
    want = 100 * waves / 896; med = lambda f: statistics.median(f(x) for x in l)
    row = {'kernel': kern, 'waves': waves, 'expected_pct': round(want, 4), 'launches': len(l), 'duration_us': round(med(lambda x: x['us']), 1)}
    for n in ('SQ_WAVES', 'SQ_WAVE_CYCLES', 'SQ_BUSY_CYCLES', 'GRBM_GUI_ACTIVE', 'GRBM_COUNT'): row[n] = med(lambda x: x[n])
    row['busy_over_gui'] = round(med(lambda x: x['SQ_BUSY_CYCLES'] / x['GRBM_GUI_ACTIVE']), 4)
    for dn, den in (('gui', lambda x: x['GRBM_GUI_ACTIVE'] * 896), ('busy', lambda x: x['SQ_BUSY_CYCLES'] / 14 * 896)):
        for f in (1, 4):
            v = [100 * f * x['SQ_WAVE_CYCLES'] / den(x) for x in l]; m = statistics.median(v)
            row[f'pct_{dn}_x{f}'] = round(m, 4); row[f'spread_{dn}_x{f}'] = round(max(v) - min(v), 4)
            if kern == 'spinTime': ok.setdefault((dn, f), []).append(abs(m / want - 1) <= 0.03)
    rows.append(row)
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
good = [k for k, v in ok.items() if len(v) == 4 and all(v)]
print('ACCEPTED' if good else 'NOT ACCEPTED', good, ok); sys.exit(0 if good else 1)
