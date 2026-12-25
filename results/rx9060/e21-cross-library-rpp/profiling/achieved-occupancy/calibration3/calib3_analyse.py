#!/usr/bin/env python3
"""calib2_analyse.py <run dir> <probe|full> [out csv]. counter % = 100 * SQ_WAVE_CYCLES / GRBM_GUI_ACTIVE / 896; own % = 100 * sum(t1-t0) / dispatch
duration / 896. Launches whose SQ_WAVES is not their own count are discarded. probe passes with >= 18 of 20 clean; full passes when every
wave count has >= 5 clean launches, a median counter/own ratio within 3 % of 1, all starts of every clean launch within 1 ms
(one round; the rounds of calibration 2 are 5 ms apart) and a median own % of at least 95 % of the nominal one."""
import csv, statistics, sys
D, mode = sys.argv[1:3]; c, w = {}, {}
for r in csv.DictReader(open(f'{D}/trace/e21rpp_counter_collection.csv')):
    x = c.setdefault(int(r['Dispatch_Id']), {'kernel': r['Kernel_Name'], 'ns': int(r['End_Timestamp']) - int(r['Start_Timestamp'])}); x[r['Counter_Name']] = float(r['Counter_Value'])
c = [c[k] for k in sorted(c)]; assert all('spinRec' in x['kernel'] for x in c), 'another dispatch in the trace'
for r in csv.DictReader(open(f'{D}/waves.csv')): w.setdefault(int(r['launch']), []).append(r)
assert len(c) == len(w), (len(c), len(w)); rows = []
for x, l in zip(c, sorted(w)):
    v = w[l]; hz = int(v[0]['clock_khz']) * 1e3; t = [(int(r['t0']), int(r['t1'])) for r in v]; assert all(a and b > a for a, b in t)
    ev = sorted([(a, 1) for a, b in t] + [(b, -1) for a, b in t]); n = peak = 0
    for _, s in ev: n += s; peak = max(peak, n)
    hw = [int(r['hw_id1']) for r in v]; own = 100 * sum(b - a for a, b in t) / hz / (x['ns'] / 1e9) / 896; cnt = 100 * x['SQ_WAVE_CYCLES'] / x['GRBM_GUI_ACTIVE'] / 896
    rows.append({'launch': l, 'waves': len(v), 'SQ_WAVES': int(x['SQ_WAVES']), 'clean': x['SQ_WAVES'] == len(v), 'dispatch_ms': round(x['ns'] / 1e6, 3), 'waves_span_ms': round((max(b for a, b in t) - min(a for a, b in t)) / hz * 1e3, 3),
        'peak_resident': peak, 'start_spread_ms': round((max(a for a, b in t) - min(a for a, b in t)) / hz * 1e3, 4), 'simds_used': len({(h >> 8) & 0x1fff for h in hw}), 'own_pct': round(own, 4), 'counter_pct': round(cnt, 4), 'ratio': round(cnt / own, 4), 'SQ_WAVE_CYCLES': x['SQ_WAVE_CYCLES'], 'GRBM_GUI_ACTIVE': x['GRBM_GUI_ACTIVE'], 'SQ_BUSY_CYCLES': x['SQ_BUSY_CYCLES']})
if len(sys.argv) > 3:
    with open(sys.argv[3], 'w', newline='') as f: o = csv.DictWriter(f, rows[0]); o.writeheader(); o.writerows(rows)
ok = True
for n in dict.fromkeys(r['waves'] for r in rows):
    g = [r for r in rows if r['waves'] == n]; k = [r for r in g if r['clean']]; s = k or g; m = lambda f: statistics.median(r[f] for r in s)
    q = m('ratio'); p = len(k) >= 18 if mode == 'probe' else len(k) >= 5 and abs(q - 1) <= .03 and max(r['start_spread_ms'] for r in k) < 1.0 and m('own_pct') >= .95 * 100 * n / 896; ok &= p
    print(f"{n} waves: clean {len(k)}/{len(g)}{'' if k else ' (values below from unclean launches)'}; ideal {100*n/896:.3f} %, own {m('own_pct'):.3f}, counter {m('counter_pct'):.3f}, ratio {q:.4f} ({min(r['ratio'] for r in s):.4f}-{max(r['ratio'] for r in s):.4f}); dispatch {m('dispatch_ms')} ms, waves' span {m('waves_span_ms')} ms, start spread max {max(r['start_spread_ms'] for r in s)} ms, own/ideal {m('own_pct')/(100*n/896):.4f}, peak resident {m('peak_resident')}, SIMDs {m('simds_used')}: {'PASS' if p else 'FAIL'}")
print('ACCEPTED' if ok else 'NOT ACCEPTED'); sys.exit(0 if ok else 1)
