#!/usr/bin/env python3
"""E16-COMPOSE: the SM clock of every timed row of one window, and the common clock flag rule (CPU only: reads CSVs; nothing is run).

  e16_compose_clock.py <window label> <gpu_clocks.csv> <e16_join_clock.py> --run LABEL CSV [--run LABEL CSV ...] --csv out.csv --out out.txt

The readings are the window's gpu_clocks.csv (nvidia-smi, one sample about every 0.1 s), parsed by the repository's scripts/e16_join_clock.py
(its samples(): local wall time, as the program's t_start_ms / t_end_ms). Every row with a time (time_ms_median not empty and not 0) has
t_start_ms and t_end_ms, the wall clock of its timed blocks. Per row:
- the reading at start: the last reading at or before t_start_ms;
- the readings of the span: those inside [t_start_ms, t_end_ms] (the nearest reading when there is none, as e16_join_clock.py does); their
  number, minimum, median and maximum.
The flag rule (set by the coordinator, the same as E21's): a row is flagged when its reading at start, or the minimum over its span, is more
than 5 % below the median of all the window's timed-span readings (the readings of all the rows given, each row's span counted once).
Rows without a time (E16's untimed rows, and E16_PROFILE runs) are not counted.
The power (samples() too) and the temperature (the file's last column, read here with the same time stamps) of the span readings are given per
row as data (median, max); no cause is drawn from them.
"""
import argparse, bisect, csv, importlib.util, statistics

ap = argparse.ArgumentParser()
ap.add_argument("window"); ap.add_argument("clocks"); ap.add_argument("join")
ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("LABEL", "CSV"))
ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("e16_join_clock", a.join)
jc = importlib.util.module_from_spec(spec); spec.loader.exec_module(jc)
smp = jc.samples(a.clocks)
times = [x[0] for x in smp]
temp = {}
with open(a.clocks, newline="") as f:
    for r in csv.reader(f):
        try:
            temp[jc.datetime.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp() * 1000.0] = float(r[6].strip().split()[0])
        except (ValueError, IndexError):
            continue


def rows_of(path):
    with open(path) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


rows, allspan = [], []
for label, path in a.run:
    for r in rows_of(path):
        t = r.get("time_ms_median", "")
        if t == "" or float(t) == 0.0:
            continue
        t0, t1 = float(r["t_start_ms"]), float(r["t_end_ms"])
        lo, hi = bisect.bisect_left(times, t0), bisect.bisect_right(times, t1)
        sel = smp[lo:hi]
        how = "span"
        if not sel:
            sel = [smp[min(max(lo, 0), len(smp) - 1)]]
            how = "nearest"
        i0 = bisect.bisect_right(times, t0) - 1
        start = smp[i0] if i0 >= 0 else smp[0]
        mhz = [x[1] for x in sel]
        allspan += mhz
        rows.append(dict(window=a.window, run=label, variant=r["variant"], d=r["d"], seq=r["seq"], bh=r["bh"], causal=r["causal"],
                         time_ms_median=t, t_start_ms=r["t_start_ms"], t_end_ms=r["t_end_ms"], start_mhz=f"{start[1]:.0f}",
                         span_n=len(sel), span_how=how, span_min_mhz=f"{min(mhz):.0f}", span_median_mhz=f"{statistics.median(mhz):.0f}",
                         span_max_mhz=f"{max(mhz):.0f}", span_power_median_w=f"{statistics.median(x[2] for x in sel):.1f}",
                         span_power_max_w=f"{max(x[2] for x in sel):.1f}", span_temp_max_c=f"{max(temp.get(x[0], float('nan')) for x in sel):.0f}"))
med = statistics.median(allspan)
line = 0.95 * med
for r in rows:
    r["flag"] = "yes" if (float(r["start_mhz"]) < line or float(r["span_min_mhz"]) < line) else "no"
with open(a.csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
fl = [r for r in rows if r["flag"] == "yes"]
out = [f"SM clock per timed row, window {a.window} ({a.clocks}: {len(smp)} readings)",
       f"rows: {len(rows)} from {len(a.run)} runs; median of all {len(allspan)} timed-span readings: {med:.1f} MHz; flag line (5 % below): {line:.1f} MHz",
       f"span readings: min {min(allspan):.0f}, max {max(allspan):.0f} MHz; rows whose span held no reading (nearest used): {sum(r['span_how'] == 'nearest' for r in rows)}",
       f"start readings: min {min(float(r['start_mhz']) for r in rows):.0f}, max {max(float(r['start_mhz']) for r in rows):.0f} MHz",
       f"flagged rows: {len(fl)}", ""]
for lab, _ in a.run:
    rr = [r for r in rows if r["run"] == lab]
    out.append(f"{lab}: {len(rr)} rows; start {min(float(r['start_mhz']) for r in rr):.0f}-{max(float(r['start_mhz']) for r in rr):.0f} MHz; span min "
               f"{min(float(r['span_min_mhz']) for r in rr):.0f} MHz; median of the span medians {statistics.median(float(r['span_median_mhz']) for r in rr):.0f} MHz; "
               f"power median of the rows' medians {statistics.median(float(r['span_power_median_w']) for r in rr):.1f} W, max {max(float(r['span_power_max_w']) for r in rr):.1f} W; "
               f"temperature max {max(float(r['span_temp_max_c']) for r in rr):.0f} C; flagged {sum(r['flag'] == 'yes' for r in rr)}")
out.append("")
for r in fl:
    out.append(f"FLAG {r['run']} D={r['d']} S={r['seq']} BH={r['bh']} {'causal' if r['causal'] == '1' else 'full'} {r['variant']}: start {r['start_mhz']} MHz, span "
               f"{r['span_min_mhz']}/{r['span_median_mhz']}/{r['span_max_mhz']} MHz ({r['span_n']} readings), {r['time_ms_median']} ms")
open(a.out, "w").write("\n".join(out) + "\n")
print("\n".join(out[:5 + len(a.run) + 1 + 40]))
