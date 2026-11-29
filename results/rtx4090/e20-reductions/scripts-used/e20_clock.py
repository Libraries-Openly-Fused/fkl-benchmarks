#!/usr/bin/env python3
"""WIN-4090: the SM clock of the RTX 4090 during every run of the E20 window, from the window's nvidia-smi readings (CPU only: reads files).

  e20_clock.py <window folder> --out clock-by-run.txt --csv clock-by-run.csv

Reads <window>/gpu_clocks.csv (timestamp, clocks.sm, clocks.mem, pstate, utilization.gpu, power.draw, temperature.gpu, every 100 ms) and every
run's load.txt (its start and end). For every run: the readings between its start and end, the SM clock values seen (MHz: the number of
readings at each), the highest one, the time from the run's start to its first reading at the highest clock, and the readings at it in %.
The program warms the GPU up after each N's checks (one untimed gpuSpin of 500 ms: its header); this shows the clock at the start of every
run. No cause is named.
"""
import argparse
import collections
import csv
import datetime
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument("window"); ap.add_argument("--out", required=True); ap.add_argument("--csv", required=True)
a = ap.parse_args()
RUNS = ["unused", "quiet-run1", "quiet-run2", "quiet-run3", "nsys"]
readings = []
for line in open(os.path.join(a.window, "gpu_clocks.csv")):
    f = [x.strip() for x in line.split(",")]
    if len(f) < 3:
        continue
    try:
        t = datetime.datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f")
        sm = int(f[1].split()[0])
    except ValueError:
        continue
    readings.append((t, sm, f[3] if len(f) > 3 else ""))
lines, rows = [f"SM clock during the runs, from {len(readings)} readings of {os.path.join(a.window, 'gpu_clocks.csv')}"], []
for run in RUNS:
    p = os.path.join(a.window, run, "load.txt")
    if not os.path.exists(p):
        continue
    txt = open(p).read()
    st = re.search(r"start (\S+?)(;|\s|$)", txt); en = re.search(r"end (\S+)", txt)
    if not (st and en):
        lines.append(f"{run}: no start or end in {p}"); continue
    t0 = datetime.datetime.fromisoformat(st.group(1)).replace(tzinfo=None)
    t1 = datetime.datetime.fromisoformat(en.group(1)).replace(tzinfo=None)
    rr = [r for r in readings if t0 <= r[0] <= t1]
    if not rr:
        lines.append(f"{run}: no reading between {t0} and {t1}"); continue
    cnt = collections.Counter(r[1] for r in rr)
    top = max(cnt)
    first_top = next(r[0] for r in rr if r[1] == top)
    rows.append(dict(run=run, start=t0.isoformat(), end=t1.isoformat(), readings=len(rr), highest_mhz=top,
                     seconds_to_highest=round((first_top - t0).total_seconds(), 1), share_at_highest_pct=round(100.0 * cnt[top] / len(rr), 1),
                     clocks=" ".join(f"{k}:{v}" for k, v in sorted(cnt.items()))))
    lines.append(f"{run}: {len(rr)} readings {t0.time()} - {t1.time()}; SM clock (MHz: readings) {dict(sorted(cnt.items()))}; highest {top} MHz, "
                 f"first at {rows[-1]['seconds_to_highest']} s after the start; {rows[-1]['share_at_highest_pct']} % of the readings at it")
open(a.out, "w").write("\n".join(lines) + "\n")
with open(a.csv, "w", newline="") as f:
    w = csv.DictWriter(f, ["run", "start", "end", "readings", "highest_mhz", "seconds_to_highest", "share_at_highest_pct", "clocks"])
    w.writeheader(); w.writerows(rows)
print("\n".join(lines))
