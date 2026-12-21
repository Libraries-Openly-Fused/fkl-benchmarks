#!/usr/bin/env python3
"""E21-RPP: the GPU clock of every (run, N, row) and the low-clock flag (the coordinator's rule for both GPUs, 2026-12-21).

  e21_rpp_clocks.py <runs dir> <out csv>

Readings: the program reads sclk (hwmon) right before the first timed call (sclk_mhz_timed_start) and right after the last
(sclk_mhz_after). The window's 100 ms sampler cannot resolve a row's timed span (4.6 ms for the N = 10 FKL rows, at most 278 ms for rpp at
N = 150), so each row has these two readings; min, median and max are over them.
Rule: a (run, N, row) is flagged when its start reading, or its minimum over the timed span, is more than 5 % below the median of all the
window's timed-span readings (both readings of every row of the six timed runs: unused, quiet-run1..3, rocprof-run1..3).
"""
import csv, os, statistics, sys

runs_dir, out = sys.argv[1], sys.argv[2]
RUNS = ["unused", "quiet-run1", "quiet-run2", "quiet-run3", "rocprof-run1", "rocprof-run2", "rocprof-run3"]
rows = []
for run in RUNS:
    for r in csv.DictReader(l for l in open(os.path.join(runs_dir, run, "e21_rpp_timing.csv")) if not l.startswith("#")):
        rows.append((run, r))
allv = [float(r[k]) for _, r in rows for k in ("sclk_mhz_timed_start", "sclk_mhz_after")]
med = statistics.median(allv)
thr = 0.95 * med
res = []
for run, r in rows:
    s, e = float(r["sclk_mhz_timed_start"]), float(r["sclk_mhz_after"])
    flag = s < thr or min(s, e) < thr
    res.append({"run": run, "n": r["n"], "row": r["row"], "sclk_mhz_before_warmup": r["sclk_mhz_before_warmup"], "sclk_mhz_timed_start": r["sclk_mhz_timed_start"],
                "sclk_mhz_after": r["sclk_mhz_after"], "min": f"{min(s, e):.0f}", "median": f"{statistics.median([s, e]):.1f}", "max": f"{max(s, e):.0f}",
                "window_median": f"{med:.1f}", "flag_line": f"{thr:.1f}", "flagged": "yes" if flag else "no",
                "mclk_mhz_before_warmup": r["mclk_mhz_before_warmup"], "mclk_mhz_after": r["mclk_mhz_after"]})
with open(out, "w", newline="") as f:
    f.write(f"# readings {len(allv)}, window median {med:.1f} MHz, flag line (5 % below) {thr:.1f} MHz\n")
    w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
print(f"{len(allv)} readings, window median {med:.1f} MHz, flag line {thr:.1f} MHz; flagged: "
      + "; ".join(f"{x['run']} N {x['n']} {x['row']}" for x in res if x["flagged"] == "yes"))
