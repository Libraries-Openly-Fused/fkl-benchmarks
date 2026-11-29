#!/usr/bin/env python3
"""WIN-4090: the E19 crop sweep timed again at fkl-benchmarks main with FKL 9139ee0 (one binary, "new"), against side B of the re-time at FKL
304492a (results/rtx4090/e19-crop-sweep-retime-304492a/window, "B") and the original record (results/rtx4090/e19-crop-sweep, "old"). CPU only:
reads the CSVs. rt1_report.py of the 304492a record (RT-1), with three sides.

  e19_retime_report.py <old record folder> <304492a window folder> <new window folder> [--new-sweeps a,b,c] [--b-sweeps a,b,c]
                       [--out report.txt] [--csv table.csv] [--md table.md]

Reads <folder>/<sweep>/N<NNN>/e19_batched_box.csv (mean_ms of 100 calls per row and interval): old quiet-run1..3; B quiet-run1-B..3-B; new
quiet-run1..3 (by default; --new-sweeps and --b-sweeps change the sweeps, for the self-test on the 304492a record); new's warmup for reference.
fkl_loop is in the raw CSVs only: no table and no ratio here uses it (Oscar 2026-11-20).
For every N, row (fkl_batch, opencv_cuda, npp) and interval (whole_call, kernel_only):
  old, B, new    the median of the 3 quiet means in us, and the spread (max - min) / median
  new vs B       the change of the medians in %, whether it exceeds the larger of the two spreads, whether the two 3-run ranges overlap
  new vs old     the same; B vs old, the same (reference: RT-1's B against the record)
  bound          whole_call / kernel_only of the new side's medians: within 3 % of 1 the number is GPU-bound, otherwise host-bound
  flag           a GPU-bound change above 3 %, or a host-bound change above 5 % (the standing report form); the cause is "not shown"
Ratios: opencv_cuda / fkl_batch and npp / fkl_batch, the median of the per-sweep ratios, for old, B and new (informational).
"""
import argparse
import csv
import glob
import math
import os
import re
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("old"); ap.add_argument("b"); ap.add_argument("new")
ap.add_argument("--new-sweeps", default="quiet-run1,quiet-run2,quiet-run3"); ap.add_argument("--b-sweeps", default="quiet-run1-B,quiet-run2-B,quiet-run3-B")
ap.add_argument("--warmup", default="warmup", help="the new side's warm-up sweep (reference only; empty for none)")
ap.add_argument("--out"); ap.add_argument("--csv"); ap.add_argument("--md")
a = ap.parse_args()
ROWS, INTERVALS = ["fkl_batch", "opencv_cuda", "npp"], ["whole_call", "kernel_only"]
CROPS = [1] + list(range(10, 151, 10))


def read(folder, sweep):
    out = {}
    for d in sorted(glob.glob(os.path.join(folder, sweep, "N*"))):
        n = int(re.search(r"N(\d+)$", d).group(1))
        p = os.path.join(d, "e19_batched_box.csv")
        lines = open(p).read().splitlines()
        if any(l.startswith("# INCOMPLETE") for l in lines):
            raise SystemExit(f"{p}: INCOMPLETE")
        for r in csv.DictReader(l for l in lines if not l.startswith("#")):
            if int(r["crops"]) != n:
                raise SystemExit(f"{p}: crops {r['crops']} is not {n}")
            try:
                x = float(r["mean_ms"]) * 1000.0
            except ValueError:
                x = float("nan")
            if not math.isfinite(x) or x <= 0:
                raise SystemExit(f"{p}: N {n}, {r['version']}, {r['interval']}: mean_ms '{r['mean_ms']}' is not a positive finite number")
            out[(n, r["version"], r["interval"])] = x
    return out


def side(folder, sweeps):
    runs = [read(folder, s) for s in sweeps]
    for s, r in zip(sweeps, runs):
        missing = [(n, v, i) for n in CROPS for v in ROWS for i in INTERVALS if (n, v, i) not in r]
        if missing:
            raise SystemExit(f"{folder}/{s}: missing {missing[:4]}")
    return runs


OLD = side(a.old, ["quiet-run1", "quiet-run2", "quiet-run3"])
B = side(a.b, a.b_sweeps.split(","))
NEW = side(a.new, a.new_sweeps.split(","))
WARM = read(a.new, a.warmup) if a.warmup and os.path.isdir(os.path.join(a.new, a.warmup)) else None


def stats(runs, key):
    v = [r[key] for r in runs]
    med = statistics.median(v)
    return dict(med=med, lo=min(v), hi=max(v), spread=(max(v) - min(v)) / med * 100.0, values=v)


def compare(x, y, bound_ratio):
    ch = (y["med"] - x["med"]) / x["med"] * 100.0
    larger = max(x["spread"], y["spread"])
    exceeds = abs(ch) > larger
    overlap = not (y["lo"] > x["hi"] or y["hi"] < x["lo"])
    gpu = abs(bound_ratio - 1.0) <= 0.03
    flag = abs(ch) > (3.0 if gpu else 5.0)
    return dict(change=ch, exceeds=exceeds, overlap=overlap, bound="GPU-bound" if gpu else "host-bound", flag=flag)


rows, lines = [], []
for n in CROPS:
    for v in ROWS:
        for i in INTERVALS:
            k = (n, v, i)
            o, sb, sn = stats(OLD, k), stats(B, k), stats(NEW, k)
            bnd = {}
            for nm, runs in (("B", B), ("new", NEW)):
                bnd[nm] = statistics.median(r[(n, v, "whole_call")] for r in runs) / statistics.median(r[(n, v, "kernel_only")] for r in runs)
            nb, no, bo = compare(sb, sn, bnd["new"]), compare(o, sn, bnd["new"]), compare(o, sb, bnd["B"])
            rows.append(dict(crops=n, row=v, interval=i,
                             old_us=o["med"], old_min=o["lo"], old_max=o["hi"], old_spread_pct=o["spread"],
                             B_us=sb["med"], B_min=sb["lo"], B_max=sb["hi"], B_spread_pct=sb["spread"],
                             new_us=sn["med"], new_min=sn["lo"], new_max=sn["hi"], new_spread_pct=sn["spread"],
                             new_vs_B_pct=nb["change"], new_vs_B_exceeds=nb["exceeds"], new_vs_B_overlap=nb["overlap"], new_vs_B_flag=nb["flag"],
                             new_vs_old_pct=no["change"], new_vs_old_exceeds=no["exceeds"], new_vs_old_overlap=no["overlap"], new_vs_old_flag=no["flag"],
                             B_vs_old_pct=bo["change"], B_vs_old_exceeds=bo["exceeds"], B_vs_old_flag=bo["flag"],
                             new_bound=nb["bound"], new_whole_over_kernel=bnd["new"], B_bound=bo["bound"],
                             warmup_vs_new_pct=((WARM[k] - sn["med"]) / sn["med"] * 100.0) if WARM else ""))


def yn(b):
    return "yes" if b else "no"


md = ["| N | row, interval | old, us (spread) | B 304492a, us (spread) | new 9139ee0, us (spread) | new vs B | exceeds? | new vs old | exceeds? | bound (new) | flag |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    flag = [x for x, f in (("new vs B", r["new_vs_B_flag"]), ("new vs old", r["new_vs_old_flag"])) if f]
    md.append(f"| {r['crops']} | {r['row']} {r['interval']} | {r['old_us']:.2f} ({r['old_spread_pct']:.2f} %) | {r['B_us']:.2f} ({r['B_spread_pct']:.2f} %) | "
              f"{r['new_us']:.2f} ({r['new_spread_pct']:.2f} %) | {r['new_vs_B_pct']:+.2f} % | {yn(r['new_vs_B_exceeds'])}{'' if r['new_vs_B_overlap'] else ' (no overlap)'} | "
              f"{r['new_vs_old_pct']:+.2f} % | {yn(r['new_vs_old_exceeds'])}{'' if r['new_vs_old_overlap'] else ' (no overlap)'} | {r['new_bound']} | {', '.join(flag) or '-'} |")
lines.append(f"E19 crop sweep re-time at 9139ee0: {len(rows)} numbers (16 N x 3 rows x 2 intervals); old = {a.old}; B = {a.b} ({a.b_sweeps}); "
             f"new = {a.new} ({a.new_sweeps})")
for lbl, key in (("new vs B", "new_vs_B_pct"), ("new vs old", "new_vs_old_pct"), ("B vs old", "B_vs_old_pct")):
    for v in ROWS:
        for i in INTERVALS:
            cs = [r[key] for r in rows if r["row"] == v and r["interval"] == i]
            cs10 = [r[key] for r in rows if r["row"] == v and r["interval"] == i and r["crops"] >= 10]
            lines.append(f"  {lbl:10} {v:11} {i:11}: {min(cs):+.2f} % to {max(cs):+.2f} % (N >= 10: {min(cs10):+.2f} % to {max(cs10):+.2f} %)")
for lbl, key in (("new vs B", "new_vs_B"), ("new vs old", "new_vs_old")):
    fl = [r for r in rows if r[key + "_flag"]]
    ex = [r for r in rows if r[key + "_exceeds"]]
    lines.append(f"  {lbl}: flags (GPU-bound above 3 %, host-bound above 5 %) {len(fl)}; changes that exceed the larger spread {len(ex)} of {len(rows)}, "
                 f"of them with ranges not overlapping {sum(1 for r in ex if not r[key + '_overlap'])}")
    for r in fl:
        lines.append(f"    {lbl} N {r['crops']} {r['row']} {r['interval']}: {r[key + '_pct']:+.2f} % ({r['new_bound']}; spreads "
                     f"{r['B_spread_pct' if key == 'new_vs_B' else 'old_spread_pct']:.2f} %, {r['new_spread_pct']:.2f} %)")
lines.append("  ratios (median of the per-sweep ratios): N, interval: opencv_cuda / fkl_batch old, B, new | npp / fkl_batch old, B, new")
for n in CROPS:
    for i in INTERVALS:
        def rat(runs, v):
            return statistics.median(r[(n, v, i)] / r[(n, "fkl_batch", i)] for r in runs)
        lines.append(f"    {n:3} {i:11}: {rat(OLD, 'opencv_cuda'):.3f} {rat(B, 'opencv_cuda'):.3f} {rat(NEW, 'opencv_cuda'):.3f} | "
                     f"{rat(OLD, 'npp'):.3f} {rat(B, 'npp'):.3f} {rat(NEW, 'npp'):.3f}")
text = "\n".join(lines)
print(text)
if a.out:
    open(a.out, "w").write(text + "\n")
if a.md:
    open(a.md, "w").write("\n".join(md) + "\n")
if a.csv:
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
