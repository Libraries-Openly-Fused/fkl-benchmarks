#!/usr/bin/env python3
"""E19-RETIME-94FD215: the E19 crop sweep timed again at fkl-benchmarks main with FKL 94fd215 (one binary, "new"), against the aa5a538
re-time (results/rtx4090/e19-crop-sweep-retime-aa5a538/window, "aa5a538"), side B of the re-time at FKL 304492a
(results/rtx4090/e19-crop-sweep-retime-304492a/window, "304492a") and the original record (results/rtx4090/e19-crop-sweep, "old"). CPU only:
reads the CSVs. The aa5a538 re-time's e19_retime_report.py with the aa5a538 re-time as its third side in place of the 9139ee0 re-time: the
statistics, the comparison and the flags are the same.

  e19_retime_report.py <old record folder> <304492a window folder> <aa5a538 window folder> <new window folder>
                       [--new-sweeps a,b,c] [--b-sweeps a,b,c] [--p-sweeps a,b,c] [--out report.txt] [--csv table.csv] [--md table.md]

Reads <folder>/<sweep>/N<NNN>/e19_batched_box.csv (mean_ms of 100 calls per row and interval): old quiet-run1..3; 304492a quiet-run1-B..3-B;
aa5a538 quiet-run1..3; new quiet-run1..3 (by default; --new-sweeps, --b-sweeps and --p-sweeps change the sweeps, for the self-tests); new's
warmup for reference. fkl_loop is in the raw CSVs only: no table and no ratio here uses it (Oscar 2026-11-20).
For every N, row (fkl_batch, opencv_cuda, npp) and interval (whole_call, kernel_only):
  old, 304492a, aa5a538, new   the median of the 3 quiet means in us, and the spread (max - min) / median
  new vs aa5a538, new vs 304492a, new vs old
                 the change of the medians in %, whether it exceeds the larger of the two spreads, whether the two 3-run ranges overlap
  aa5a538 vs 304492a   the same (reference: the aa5a538 re-time's new against its B)
  bound          whole_call / kernel_only of the new side's medians (of the aa5a538 side's for the reference): within 3 % of 1 the number is
                 GPU-bound, otherwise host-bound
  flag           a GPU-bound change above 3 %, or a host-bound change above 5 % (the standing report form); the cause is "not shown"
Ratios: opencv_cuda / fkl_batch and npp / fkl_batch, the median of the per-sweep ratios, for old, 304492a, aa5a538 and new (informational).
"""
import argparse
import csv
import glob
import math
import os
import re
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("old"); ap.add_argument("b"); ap.add_argument("p"); ap.add_argument("new")
ap.add_argument("--new-sweeps", default="quiet-run1,quiet-run2,quiet-run3"); ap.add_argument("--b-sweeps", default="quiet-run1-B,quiet-run2-B,quiet-run3-B")
ap.add_argument("--p-sweeps", default="quiet-run1,quiet-run2,quiet-run3")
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
P = side(a.p, a.p_sweeps.split(","))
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


# the comparisons: (label, key, the side compared with, its spread key)
CMP = (("new vs aa5a538", "new_vs_aa5a538", "paa5a538"), ("new vs 304492a", "new_vs_304492a", "b304492a"), ("new vs old", "new_vs_old", "old"))
rows, lines = [], []
for n in CROPS:
    for v in ROWS:
        for i in INTERVALS:
            k = (n, v, i)
            o, sb, sp, sn = stats(OLD, k), stats(B, k), stats(P, k), stats(NEW, k)
            bnd = {}
            for nm, runs in (("p", P), ("new", NEW)):
                bnd[nm] = statistics.median(r[(n, v, "whole_call")] for r in runs) / statistics.median(r[(n, v, "kernel_only")] for r in runs)
            c = {"new_vs_aa5a538": compare(sp, sn, bnd["new"]), "new_vs_304492a": compare(sb, sn, bnd["new"]),
                 "new_vs_old": compare(o, sn, bnd["new"]), "paa5a538_vs_304492a": compare(sb, sp, bnd["p"])}
            r = dict(crops=n, row=v, interval=i)
            for nm, s in (("old", o), ("b304492a", sb), ("paa5a538", sp), ("new", sn)):
                r.update({f"{nm}_us": s["med"], f"{nm}_min": s["lo"], f"{nm}_max": s["hi"], f"{nm}_spread_pct": s["spread"]})
            for key, x in c.items():
                r.update({f"{key}_pct": x["change"], f"{key}_exceeds": x["exceeds"], f"{key}_overlap": x["overlap"], f"{key}_flag": x["flag"]})
            r.update(new_bound=c["new_vs_aa5a538"]["bound"], new_whole_over_kernel=bnd["new"], paa5a538_bound=c["paa5a538_vs_304492a"]["bound"],
                     warmup_vs_new_pct=((WARM[k] - sn["med"]) / sn["med"] * 100.0) if WARM else "")
            rows.append(r)


def yn(b):
    return "yes" if b else "no"


md = ["| N | row, interval | old, us (spread) | 304492a, us (spread) | aa5a538, us (spread) | new 94fd215, us (spread) | new vs aa5a538 | exceeds? | "
      "new vs 304492a | exceeds? | new vs old | bound (new) | flag |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    flag = [lbl for lbl, key, _ in CMP if r[key + "_flag"]]
    md.append(f"| {r['crops']} | {r['row']} {r['interval']} | {r['old_us']:.2f} ({r['old_spread_pct']:.2f} %) | {r['b304492a_us']:.2f} ({r['b304492a_spread_pct']:.2f} %) | "
              f"{r['paa5a538_us']:.2f} ({r['paa5a538_spread_pct']:.2f} %) | {r['new_us']:.2f} ({r['new_spread_pct']:.2f} %) | "
              f"{r['new_vs_aa5a538_pct']:+.2f} % | {yn(r['new_vs_aa5a538_exceeds'])}{'' if r['new_vs_aa5a538_overlap'] else ' (no overlap)'} | "
              f"{r['new_vs_304492a_pct']:+.2f} % | {yn(r['new_vs_304492a_exceeds'])}{'' if r['new_vs_304492a_overlap'] else ' (no overlap)'} | "
              f"{r['new_vs_old_pct']:+.2f} % | {r['new_bound']} | {', '.join(flag) or '-'} |")
lines.append(f"E19 crop sweep re-time at 94fd215: {len(rows)} numbers (16 N x 3 rows x 2 intervals); old = {a.old}; 304492a = {a.b} ({a.b_sweeps}); "
             f"aa5a538 = {a.p} ({a.p_sweeps}); new = {a.new} ({a.new_sweeps})")
for lbl, key in [(l, k) for l, k, _ in CMP] + [("aa5a538 vs 304492a", "paa5a538_vs_304492a")]:
    for v in ROWS:
        for i in INTERVALS:
            cs = [r[key + "_pct"] for r in rows if r["row"] == v and r["interval"] == i]
            cs10 = [r[key + "_pct"] for r in rows if r["row"] == v and r["interval"] == i and r["crops"] >= 10]
            lines.append(f"  {lbl:18} {v:11} {i:11}: {min(cs):+.2f} % to {max(cs):+.2f} % (N >= 10: {min(cs10):+.2f} % to {max(cs10):+.2f} %)")
for lbl, key, other in CMP:
    fl = [r for r in rows if r[key + "_flag"]]
    ex = [r for r in rows if r[key + "_exceeds"]]
    lines.append(f"  {lbl}: flags (GPU-bound above 3 %, host-bound above 5 %) {len(fl)}; changes that exceed the larger spread {len(ex)} of {len(rows)}, "
                 f"of them with ranges not overlapping {sum(1 for r in ex if not r[key + '_overlap'])}")
    for r in fl:
        lines.append(f"    {lbl} N {r['crops']} {r['row']} {r['interval']}: {r[key + '_pct']:+.2f} % ({r['new_bound']}; spreads "
                     f"{r[other + '_spread_pct']:.2f} %, {r['new_spread_pct']:.2f} %)")
lines.append("  ratios (median of the per-sweep ratios): N, interval: opencv_cuda / fkl_batch old, 304492a, aa5a538, new | npp / fkl_batch old, 304492a, aa5a538, new")
for n in CROPS:
    for i in INTERVALS:
        def rat(runs, v):
            return statistics.median(r[(n, v, i)] / r[(n, "fkl_batch", i)] for r in runs)
        lines.append(f"    {n:3} {i:11}: {rat(OLD, 'opencv_cuda'):.3f} {rat(B, 'opencv_cuda'):.3f} {rat(P, 'opencv_cuda'):.3f} {rat(NEW, 'opencv_cuda'):.3f} | "
                     f"{rat(OLD, 'npp'):.3f} {rat(B, 'npp'):.3f} {rat(P, 'npp'):.3f} {rat(NEW, 'npp'):.3f}")
text = "\n".join(lines)
print(text)
if a.out:
    open(a.out, "w").write(text + "\n")
if a.md:
    open(a.md, "w").write("\n".join(md) + "\n")
if a.csv:
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
