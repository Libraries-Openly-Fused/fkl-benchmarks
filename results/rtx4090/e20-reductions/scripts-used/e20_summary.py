#!/usr/bin/env python3
"""WIN-4090: the summary of the E20 window on the RTX 4090 (CPU only: reads the CSVs the program wrote; nothing is run).

  e20_summary.py <window folder> --out-dir <analysis folder>

Reads <window>/quiet-run1..3/e20_reductions.csv (the times used) and e20_reductions_checks.csv, and the unused and nsys runs for reference.
  1. provenance: the header lines (repo, fkl, cvGPUSpeedup, FastNPP, nvcc, gpu, driver) must be the same in every run; they are reported once;
  2. checks: every line of every run's checks CSV (2 frames x 16 N x 5 rows x 8 statistics) has ok = yes; the lines per run, the lines not ok
     (listed), and the lines whose differing_from_the_other_sampling is above 0 (the check tells the two samplings apart);
  3. times (e20-summary.csv): for every N, row and interval, the mean of 100 calls of each quiet run in us, the median of the three, the min,
     the max and the spread ((max - min) / median, %); the unused and nsys runs' values (not used); library_calls and
     intermediate_image_bytes (they must be the same in every run); bound: whole_call / kernel_only of the medians beyond 3 % of 1 = host-bound;
     within 3 % = GPU-bound only if the traced run (--trace) shows the spin covering every kernel_only call of that row and N, otherwise "not
     determined" (kernel_only then holds host work too); the cell (N = 1, fkl, whole_call) is marked: it is the first interval of every run;
  4. ratios (e20-ratios.csv): the pairs of the paper, opencv_cuda / fkl, thrust / fkl and npp / fkl_half_pixel, and fkl_half_pixel / fkl
     (information), for every N and interval: the ratio of the two means in each quiet run, and the median (min - max) of the three;
  5. e20-report.txt and e20-tables.md: the same, readable.
No cause is named. Exit 1 when a check is not ok, the checks are not the expected 1,280 lines, a run or a cell is missing, a time is not a
positive finite number, or the provenance differs between runs.
"""
import argparse
import csv
import math
import os
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("window"); ap.add_argument("--out-dir", required=True)
ap.add_argument("--trace", help="e20-trace.csv of the nsys run (e20_trace.py): a cell is GPU-bound only if the spin covered every kernel_only call there")
a = ap.parse_args()
ROWS = ["fkl", "fkl_half_pixel", "opencv_cuda", "npp", "thrust"]
INTERVALS = ["whole_call", "kernel_only"]
CROPS = [1] + list(range(10, 151, 10))
QUIET = ["quiet-run1", "quiet-run2", "quiet-run3"]
REF = ["unused", "nsys"]
PAIRS = [("opencv_cuda", "fkl"), ("thrust", "fkl"), ("npp", "fkl_half_pixel"), ("fkl_half_pixel", "fkl")]
PROV = ("repo", "fkl", "cvGPUSpeedup", "FastNPP", "nvcc", "gpu", "nvidia-smi driver", "cuda driver api")
STATS = ["minimum", "maximum", "non_zero", "sum", "sum_of_squares", "mean", "variance", "std_dev"]
FRAMES = ["probe", "benchmark"]
FIRST = (1, "fkl", "whole_call")   # the first interval of every complete run (marked as that only)
problems = []


def read(run, name):
    p = os.path.join(a.window, run, name)
    if not os.path.exists(p):
        if run in QUIET:   # the unused and nsys runs are for reference only
            problems.append(f"{p}: missing")
        return {}, []
    lines = open(p).read().splitlines()
    if any(l.startswith("# INCOMPLETE") for l in lines):
        problems.append(f"{p}: INCOMPLETE")
    head = {}
    for l in lines:
        if l.startswith("# ") and ": " in l:
            k, v = l[2:].split(": ", 1)
            head[k] = v
    return head, list(csv.DictReader(l for l in lines if not l.startswith("#")))


times, checks, heads = {}, {}, {}
for run in QUIET + REF:
    h, rows = read(run, "e20_reductions.csv")
    heads[run] = h
    times[run] = {(int(r["crops"]), r["version"], r["interval"]): r for r in rows}
    hc, rc = read(run, "e20_reductions_checks.csv")
    checks[run] = rc
    heads[run + "/checks"] = hc
# 1. provenance
prov = {}
for k in PROV:
    vals = {run: h.get(k) for run, h in heads.items() if h}
    distinct = set(vals.values())
    prov[k] = sorted(distinct, key=str)
    if len(distinct) != 1:
        problems.append(f"provenance '{k}' differs between the runs: {vals}")
# 2. checks
chk_lines = []
for run in QUIET + [r for r in REF if checks[r]]:
    rc = checks[run]
    bad = [r for r in rc if r.get("ok") != "yes"]
    told = sum(1 for r in rc if r.get("differing_from_the_other_sampling") not in ("0", "", None))
    frames = sorted({r["frame"] for r in rc}); ns = sorted({int(r["crops"]) for r in rc})
    chk_lines.append(f"{run}: {len(rc)} check lines (frames {frames}, {len(ns)} N, rows {sorted({r['version'] for r in rc})}); not ok: {len(bad)}; "
                     f"lines that differ from the other sampling's reference: {told}")
    for r in bad[:20]:
        chk_lines.append(f"  NOT OK {run}: " + ",".join(f"{k}={v}" for k, v in r.items()))
    if bad:
        problems.append(f"{run}: {len(bad)} check lines not ok")
    if run in QUIET:
        want = {(n, f, v, st) for n in CROPS for f in FRAMES for v in ROWS for st in STATS}
        have = [(int(r["crops"]), r["frame"], r["version"], r["statistic"]) for r in rc]
        if set(have) != want or len(have) != len(want):
            problems.append(f"{run}: the checks are not exactly 16 N x 2 frames x 5 rows x 8 statistics ({len(have)} lines; missing "
                            f"{sorted(want - set(have))[:3]}; not expected {sorted(set(have) - want)[:3]}; repeated {len(have) - len(set(have))})")
# 3. times
summary = []
for n in CROPS:
    for v in ROWS:
        for i in INTERVALS:
            vals, meta = [], set()
            for run in QUIET:
                r = times[run].get((n, v, i))
                if r is None:
                    problems.append(f"{run}: no time for N {n}, {v}, {i}"); continue
                try:
                    x = float(r["mean_ms"]) * 1000.0
                except ValueError:
                    x = float("nan")
                if not math.isfinite(x) or x <= 0:
                    problems.append(f"{run}: N {n}, {v}, {i}: mean_ms '{r['mean_ms']}' is not a positive finite number"); continue
                vals.append(x)
                meta.add((r["sampling"], r["library_calls"], r["intermediate_image_bytes"], r["iterations"], r["spin_us"]))
            if len(vals) != 3:
                continue
            if len(meta) != 1:
                problems.append(f"N {n}, {v}, {i}: library_calls / intermediate_image_bytes / iterations differ between the runs: {meta}")
            sampling, calls, inter, iters, spin = sorted(meta)[0]
            med = statistics.median(vals)
            rec = dict(crops=n, row=v, interval=i, sampling=sampling, library_calls=calls, intermediate_image_bytes=inter, iterations=iters,
                       spin_us=spin, run1_us=vals[0], run2_us=vals[1], run3_us=vals[2], median_us=med, min_us=min(vals), max_us=max(vals),
                       spread_pct=(max(vals) - min(vals)) / med * 100.0)
            for run in REF:
                r = times[run].get((n, v, i))
                rec[run + "_us"] = float(r["mean_ms"]) * 1000.0 if r else ""
            summary.append(rec)
med = {(r["crops"], r["row"], r["interval"]): r["median_us"] for r in summary}
cover = {}
if a.trace:
    for t in csv.DictReader(open(a.trace)):
        if t["interval"] == "kernel_only":
            cover[(int(t["crops"]), t["row"])] = (int(t["covered"]), int(t["calls_behind_spin"]))
for r in summary:
    w, k = med.get((r["crops"], r["row"], "whole_call")), med.get((r["crops"], r["row"], "kernel_only"))
    r["whole_over_kernel"] = w / k if w and k else ""
    cv = cover.get((r["crops"], r["row"]))
    r["spin_covered_in_trace"] = f"{cv[0]} of {cv[1]}" if cv else ""
    if not (w and k):
        r["bound"] = ""
    elif abs(w / k - 1.0) > 0.03:
        r["bound"] = "host-bound"
    elif not a.trace:
        r["bound"] = "GPU-bound (whole/kernel within 3 %; not checked against the trace)"
    elif cv and cv[0] == cv[1]:
        r["bound"] = "GPU-bound"
    else:
        r["bound"] = (f"not determined: whole/kernel within 3 %, but kernel_only holds host work (spin covered "
                      f"{cv[0] if cv else '?'} of {cv[1] if cv else '?'} calls in the traced run)")
    r["note"] = "the first interval of every run" if (r["crops"], r["row"], r["interval"]) == FIRST else ""
# 4. ratios
ratios = []
for n in CROPS:
    for i in INTERVALS:
        for num, den in PAIRS:
            per = []
            for run in QUIET:
                x, y = times[run].get((n, num, i)), times[run].get((n, den, i))
                if x and y:
                    per.append(float(x["mean_ms"]) / float(y["mean_ms"]))
            if len(per) == 3:
                ratios.append(dict(crops=n, interval=i, pair=f"{num}/{den}", run1=per[0], run2=per[1], run3=per[2], median=statistics.median(per),
                                   min=min(per), max=max(per)))
os.makedirs(a.out_dir, exist_ok=True)
F1 = ["crops", "row", "interval", "sampling", "library_calls", "intermediate_image_bytes", "iterations", "spin_us", "run1_us", "run2_us", "run3_us",
      "median_us", "min_us", "max_us", "spread_pct", "whole_over_kernel", "spin_covered_in_trace", "bound", "note", "unused_us", "nsys_us"]
with open(os.path.join(a.out_dir, "e20-summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, F1); w.writeheader(); w.writerows(summary)
with open(os.path.join(a.out_dir, "e20-ratios.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, ["crops", "interval", "pair", "run1", "run2", "run3", "median", "min", "max"]); w.writeheader(); w.writerows(ratios)
# 5. readable
md = ["# E20 on the RTX 4090: medians of three quiet runs (us), and the paper's pairs", ""]
for i in INTERVALS:
    md += [f"## {i}: median us (spread %)", "", "| N | " + " | ".join(ROWS) + " |", "|---|" + "---|" * len(ROWS)]
    for n in CROPS:
        cells = []
        for v in ROWS:
            r = next((x for x in summary if x["crops"] == n and x["row"] == v and x["interval"] == i), None)
            cells.append(f"{r['median_us']:.2f} ({r['spread_pct']:.1f} %)" if r else "-")
        md.append(f"| {n} | " + " | ".join(cells) + " |")
    md += ["", f"## {i}: ratios, median (min - max) of the three runs", "", "| N | " + " | ".join(f"{p[0]} / {p[1]}" for p in PAIRS) + " |",
           "|---|" + "---|" * len(PAIRS)]
    for n in CROPS:
        cells = []
        for num, den in PAIRS:
            r = next((x for x in ratios if x["crops"] == n and x["interval"] == i and x["pair"] == f"{num}/{den}"), None)
            cells.append(f"{r['median']:.2f} ({r['min']:.2f} - {r['max']:.2f})" if r else "-")
        md.append(f"| {n} | " + " | ".join(cells) + " |")
    md.append("")
host = [r for r in summary if r["bound"] == "host-bound" and r["interval"] == "whole_call"]
rep = ["E20 reductions on the RTX 4090, the window's summary (e20_summary.py)", "", "provenance (the same in every run unless listed below):"]
rep += [f"  {k}: {' | '.join(str(x) for x in v)}" for k, v in prov.items()]
rep += ["", "checks:"] + ["  " + l for l in chk_lines]
rep += ["", f"times: {len(summary)} cells of {len(CROPS) * len(ROWS) * len(INTERVALS)} (N x row x interval), medians of 3 quiet runs; "
        f"largest spread {max((r['spread_pct'] for r in summary), default=0):.2f} %; cells above 3 %: "
        f"{sum(1 for r in summary if r['spread_pct'] > 3.0)}",
        f"host-bound rows (whole_call / kernel_only beyond 3 %): " + (", ".join(f"{r['row']} N {r['crops']} ({r['whole_over_kernel']:.3f})" for r in host) or "none"),
        f"not determined (kernel_only holds host work in the traced run): " + (", ".join(f"{r['row']} N {r['crops']}" for r in summary
            if r["interval"] == "whole_call" and r["bound"].startswith("not determined")) or "none"),
        f"marked: N {FIRST[0]} {FIRST[1]} {FIRST[2]} is the first interval of every run; the N = 1 pairs with fkl use it"]
rep += ["", "\n".join(md)]
if problems:
    rep += ["", "PROBLEMS:"] + ["  " + p for p in problems]
open(os.path.join(a.out_dir, "e20-report.txt"), "w").write("\n".join(rep) + "\n")
open(os.path.join(a.out_dir, "e20-tables.md"), "w").write("\n".join(md) + "\n")
print("\n".join(rep[:rep.index("\n".join(md))]))
if problems:
    print("PROBLEMS:\n  " + "\n  ".join(problems))
raise SystemExit(1 if problems else 0)
