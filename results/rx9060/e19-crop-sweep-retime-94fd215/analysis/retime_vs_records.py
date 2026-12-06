#!/usr/bin/env python3
"""The E19 crop sweep re-time after the pin move to FKL 94fd215, against the aa5a538 and 304492a re-times and the record (no GPU).

  retime_vs_records.py <analysis folder> <results/rx9060 of the checkout> <window-run folder>

../../e19-crop-sweep-retime-aa5a538/analysis/retime_vs_records.py with the aa5a538 re-time in place of the 9139ee0 re-time. The states:
  old   the record                   e19-crop-sweep/summary/, analysis/kernels-and-spin.tsv
  p304  the 304492a re-time (its B)  e19-crop-sweep-retime-304492a/summary/B/, analysis/kernels-and-spin-B.tsv
  paa5  the aa5a538 re-time          e19-crop-sweep-retime-aa5a538/summary/report/, summary/kernels-and-spin.tsv
  new   this window                  <analysis>/summary/ (the record's e19_crop_sweep_report.py on it), <analysis>/kernels-and-spin.tsv
and the checks CSVs of every run of this window. fkl_loop is left out (Oscar, 2026-11-20). Writes into <analysis>:
  retime.csv          per N, row (fkl_batch, rpp) and interval: each state's median of the three quiet runs' means and its spread
                      ((max - min) / median); new against paa5, against p304 and against old: the change; whether it exceeds the larger of
                      the two spreads; whether the two ranges of the three means (min to max) overlap; a flag when the change is above 3 %
                      where new is GPU-bound and above 5 % where it is host-bound (the coordinator's rule for this re-time, 2026-12-02); the
                      GPU- or host-bound label of new (kernel_only within 3 % of whole_call, the record's criterion)
  ratios-retime.csv   per N and interval: rpp / fkl_batch, the median (min-max) of the three per-run ratios: old, p304, paa5, new
  checks-identity.txt every run's checks CSV (its data rows) against the record's quiet-run1 checks at the same N
  kernels-retime.txt  the kernels per call and the spin coverage, new against paa5, p304 and the record
  retime-report.md    the tables in Markdown
  paper-data/e19_crop_sweep_times.csv, e19_crop_sweep_kernels.csv: the coordinator's package layout of 2026-11-26 (as RT-A1's paper-data)
"""
import csv
import os
import sys

A, R, W = sys.argv[1], sys.argv[2], sys.argv[3]
OLD = os.path.join(R, "e19-crop-sweep")
P304 = os.path.join(R, "e19-crop-sweep-retime-304492a")
PAA5 = os.path.join(R, "e19-crop-sweep-retime-aa5a538")
SWEEP = [1] + list(range(10, 151, 10))
ROWS = ["fkl_batch", "rpp"]
INTERVALS = ["whole_call", "kernel_only"]
FLAG = {"GPU": 3.0, "host": 5.0}
GPU = "rx9060"
RUNS = ["warmup", "quiet-run1", "quiet-run2", "quiet-run3", "rocprofv3"]
STATES = ["old", "p304", "paa5", "new"]
AGAINST = ["paa5", "p304", "old"]
LABEL = {"old": "old", "p304": "304492a", "paa5": "aa5a538", "new": "new"}


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def summ(folder):
    return {(int(r["crops"]), r["row"], r["interval"]): r for r in read(os.path.join(folder, "summary.csv"))}


def rats(folder):
    return {(int(r["crops"]), r["interval"]): r for r in read(os.path.join(folder, "ratios.csv"))}


def pct(new, old):
    return 100.0 * (new - old) / old


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


SRC = {"old": os.path.join(OLD, "summary"), "p304": os.path.join(P304, "summary", "B"), "paa5": os.path.join(PAA5, "summary", "report"),
       "new": os.path.join(A, "summary")}
S = {x: summ(SRC[x]) for x in STATES}
Q = {x: rats(SRC[x]) for x in STATES}
BOUND = {(int(r["crops"]), r["row"]): r["bound"] for r in read(os.path.join(A, "summary", "bound.csv"))}

retime = []
for n in SWEEP:
    for row in ROWS:
        for it in INTERVALS:
            s = {x: S[x][(n, row, it)] for x in STATES}
            v = {x: float(s[x]["median_of_means_ms"]) for x in STATES}
            sp = {x: float(s[x]["spread_pct"]) for x in STATES}
            lo = {x: float(s[x]["min_of_means_ms"]) for x in STATES}
            hi = {x: float(s[x]["max_of_means_ms"]) for x in STATES}
            bound = BOUND[(n, row)]
            r = {"crops": n, "row": row, "interval": it}
            for x in STATES:
                r[f"{x}_ms"], r[f"{x}_spread_pct"] = f"{v[x]:.6f}", f"{sp[x]:.2f}"
            for x in AGAINST:
                ch = pct(v["new"], v[x])
                r[f"new_vs_{x}_pct"] = f"{ch:+.2f}"
                r[f"new_vs_{x}_exceeds_spread"] = "yes" if abs(ch) > max(sp["new"], sp[x]) else "no"
                r[f"new_vs_{x}_ranges_overlap"] = "yes" if lo["new"] <= hi[x] and lo[x] <= hi["new"] else "no"
                r[f"new_vs_{x}_flag"] = "FLAG" if abs(ch) > FLAG[bound] else "no"
            r["bound_new"], r["flag_threshold_pct"] = bound, f"{FLAG[bound]:g}"
            retime.append(r)
write(os.path.join(A, "retime.csv"), retime)

ratios = []
for n in SWEEP:
    for it in INTERVALS:
        r = {"crops": n, "interval": it}
        for x in STATES:
            q = Q[x][(n, it)]
            r[f"{x}_median"], r[f"{x}_min"], r[f"{x}_max"] = q["median"], q["min"], q["max"]
        ratios.append(r)
write(os.path.join(A, "ratios-retime.csv"), ratios)


def data_rows(path):
    with open(path) as f:
        return [line.rstrip("\n") for line in f if not line.startswith("#")]


ident, same_count = [], 0
for run in RUNS:
    for n in SWEEP:
        mine = data_rows(os.path.join(W, run, f"n{n:03d}", "e19_batched_box_checks_GPU_AMD.csv"))
        rec = data_rows(os.path.join(OLD, "quiet-run1", f"n{n:03d}", "e19_batched_box_checks_GPU_AMD.csv"))
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(mine, rec)) if a != b]
        same = len(mine) == len(rec) and not diff
        same_count += same
        if not same:
            ident.append(f"{run} n{n:03d}: rows {len(mine)} against {len(rec)}; differing rows: " +
                         "; ".join(f"#{i}: {a!r} | record {b!r}" for i, a, b in diff[:4]))
with open(os.path.join(A, "checks-identity.txt"), "w") as f:
    f.write("Every run's checks CSV (the data rows: the header and the column names included, the # build lines left out) against the record's\n"
            "quiet-run1 checks CSV at the same N (e19-crop-sweep/quiet-run1/nNNN/e19_batched_box_checks_GPU_AMD.csv).\n")
    f.write(f"{same_count} of {len(RUNS) * len(SWEEP)} runs identical to the record's\n")
    f.write("\n".join(ident) + ("\n" if ident else ""))


def kern(path):
    with open(path) as f:
        return {(int(r["crops"]), r["row"]): r for r in csv.DictReader(f, delimiter="\t")}


K = {"old": kern(os.path.join(OLD, "analysis", "kernels-and-spin.tsv")), "p304": kern(os.path.join(P304, "analysis", "kernels-and-spin-B.tsv")),
     "paa5": kern(os.path.join(PAA5, "summary", "kernels-and-spin.tsv")), "new": kern(os.path.join(A, "kernels-and-spin.tsv"))}
x = "new"
ok = [k for k in K[x] if all(K[x][k][c] == K[x][k][c.replace("kernels", "expected")] for c in ("whole_call_kernels", "kernel_only_kernels"))]
cov = [k for k in K[x] if K[x][k]["covered"] == "100 of 100"]
cols = ("whole_call_kernels", "kernel_only_kernels", "covered")
same = {y: [k for k in K[x] if all(K[x][k][c] == K[y][k][c] for c in cols)] for y in AGAINST}
mn = min(K[x].values(), key=lambda r: float(r["margin_min_us"]))
klines = ["The kernels per timed range and the spin coverage (kernels-and-spin.tsv), new against the aa5a538 re-time, the 304492a re-time's B"
          " and the record:",
          f"new: {len(ok)} of {len(K[x])} (N, row) with the expected kernels; spin covers 100 of 100 in {len(cov)} of {len(K[x])}; kernels and "
          f"coverage as the aa5a538 re-time's in {len(same['paa5'])}, as the 304492a re-time's in {len(same['p304'])} and as the record's in "
          f"{len(same['old'])} of {len(K[x])}; smallest margin {mn['margin_min_us']} us ({mn['row']}, N = {mn['crops']})"]
with open(os.path.join(A, "kernels-retime.txt"), "w") as f:
    f.write("\n".join(klines) + "\n")

times = []
for n in SWEEP:
    for row in ROWS:
        for it in INTERVALS:
            s = S["new"][(n, row, it)]
            r = {"gpu": GPU, "crops": n, "row": row, "interval": it, "median_us": f"{1000 * float(s['median_of_means_ms']):.3f}",
                 "min_us": f"{1000 * float(s['min_of_means_ms']):.3f}", "max_us": f"{1000 * float(s['max_of_means_ms']):.3f}",
                 "spread_pct": s["spread_pct"], "ratio_row_over_fkl_batch_median": "", "ratio_min": "", "ratio_max": ""}
            if row != "fkl_batch":
                q = Q["new"][(n, it)]
                r["ratio_row_over_fkl_batch_median"], r["ratio_min"], r["ratio_max"] = q["median"], q["min"], q["max"]
            times.append(r)
write(os.path.join(A, "paper-data", "e19_crop_sweep_times.csv"), times)
kernels = [{"gpu": GPU, "crops": n, "row": row, "kernels_per_frame": f"{int(K['new'][(n, row)]['whole_call_kernels']) / 101:g}"}
           for n in SWEEP for row in ROWS]
write(os.path.join(A, "paper-data", "e19_crop_sweep_kernels.csv"), kernels)

md = ["# The E19 crop sweep re-time after the pin move to FKL 94fd215: old (e19-crop-sweep/) / 304492a (e19-crop-sweep-retime-304492a/, B) / "
      "aa5a538 (e19-crop-sweep-retime-aa5a538/) / new",
      "", "The median of the three quiet runs' means (ms) and its spread. new against aa5a538, 304492a and old: the change; x = it *exceeds* the",
      "larger of the two spreads; ov = the two ranges of the three means overlap; FLAG = above 3 % where new is GPU-bound, above 5 % where it is",
      "host-bound. Bound: kernel_only within 3 % of whole_call (the record's criterion).", ""]


def cell(r, y):
    return (f"{r[f'new_vs_{y}_pct']} %" + (" x" if r[f"new_vs_{y}_exceeds_spread"] == "yes" else "") +
            (" ov" if r[f"new_vs_{y}_ranges_overlap"] == "yes" else "") + (" FLAG" if r[f"new_vs_{y}_flag"] == "FLAG" else ""))


for row in ROWS:
    for it in INTERVALS:
        md += [f"## {row} {it}", "", "| N | old | 304492a | aa5a538 | new | new vs aa5a538 | new vs 304492a | new vs old | bound |",
               "|--:|--:|--:|--:|--:|--:|--:|--:|---|"]
        for r in [r for r in retime if r["row"] == row and r["interval"] == it]:
            md.append(f"| {r['crops']} | " + " | ".join(f"{float(r[x + '_ms']):.4f} ({r[x + '_spread_pct']} %)" for x in STATES) + " | " +
                      " | ".join(cell(r, y) for y in AGAINST) + f" | {r['bound_new']} |")
        md.append("")
md += ["## rpp / fkl_batch: the median (min-max) of the three per-run ratios", "", "| N | interval | old | 304492a | aa5a538 | new |",
       "|--:|---|--:|--:|--:|--:|"]
for r in ratios:
    md.append(f"| {r['crops']} | {r['interval']} | " + " | ".join(f"{float(r[x + '_median']):.2f} ({float(r[x + '_min']):.2f}-{float(r[x + '_max']):.2f})"
                                                        for x in STATES) + " |")
for name in ("checks-identity.txt", "kernels-retime.txt"):
    md += ["", f"## {name}", "", "```", open(os.path.join(A, name)).read().rstrip("\n")[:6000], "```"]
md += ["", "## Flags, of " + f"{len(retime)} (N, row, interval): " +
       ", ".join(f"{sum(r[f'new_vs_{y}_flag'] == 'FLAG' for r in retime)} new vs {LABEL[y]}" for y in AGAINST), ""]
for r in retime:
    f = [y for y in AGAINST if r[f"new_vs_{y}_flag"] == "FLAG"]
    if f:
        md.append(f"- N = {r['crops']} {r['row']} {r['interval']} ({r['bound_new']}-bound, threshold {r['flag_threshold_pct']} %): " +
                  ", ".join(f"new vs {LABEL[y]} {r[f'new_vs_{y}_pct']} %" + (" FLAG" if y in f else "") for y in AGAINST))
with open(os.path.join(A, "retime-report.md"), "w") as f:
    f.write("\n".join(md) + "\n")
print("\n".join(md))
