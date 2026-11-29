#!/usr/bin/env python3
"""The E19 crop sweep re-time after the pin move to FKL 9139ee0, against the 304492a re-time and the record (no GPU).

  retime_vs_records.py <analysis folder> <results/rx9060 of the checkout> <window-run folder>

RT-A1's retime_report.py (results/rx9060/e19-crop-sweep-retime-304492a/analysis/) for one binary. Reads <analysis>/summary/ (the record's
e19_crop_sweep_report.py on this window), <analysis>/kernels-and-spin.tsv, the 304492a re-time's summary/B and analysis/kernels-and-spin-B.tsv
(its B: main 73a9650 with FKL 304492a), the record's summary/ and analysis/kernels-and-spin.tsv (e19-crop-sweep), and the checks CSVs of every
run of this window. fkl_loop is left out (Oscar, 2026-11-20). Writes into <analysis>:
  retime.csv          per N, row (fkl_batch, rpp) and interval: old (the record), p304 (the 304492a re-time's B) and new, each the median of the
                      three quiet runs' means and its spread ((max - min) / median); new against p304 and new against old: the change, whether
                      it exceeds the larger of the two spreads, and a flag above 3 %; the GPU- or host-bound label of new (kernel_only within
                      3 % of whole_call)
  ratios-retime.csv   per N and interval: rpp / fkl_batch, the median (min-max) of the three per-run ratios: old, p304, new
  checks-identity.txt every run's checks CSV (its data rows) against the record's quiet-run1 checks at the same N
  kernels-retime.txt  the kernels per call and the spin coverage, new against p304 and the record
  retime-report.md    the tables in Markdown
  paper-data/e19_crop_sweep_times.csv, e19_crop_sweep_kernels.csv: the coordinator's package layout of 2026-11-26 (as RT-A1's paper-data)
"""
import csv
import os
import sys

A, R, W = sys.argv[1], sys.argv[2], sys.argv[3]
OLD = os.path.join(R, "e19-crop-sweep")
P304 = os.path.join(R, "e19-crop-sweep-retime-304492a")
SWEEP = [1] + list(range(10, 151, 10))
ROWS = ["fkl_batch", "rpp"]
INTERVALS = ["whole_call", "kernel_only"]
FLAG = 3.0
GPU = "rx9060"
RUNS = ["warmup", "quiet-run1", "quiet-run2", "quiet-run3", "rocprofv3"]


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


def compare(new, newsp, old, oldsp):
    ch = pct(new, old)
    return ch, abs(ch) > max(newsp, oldsp), abs(ch) > FLAG


SRC = {"old": os.path.join(OLD, "summary"), "p304": os.path.join(P304, "summary", "B"), "new": os.path.join(A, "summary")}
S = {x: summ(f) for x, f in SRC.items()}
Q = {x: rats(f) for x, f in SRC.items()}
BOUND = {(int(r["crops"]), r["row"]): r["bound"] for r in read(os.path.join(A, "summary", "bound.csv"))}

retime = []
for n in SWEEP:
    for row in ROWS:
        for it in INTERVALS:
            v = {x: float(S[x][(n, row, it)]["median_of_means_ms"]) for x in S}
            sp = {x: float(S[x][(n, row, it)]["spread_pct"]) for x in S}
            np_ = compare(v["new"], sp["new"], v["p304"], sp["p304"])
            no = compare(v["new"], sp["new"], v["old"], sp["old"])
            retime.append({"crops": n, "row": row, "interval": it,
                           "old_ms": f"{v['old']:.6f}", "old_spread_pct": f"{sp['old']:.2f}", "p304_ms": f"{v['p304']:.6f}",
                           "p304_spread_pct": f"{sp['p304']:.2f}", "new_ms": f"{v['new']:.6f}", "new_spread_pct": f"{sp['new']:.2f}",
                           "new_vs_p304_pct": f"{np_[0]:+.2f}", "new_vs_p304_exceeds_spread": "yes" if np_[1] else "no",
                           "new_vs_p304_flag": "FLAG" if np_[2] else "no",
                           "new_vs_old_pct": f"{no[0]:+.2f}", "new_vs_old_exceeds_spread": "yes" if no[1] else "no",
                           "new_vs_old_flag": "FLAG" if no[2] else "no", "bound_new": BOUND[(n, row)]})
write(os.path.join(A, "retime.csv"), retime)

ratios = []
for n in SWEEP:
    for it in INTERVALS:
        r = {"crops": n, "interval": it}
        for x in ("old", "p304", "new"):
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
     "new": kern(os.path.join(A, "kernels-and-spin.tsv"))}
x = "new"
ok = [k for k in K[x] if all(K[x][k][c] == K[x][k][c.replace("kernels", "expected")] for c in ("whole_call_kernels", "kernel_only_kernels"))]
cov = [k for k in K[x] if K[x][k]["covered"] == "100 of 100"]
cols = ("whole_call_kernels", "kernel_only_kernels", "covered")
same_old = [k for k in K[x] if all(K[x][k][c] == K["old"][k][c] for c in cols)]
same_p304 = [k for k in K[x] if all(K[x][k][c] == K["p304"][k][c] for c in cols)]
mn = min(K[x].values(), key=lambda r: float(r["margin_min_us"]))
klines = ["The kernels per timed range and the spin coverage (kernels-and-spin.tsv), new against the 304492a re-time's B and the record:",
          f"new: {len(ok)} of {len(K[x])} (N, row) with the expected kernels; spin covers 100 of 100 in {len(cov)} of {len(K[x])}; kernels and "
          f"coverage as the 304492a re-time's in {len(same_p304)} and as the record's in {len(same_old)} of {len(K[x])}; smallest margin "
          f"{mn['margin_min_us']} us ({mn['row']}, N = {mn['crops']})"]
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

md = ["# The E19 crop sweep re-time after the pin move to FKL 9139ee0: old (e19-crop-sweep/) / 304492a (e19-crop-sweep-retime-304492a/, B) / new",
      "", "The median of the three quiet runs' means (ms) and its spread. new against 304492a and new against old: the change; *exceeds* = larger",
      "than the larger of the two spreads; FLAG = above 3 %. Bound: kernel_only within 3 % of whole_call (the record's criterion).", ""]
for row in ROWS:
    for it in INTERVALS:
        md += [f"## {row} {it}", "", "| N | old | 304492a | new | new vs 304492a | exceeds? | flag | new vs old | exceeds? | flag | bound |",
               "|--:|--:|--:|--:|--:|---|---|--:|---|---|---|"]
        for r in [r for r in retime if r["row"] == row and r["interval"] == it]:
            md.append(f"| {r['crops']} | {float(r['old_ms']):.4f} ({r['old_spread_pct']} %) | {float(r['p304_ms']):.4f} ({r['p304_spread_pct']} %) | "
                      f"{float(r['new_ms']):.4f} ({r['new_spread_pct']} %) | {r['new_vs_p304_pct']} % | {r['new_vs_p304_exceeds_spread']} | "
                      f"{r['new_vs_p304_flag']} | {r['new_vs_old_pct']} % | {r['new_vs_old_exceeds_spread']} | {r['new_vs_old_flag']} | {r['bound_new']} |")
        md.append("")
md += ["## rpp / fkl_batch: the median (min-max) of the three per-run ratios", "", "| N | interval | old | 304492a | new |", "|--:|---|--:|--:|--:|"]
for r in ratios:
    md.append(f"| {r['crops']} | {r['interval']} | " + " | ".join(f"{float(r[x + '_median']):.2f} ({float(r[x + '_min']):.2f}-{float(r[x + '_max']):.2f})"
                                                        for x in ("old", "p304", "new")) + " |")
for name in ("checks-identity.txt", "kernels-retime.txt"):
    md += ["", f"## {name}", "", "```", open(os.path.join(A, name)).read().rstrip("\n")[:6000], "```"]
flags = [r for r in retime if r["new_vs_p304_flag"] == "FLAG" or r["new_vs_old_flag"] == "FLAG"]
md += ["", f"## Flags: {sum(r['new_vs_p304_flag'] == 'FLAG' for r in retime)} new vs 304492a, {sum(r['new_vs_old_flag'] == 'FLAG' for r in retime)} "
       f"new vs old, of {len(retime)} (N, row, interval)", ""]
for r in flags:
    md.append(f"- N = {r['crops']} {r['row']} {r['interval']}: new vs 304492a {r['new_vs_p304_pct']} % ({r['new_vs_p304_flag']}), "
              f"new vs old {r['new_vs_old_pct']} % ({r['new_vs_old_flag']})")
with open(os.path.join(A, "retime-report.md"), "w") as f:
    f.write("\n".join(md) + "\n")
print("\n".join(md))
