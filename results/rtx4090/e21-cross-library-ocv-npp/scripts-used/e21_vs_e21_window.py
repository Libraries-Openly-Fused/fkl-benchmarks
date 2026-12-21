#!/usr/bin/env python3
"""E21-OCV-NPP: every C++ row of this window against the E21 window of 2026-12-04 (CPU only, read-only).

  e21_vs_e21_window.py <old summary.csv> <new summary.csv> --csv <out.csv> --out <out.txt>

<old summary.csv>: results/rtx4090/e21-cross-library/analysis/summary.csv (the 2026-12-04 window: main 145e6f0, FKL aa5a538);
<new summary.csv>: this window's analysis/summary.csv (scripts-used/e21_summary.py). Per row and N that both have (the six C++ rows of E21;
opencv_percrop and npp are new and have no old value), for whole_call and for kernel_only:
  old, new          the medians of the three quiet runs (whole_call) or of the three nsys runs (kernel_only)
  change_pct        (new - old) / old x 100
  spread_old/new    each window's spread (largest minus smallest run mean, % of its median)
  kernel_share      the row's kernel_only median over its whole_call median in the new window
  bound             GPU if kernel_share is at least 0.5, else host (data only; a share near 0.5 is near the line, the README says so)
  threshold_pct     3 for a GPU-bound row, 5 for a host-bound row (the report rule of these records); kernel_only always 3
  exceeds           "yes" if |change_pct| is above the threshold AND above both windows' spreads, else "no"
No cause is computed: the README says what changed between the two windows (FKL aa5a538 -> ad1dbbb, the main commit, the new rows) and
whether that is shown to be the cause.
"""
import argparse
import csv
import sys

ap = argparse.ArgumentParser()
ap.add_argument("old")
ap.add_argument("new")
ap.add_argument("--csv", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def rows_of(path):
    return {(int(x["n"]), x["row"]): x for x in csv.DictReader(l for l in open(path) if not l.startswith("#"))}


old, new = rows_of(a.old), rows_of(a.new)
keys = [k for k in new if k in old]
only_new = sorted(k for k in new if k not in old)
only_old = sorted(k for k in old if k not in new and k[1] in ("fkl", "fkl_half_pixel", "hand_cuda", "thrust_per_crop", "thrust_batch",
                                                                 "thrust_batch_table"))
out = []
for k in keys:
    o, n = old[k], new[k]
    share = float(n["kernel_only_median_us"]) / float(n["whole_call_median_us"])
    bound = "GPU" if share >= 0.5 else "host"
    for metric in ("whole_call", "kernel_only"):
        ov, nv = float(o[f"{metric}_median_us"]), float(n[f"{metric}_median_us"])
        so, sn = float(o[f"{metric}_spread_pct"]), float(n[f"{metric}_spread_pct"])
        ch = (nv - ov) / ov * 100
        thr = 3.0 if (metric == "kernel_only" or bound == "GPU") else 5.0
        out.append({"n": k[0], "row": k[1], "metric": metric, "old_us": f"{ov:.3f}", "new_us": f"{nv:.3f}", "change_pct": f"{ch:+.2f}",
                    "spread_old_pct": f"{so:.2f}", "spread_new_pct": f"{sn:.2f}", "kernel_share": f"{share:.3f}", "bound": bound, "threshold_pct": f"{thr:.0f}",
                    "exceeds": "yes" if abs(ch) > thr and abs(ch) > so and abs(ch) > sn else "no"})
with open(a.csv, "w", newline="") as f:
    f.write(f"# E21-OCV-NPP: the C++ rows against the E21 window of 2026-12-04; old {a.old}; new {a.new}\n")
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(out)
with open(a.out, "w") as f:
    f.write("N    row                 metric       old (us)    new (us)  change %  spread old/new %  share  bound  thr %  exceeds\n")
    for x in out:
        f.write(f"{x['n']:<4d} {x['row']:19s} {x['metric']:11s} {x['old_us']:>10s} {x['new_us']:>10s} {x['change_pct']:>8s}  "
                f"{x['spread_old_pct']:>6s} / {x['spread_new_pct']:<6s}  {x['kernel_share']:>5s}  {x['bound']:5s}  {x['threshold_pct']:>4s}   {x['exceeds']}\n")
    f.write(f"rows only in the new window: {only_new}\n")
    f.write("problems: " + (f"C++ rows of the old window missing in the new: {only_old}" if only_old else "none") + "\n")
print(open(a.out).read())
sys.exit(1 if only_old else 0)
