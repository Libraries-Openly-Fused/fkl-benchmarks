#!/usr/bin/env python3
"""E21-TRITON-HALIDE: the summary of the window e21-cross-library-triton-halide (CPU only, read-only on the window's files). E21's
e21_summary.py (results/rtx4090/e21-cross-library/scripts-used/) with the programs cpp (the control rows fkl and fkl_half_pixel), triton and
halide, the module loads per timed call (api_module_loads of e21_nsys_calls.py), and old / new for every row that the E21 record has (--old).

  e21th_summary.py <window folder> <analysis folder> [--quiet quiet-run] [--nsys nsys-run] [--old <E21 record summary.csv>] --csv <summary.csv>
                   --md <summary.md> --out <summary.txt>

Inputs: the window's run folders (<window>/<run>/<program>/e21_<program>_timing.csv, e21_torch_compiles.csv, load.txt), the window's
gpu_clocks.csv, and, in the analysis folder, pairs.csv (e21_compare_outputs.py on the check pass) and nsys/<run>-<program>-rows.csv
(e21_nsys_calls.py on every nsys run). Runs whose folder name starts with --quiet (default quiet-run) give whole_call; runs that start with
--nsys (default nsys-run) give kernel_only, the span and the counts per call. The other runs (check-pass, unused) are not used here.
Per row and N:
  whole_call       the mean of the 100 timed calls of every quiet run; the median of the runs' means; the spread = the largest minus the
                   smallest run mean, in % of the median; the smallest minimum and the largest maximum of any run
  kernel_only      the same from the nsys runs (the per-call sum of the call's GPU activities), and the span's median
  counts           kernels, memcpy, memset and the API launches, copies, sets and waits per call: the smallest and largest over every call of
                   every nsys run ("a-b", or one number when equal)
  vs pair          the row's median over its pair's median (whole_call and kernel_only), and the largest |diff| of its check-pass outputs from
                   its pair's (P0 and P1) with the flag (above 1e-4 output units)
  recompiled       "yes" if any quiet or nsys run marked the row recompiled_during_timing
  intermediate     the intermediate bytes of the first quiet run (the C++ rows 0 by construction; tvm not measured)
  old              --old (the E21 record's analysis/summary.csv, #94): the record's whole_call and kernel_only medians and spreads of the same row
                   and N, and new / old - 1 in % (the control rows fkl and fkl_half_pixel; data only)
Clock: for every run and program, the readings of gpu_clocks.csv inside the process's start and end (load.txt): their number, the SM clock's
minimum, median and maximum, and the share of readings at the window's highest SM clock. Data only; no cause is claimed.
Exit 1 if a quiet run or an nsys run misses a row or N that another has.
"""
import argparse
import collections
import csv
import datetime
import glob
import os
import statistics
import sys

ap = argparse.ArgumentParser()
ap.add_argument("window")
ap.add_argument("analysis")
ap.add_argument("--quiet", default="quiet-run")
ap.add_argument("--nsys", default="nsys-run")
ap.add_argument("--old")
ap.add_argument("--csv", required=True)
ap.add_argument("--md", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
PROGRAMS = ("cpp", "triton", "halide")
ORDER = ["fkl", "fkl_half_pixel", "triton", "halide"]
problems = []


def rows_of(path):
    return list(csv.DictReader(l for l in open(path) if not l.startswith("#")))


runs = sorted(d for d in os.listdir(a.window) if os.path.isdir(os.path.join(a.window, d)))
quiet = [r for r in runs if r.startswith(a.quiet)]
nsys = [r for r in runs if r.startswith(a.nsys)]
whole = collections.defaultdict(dict)       # (n, row) -> run -> timing row
pair_of, sampling_of, recompiled = {}, {}, collections.defaultdict(set)
for r in quiet + nsys:
    for p in PROGRAMS:
        for x in rows_of(os.path.join(a.window, r, p, f"e21_{p}_timing.csv")):
            k = (int(x["n"]), x["row"])
            if r in quiet:
                whole[k][r] = x
            pair_of[k] = x["pair"] if x["pair"] != "-" else ""
            sampling_of[k] = x["sampling"]
            if x.get("recompiled_during_timing") == "yes":
                recompiled[k].add(r)
kern = collections.defaultdict(dict)        # (n, row) -> run -> nsys rows-CSV row
for r in nsys:
    for p in PROGRAMS:
        f = os.path.join(a.analysis, "nsys", f"{r}-{p}-rows.csv")
        for x in rows_of(f):
            kern[(int(x["n"]), x["row"])][r] = x
pairs = collections.defaultdict(list)
pf = os.path.join(a.analysis, "pairs.csv")
if os.path.exists(pf):
    for x in rows_of(pf):
        pairs[(int(x["n"]), x["row"])].append((float(x["max_abs_diff"]), x["flagged"]))
old = {}
if a.old:
    for x in rows_of(a.old):
        old[(int(x["n"]), x["row"])] = x
keys = sorted(set(whole) | set(kern), key=lambda k: (k[0], ORDER.index(k[1]) if k[1] in ORDER else 99))
for k in keys:
    if quiet and set(whole[k]) != set(quiet):
        problems.append(f"{k}: whole_call missing in {sorted(set(quiet) - set(whole[k]))}")
    if nsys and set(kern[k]) != set(nsys):
        problems.append(f"{k}: kernel_only missing in {sorted(set(nsys) - set(kern[k]))}")


def med_spread(values):
    if not values:
        return None, None
    m = statistics.median(values)
    return m, (max(values) - min(values)) / m * 100 if m else float("nan")


COUNTS = ("kernels", "memcpy", "memset", "api_kernel_launches", "api_graph_launches", "api_memcpy", "api_memset", "api_waits", "api_module_loads")
out = []
for k in keys:
    n, row = k
    wm = [float(whole[k][r]["mean_us"]) for r in quiet if r in whole[k]]
    wmin = min((float(whole[k][r]["min_us"]) for r in quiet if r in whole[k]), default=None)
    wmax = max((float(whole[k][r]["max_us"]) for r in quiet if r in whole[k]), default=None)
    km = [float(kern[k][r]["kernel_only_mean_us"]) for r in nsys if r in kern[k]]
    sm = [float(kern[k][r]["span_mean_us"]) for r in nsys if r in kern[k]]
    wmed, wspread = med_spread(wm)
    kmed, kspread = med_spread(km)
    counts = {}
    for c in COUNTS:
        lo = min((int(kern[k][r][f"{c}_min"]) for r in nsys if r in kern[k]), default=None)
        hi = max((int(kern[k][r][f"{c}_max"]) for r in nsys if r in kern[k]), default=None)
        counts[c] = "-" if lo is None else (str(lo) if lo == hi else f"{lo}-{hi}")
    pair = pair_of.get(k, "")
    pk = (n, pair)
    pw = statistics.median([float(whole[pk][r]["mean_us"]) for r in quiet if r in whole.get(pk, {})]) if pair and whole.get(pk) else None
    pkm = statistics.median([float(kern[pk][r]["kernel_only_mean_us"]) for r in nsys if r in kern.get(pk, {})]) if pair and kern.get(pk) else None
    pd = pairs.get(k, [])
    first = whole[k].get(quiet[0], {}) if quiet else {}
    o = old.get(k, {})
    ow = float(o["whole_call_median_us"]) if o.get("whole_call_median_us") else None
    ok_ = float(o["kernel_only_median_us"]) if o.get("kernel_only_median_us") else None
    out.append({
        "n": n, "row": row, "pair": pair or "-", "sampling": sampling_of.get(k, ""),
        **{f"whole_call_mean_us_{r}": f"{float(whole[k][r]['mean_us']):.3f}" if r in whole[k] else "" for r in quiet},
        "whole_call_median_us": f"{wmed:.3f}" if wmed is not None else "", "whole_call_spread_pct": f"{wspread:.2f}" if wspread is not None else "",
        "whole_call_min_us": f"{wmin:.3f}" if wmin is not None else "", "whole_call_max_us": f"{wmax:.3f}" if wmax is not None else "",
        **{f"kernel_only_mean_us_{r}": kern[k][r]["kernel_only_mean_us"] if r in kern[k] else "" for r in nsys},
        "kernel_only_median_us": f"{kmed:.3f}" if kmed is not None else "", "kernel_only_spread_pct": f"{kspread:.2f}" if kspread is not None else "",
        "span_median_us": f"{statistics.median(sm):.3f}" if sm else "",
        **{f"{c}_per_call": counts[c] for c in COUNTS},
        "whole_call_vs_pair": f"{wmed / pw:.4f}" if pw and wmed else "",
        "kernel_only_vs_pair": f"{kmed / pkm:.4f}" if pkm and kmed else "",
        "pair_max_abs_diff": f"{max(d for d, _ in pd):.3e}" if pd else "",
        "pair_flagged": ("yes" if any(f == "yes" for _, f in pd) else "no") if pd else "",
        "recompiled_during_timing": "yes (" + " ".join(sorted(recompiled[k])) + ")" if recompiled[k] else "no",
        "intermediate_bytes": first.get("intermediate_bytes", ""),
        "old_whole_call_median_us": f"{ow:.3f}" if ow else "", "old_whole_call_spread_pct": o.get("whole_call_spread_pct", ""),
        "whole_call_new_vs_old_pct": f"{(wmed / ow - 1) * 100:+.2f}" if ow and wmed else "",
        "old_kernel_only_median_us": f"{ok_:.3f}" if ok_ else "", "old_kernel_only_spread_pct": o.get("kernel_only_spread_pct", ""),
        "kernel_only_new_vs_old_pct": f"{(kmed / ok_ - 1) * 100:+.2f}" if ok_ and kmed else "",
    })

with open(a.csv, "w", newline="") as f:
    f.write(f"# experiment: E21 cross-library pre-processing, the Triton and Halide rows: the summary of the window {a.window}\n")
    f.write(f"# old: {a.old or '-'}\n")
    f.write(f"# whole_call runs: {' '.join(quiet)}; kernel_only runs: {' '.join(nsys)}\n")
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()) if out else ["n"])
    w.writeheader()
    w.writerows(out)

# the clock, per run and program
clock_lines = []
readings = []
cf = os.path.join(a.window, "gpu_clocks.csv")
if os.path.exists(cf):
    for l in open(cf):
        parts = [p.strip() for p in l.split(",")]
        try:
            t = datetime.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f")
            readings.append((t, int(parts[1].split()[0])))
        except (ValueError, IndexError):
            continue
top = max((c for _, c in readings), default=0)
for r in runs:
    for p in PROGRAMS:
        lf = os.path.join(a.window, r, p, "load.txt")
        if not os.path.exists(lf):
            continue
        txt = open(lf).read()
        try:
            s = datetime.datetime.fromisoformat(txt.split("start ")[1].split()[0].rstrip(";")).replace(tzinfo=None)
            e = datetime.datetime.fromisoformat(txt.split("end ")[1].split()[0].rstrip(";")).replace(tzinfo=None)
        except (IndexError, ValueError):
            continue
        c = [x for t, x in readings if s <= t <= e]
        if c:
            clock_lines.append(f"{r:12s} {p:6s} {len(c):6d} readings, SM clock min {min(c)} median {statistics.median(c):.0f} max {max(c)} MHz, "
                               f"{sum(1 for x in c if x == top) / len(c) * 100:5.1f} % at {top} MHz")

with open(a.md, "w") as f:
    f.write("| N | row | pair | whole_call median (us) | spread % | kernel_only median (us) | span (us) | kernels | memcpy | API launches (kernel+graph) | "
            "API waits | module loads | whole vs pair | kernel vs pair | max abs diff vs pair | recompiled | whole new vs old | kernel new vs old |\n")
    f.write("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|\n")
    for x in out:
        f.write(f"| {x['n']} | {x['row']} | {x['pair']} | {x['whole_call_median_us']} | {x['whole_call_spread_pct']} | {x['kernel_only_median_us']} | "
                f"{x['span_median_us']} | {x['kernels_per_call']} | {x['memcpy_per_call']} | {x['api_kernel_launches_per_call']}+{x['api_graph_launches_per_call']} | "
                f"{x['api_waits_per_call']} | {x['api_module_loads_per_call']} | {x['whole_call_vs_pair']} | {x['kernel_only_vs_pair']} | {x['pair_max_abs_diff']}"
                f"{' (flag)' if x['pair_flagged'] == 'yes' else ''} | {x['recompiled_during_timing']} | {x['whole_call_new_vs_old_pct'] or '-'} | "
                f"{x['kernel_only_new_vs_old_pct'] or '-'} |\n")
with open(a.out, "w") as f:
    f.write(f"E21 window {a.window}: whole_call runs {quiet}, kernel_only runs {nsys}\n\n")
    for x in out:
        f.write(f"N {x['n']:3d} {x['row']:19s} whole_call median {x['whole_call_median_us']:>10s} us (spread {x['whole_call_spread_pct']} %), "
                f"kernel_only median {x['kernel_only_median_us']:>10s} us, kernels {x['kernels_per_call']}, vs pair {x['whole_call_vs_pair'] or '-'} / "
                f"{x['kernel_only_vs_pair'] or '-'}, diff {x['pair_max_abs_diff'] or '-'}, recompiled {x['recompiled_during_timing']}, module loads "
                f"{x['api_module_loads_per_call']}" + (f", old {x['old_whole_call_median_us']} us ({x['whole_call_new_vs_old_pct']} %), kernel_only old "
                f"{x['old_kernel_only_median_us']} us ({x['kernel_only_new_vs_old_pct']} %)" if x['old_whole_call_median_us'] else "") + "\n")
    f.write("\nclock (gpu_clocks.csv inside every process):\n" + "\n".join(clock_lines) + "\n")
    f.write("problems: " + ("none" if not problems else "; ".join(problems)) + "\n")
print(open(a.out).read())
sys.exit(1 if problems else 0)
