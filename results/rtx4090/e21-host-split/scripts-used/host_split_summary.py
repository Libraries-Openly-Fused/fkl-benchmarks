#!/usr/bin/env python3
"""E21-DIAG: the summary of the e21-host-split window (CPU only, read-only on the window's files).

  host_split_summary.py <window folder> <analysis folder> [--quiet quiet-run] [--nsys nsys-run] --csv <summary.csv> --md <summary.md>

For every quantity: the mean of the 100 timed calls of each run, then the MEDIAN of the runs' means and their MIN-MAX (three quiet runs for
A, B and C's whole_call; three nsys runs for C's kernel_only). Data only; no cause is claimed.
  A  e21_split_steps.csv of the quiet runs: fkl_split's steps (views, ops, execute, destroy, sync, total) and hand_split's (rects, params,
     launch, sync, total); the sum of the step medians next to the median total; fkl_split minus hand_split per matched step (views - rects,
     ops - params, execute - launch, destroy, sync - sync, total - total), from the medians. e21_split_clock.csv: the empty pair of stamps.
  B  e21_split_launch.csv of the quiet runs: launch_fkl_size and launch_hand_size, and their difference.
  C  e21_split_timing.csv of the quiet runs (whole_call) and analysis/nsys/<run>-split-rows.csv (kernel_only, span, the counts per call) of the
     nsys runs: fkl, hand_cuda, hand_padded. Also A's stamped total next to C's unstamped whole_call of the same call (fkl_split - fkl,
     hand_split - hand_cuda), both from the quiet runs.
Exit 1 if a quiet or nsys run misses a row or N, or a row has not 100 calls in a run.
"""
import argparse
import collections
import csv
import os
import statistics
import sys

ap = argparse.ArgumentParser()
ap.add_argument("window")
ap.add_argument("analysis")
ap.add_argument("--quiet", default="quiet-run")
ap.add_argument("--nsys", default="nsys-run")
ap.add_argument("--csv", required=True)
ap.add_argument("--md", required=True)
a = ap.parse_args()
problems = []
runs = sorted(d for d in os.listdir(a.window) if os.path.isdir(os.path.join(a.window, d)))
quiet = [r for r in runs if r.startswith(a.quiet)]
nsys = [r for r in runs if r.startswith(a.nsys)]


def rows_of(path):
    return list(csv.DictReader(l for l in open(path) if not l.startswith("#")))


def per_run_means(file, key_fields, value_fields, runs_):
    """{key: {value_field: [mean of run 1, mean of run 2, ...]}} over the given runs; every key must have 100 values in every run."""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in runs_:
        vals = collections.defaultdict(lambda: collections.defaultdict(list))
        for x in rows_of(os.path.join(a.window, r, "split", file)):
            k = tuple(x[f] for f in key_fields)
            for v in value_fields:
                if x.get(v, "-") != "-":
                    vals[k][v].append(float(x[v]))
        for k, d in vals.items():
            for v, lst in d.items():
                if len(lst) != 100:
                    problems.append(f"{file} {r} {k} {v}: {len(lst)} values, not 100")
                acc[k][v].append(statistics.mean(lst))
    for k, d in acc.items():
        for v, lst in d.items():
            if len(lst) != len(runs_):
                problems.append(f"{file} {k} {v}: in {len(lst)} of {len(runs_)} runs")
    return acc


def stat(lst):
    return (statistics.median(lst), min(lst), max(lst)) if lst else (float("nan"),) * 3


out = []   # (n, part, row, quantity, median, min, max, runs)


def add(n, part, row, q, lst, runs_):
    m, lo, hi = stat(lst)
    out.append((n, part, row, q, m, lo, hi, len(runs_)))
    return m


STEPS = {"fkl_split": [("step1_us", "views"), ("step2_us", "ops"), ("step3_us", "execute"), ("step4_us", "destroy"), ("sync_us", "sync"), ("total_us", "total")],
         "hand_split": [("step1_us", "rects"), ("step2_us", "params"), ("step3_us", "launch"), ("sync_us", "sync"), ("total_us", "total")]}
steps = per_run_means("e21_split_steps.csv", ("n", "row"), ["step1_us", "step2_us", "step3_us", "step4_us", "sync_us", "total_us"], quiet)
clock = per_run_means("e21_split_clock.csv", ("n",), ["empty_pair_us"], quiet)
launch = per_run_means("e21_split_launch.csv", ("n", "row"), ["launch_us"], quiet)
whole = per_run_means("e21_split_calls.csv", ("n", "row"), ["whole_call_us"], quiet)
kern = collections.defaultdict(lambda: collections.defaultdict(list))
for r in nsys:
    f = os.path.join(a.analysis, "nsys", f"{r}-split-rows.csv")
    if not os.path.exists(f):
        problems.append(f"no {f}")
        continue
    for x in rows_of(f):
        k = (x["n"], x["row"])
        for v in ("kernel_only_mean_us", "span_mean_us"):
            kern[k][v].append(float(x[v]))
        for c in ("kernels", "memcpy", "memset", "api_kernel_launches", "api_waits"):
            kern[k][c + "_min"].append(float(x[c + "_min"]))
            kern[k][c + "_max"].append(float(x[c + "_max"]))

md = []
for n in ("10", "150"):
    md.append(f"\n### N = {n}\n")
    # A
    med = {}
    md.append("**A. The host split** (us; median of the quiet runs' means, min-max)\n")
    md.append("| row | step | median | min | max |\n|---|---|---:|---:|---:|")
    for row, lst in STEPS.items():
        s = 0.0
        for field, name in lst:
            m = add(n, "A", row, name, steps[(n, row)][field], quiet)
            med[(row, name)] = m
            if name != "total":
                s += m
            md.append(f"| {row} | {name} | {m:.3f} | {min(steps[(n, row)][field]):.3f} | {max(steps[(n, row)][field]):.3f} |")
        out.append((n, "A", row, "sum of the step medians", s, s, s, len(quiet)))
        md.append(f"| {row} | sum of the step medians | {s:.3f} | | |")
    cm = add(n, "A", "clock", "empty pair of stamps", clock[(n,)]["empty_pair_us"], quiet)
    md.append(f"| clock | empty pair of stamps | {cm:.4f} | {min(clock[(n,)]['empty_pair_us']):.4f} | {max(clock[(n,)]['empty_pair_us']):.4f} |")
    md.append("\nfkl_split minus hand_split, from the medians (us):\n")
    md.append("| fkl_split step | hand_split step | difference |\n|---|---|---:|")
    for fs, hs in (("views", "rects"), ("ops", "params"), ("execute", "launch"), ("destroy", None), ("sync", "sync"), ("total", "total")):
        d = med[("fkl_split", fs)] - (med[("hand_split", hs)] if hs else 0.0)
        out.append((n, "A", "fkl_split - hand_split", f"{fs} - {hs or '0'}", d, d, d, len(quiet)))
        md.append(f"| {fs} | {hs or '-'} | {d:+.3f} |")
    # B
    md.append("\n**B. The launch control** (us, the host time of the launch alone; median of the quiet runs' means, min-max)\n")
    md.append("| empty kernel | median | min | max |\n|---|---:|---:|---:|")
    bm = {}
    for row in ("launch_fkl_size", "launch_hand_size"):
        bm[row] = add(n, "B", row, "launch", launch[(n, row)]["launch_us"], quiet)
        md.append(f"| {row} | {bm[row]:.3f} | {min(launch[(n, row)]['launch_us']):.3f} | {max(launch[(n, row)]['launch_us']):.3f} |")
    d = bm["launch_fkl_size"] - bm["launch_hand_size"]
    out.append((n, "B", "launch_fkl_size - launch_hand_size", "launch", d, d, d, len(quiet)))
    md.append(f"| difference | {d:+.3f} | | |")
    # C
    md.append("\n**C. The GPU side** (us; whole_call from the quiet runs, kernel_only and span from the nsys runs; median, min-max; the counts per call)\n")
    md.append("| row | whole_call | kernel_only | span | kernels | API launches | API waits |\n|---|---:|---:|---:|---:|---:|---:|")
    cw = {}
    for row in ("fkl", "hand_cuda", "hand_padded"):
        w = whole[(n, row)]["whole_call_us"]
        k = kern[(n, row)]["kernel_only_mean_us"]
        sp = kern[(n, row)]["span_mean_us"]
        cw[row] = add(n, "C", row, "whole_call", w, quiet)
        km = add(n, "C", row, "kernel_only", k, nsys)
        spm = add(n, "C", row, "span", sp, nsys)
        cnt = lambda c: (f"{int(min(kern[(n, row)][c + '_min']))}" if min(kern[(n, row)][c + "_min"]) == max(kern[(n, row)][c + "_max"])
                         else f"{int(min(kern[(n, row)][c + '_min']))}-{int(max(kern[(n, row)][c + '_max']))}") if kern[(n, row)][c + "_min"] else "-"
        md.append(f"| {row} | {cw[row]:.3f} ({min(w):.3f}-{max(w):.3f}) | {km:.3f} ({min(k) if k else float('nan'):.3f}-{max(k) if k else float('nan'):.3f}) | "
                  f"{spm:.3f} | {cnt('kernels')} | {cnt('api_kernel_launches')} | {cnt('api_waits')} |")
    md.append("\nA's stamped total minus C's unstamped whole_call of the same call (quiet runs, medians, us):\n")
    for a_row, c_row in (("fkl_split", "fkl"), ("hand_split", "hand_cuda")):
        d = med[(a_row, "total")] - cw[c_row]
        out.append((n, "A-C", f"{a_row} - {c_row}", "total - whole_call", d, d, d, len(quiet)))
        md.append(f"- {a_row} total {med[(a_row, 'total')]:.3f} - {c_row} whole_call {cw[c_row]:.3f} = {d:+.3f}")

with open(a.csv, "w", newline="") as f:
    f.write(f"# experiment: E21-DIAG host split: the summary of {a.window} (quiet runs {' '.join(quiet)}; nsys runs {' '.join(nsys)})\n")
    w = csv.writer(f)
    w.writerow(["n", "part", "row", "quantity", "median_us", "min_us", "max_us", "runs"])
    for x in out:
        w.writerow([x[0], x[1], x[2], x[3], f"{x[4]:.4f}", f"{x[5]:.4f}", f"{x[6]:.4f}", x[7]])
with open(a.md, "w") as f:
    f.write(f"E21-DIAG host split, window {a.window}: quiet runs {quiet}, nsys runs {nsys}\n" + "\n".join(md) + "\n\nproblems: "
            + ("none" if not problems else "; ".join(problems)) + "\n")
print(open(a.md).read())
sys.exit(1 if problems else 0)
