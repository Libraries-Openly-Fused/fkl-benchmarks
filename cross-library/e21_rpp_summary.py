#!/usr/bin/env python3
# Copyright 2026 Oscar Amoros Huguet
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This is the script of the record results/rx9060/e21-cross-library-rpp (100 timed calls in every process). The program now makes 20 repetitions in a
# start and does not read the clock at the timed start; its runs: results/rx9060/repetitions-100/window.sh.
"""E21 on the AMD GPU: the summary of one window of cross-library/e21_rpp_window.sh (CPU only).

  e21_rpp_summary.py <out dir>

Writes <out dir>/analysis/:
  provenance.txt   the repository and FKL commits every CSV of the window names (one of each, no -dirty), the frame's sha256 in every CSV's
                   notes, the RPP and ROCm versions of the notes
  summary.csv      per N and row (E21's tables):
    whole_call_us            the median of the three quiet runs' means (100 calls each), and the spread: (max - min) / median of the three
    whole_call_run_means_us  the three means
    kernel_only_us, span_us  the median of the three rocprof runs' means (e21_rocprof_calls.py), and their spread
    kernels, memcpy, memset, api_kernel_launches, api_memcpy, api_memset, api_waits   per call, the minimum and maximum over every call of the
                             three rocprof runs ("a" or "a-b")
    whole_call_vs_pair, kernel_only_vs_pair   the row's median over its pair's
    max_abs_diff_vs_pair ... the check pass's pair comparison (e21_rpp_pairs.csv), the largest over P0 and P1: over the whole tensor, without
                             the last column and the last row of every plane, the elements above 1e-4, bitwise equality
    max_abs_diff_own_reference   the largest over every run's checks (P0 and P1), and the number of check lines that passed
    sclk_timed_start_mhz     the program's reading of the graphics clock right before the timed calls (after the warm-up), in each quiet run
    low_clock                1 when one of those three readings is below LOW_CLOCK_FRACTION (0.9) times the median of the readings of every
                             row of the three quiet runs
    sclk_median_in_process_mhz   the median of the sampler's sclk readings (100 ms) inside the three quiet-run processes
    intermediate_bytes
  summary.txt      the same as text tables
"""
import csv
import glob
import os
import re
import statistics
import sys

OUT = sys.argv[1]
A = os.path.join(OUT, "analysis")
os.makedirs(A, exist_ok=True)
LOW_CLOCK_FRACTION = 0.9
QUIET = ["quiet-run1", "quiet-run2", "quiet-run3"]
PROF = ["rocprof-run1", "rocprof-run2", "rocprof-run3"]
COUNTS = ["kernels", "memcpy", "memset", "api_kernel_launches", "api_memcpy", "api_memset", "api_waits"]


def rows_of(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def header_of(path):
    h = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            k, _, v = line[2:].partition(": ")
            h[k] = v.strip()
    return h


# ---- provenance
csvs = sorted(glob.glob(os.path.join(OUT, "runs", "*", "e21_rpp_*.csv")))
repos, fkls, frames, notes = set(), set(), set(), set()
for p in csvs:
    h = header_of(p)
    if not h:
        continue   # the rocprof per-call files written by e21_rocprof_calls.py have no header
    repos.add(h.get("repo"))
    fkls.add(h.get("fkl"))
    m = re.search(r"sha256 ([0-9a-f]{64})", h.get("notes", ""))
    frames.add(m.group(1) if m else None)
    m = re.search(r"(RPP [^;]*?), (ROCm [^;]*)", h.get("notes", ""))
    notes.add(f"{m.group(1)}; {m.group(2)}" if m else None)
problems = []
if len(repos) != 1 or any(r is None or r.endswith("-dirty") for r in repos):
    problems.append(f"repository commits: {sorted(map(str, repos))}")
if len(fkls) != 1:
    problems.append(f"FKL commits: {sorted(map(str, fkls))}")
if len(frames) != 1:
    problems.append(f"frames: {sorted(map(str, frames))}")
with open(os.path.join(A, "provenance.txt"), "w") as f:
    f.write(f"{len([p for p in csvs if header_of(p)])} CSV files of the program in runs/\n")
    f.write(f"repo: {sorted(map(str, repos))}\nfkl: {sorted(map(str, fkls))}\nframe sha256: {sorted(map(str, frames))}\nversions: {sorted(map(str, notes))}\n")
    f.write("problems: " + ("; ".join(problems) if problems else "none") + "\n")

# ---- the sampler, inside every quiet-run process
clocks = rows_of(os.path.join(OUT, "window", "gpu_clocks.csv"))
inside = {}
for run in QUIET:
    t0, t1 = map(int, open(os.path.join(OUT, "runs", run, "interval_ns.txt")).read().split(","))
    inside[run] = [int(c["sclk_hz"]) / 1e6 for c in clocks if t0 <= int(c["time_ns"]) <= t1 and c["sclk_hz"]]

# ---- the timing, the traces, the checks, the pairs
timing = {run: rows_of(os.path.join(OUT, "runs", run, "e21_rpp_timing.csv")) for run in QUIET}
prof = {run: rows_of(os.path.join(OUT, "runs", run, "e21_rpp_rocprof_rows.csv")) for run in PROF}
checks = [r for run in ["check-pass", "unused"] + QUIET + PROF for r in rows_of(os.path.join(OUT, "runs", run, "e21_rpp_checks.csv"))]
pairs = rows_of(os.path.join(OUT, "runs", "check-pass", "e21_rpp_pairs.csv"))
all_starts = [float(r["sclk_mhz_timed_start"]) for run in QUIET for r in timing[run]]
reference_clock = statistics.median(all_starts)
keys = [(int(r["n"]), r["row"]) for r in timing[QUIET[0]]]
pair_of = {(int(r["n"]), r["row"]): r["pair"] for r in timing[QUIET[0]]}


def med_spread(values):
    m = statistics.median(values)
    return m, (max(values) - min(values)) / m * 100.0


out = []
summary = {}
for n, row in keys:
    q = [float(next(r for r in timing[run] if int(r["n"]) == n and r["row"] == row)["mean_us"]) for run in QUIET]
    starts = [float(next(r for r in timing[run] if int(r["n"]) == n and r["row"] == row)["sclk_mhz_timed_start"]) for run in QUIET]
    pr = [next(r for r in prof[run] if int(r["n"]) == n and r["row"] == row) for run in PROF]
    wc, wcs = med_spread(q)
    ko, kos = med_spread([float(r["kernel_only_mean_us"]) for r in pr])
    sp, sps = med_spread([float(r["span_mean_us"]) for r in pr])
    counts = {}
    for k in COUNTS:
        lo, hi = min(int(r[f"{k}_min"]) for r in pr), max(int(r[f"{k}_max"]) for r in pr)
        counts[k] = f"{lo}" if lo == hi else f"{lo}-{hi}"
    own = [float(c["max_abs_diff_own_reference"]) for c in checks if int(c["n"]) == n and c["row"] == row]
    passed = sum(1 for c in checks if int(c["n"]) == n and c["row"] == row and c["ok"] == "yes")
    pp = [p for p in pairs if int(p["n"]) == n and p["row"] == row]
    summary[(n, row)] = (wc, ko)
    out.append({
        "n": n, "row": row, "pair": pair_of[(n, row)],
        "whole_call_us": f"{wc:.3f}", "whole_call_spread_pct": f"{wcs:.2f}", "whole_call_run_means_us": " ".join(f"{v:.3f}" for v in q),
        "kernel_only_us": f"{ko:.3f}", "kernel_only_spread_pct": f"{kos:.2f}", "span_us": f"{sp:.3f}", "span_spread_pct": f"{sps:.2f}",
        **counts,
        "max_abs_diff_own_reference": f"{max(own):.3e}", "checks_passed": f"{passed} of {len(own)}",
        "max_abs_diff_vs_pair": f"{max(float(p['max_abs_diff']) for p in pp):.4g}" if pp else "-",
        "max_abs_diff_vs_pair_without_last_column_and_row": f"{max(float(p['max_abs_diff_without_last_column_and_row']) for p in pp):.4g}" if pp else "-",
        "elements_above_1e-4_vs_pair": " ".join(f"P{p['positions']} {p['elements_above_1e-4']} of {p['elements']}" for p in pp) if pp else "-",
        "bitwise_equal_to_pair": " ".join(p["bitwise_equal"] for p in pp) if pp else "-",
        "sclk_timed_start_mhz": " ".join(f"{v:.0f}" for v in starts),
        "low_clock": 1 if min(starts) < LOW_CLOCK_FRACTION * reference_clock else 0,
        "intermediate_bytes": next(r for r in timing[QUIET[0]] if int(r["n"]) == n and r["row"] == row)["intermediate_bytes"],
    })
for o in out:
    pair = o["pair"]
    if pair != "-" and (o["n"], pair) in summary:
        o["whole_call_vs_pair"] = f"{summary[(o['n'], o['row'])][0] / summary[(o['n'], pair)][0]:.4f}"
        o["kernel_only_vs_pair"] = f"{summary[(o['n'], o['row'])][1] / summary[(o['n'], pair)][1]:.4f}"
    else:
        o["whole_call_vs_pair"] = o["kernel_only_vs_pair"] = "-"
    o["sclk_median_in_process_mhz"] = " ".join(f"{statistics.median(inside[r]):.0f}" if inside[r] else "-" for r in QUIET)
cols = ["n", "row", "pair", "whole_call_us", "whole_call_spread_pct", "whole_call_run_means_us", "kernel_only_us", "kernel_only_spread_pct", "span_us",
        "span_spread_pct"] + COUNTS + ["whole_call_vs_pair", "kernel_only_vs_pair", "max_abs_diff_vs_pair", "max_abs_diff_vs_pair_without_last_column_and_row",
        "elements_above_1e-4_vs_pair", "bitwise_equal_to_pair", "max_abs_diff_own_reference", "checks_passed", "sclk_timed_start_mhz", "low_clock",
        "sclk_median_in_process_mhz", "intermediate_bytes"]
with open(os.path.join(A, "summary.csv"), "w", newline="") as f:
    f.write(f"# E21 on the AMD GPU, the summary of the window {os.path.abspath(OUT)} (cross-library/e21_rpp_summary.py)\n")
    f.write(f"# provenance: repo {sorted(map(str, repos))}, fkl {sorted(map(str, fkls))}, {sorted(map(str, notes))}\n")
    f.write("# whole_call: the median of the three quiet runs' means and the spread (max - min) / median; kernel_only and span: the same over the "
            "three rocprof runs; counts per call over every call of the rocprof runs; *_vs_pair: the row's median over its pair's; low_clock: one of "
            f"the three sclk readings at the timed start below {LOW_CLOCK_FRACTION} x the median of every such reading of the quiet runs "
            f"({reference_clock:.0f} MHz)\n")
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(out)
with open(os.path.join(A, "summary.txt"), "w") as f:
    for o in out:
        f.write(f"N {o['n']:3d} {o['row']:15s} whole_call {o['whole_call_us']:>10s} us ({o['whole_call_spread_pct']} %), kernel_only {o['kernel_only_us']:>10s} us "
                f"({o['kernel_only_spread_pct']} %), span {o['span_us']:>10s} us; kernels {o['kernels']}, memcpy {o['memcpy']}, memset {o['memset']}, "
                f"API launches {o['api_kernel_launches']}, memcpy {o['api_memcpy']}, memset {o['api_memset']}, waits {o['api_waits']}; vs pair "
                f"{o['whole_call_vs_pair']} / {o['kernel_only_vs_pair']}; diff vs pair {o['max_abs_diff_vs_pair']} (inner {o['max_abs_diff_vs_pair_without_last_column_and_row']}); "
                f"own ref {o['max_abs_diff_own_reference']} ({o['checks_passed']}); sclk timed start {o['sclk_timed_start_mhz']}, low_clock {o['low_clock']}\n")
    f.write("provenance problems: " + ("; ".join(problems) if problems else "none") + "\n")
print(open(os.path.join(A, "summary.txt")).read(), end="")
sys.exit(1 if problems else 0)
