#!/usr/bin/env python3
"""The summary of the official E20 window on the RX 9060, made after the window, without the GPU.

  e20_report.py <window-run folder> [--rocprof-calls <rocprof_calls.py>] [--out <report.txt>]

The window (results/rx9060/e20-reductions/window.sh) writes unused/, quiet-run1..3/, rocprofv3/, window-console.txt and gpu_clocks.csv.
  1. the runs: each run's line of the console (exit status, checks, INCOMPLETE, -nan, samples with a CI job or another GPU process);
  2. the build info of every timing CSV (repo, fkl): the same in all runs, no -dirty;
  3. the checks of the three quiet runs: every line ok, with the criteria used per row and statistic;
  4. library_calls and gpu_operations per row and N (the same in every run);
  5. the times: per row, N and interval the median of the three quiet runs' means, their min and max, and the spread (max - min) / median;
     the whole_call factor rpp / fkl per N from the medians; sclk before and after the intervals (min, max);
  6. gpu_clocks.csv: sclk, power and junction temperature during each run (by the console's start and end times);
  7. rocprofv3: the rocprofv3 run's times against the quiet medians (informative: the tracer adds work), and rocprof_calls.py --spin of the
     E18 record (results/rx9060/e18-box-phase1/rocprofv3/rocprof_calls.py) on its trace: the GPU operations of every range and the spin
     coverage of the kernel_only ranges.
"""
import argparse, collections, csv, datetime, os, statistics as st, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("window")
ap.add_argument("--rocprof-calls", default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()
W = a.window
out = []
p = out.append
QUIET = [f"quiet-run{k}" for k in (1, 2, 3)]


def rows_of(path):
    with open(path, newline="") as f:
        lines = list(csv.reader(f))
    head = [r for r in lines if r and r[0].startswith("#")]
    body = [r for r in lines if r and not r[0].startswith("#")]
    return head, (body[0] if body else []), body[1:]


# 1. the runs
p("== 1. the runs (window-console.txt)")
console = os.path.join(W, "window-console.txt")
spans = {}
if os.path.exists(console):
    starts = {}
    for line in open(console):
        line = line.rstrip("\n")
        if not line.startswith("# "):
            continue
        parts = line.split(" ", 3)
        if len(parts) < 3:
            continue
        try:
            t = datetime.datetime.fromisoformat(parts[1])
        except ValueError:
            continue
        name = parts[2]
        if len(parts) > 3 and parts[3].startswith("exit "):
            p("  " + line[2:])
            if name in starts:
                spans[name] = (starts[name], t)
        elif name in ["unused", "rocprofv3"] + QUIET:
            starts[name] = t
        elif "FAILED" in line or "not idle" in line or "window" in line:
            p("  " + line[2:])
else:
    p("  window-console.txt is missing")

# 2-5. the quiet runs
times = collections.defaultdict(list)
calls, info, sclk = {}, collections.defaultdict(set), collections.defaultdict(list)
for run in QUIET:
    path = os.path.join(W, run, "e20_reductions_GPU_AMD.csv")
    if not os.path.exists(path):
        p(f"  {run}: e20_reductions_GPU_AMD.csv is missing")
        continue
    head, cols, body = rows_of(path)
    for h in head:
        for key in ("# repo:", "# fkl:"):
            if h[0].startswith(key):
                info[key].add(h[0][len(key):].strip())
    i = {k: cols.index(k) for k in cols}
    for r in body:
        key = (r[i["version"]], int(r[i["crops"]]))
        times[key + (r[i["interval"]],)].append(float(r[i["mean_ms"]]) * 1000.0)
        c = (r[i["library_calls"]], r[i["gpu_operations"]])
        if calls.setdefault(key, c) != c:
            p(f"  WARNING: {key}: library_calls / gpu_operations differ between the runs: {calls[key]} against {c}")
        for col in ("sclk_before_mhz", "sclk_after_mhz"):
            if r[i[col]]:
                sclk[run].append(int(r[i[col]]))
p("== 2. the build info of the timing CSVs")
for key, vals in info.items():
    p(f"  {key} {' / '.join(sorted(vals))}" + ("" if len(vals) == 1 else "   <-- DIFFERS between the runs") +
      ("   <-- -dirty" if any(v.endswith("-dirty") for v in vals) else ""))
p("== 3. the checks of the quiet runs")
total, failed, criteria = 0, [], collections.defaultdict(set)
for run in QUIET:
    path = os.path.join(W, run, "e20_reductions_checks_GPU_AMD.csv")
    if not os.path.exists(path):
        p(f"  {run}: the checks CSV is missing")
        continue
    _, cols, body = rows_of(path)
    i = {k: cols.index(k) for k in cols}
    for r in body:
        total += 1
        criteria[(r[i["version"]], r[i["statistic"]])].add(r[i["criterion"]])
        if r[i["ok"]] != "yes":
            failed.append((run, r))
p(f"  {total - len(failed)} of {total} lines ok" + ("" if not failed else f"; FAILED: {failed[:5]}"))
versions = sorted({k[0] for k in times})
for v in versions:
    p(f"  {v}: " + "; ".join(f"{s} {' / '.join(sorted(c))}" for (vv, s), c in sorted(criteria.items()) if vv == v))
p("== 4. library_calls / gpu_operations")
Ns = sorted({k[1] for k in times})
for v in versions:
    seen = collections.OrderedDict()
    for N in Ns:
        seen.setdefault(calls.get((v, N)), []).append(N)
    for c, ns in seen.items():
        p(f"  {v} N {ns[0]}..{ns[-1]} ({len(ns)} N): library_calls {c[0]}, gpu_operations {c[1]}")
p("== 5. the times (us): per N and row, the median of the 3 quiet runs' means [min, max] spread")
med = {}
for interval in ("whole_call", "kernel_only"):
    p(f"  -- {interval}" + ("; rpp / fkl from the medians" if interval == "whole_call" else ""))
    for N in Ns:
        parts = []
        for v in versions:
            m = times.get((v, N, interval), [])
            if len(m) != 3:
                parts.append(f"{v} ({len(m)} runs)")
                continue
            med[(v, N, interval)] = st.median(m)
            parts.append(f"{v} {med[(v, N, interval)]:9.1f} [{min(m):.1f}, {max(m):.1f}] {100 * (max(m) - min(m)) / st.median(m):4.1f}%")
        line = f"  {N:3d}  " + "   ".join(parts)
        if interval == "whole_call" and ("rpp", N, interval) in med and ("fkl", N, interval) in med:
            line += f"   rpp / fkl {med[('rpp', N, interval)] / med[('fkl', N, interval)]:5.2f}"
        p(line)
for run in QUIET:
    if sclk[run]:
        p(f"  sclk around the intervals, {run}: min {min(sclk[run])} MHz, max {max(sclk[run])} MHz")

# 6. gpu_clocks.csv
p("== 6. gpu_clocks.csv during each run")
clocks = os.path.join(W, "gpu_clocks.csv")
if os.path.exists(clocks) and spans:
    with open(clocks, newline="") as f:
        rows = list(csv.DictReader(f))
    for name, (t0, t1) in spans.items():
        a0, a1 = t0.timestamp() * 1e9, (t1.timestamp() + 1) * 1e9
        sel = [r for r in rows if r["sclk_hz"] and a0 <= int(r["time_ns"]) <= a1]
        if not sel:
            p(f"  {name}: no samples")
            continue
        s = [int(r["sclk_hz"]) / 1e6 for r in sel]
        pw = [int(r["power_uw"]) / 1e6 for r in sel if r["power_uw"]]
        tj = [int(r["temp_junction_mc"]) / 1e3 for r in sel if r["temp_junction_mc"]]
        p(f"  {name}: {len(sel)} samples; sclk median {st.median(s):.0f} MHz [{min(s):.0f}, {max(s):.0f}]" +
          (f"; power median {st.median(pw):.1f} W, max {max(pw):.1f} W" if pw else "") + (f"; junction max {max(tj):.0f} C" if tj else "") +
          f"; samples with a Runner.Worker {sum(r['runner_worker'] == '1' for r in sel)}, with another GPU process {sum(int(r['gpu_processes']) > 1 for r in sel)}")
else:
    p("  gpu_clocks.csv or the console's run times are missing")

# 7. rocprofv3
p("== 7. rocprofv3")
rp = os.path.join(W, "rocprofv3", "e20_reductions_GPU_AMD.csv")
if os.path.exists(rp):
    _, cols, body = rows_of(rp)
    i = {k: cols.index(k) for k in cols}
    ratios = collections.defaultdict(list)
    for r in body:
        key = (r[i["version"]], int(r[i["crops"]]), r[i["interval"]])
        if key in med:
            ratios[(key[0], key[2])].append(float(r[i["mean_ms"]]) * 1000.0 / med[key])
    for (v, interval), rs in sorted(ratios.items()):
        p(f"  traced / quiet median, {v} {interval}: median {st.median(rs):.3f} [{min(rs):.3f}, {max(rs):.3f}] over {len(rs)} N")
else:
    p("  the rocprofv3 run's timing CSV is missing")
trace = os.path.join(W, "rocprofv3", "trace")
if a.rocprof_calls and os.path.isdir(trace):
    res = subprocess.run([sys.executable, "-I", a.rocprof_calls, trace, "e20", "--spin", "--out", os.path.join(W, "rocprof-calls.txt"),
                          "--tsv", os.path.join(W, "rocprof-calls.tsv")], capture_output=True, text=True)
    text = res.stdout.split("summary per range name", 1)
    p(f"  rocprof_calls.py exit {res.returncode}; the full listing is rocprof-calls.txt")
    if len(text) == 2:
        p("  summary per range name" + text[1].rstrip("\n").replace("\n", "\n  "))
    if res.stderr:
        p("  stderr: " + res.stderr.strip()[:2000])
else:
    p("  no trace folder, or no --rocprof-calls")

text = "\n".join(out) + "\n"
if a.out:
    open(a.out, "w").write(text)
print(text, end="")
