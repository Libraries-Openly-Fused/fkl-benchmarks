#!/usr/bin/env python3
"""E21-OCV-NPP: the SM clock at the start of every row's timed calls, and over its timed span (CPU only, read-only on the window's files).
Asked by the coordinator on 2026-12-21: the window script and the program are as merged, and the program writes no per-row timestamps.

  e21_row_clock.py <window folder> <nsys export folder> --csv <out.csv> --out <out.txt>

The readings: the window's gpu_clocks.csv (nvidia-smi every 100 ms; its values change about every 0.5 s, each value repeats over ~5 lines).
  reading at start   the last reading at or before the start of the row's first timed call
  span readings      that reading and every reading after it up to the end of the row's last timed call (min, median, max)
The times of each row's timed calls (the first call's start, the last call's end):
  nsys-run1..3       EXACT: the NVTX ranges call:<row>:<N>:P<p> of the run's SQLite export (min start, max end), in wall time
                     (TARGET_INFO_SESSION_START_TIME.utcEpochNs + the range's ns), local time as gpu_clocks.csv.
  every other run    RECONSTRUCTED from the run's own files: the program flushes e21_cpp_checks.csv after every check row and
                     e21_cpp_timing.csv after every row's timing, so their final modification times are
                       A = the end of the N = 150 checks (its last check row), right before the N = 150 timing starts;
                       B = the end of the last row's timing (npp, N = 150).
                     N = 150: forward from A, row by row, each row taking its warm-up (warmup_ms of the timing CSV) and then its timed
                     calls (the sum of its 100 whole_call_us of the calls CSV); the timed calls start after the warm-up. The forward end
                     is compared with B: the difference (the time the sums do not hold: prints, NVTX, CSV writes) is reported.
                     N = 10: the block ends G before A, where G (the N = 150 set-up, first calls and checks, between the end of the
                     N = 10 timing and A) is the median over the nsys runs of A minus the exact end of their N = 10 timing; the rows go
                     backward from there with the same durations.
                     Validation: each nsys run is also reconstructed this way (its G from the OTHER nsys runs) and compared with its exact
                     times; the largest difference is reported.
Flag (the coordinator's rule): a row whose reading at start, or whose minimum over its span, is more than 5 % below the median of all the
window's span readings (every timed run: unused, quiet-run*, nsys-run*). Every row's values are written. Data only; no cause is claimed.
"""
import argparse
import csv
import datetime
import os
import sqlite3
import statistics
import sys

ap = argparse.ArgumentParser()
ap.add_argument("window")
ap.add_argument("exports")
ap.add_argument("--csv", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
problems = []


def rows_of(path):
    return list(csv.DictReader(l for l in open(path) if not l.startswith("#")))


def mtime(path):
    return datetime.datetime.fromtimestamp(os.stat(path).st_mtime_ns / 1e9)


readings = []
for l in open(os.path.join(a.window, "gpu_clocks.csv")):
    p = [x.strip() for x in l.split(",")]
    try:
        readings.append((datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f"), int(p[1].split()[0])))
    except (ValueError, IndexError):
        continue
readings.sort()


def span_readings(s, e):
    before = [r for r in readings if r[0] <= s]
    if not before:
        return None, []
    inside = [r for r in readings if s < r[0] <= e]
    return before[-1], [before[-1]] + inside


runs = sorted(d for d in os.listdir(a.window) if os.path.isdir(os.path.join(a.window, d, "cpp")) and d != "check-pass")
td = datetime.timedelta


def durations(run):
    d = os.path.join(a.window, run, "cpp")
    timing = rows_of(os.path.join(d, "e21_cpp_timing.csv"))
    calls = rows_of(os.path.join(d, "e21_cpp_calls.csv"))
    tsum = {}
    for c in calls:
        k = (int(c["n"]), c["row"])
        tsum[k] = tsum.get(k, 0.0) + float(c["whole_call_us"])
    out = []
    for t in timing:
        k = (int(t["n"]), t["row"])
        out.append((k, float(t["warmup_ms"]) / 1e3, tsum[k] / 1e6))
    return out, mtime(os.path.join(d, "e21_cpp_checks.csv")), mtime(os.path.join(d, "e21_cpp_timing.csv"))


def exact(run):
    db = os.path.join(a.exports, run, "cpp.sqlite")
    c = sqlite3.connect(db)
    utc = c.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    out = {}
    for text, s, e in c.execute("select text, min(start), max(end) from NVTX_EVENTS where text like 'call:%' group by text"):
        _, row, n, _p = text.split(":")
        k = (int(n), row)
        s = datetime.datetime.fromtimestamp((utc + s) / 1e9)
        e = datetime.datetime.fromtimestamp((utc + e) / 1e9)
        o = out.get(k)
        out[k] = (min(s, o[0]), max(e, o[1])) if o else (s, e)
    return out


def reconstruct(dur, A, B, G):
    times, gaps = {}, {}
    t = A
    for k, w, c in [x for x in dur if x[0][0] == 150]:
        times[k] = (t + td(seconds=w), t + td(seconds=w + c))
        t = t + td(seconds=w + c)
    gaps["n150_forward_end_minus_B_s"] = (t - B).total_seconds()
    t = A - td(seconds=G)
    for k, w, c in reversed([x for x in dur if x[0][0] == 10]):
        times[k] = (t - td(seconds=c), t)
        t = t - td(seconds=w + c)
    return times, gaps


nsys_runs = [r for r in runs if r.startswith("nsys-run")]
ex, Gs = {}, {}
for r in nsys_runs:
    ex[r] = exact(r)
    dur, A, B = durations(r)
    last10 = [x[0] for x in dur if x[0][0] == 10][-1]
    Gs[r] = (A - ex[r][last10][1]).total_seconds()
G = statistics.median(Gs.values()) if Gs else None
valid = []
for r in nsys_runs:
    dur, A, B = durations(r)
    others = [Gs[o] for o in nsys_runs if o != r]
    rec, _ = reconstruct(dur, A, B, statistics.median(others))
    for k in rec:
        valid.append((r, k, (rec[k][0] - ex[r][k][0]).total_seconds()))

lines, pool = [], []
for r in runs:
    dur, A, B = durations(r)
    if r in ex:
        times, how, gaps = ex[r], "exact (nsys NVTX)", {}
    else:
        times, gaps = reconstruct(dur, A, B, G)
        how = "reconstructed (about +-0.2 s)"
    for k, _w, _c in dur:
        s, e = times[k]
        r0, sp = span_readings(s, e)
        if r0 is None:
            problems.append(f"{r} {k}: no reading before the start")
            continue
        mhz = [x[1] for x in sp]
        pool += mhz
        lines.append({"run": r, "n": k[0], "row": k[1], "timed_start": s.strftime("%H:%M:%S.%f")[:-3], "timed_end": e.strftime("%H:%M:%S.%f")[:-3],
                      "how": how, "reading_at_start_mhz": r0[1], "reading_at_start_time": r0[0].strftime("%H:%M:%S.%f")[:-3],
                      "span_readings": len(mhz), "span_min_mhz": min(mhz), "span_median_mhz": statistics.median(mhz), "span_max_mhz": max(mhz),
                      **{k2: f"{v:.3f}" for k2, v in gaps.items()}})
med = statistics.median(pool)
for x in lines:
    x["flag"] = "yes" if (x["reading_at_start_mhz"] < 0.95 * med or x["span_min_mhz"] < 0.95 * med) else "no"
fields = ["run", "n", "row", "how", "timed_start", "timed_end", "reading_at_start_mhz", "reading_at_start_time", "span_readings", "span_min_mhz",
          "span_median_mhz", "span_max_mhz", "n150_forward_end_minus_B_s", "flag"]
with open(a.csv, "w", newline="") as f:
    f.write(f"# E21-OCV-NPP: the SM clock at the start of every row's timed calls and over its timed span; window {a.window}\n")
    f.write(f"# median of all span readings {med} MHz; flag below {0.95 * med:.1f} MHz (5 % below); G (N = 150 set-up and checks) = {G:.3f} s "
            f"(nsys runs: {', '.join(f'{r} {g:.3f}' for r, g in Gs.items())})\n")
    w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for x in lines:
        w.writerow(x)
with open(a.out, "w") as f:
    f.write(f"SM clock at the start of the timed calls, per row (window {a.window})\n")
    f.write(f"median of all {len(pool)} span readings: {med} MHz; flag rule: reading at start or span minimum below {0.95 * med:.1f} MHz\n")
    f.write(f"G = {G:.3f} s (median over {', '.join(f'{r} {g:.3f} s' for r, g in Gs.items())})\n")
    if valid:
        worst = max(valid, key=lambda v: abs(v[2]))
        f.write(f"validation (each nsys run reconstructed, G from the other nsys runs, against its exact NVTX times): largest |difference| "
                f"{abs(worst[2]):.3f} s ({worst[0]} {worst[1]}); N = 150 rows {max(abs(v[2]) for v in valid if v[1][0] == 150):.3f} s, "
                f"N = 10 rows {max(abs(v[2]) for v in valid if v[1][0] == 10):.3f} s\n")
    f.write("run          N    row                 timed start   reading at start (time)   span n  min/median/max MHz   flag   how\n")
    for x in lines:
        f.write(f"{x['run']:12s} {x['n']:<4d} {x['row']:19s} {x['timed_start']}  {x['reading_at_start_mhz']:>5d} ({x['reading_at_start_time']})"
                f"   {x['span_readings']:>4d}  {x['span_min_mhz']}/{x['span_median_mhz']:g}/{x['span_max_mhz']}   {x['flag']:4s}   {x['how']}"
                f"{'  (N=150 forward end - B: ' + x['n150_forward_end_minus_B_s'] + ' s)' if 'n150_forward_end_minus_B_s' in x and x['row'] == 'npp' and x['n'] == 150 else ''}\n")
    f.write("flagged rows: " + (", ".join(f"{x['run']} N {x['n']} {x['row']}" for x in lines if x["flag"] == "yes") or "none") + "\n")
    f.write("problems: " + ("none" if not problems else "; ".join(problems)) + "\n")
print(open(a.out).read())
sys.exit(1 if problems else 0)
