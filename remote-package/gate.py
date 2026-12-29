#!/usr/bin/env python3
"""The step gate: what does a pause before a call change on this GPU? No time of it is printed.

  python3 gate.py <record of the step gate>

It compares the repetitions in gate-none (no pause) with those in gate-all (a pause before every call), for the library's own choice of cuDNN and of CUTLASS's example 77 from C++. It prints one line for each row and one
for the card, and writes gate.csv (every point) and result.txt: "ok", or "slower" if the pause makes a row slower by more than 1 % in the mean of its points. Two starts of the same program on the RTX 4090 never differed
by more than that. A point where the CPU needs more than half of the call to start it does not count: there the pause removes the time of the CPU, and that could hide a slower GPU.
Exit code 0: compared. 1: nothing to compare, and no result.txt."""
import csv
import glob
import os
import statistics
import sys

ROWS, SLOWER = ("cudnn_fp8", "cudnn_bf16", "cutlass77_fp8", "cutlass77_bf16"), 0.01
record = sys.argv[1]


def table(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader((x for x in f if not x.startswith("#")), skipinitialspace=True))


def files(kind):
    return [p for p in sorted(glob.glob(os.path.join(record, "gate-" + kind, "*", "e16_*.csv"))) if open(os.path.join(os.path.dirname(p), "exit_code.txt")).read().strip() == "0"]


def times(kind):   # {(row, point): the mean of its repetitions}
    seen = {}
    for x in (x for p in files(kind) if p.endswith("_repetitions.csv") for x in table(p) if x["version"] in ROWS):
        seen.setdefault((x["version"], x["point"]), []).append(float(x["time_ms"]))
    return {k: statistics.mean(v) for k, v in seen.items()}


def by_cpu():   # the points where the CPU needs more than half of the call, without the pause
    return {(x["variant"], f"d{x['d']}_c{int(x['causal'] in ('1', 'True'))}_s{x['seq']}") for p in files("none") if not p.endswith("_repetitions.csv") for x in table(p)
            if float(x["time_ms_median"] or 0) and float(x.get("start_us_per_call") or 0) > 500 * float(x["time_ms_median"])}


def text(change):
    return f"{100 * abs(change):.1f} % {'slower' if change > 0 else 'faster'}"


none, every, cpu, lines, means = times("none"), times("all"), by_cpu(), [], {}
for row in ROWS:
    points = [p for r, p in none if r == row and (r, p) in every]
    change = {p: every[row, p] / none[row, p] - 1 for p in points}
    lines += [[row, p, f"{none[row, p]:.6f}", f"{every[row, p]:.6f}", f"{1 + change[p]:.4f}", int((row, p) in cpu)] for p in points]
    counted = [change[p] for p in points if (row, p) not in cpu]
    if not counted:
        print(f"  {row}: " + (f"NO COMPARISON: at all {len(points)} points the CPU needs more than half of the call" if points else "no times"))
        continue
    means[row] = statistics.mean(counted)
    print(f"  {row}: " + ("THE PAUSE MAKES THIS ROW SLOWER: " if means[row] > SLOWER else "with the pause ") + f"{text(means[row])} in the mean of {len(counted)} points ({text(min(counted))} to {text(max(counted))})"
          + (f"; {len(points) - len(counted)} points do not count, there the CPU needs more than half of the call" if len(points) > len(counted) else ""))
with open(os.path.join(record, "gate.csv"), "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerows([["row", "point", "ms_without_pause", "ms_with_pause", "with_over_without", "start_is_more_than_half_of_the_call"], *lines])
if not means:
    print("  THE PAUSE WAS NOT COMPARED: " + ("the CPU needs more than half of the call at every point of every row" if lines else "no row has times with it and without it"))
    sys.exit(1)
slower = [r for r, m in means.items() if m > SLOWER]
with open(os.path.join(record, "result.txt"), "w") as f:
    f.write("slower\n" if slower else "ok\n")
print(f"  THIS CARD: a pause before every call makes the rows {text(statistics.mean(means.values()))} in the mean" + (f". SLOWER BY MORE THAN 1 %: {', '.join(slower)}" if slower else ""))
