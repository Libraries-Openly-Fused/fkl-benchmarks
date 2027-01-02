#!/usr/bin/env python3
"""restarts.py <starts>: the timed rows that ran when the remote desktop program of the computer restarted itself, as a table

The times of the restarts are from the log of the system (the moment at which the program's virtual keyboard appears). A row is listed if it ran, its warm-up of 2 s included, between 1 s before and 8 s after a restart (the
program's own log of a restart ends after 5.4 s in six of the seven and after 11.7 s at 03:30; up to 12 s this one
would touch two more rows, triton_fp8 and aiter_triton_fp8, D 128, no mask, S 2048, each +0.2 %).
The difference is its median time against the median of the same row in the other four starts of the same kind. The last lines say how large this difference is for all timed rows.
"""
import collections
import csv
import datetime
import glob
import os
import statistics
import sys

RESTARTS = ["2027-01-01T23:30:22.650", "2027-01-02T00:30:23.876", "2027-01-02T01:30:25.015", "2027-01-02T02:30:26.543", "2027-01-02T03:30:27.902", "2027-01-02T04:30:29.052", "2027-01-02T05:30:30.286"]


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(sys.argv[1], "*", "run*", "e16_attention_rocm.csv"))):
        start = os.path.relpath(os.path.dirname(path), sys.argv[1])
        with open(path) as f:
            for x in csv.DictReader(line for line in f if not line.startswith("#")):
                if x["time_ms_median"]:
                    rows.append((start, (start.split("/")[0], x["variant"], int(x["d"]), int(x["causal"]), int(x["seq"])), float(x["time_ms_median"]), float(x["t_start_ms"]) / 1e3, float(x["t_end_ms"]) / 1e3))
    same = collections.defaultdict(dict)
    for start, key, time, _, _ in rows:
        same[key][start] = time
    difference = {(start, key): 100 * (time / statistics.median(t for s, t in same[key].items() if s != start) - 1) for start, key, time, _, _ in rows}
    touched = []
    print("| restart | start | row | configuration | against the other four starts |\n|---|---|---|---|--:|")
    for restart in RESTARTS:
        t = datetime.datetime.fromisoformat(restart + "+01:00").timestamp()
        for start, key, _, first, last in rows:
            if first - 2 <= t + 8 and last >= t - 1:
                touched.append((start, key))
                print(f"| {restart[11:19]} | {start} | `{key[1]}` | D {key[2]}, {'causal' if key[3] else 'no mask'}, S {key[4]} | {difference[start, key]:+.2f} % |")
    size = sorted(map(abs, difference.values()))
    print(f"\n{len(touched)} rows, {min(difference[x] for x in touched):+.2f} to {max(difference[x] for x in touched):+.2f} %, {sum(abs(difference[x]) < 0.7 for x in touched)} of them by less than 0.7 %.")
    print(f"All {len(size)} timed rows: median {statistics.median(size):.2f} %, 99 % of them below {size[int(0.99 * len(size))]:.2f} %, largest {size[-1]:.2f} %; "
          f"{sum(x > 1.5 for x in size)} by more than 1.5 %, {sum(abs(difference[x]) > 1.5 for x in touched)} of these among the {len(touched)}.")


if __name__ == "__main__":
    main()
