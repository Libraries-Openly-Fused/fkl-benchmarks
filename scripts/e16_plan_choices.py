#!/usr/bin/env python3
"""The check before E16's timed rounds, for the Python rows: is another plan faster than the library's own choice, per row and configuration?

e16_baselines.py --plans all times every other plan as a row <row>@<number> next to <row>; its column schedule ends with " | plan <name>". This script takes the median
over the passes and writes a tab-separated file with one line for every row and configuration in which another plan has the lowest time. The timed rounds read that file
(--plan-choices) and add the row <row>_alt there, next to the library's own choice. Choosing and measuring stay separate: no time of the check is a result.
The C++ cuDNN program needs no such file: it calls cuDNN's own autotune() (rows *_autotune).

    python3 scripts/e16_plan_choices.py -o plan-choices.tsv pass0/e16_baselines.csv pass1/e16_baselines.csv pass2/e16_baselines.csv
"""
import argparse
import csv
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("csv", nargs="+")
    a = parser.parse_args()
    times, plans = {}, {}
    for path in a.csv:
        with open(path) as f:
            for x in csv.DictReader((line for line in f if not line.startswith("#")), skipinitialspace=True):
                row, _, _ = x["variant"].partition("@")
                key = (row, int(x["d"]), int(x["seq"]), int(x["causal"]))
                if float(x["time_ms_median"] or 0) > 0:
                    times.setdefault(key, {}).setdefault(x["variant"], []).append(float(x["time_ms_median"]))
                    plans[key + (x["variant"],)] = x["schedule"].rpartition(" | plan ")[2]
    keys = [k for k in sorted(times) if len(times[k]) > 1]   # the rows with a list of plans
    lines = []
    for key in keys:
        t = times[key]
        if len({len(v) for v in t.values()}) != 1:
            raise SystemExit(f"{key}: the plans were not timed equally often: {({v: len(x) for v, x in t.items()})}")
        own, best = key[0], min(t, key=lambda v: (statistics.median(t[v]), v != key[0]))
        ratio = statistics.median(t[best]) / statistics.median(t[own])
        spread = max(max(v) / min(v) for v in (t[own], t[best])) - 1
        print(f"{key[0]} D={key[1]} S={key[2]} causal={key[3]}: {len(t)} plans, own choice {statistics.median(t[own]):.4f} ms, " +
              ("which is the fastest" if best == own else f"fastest {plans[key + (best,)]} at {ratio:.4f} of it (spread {100 * spread:.1f} %)"))
        if best != own:
            lines.append("\t".join([*map(str, key), plans[key + (best,)], f"{statistics.median(t[best]):.6f}", f"{statistics.median(t[own]):.6f}", f"{ratio:.4f}", f"{spread:.4f}",
                                    str(len(t)), str(len(t[own])), plans[key + (own,)]]))
    with open(a.output, "w") as f:
        f.write("\t".join(["#row", "d", "seq", "causal", "plan", "plan_ms", "own_choice_ms", "plan_over_own_choice", "largest_spread", "plans", "passes", "own_choice"]) + "\n")
        f.writelines(line + "\n" for line in lines)
    print(f"{len(lines)} of {len(keys)} rows and configurations have a faster plan than the library's own choice: {a.output}")


if __name__ == "__main__":
    main()
