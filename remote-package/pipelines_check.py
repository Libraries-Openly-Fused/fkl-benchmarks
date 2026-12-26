#!/usr/bin/env python3
"""Did a run of one of the application pipelines pass the checks of its own outputs, and is what it wrote complete?

  python3 pipelines_check.py e4|npp|e19|e20 <folder of the run>

The programs compare their outputs with references before they time them. This script reads what they wrote about it: every check must have passed, and no file may be missing, incomplete or hold a time
that is not a positive number. It prints nothing when everything is right. Exit 1 with one line per problem otherwise."""
import csv
import math
import os
import sys

kind, folder = sys.argv[1:]
problems = []


def rows(name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        problems.append(f"{name} is missing")
        return []
    text = open(path).read()
    if "# INCOMPLETE" in text:
        problems.append(f"{name} is incomplete: the program stopped with an error")
    table = list(csv.DictReader((x for x in text.splitlines() if not x.startswith("#")), skipinitialspace=True))
    if not table:
        problems.append(f"{name} has no rows")
    return table


def times(name, columns):
    table = rows(name)
    for r in table:
        for c in columns:
            try:
                good = math.isfinite(float(r[c])) and float(r[c]) > 0
            except (KeyError, TypeError, ValueError):
                good = False
            if not good:
                problems.append(f"{name}: {c} is {r.get(c)!r} in the row {', '.join(str(x) for x in list(r.values())[:4])}")
    return table


def passed(name, column, good):
    table = rows(name)
    bad = [r for r in table if r.get(column) != good]
    for r in bad[:5]:
        problems.append(f"{name}: a check failed: {', '.join(f'{k} {v}' for k, v in r.items())}")
    if len(bad) > 5:
        problems.append(f"{name}: {len(bad)} failed checks in all")
    return table


def says(line):
    if line not in open(os.path.join(folder, "stdout.txt"), errors="replace").read().splitlines():
        problems.append(f"the output does not say '{line}'")


if kind == "e4":
    t, c = times("e4_preprocessing.csv", ["gpu_mean_ms", "gpu_min_ms"]), passed("e4_preprocessing_agreement.csv", "ok_own", "1")
    if [(r["experiment"], r["batch"], r["version"]) for r in t] != [(r["experiment"], r["batch"], r["version"]) for r in c]:
        problems.append("the times and the checks are not of the same versions")
elif kind == "npp":
    for test in ("test_npp_batchresize_x_split3D", "test_npp_batchresize_x_split3D_No_CPU_Overhead"):   # FastNPP's CPU part in every call, and once
        t, c = times(test + ".csv", ["NPP MeanTime", "NPP MinTime", "FK MeanTime", "FK MinTime", "Mean Speedup"]), rows(test + "_agreement.csv")
        for r in c:
            if "none" in (r["FastNPP_follows"], r["NPP_follows"]):
                problems.append(f"{test}: a check failed: batch {r['batch']}, FastNPP follows {r['FastNPP_follows']}, NPP follows {r['NPP_follows']}")
        if [r["Batch size"] for r in t] * 2 != [r["batch"] for r in c]:   # the program's own warm-up sweep is checked too
            problems.append(f"{test}: the times and the checks are not of the same batches")
        says(test + " passed!!")
elif kind == "e19":
    times("e19_batched_box.csv", ["mean_ms", "min_ms"])
    passed("e19_batched_box_checks.csv", "ok", "yes")
    says("E19 batched box checks passed")
elif kind == "e20":
    times("e20_reductions.csv", ["mean_ms", "min_ms"])
    passed("e20_reductions_checks.csv", "ok", "yes")
    says("E20 reductions checks passed")
else:
    sys.exit(__doc__)
for p in problems:
    print("  " + p)
sys.exit(1 if problems else 0)
