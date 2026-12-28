#!/usr/bin/env python3
"""Did a run of one of the application pipelines pass the checks of its own outputs, and is what it wrote complete?

  python3 pipelines_check.py e4|npp|e19|e20 <folder of the run>
  python3 pipelines_check.py e19:30 <folder>      one process of e19, with 30 crops (without the number: a sweep, with one folder N001 to N150 for each number of crops)

The programs compare their outputs with references before they time them. This script reads what they wrote about it: every check must have passed. No file may be incomplete, and the file of the repetitions has
to hold every pair at every number of crops with the repetitions 0 to 19, the two rows of a pair strictly in turn, each with a positive time. The rules are those of check_run.py of the official RTX 4090 run.
It prints nothing when everything is right. Exit 1 with one line per problem otherwise."""
import csv
import glob
import itertools
import math
import os
import re
import sys

if len(sys.argv) != 3:
    sys.exit(__doc__)
kind, folder = sys.argv[1:]
CROPS, REPETITIONS = [str(n) for n in range(10, 151, 10)], 20
problems = []


def rows(path):
    if not os.path.exists(path):
        problems.append(f"{os.path.relpath(path, folder)} is missing")
        return []
    return list(csv.DictReader((x for x in open(path).read().splitlines() if not x.startswith("#")), skipinitialspace=True))


def whole(where):   # every file of the run, to its last line
    for path in glob.glob(os.path.join(where, "*.csv")):
        if os.path.basename(path) in ("gpu-before.csv", "gpu-after.csv"):   # written by run.sh
            continue
        name, text = os.path.relpath(path, folder), open(path).read()
        if "# INCOMPLETE" in text or not text.endswith("\n"):
            problems.append(f"{name} is incomplete: the program stopped with an error")
        if any(re.search(r"(^|,)\s*[+-]?nan\s*(,|$)", x, re.I) for x in text.splitlines() if not x.startswith("#")):
            problems.append(f"{name} has a nan")


def positive(text):
    try:
        return math.isfinite(float(text)) and float(text) > 0
    except (TypeError, ValueError):
        return False


def repetitions(where, name, experiment, points, pairs):
    path = os.path.join(where, name + "_repetitions.csv")
    table, name = rows(path), os.path.relpath(path, folder)
    for r in table:
        if r["experiment"] != experiment or not positive(r["time_ms"]) or not str(r["calls"]).isdigit() or int(r["calls"]) < 1:
            problems.append(f"{name}: not a time of this program: {', '.join(str(x) for x in r.values())}")
            break
    seen = {}
    for key, group in itertools.groupby(table, key=lambda r: (r["point"], r["pair"])):
        seen.setdefault(key, []).extend((r["version"], r["repetition"]) for r in group)
    for point, pair in itertools.product(points, pairs):
        got = seen.pop((point, pair), [])
        if got != [(v, str(i)) for i in range(REPETITIONS) for v in pair.split("|")]:
            problems.append(f"{name}: {pair} with {point} crops has {len(got)} values, not {REPETITIONS} of each, in turn")
    if seen:
        problems.append(f"{name}: rows that nobody asked for: {next(iter(seen))}")


def passed(where, name, column, good, count=None):
    table = rows(os.path.join(where, name))
    bad = [r for r in table if r.get(column) != good]
    for r in bad[:5]:
        problems.append(f"{name}: a check failed: {', '.join(f'{k} {v}' for k, v in r.items())}")
    if len(bad) > 5:
        problems.append(f"{name}: {len(bad)} failed checks in all")
    if not table or count not in (None, len(table)):
        problems.append(f"{name}: {len(table)} checks" + (f", not {count}" if count else ""))


def says(where, line):
    path = os.path.join(where, "stdout.txt")
    if not os.path.exists(path) or line not in open(path, errors="replace").read().splitlines():
        problems.append(f"{os.path.relpath(path, folder)} does not say '{line}'")


def e19(where, crops):
    whole(where)
    repetitions(where, "e19_crop_sweep", "stencil", [crops], ["opencv_cuda|fkl_batch", "npp|fkl_batch"])
    passed(where, "e19_batched_box_checks.csv", "ok", "yes")
    says(where, "E19 batched box checks passed")


if kind == "e4":
    whole(folder)
    repetitions(folder, "e4_preprocessing", "pipeline", CROPS, ["opencv_percrop|cvgs_fused_once", "hand_roi_once|fkl_fused_once"])
    passed(folder, "e4_preprocessing_agreement.csv", "ok_own", "1", 225)
elif kind == "npp":
    whole(folder)
    repetitions(folder, "benchmark_npp_batchresize_x_split3D", "npp", CROPS, ["npp|fastnpp", "npp|fastnpp_every_call"])
    for test in ("test_npp_batchresize_x_split3D", "test_npp_batchresize_x_split3D_No_CPU_Overhead"):   # FastNPP's CPU part in every call, and once
        table = rows(os.path.join(folder, test + "_agreement.csv"))
        for r in table:
            if "none" in (r["FastNPP_follows"], r["NPP_follows"]):
                problems.append(f"{test}: a check failed: batch {r['batch']}, FastNPP follows {r['FastNPP_follows']}, NPP follows {r['NPP_follows']}")
        if {r["batch"] for r in table} != set(CROPS):
            problems.append(f"{test}: the checks are not of the timed batches")
        says(folder, test + " passed!!")
elif kind == "e19":
    for n in ["1"] + CROPS:
        e19(os.path.join(folder, f"N{int(n):03d}"), n)
elif kind.startswith("e19:"):
    e19(folder, kind[4:])
elif kind == "e20":
    whole(folder)
    repetitions(folder, "e20_reductions", "reduction", ["1"] + CROPS, ["opencv_cuda|fkl", "npp|fkl_half_pixel", "thrust|fkl"])
    passed(folder, "e20_reductions_checks.csv", "ok", "yes")
    says(folder, "E20 reductions checks passed")
else:
    sys.exit(__doc__)
for p in problems:
    print("  " + p)
sys.exit(1 if problems else 0)
