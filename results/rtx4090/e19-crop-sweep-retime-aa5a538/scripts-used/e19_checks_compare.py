#!/usr/bin/env python3
"""E19-RETIME-AA5A538: the checks CSVs (e19_batched_box_checks.csv) of a window's runs against those of another window, line by line
(CPU only: reads files). The lines that start with "#" (the run's provenance, GPU, clocks) are left out; every other line is compared as it is.

  e19_checks_compare.py <window folder> <sweep>... --ref <label>=<template> [--ref ...] --out <report.txt>

For every sweep given, every N (1, 10, 20, ..., 150) must have <window>/<sweep>/N<NNN>/e19_batched_box_checks.csv, complete (no
"# INCOMPLETE"). A template names the reference runs of one N: a glob pattern with {n} (the number of crops, e.g. {n:03d}); every file
e19_batched_box_checks.csv in a folder it matches is a reference run of that N. For every reference and every N with at least one reference
run: whether the reference runs are identical to each other, and whether every run of the window is identical to them (the first lines
that differ are shown). N without a reference run are listed. Exit 0 when every comparison could be made (identical or not), 1 when a file
is missing or incomplete.
"""
import argparse
import glob
import os

ap = argparse.ArgumentParser()
ap.add_argument("window"); ap.add_argument("sweeps", nargs="+")
ap.add_argument("--ref", action="append", required=True, help="<label>=<glob template with {n}>")
ap.add_argument("--out", required=True)
a = ap.parse_args()
CROPS = [1] + list(range(10, 151, 10))


def data(p):
    lines = open(p).read().splitlines()
    if any(l.startswith("# INCOMPLETE") for l in lines):
        raise SystemExit(f"{p}: INCOMPLETE")
    d = [l for l in lines if not l.startswith("#")]
    if len(d) < 2:
        raise SystemExit(f"{p}: no check lines")
    return d


new = {}
for s in a.sweeps:
    for n in CROPS:
        p = os.path.join(a.window, s, f"N{n:03d}", "e19_batched_box_checks.csv")
        if not os.path.isfile(p):
            raise SystemExit(f"{p}: missing")
        new[(s, n)] = data(p)
out = [f"the checks CSVs of {a.window} ({', '.join(a.sweeps)}: {len(new)} runs), the lines without '#', against:"]
for ref in a.ref:
    label, tmpl = ref.split("=", 1)
    total = same = 0; nref = []; noref = []
    out.append(f"{label} ({tmpl}):")
    for n in CROPS:
        files = sorted(f for d in glob.glob(tmpl.format(n=n)) for f in [os.path.join(d, "e19_batched_box_checks.csv")] if os.path.isfile(f))
        if not files:
            noref.append(n); continue
        refs = [data(f) for f in files]
        inner = all(r == refs[0] for r in refs)
        diff = [s for s in a.sweeps if new[(s, n)] != refs[0]]
        total += len(a.sweeps); same += len(a.sweeps) - len(diff); nref.append(n)
        out.append(f"  N {n:3}: {len(files)} reference runs, identical to each other: {'yes' if inner else 'NO'}; {len(refs[0]) - 1} check lines; "
                   f"the window's runs identical to them: {len(a.sweeps) - len(diff)} of {len(a.sweeps)}" + (f" (differ: {', '.join(diff)})" if diff else ""))
        for s in diff[:1]:
            x, y = refs[0], new[(s, n)]
            dl = [(i, u, v) for i, (u, v) in enumerate(zip(x, y)) if u != v][:3]
            out.append(f"         {s}: {len(x)} reference lines, {len(y)} lines; first differences: " + "; ".join(f"line {i}: '{u}' | '{v}'" for i, u, v in dl))
    out.append(f"  {label}: {same} of {total} runs identical to the reference, at N = {', '.join(map(str, nref)) or 'none'}"
               + (f"; no reference run at N = {', '.join(map(str, noref))}" if noref else ""))
text = "\n".join(out)
print(text)
open(a.out, "w").write(text + "\n")
