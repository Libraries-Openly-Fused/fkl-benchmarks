#!/usr/bin/env python3
"""The memory and the core clock of every point of the window, from its sampler (one line every 100 ms) and from the programs' own files (CPU only).

  python3 -I results/rx9060/repetitions-100/analysis/clocks.py results/rx9060/repetitions-100/window [table.csv]

stencil    the samples between "timing start" and "timing end" (stdout.txt): the warm-up of the pair and its 20 repetitions
pipeline   the clocks that the program reads directly after the last repetition of a pair
table3     the same, after the last repetition of a row
reduction  the program does not read the memory clock and does not write the time of a point, so: the sampled memory clock over the whole process, as
           lengths of time at one value; and the core clock that the program reads directly after the last repetition
"""
import csv
import datetime
import itertools
import pathlib
import re
import sys

W = pathlib.Path(sys.argv[1])


def table(p):
    return list(csv.DictReader(line for line in open(p) if not line.startswith("#")))


S = [(int(r["time_ns"]), int(r["sclk_hz"]) / 1e6, int(r["mclk_hz"]) / 1e6) for r in table(W / "gpu_clocks.csv") if r["sclk_hz"] and r["mclk_hz"]]
out = [["experiment", "point", "rows", "run", "source", "samples", "mclk_min_mhz", "mclk_mean_mhz", "mclk_max_mhz", "sclk_min_mhz", "sclk_mean_mhz", "sclk_max_mhz"]]
for k in range(1, 6):
    R = W / f"run{k}"
    for d in sorted(R.glob("n[0-9]*")):
        a, b = map(int, re.search(r"timing start (\d+), timing end (\d+)", (d / "stdout.txt").read_text()).groups())
        v = [s for s in S if a <= s[0] <= b]
        m, c = [s[2] for s in v], [s[1] for s in v]
        out.append(["stencil", int(d.name[1:]), "rpp|fkl_batch", k, "sampler", len(v), min(m), sum(m) / len(m), max(m), min(c), sum(c) / len(c), max(c)])
    rows = {(r["variant"], int(r["batch"])): r for r in table(R / "pipeline/benchmark_rpp_preprocessing_a_GPU_AMD.csv")}
    for a, b in (("rpp_crop_batch_unsplit", "fastrpp_shared_once"), ("hand_roi_halfpixel_once", "fkl_fused_halfpixel_once")):
        for n in sorted({n for v, n in rows if v == a}):
            m, c = float(rows[(b, n)]["mclk_end_mhz"]), float(rows[(b, n)]["sclk_end_mhz"])
            out.append(["pipeline", n, f"{a}|{b}", k, "after the last repetition", 1, m, m, m, c, c, c])
    for r in table(R / "table3/e21_rpp_timing.csv"):
        m, c = float(r["mclk_mhz_after"]), float(r["sclk_mhz_after"])
        out.append(["table3", int(r["n"]), r["row"], k, "after the last repetition", 1, m, m, m, c, c, c])
    for r in table(R / "reduction/e20_reductions_GPU_AMD.csv"):
        if r["version"] == "fkl":
            c = float(r["sclk_after_mhz"])
            out.append(["reduction", int(r["crops"]), "rpp|fkl", k, "after the last repetition", 1, "", "", "", c, c, c])
groups = {}
for r in out[1:]:
    groups.setdefault((r[0], r[2]), {}).setdefault(r[1], []).append(r)
for (e, p), points in groups.items():
    print(f"\n{e} {p}: memory clock MHz (smallest-largest of the five starts) / core clock MHz (mean of the five starts)")
    for n, rs in sorted(points.items()):
        m = "not read" if rs[0][6] == "" else f"{min(r[6] for r in rs):.0f}-{max(r[8] for r in rs):.0f}"
        print(f"  {n:>4}: {m:>10} / {sum(r[10] for r in rs) / len(rs):.0f}")
print("\nreduction, the whole process: memory clock MHz x seconds, in order (the first seconds are the checks on the CPU before the first warm-up)")
for line in open(W / "console.txt"):
    m = re.match(r"# (\S+) (run\d)/reduction: .* : (\d+) ms after", line)
    if m:
        end = int(datetime.datetime.fromisoformat(m[1]).timestamp() * 1e9) + 10**9   # the console has whole seconds
        v = [s[2] for s in S if end - (int(m[3]) + 2000) * 10**6 <= s[0] <= end]
        print(f"  {m[2]}: " + ", ".join(f"{k:.0f} x {len(list(g)) / 10:.1f}" for k, g in itertools.groupby(v)))
if len(sys.argv) > 2:
    with open(sys.argv[2], "w", newline="") as f:
        csv.writer(f).writerows([[f"{x:.0f}" if isinstance(x, float) else x for x in r] for r in out])
