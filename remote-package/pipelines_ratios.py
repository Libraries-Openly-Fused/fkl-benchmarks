#!/usr/bin/env python3
"""The ratios of the application pipelines, each computed as its printed figure or table computes it, from the three timed runs of a program.

  python3 pipelines_ratios.py <records/pipelines...> [<work folder>/fkl-benchmarks-pipelines/results/rtx4090]
      writes ratios.csv into the record: the ratio of each run, their median, smallest and largest. With the second folder also the printed ratio of the RTX 4090.
      A program without three runs that ended well and passed their checks gets no ratios, and a line says so. Exit 1 then, or when the record has none of the programs.
  python3 pipelines_ratios.py --check <.../results/rtx4090>
      computes the printed ratios again from the raw files of the records and compares them with the printed files. Exit 1 if one differs.

The rule. Inside each run, then the median of the three runs. Never the quotient of two medians, which gives other numbers:
  e4    gpu_mean_ms of the library / gpu_mean_ms of FKL (scripts/e4_summary.py); for the hand-written version hand_roi_once / the mean of the two FKL versions that run before and after
        it, fkl_fused_once and fkl_fused_once_after (e4_build_once_report.py)
  npp   the program's own column "Mean Speedup": the mean over the 100 iterations of NPP's time / FastNPP's time, not the quotient of the two mean times (cleanup_ab_report.py).
        Both tests of the program: cpu_part_every_call, FastNPP computes its CPU part in every call, as NPP does; No_CPU_Overhead, once before the calls
  e19   mean_ms of the library / mean_ms of fkl_batch, a run is one sweep over the numbers of crops (e19_retime_report.py)
  e20   mean_ms of the library / mean_ms of fkl, for NPP of fkl_half_pixel (e20_summary.py)"""
import csv
import os
import statistics
import subprocess
import sys

CROPS = [1, *range(10, 151, 10)]
RUNS = {"e4": "quiet-run{}", "npp": "run{}", "e19": "quiet-run{}", "e20": "quiet-run{}"}
FILES = {"e4": "e4_preprocessing.csv", "e19": "e19_batched_box.csv", "e20": "e20_reductions.csv"}
NPP = {"cpu_part_every_call": "test_npp_batchresize_x_split3D.csv", "No_CPU_Overhead": "test_npp_batchresize_x_split3D_No_CPU_Overhead.csv"}
PRINTED = {"e4": "e4-build-once", "npp": "cleanup-window-a/cleaned/e0-npp", "e19": "e19-crop-sweep-retime-94fd215/window", "e20": "e20-reductions/window"}
PAIRS = {"e4": [("opencv_percrop", "fkl_fused"), ("npp", "fkl_fused_half_pixel"), ("opencv_percrop", "fkl_fused_once"), ("npp", "fkl_fused_half_pixel_once"), ("opencv_percrop", "cvgs_fused_once"),
                ("hand_roi_once", "fkl_fused_once", "fkl_fused_once_after")],   # two versions of FKL: their mean
         "e19": [("opencv_cuda", "fkl_batch"), ("npp", "fkl_batch")], "e20": [("opencv_cuda", "fkl"), ("thrust", "fkl"), ("npp", "fkl_half_pixel")]}


def table(path):
    return list(csv.DictReader((x for x in open(path) if not x.startswith("#")), skipinitialspace=True))


def folders(program, base):   # the folders of the three timed runs; a run of e19 is one process per number of crops
    runs = [os.path.join(base, RUNS[program].format(i)) for i in (1, 2, 3)]
    return [[os.path.join(r, f"N{n:03d}") for n in CROPS] if program == "e19" else [r] for r in runs]


def ratios(program, base):   # {(program, part, pair, crops): [the ratio of run 1, 2, 3]}
    out = {}
    for run in folders(program, base):
        if program == "npp":
            one = {("npp", test, "NPP/FastNPP", int(r["Batch size"])): float(r["Mean Speedup"]) for test, name in NPP.items() for r in table(os.path.join(run[0], name))}
        else:
            rows = [r for f in run for r in table(os.path.join(f, FILES[program]))]
            if program == "e4":
                time = {(f"{r['experiment']} {r['src_w']}", int(r["batch"]), r["version"]): float(r["gpu_mean_ms"]) for r in rows}
            else:
                time = {(r["interval"], int(r["crops"]), r["version"]): float(r["mean_ms"]) for r in rows}
            one = {(program, part, f"{a}/{b[0]}" if len(b) == 1 else f"{a}/mean({', '.join(b)})", n): t / statistics.mean(time[part, n, x] for x in b)
                   for a, *b in PAIRS[program] for (part, n, v), t in time.items() if v == a and all((part, n, x) in time for x in b)}
        for k, x in one.items():
            out.setdefault(k, []).append(x)
    assert out and all(len(x) == 3 for x in out.values()), f"{base}: the three runs do not have the same rows"
    return out


def problem(program, folder):   # why a run does not count
    read = lambda name: open(os.path.join(folder, name)).read().strip() if os.path.exists(os.path.join(folder, name)) else None
    if read("exit_code.txt") != "0":
        return "it did not end well"
    if read("monitor.txt"):
        return "another program ran beside it"
    check = subprocess.run([sys.executable, "-I", "-B", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipelines_check.py"), program, folder], capture_output=True, text=True)
    return (check.stdout + check.stderr).strip().split("\n")[0] if check.returncode else ""


def check(printed):
    mine = {k: statistics.median(x) for p in RUNS for k, x in ratios(p, os.path.join(printed, PRINTED[p])).items()}
    theirs = {}   # key: (value, digits in the printed file)
    for name in ("e4_speedups.csv", "e4_speedups_once.csv"):
        for r in table(os.path.join(printed, "e4-build-once", name)):
            theirs["e4", f"{r['experiment']} {r['src_w']}", f"{r['baseline']}/{r['fused']}", int(r["batch"])] = r["speedup_median"], 2
    for r in table(os.path.join(printed, "e4-build-once/e4-build-once-report.csv")):
        if r["section"].startswith("hand_roi_once / mean("):
            theirs["e4", "E4a 3840", r["section"].replace(" / ", "/"), int(r["batch"])] = r["ratio"], 9
    for r in table(os.path.join(printed, "cleanup-window-a/cleanup-windows-ab-report.csv")):
        if r["table"].startswith("NPP GPU program, ") and r["number"].endswith(" speedup"):
            test = "No_CPU_Overhead" if "No_CPU_Overhead" in r["table"] else "cpu_part_every_call"
            theirs["npp", test, "NPP/FastNPP", int(r["number"].split()[0])] = r["cleaned_median"], 6
    for x in open(os.path.join(printed, "e19-crop-sweep-retime-94fd215/analysis/retime-report.txt")):
        x = x.replace(":", " ").replace("|", " ").split()   # crops, interval, OpenCV old, 304492a, aa5a538, new, NPP the same four
        if len(x) == 10 and x[1] in ("whole_call", "kernel_only"):
            theirs["e19", x[1], "opencv_cuda/fkl_batch", int(x[0])], theirs["e19", x[1], "npp/fkl_batch", int(x[0])] = (x[5], 3), (x[9], 3)
    for r in table(os.path.join(printed, "e20-reductions/analysis/e20-ratios.csv")):
        if r["pair"] != "fkl_half_pixel/fkl":
            theirs["e20", r["interval"], r["pair"], int(r["crops"])] = r["median"], 9
    bad = [k for k in mine.keys() | theirs.keys() if k not in mine or k not in theirs or f"{mine[k]:.{theirs[k][1]}f}" != f"{float(theirs[k][0]):.{theirs[k][1]}f}"]
    for k in sorted(bad)[:10]:
        print("  differs:", *k, "computed", mine.get(k), "printed", theirs.get(k, [None])[0])
    print(f"{len(mine)} ratios computed, {len(theirs)} printed, {len(bad)} differ")
    return 1 if bad else 0


def record(base, printed):
    result, bad = {}, 0
    for p in RUNS:
        if not os.path.isdir(os.path.join(base, p)):
            continue
        why = next((f"{os.path.relpath(f, base)}: {x}" for run in folders(p, os.path.join(base, p)) for f in run for x in [problem(p, f)] if x), "")
        if why:
            print(f"  no ratios of {p}: {why}")
            bad = 1
            continue
        result.update(ratios(p, os.path.join(base, p)))
    if not result:
        print("  no ratios: the record has no program with three complete runs")
        return 1
    old = {k: statistics.median(x) for p in {k[0] for k in result} for k, x in ratios(p, os.path.join(printed, PRINTED[p])).items()} if printed else {}
    with open(os.path.join(base, "ratios.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["program", "part", "pair", "crops", "run1", "run2", "run3", "median", "min", "max"] + ["printed_rtx4090"] * bool(printed))
        for k, x in result.items():
            w.writerow([*k, *(f"{y:.4f}" for y in (*x, statistics.median(x), min(x), max(x)))] + ([f"{old[k]:.4f}" if k in old else ""] if printed else []))
    print(f"  ratios.csv: {len(result)} ratios of {', '.join(dict.fromkeys(k[0] for k in result))}, by the rule of the printed figures")
    return bad


if len(sys.argv) == 3 and sys.argv[1] == "--check":
    sys.exit(check(sys.argv[2]))
if len(sys.argv) not in (2, 3) or sys.argv[1].startswith("-"):
    sys.exit(__doc__)
sys.exit(record(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None))
