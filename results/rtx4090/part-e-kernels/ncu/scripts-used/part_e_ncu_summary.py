#!/usr/bin/env python3
"""Part E item 3: the table of the ncu slot (profiles/<run>/raw.csv, written by ncu_one.sh from each run's report).

  part_e_ncu_summary.py <profiles dir> <out csv>

Mapping: every run's kernels are in launch order. E16 runs (FKL, cuDNN, CUTLASS) make one call per configuration, in the program's loop order;
the configuration of the i-th kernel is the i-th data row of the program's own CSV in the run folder (d, seq, causal), and the script stops
unless those rows are the 8 configurations in the order D (64, 128), then S (512, 8192), then causal (0, 1). E19 and E20 runs are one kernel
(N from the run's name). FKL E16 kernels: the tile (blockQ, blockKV, numWarps) is read from the last three top-level template arguments of
FlashAttentionMmaDPP<...> in the kernel name; the grid must equal (S / blockQ) x BH with BH = 512 at S = 512 and 32 at S = 8,192 (the
E16 shape: BH x S = 262,144 tokens), and the kernel is mapped to its one-kernel TU (fkl-self/kernel-tus/<variant>_d<D>_q<Q>_kv<KV>_w<W>.cu).
Columns as E21-NCU's table: registers (launch__registers_per_thread), shared memory static/dynamic (bytes), theoretical occupancy
(sm__maximum_warps_per_active_cycle_pct), achieved occupancy (sm__warps_active.avg.pct_of_peak_sustained_active), the occupancy limiter
(the smallest launch__occupancy_limit_*, ties joined by +), grid and block. ncu's durations are not read.
"""
import csv
import os
import sys

prof, out = sys.argv[1], sys.argv[2]
RUNS = ["e16_mma_raw", "e16_mma_epilogue_fused", "e16_mma_fp8kv_fused", "e19_fkl_batch_10", "e19_fkl_batch_150", "e20_fkl_10", "e20_fkl_150",
        "cudnn_sdpa", "cudnn_fp8dequant", "cudnn_epilogue", "cutlass_fmha", "cutlass_epilogue", "cutlass_fp8dequant"]
CONFIGS = [(d, s, c) for d in (64, 128) for s in (512, 8192) for c in (0, 1)]
BH = {512: 512, 8192: 32}
LIMITS = ["registers", "shared_mem", "warps", "blocks"]
problems = []


def num(v):
    return float(v.replace(",", ""))


UNIT = {"byte/block": 1, "Kbyte/block": 1000, "Mbyte/block": 1000 ** 2}   # ncu's raw page: decimal prefixes (24.576 Kbyte = 24,576 bytes)
units = {}


def raw(run):
    rows = list(csv.reader(open(os.path.join(prof, run, "raw.csv"))))
    h = rows[0]
    units[run] = dict(zip(h, rows[1]))
    return [dict(zip(h, r)) for r in rows[2:]]


def nbytes(run, k, col):
    u = units[run][col]
    if u not in UNIT:
        problems.append(f"{run}: unit {u!r} of {col}")
        return -1
    return int(round(num(k[col]) * UNIT[u]))


def top_args(name, templ):
    """The top-level template arguments of the first `templ<...>` in name."""
    i = name.index(templ + "<") + len(templ) + 1
    depth, cur, args = 0, "", []
    while True:
        ch = name[i]
        if ch == "<" or ch == "(":
            depth += 1
        elif ch == ">" or ch == ")":
            if depth == 0:
                args.append(cur.strip())
                return args
            depth -= 1
        if ch == "," and depth == 0:
            args.append(cur.strip())
            cur = ""
        else:
            cur += ch
        i += 1


def program_configs(run):
    csvname = {"e16": "e16_attention.csv", "cudnn": "e16_cudnn.csv", "cutlass": "e16_cutlass.csv"}[run.split("_")[0]]
    lines = [l for l in open(os.path.join(prof, run, csvname)) if not l.startswith("#")]
    rd = list(csv.DictReader(lines))
    return [(int(r["d"]), int(r["seq"]), int(r["causal"])) for r in rd]


table = []
for run in RUNS:
    ks = raw(run)
    if run.startswith(("e16_", "cudnn_", "cutlass_")):
        cfg = program_configs(run)
        if cfg != CONFIGS:
            problems.append(f"{run}: the program's CSV rows are {cfg}, not the 8 configurations in loop order")
        if len(ks) != len(cfg):
            problems.append(f"{run}: {len(ks)} kernels, {len(cfg)} configurations")
        points = [f"D{d} S{s} causal{c}" for d, s, c in cfg]
    else:
        n = run.rsplit("_", 1)[1]
        if len(ks) != 1:
            problems.append(f"{run}: {len(ks)} kernels, not 1")
        points = [f"N{n}"]
    for k, point in zip(ks, points):
        grid, block = int(num(k["launch__grid_size"])), int(num(k["launch__block_size"]))
        lim = {l: num(k["launch__occupancy_limit_" + l]) for l in LIMITS}
        m = min(lim.values())
        limiter = "+".join(l for l in LIMITS if lim[l] == m)
        tu = ""
        if run.startswith("e16_"):
            d, s, c = (int(x[1:]) for x in point.replace("causal", "c").split())
            a = top_args(k["Kernel Name"], "FlashAttentionMmaDPP")
            q, kv, w = int(a[-3]), int(a[-2]), int(a[-1])
            if int(a[1]) != d:
                problems.append(f"{run} {point}: the kernel's D is {a[1]}")
            want = (s // q) * BH[s]
            if grid != want:
                problems.append(f"{run} {point}: grid {grid}, predicted (S/blockQ) x BH = {want}")
            tu = f"{run[4:]}_d{d}_q{q}_kv{kv}_w{w}"
        elif run.startswith(("e19_", "e20_")):
            tu = {"e19": "e19_fkl_batch_n", "e20": "e20_fkl_n"}[run[:3]] + run.rsplit("_", 1)[1]
        table.append({"run": run, "point": point, "kernel_short": k["Kernel Name"][:90], "tu": tu, "grid": grid, "block": block,
                      "registers": int(num(k["launch__registers_per_thread"])),
                      "smem_static_B": nbytes(run, k, "launch__shared_mem_per_block_static"),
                      "smem_dynamic_B": nbytes(run, k, "launch__shared_mem_per_block_dynamic"),
                      "theoretical_pct": num(k["sm__maximum_warps_per_active_cycle_pct"]),
                      "achieved_pct": num(k["sm__warps_active.avg.pct_of_peak_sustained_active"]),
                      "limit_registers": lim["registers"], "limit_shared_mem": lim["shared_mem"], "limit_warps": lim["warps"], "limit_blocks": lim["blocks"],
                      "limiter": limiter, "kernel_name": k["Kernel Name"]})

with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
    w.writeheader()
    w.writerows(table)
for r in table:
    print(f"{r['run']:24s} {r['point']:20s} {r['tu']:40s} grid {r['grid']:6d} x {r['block']:3d} | reg {r['registers']:3d} | theo {r['theoretical_pct']:5.1f} "
          f"| achieved {r['achieved_pct']:5.1f} | smem {r['smem_static_B']}/{r['smem_dynamic_B']} | limiter {r['limiter']} (blocks/SM: reg {r['limit_registers']:g}, smem {r['limit_shared_mem']:g}, "
          f"warps {r['limit_warps']:g}, blocks {r['limit_blocks']:g})")
print(f"{len(table)} kernels; problems: {len(problems)}")
for p in problems:
    print("PROBLEM:", p)
sys.exit(1 if problems else 0)
