#!/usr/bin/env python3
"""E16-COMPOSE record: the README's tables, from the record's own files (CPU only: reads the record; writes one markdown file).

  e16_compose_readme_numbers.py <record folder> --out analysis/readme-numbers.md

1. Table 1 per configuration, whole-call and kernel-only: composition / FKL fused (analysis/tables/table1_ratios.csv), and FKL separate / FKL fused.
2. Kernels per call of every composition and FKL row of the comparison: the nsys count of window2 (table 2: step kernels + attention kernels per call;
   for rows without a step, the program's own kernels column of the nsys run) against the kernels column of the timed runs (window/).
3. The error columns (max_abs_err against E16's fp32 reference, the program's own check) of each composition and of FKL's fused row of the same kind,
   per configuration (the three timed runs must agree).
4. Table 2 per configuration: the separate step's share of the kernel-only call.
"""
import argparse, csv, os, statistics, collections

ap = argparse.ArgumentParser()
ap.add_argument("rec"); ap.add_argument("--out", required=True)
a = ap.parse_args()
R = a.rec


def rows(p):
    with open(os.path.join(R, p)) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


CFG = lambda r: (int(r["d"]), r["causal"], int(r["seq"]), r["bh"])
t1 = rows("analysis/tables/table1_ratios.csv")
t2 = rows("analysis/tables/table2_steps.csv")
EPI = ["cudnn_epilogue", "cutlass_epilogue", "epilogue_flash", "epilogue_flashattn"]
FP8 = ["cudnn_fp8dequant", "cutlass_fp8dequant", "fp8dequant_flash", "fp8dequant_compiled_flash", "fp8dequant_flashattn", "fp8dequant_compiled_flashattn"]
out = ["# E16-COMPOSE: the README's tables (scripts-used/e16_compose_readme_numbers.py, from this record's files)", ""]
by = collections.defaultdict(dict)
for r in t1:
    by[CFG(r)][r["composition"]] = r
cfgs = sorted(by)
for kind, comps, fused, sep in (("epilogue o*a+b", EPI, "mma_epilogue_fused", "mma_epilogue_separate"), ("fp8 e4m3 K,V prologue", FP8, "mma_fp8kv_fused", "mma_fp8kv_unfused")):
    for col, what in (("composition_over_fused", "whole call (window/, median of 3 timed runs)"), ("composition_over_fused_kernel", "kernel only (window2/ nsys)")):
        sepcol = "separate_ms" if col == "composition_over_fused" else "separate_kernel_us"
        fcol = "fused_ms" if col == "composition_over_fused" else "fused_kernel_us"
        out += [f"## Table 1, {kind}: time / FKL {fused}, {what}; above 1 = FKL fused is faster", "",
                "| D | causal | S | BH | FKL fused | " + " | ".join(comps) + f" | FKL {sep} |", "|---" * (6 + len(comps)) + "|"]
        for c in cfgs:
            rr = by[c]
            anyr = rr[comps[0]]
            unit = "ms" if col == "composition_over_fused" else "us"
            out.append(f"| {c[0]} | {c[1]} | {c[2]} | {c[3]} | {float(anyr[fcol]):.4g} {unit} | " + " | ".join(f"{float(rr[x][col]):.3f}" for x in comps)
                       + f" | {float(anyr[sepcol]) / float(anyr[fcol]):.3f} |")
        out.append("")
# 2. kernels per call
timed = collections.defaultdict(set)
for prog, csvn in (("e16-attention", "e16_attention"), ("e16-cudnn", "e16_cudnn"), ("e16-cutlass", "e16_cutlass"), ("e16-baselines", "e16_baselines"), ("e16-baselines-compose", "e16_baselines_compose")):
    for k in (1, 2, 3):
        for r in rows(f"window/timed/{prog}/run{k}/{csvn}.csv"):
            timed[(r["variant"], CFG(r))].add(r["kernels"])
STEPN = {"mma_epilogue_separate": 1, "mma_fp8kv_unfused": 1, "cudnn_epilogue": 1, "cudnn_fp8dequant": 1, "cutlass_epilogue": 1, "cutlass_fp8dequant": 1, "epilogue_flash": 1,
         "epilogue_flashattn": 1, "fp8dequant_flash": 4, "fp8dequant_flashattn": 4, "fp8dequant_compiled_flash": 2, "fp8dequant_compiled_flashattn": 2}
nsk = {}
for r in t2:
    nsk[(r["row"], CFG(r))] = STEPN[r["row"]] + int(r["attention_kernels_per_call"])
out += ["## Kernels per call", "", "nsys (window2: the calls of the timed blocks; step kernels + attention kernels) and the kernels column of the 3 timed runs (window/; the C++ "
        "programs count with CUPTI, the Python script with the PyTorch profiler).", "",
        "| row | nsys, over the 20 configurations | timed runs' kernels column | equal |", "|---|---|---|---|"]
for row in ["mma_epilogue_fused", "mma_epilogue_separate"] + EPI + ["mma_fp8kv_fused", "mma_fp8kv_unfused"] + FP8:
    tv = sorted({v for (rw, c), s in timed.items() if rw == row for v in s})
    if row in STEPN:
        nv = sorted({v for (rw, c), v in nsk.items() if rw == row})
        eq = all(timed[(row, c)] == {str(v)} for (rw, c), v in nsk.items() if rw == row)
        out.append(f"| {row} | {', '.join(map(str, nv))} | {', '.join(tv)} | {'yes' if eq else 'NO'} |")
    else:
        out.append(f"| {row} | (no step: the fused kernel; table 2 does not cover it) | {', '.join(tv)} | |")
out.append("")
# 3. errors
err = collections.defaultdict(set)
for prog, csvn in (("e16-attention", "e16_attention"), ("e16-cudnn", "e16_cudnn"), ("e16-cutlass", "e16_cutlass"), ("e16-baselines", "e16_baselines"), ("e16-baselines-compose", "e16_baselines_compose")):
    for k in (1, 2, 3):
        for r in rows(f"window/timed/{prog}/run{k}/{csvn}.csv"):
            err[(r["variant"], CFG(r))].add(r["max_abs_err"])
out += ["## The error columns: max_abs_err against E16's fp32 reference (the programs' own check; first and last head)", "",
        "Per row: the range over the 20 configurations; 'runs agree' = the three timed runs give the same value in every configuration.", "",
        "| row | max_abs_err, min-max over the 20 configurations | runs agree | configurations where it is above FKL's fused row of the same kind |", "|---|---|---|---|"]
for row, fused in [(x, "mma_epilogue_fused") for x in ["mma_epilogue_fused", "mma_epilogue_separate"] + EPI] + [(x, "mma_fp8kv_fused") for x in ["mma_fp8kv_fused", "mma_fp8kv_unfused"] + FP8]:
    vals = {c: s for (rw, c), s in err.items() if rw == row}
    agree = all(len(s) == 1 for s in vals.values())
    v = [float(next(iter(s))) for s in vals.values()]
    above = sum(1 for c, s in vals.items() if float(next(iter(s))) > float(next(iter(err[(fused, c)]))))
    out.append(f"| {row} | {min(v):.3g}-{max(v):.3g} | {'yes' if agree else 'NO'} | {above} of {len(vals)} |")
out.append("")
# 4. table 2
by2 = collections.defaultdict(dict)
for r in t2:
    by2[CFG(r)][r["row"]] = r
rows2 = ["mma_epilogue_separate"] + EPI + ["mma_fp8kv_unfused"] + FP8
out += ["## Table 2: the separate step's share of the kernel-only call (window2 nsys; step kernels' time / the call's summed kernel time)", "",
        "| D | causal | S | BH | " + " | ".join(rows2) + " |", "|---" * (4 + len(rows2)) + "|"]
for c in sorted(by2):
    out.append(f"| {c[0]} | {c[1]} | {c[2]} | {c[3]} | " + " | ".join(f"{float(by2[c][x]['step_share_of_kernel_call']):.3f}" for x in rows2) + " |")
out.append("")
open(a.out, "w").write("\n".join(out) + "\n")
print(f"wrote {a.out}: {len(out)} lines")
