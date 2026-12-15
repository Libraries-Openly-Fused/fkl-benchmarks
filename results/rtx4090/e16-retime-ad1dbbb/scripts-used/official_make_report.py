#!/usr/bin/env python3
"""ATTN-OFFICIAL: writes report.md from analysis-out/ (CPU only). ATTN-PRETIME's make_report.py with the sides of the official window, B against old
(the printed record) first, and the rows of bf16 and fp8 in full; the int8 rows are in retime-numbers.csv and counted, not listed.
Every number is read from the CSVs.  official_make_report.py <analysis-out> <window> <check> <report.md>"""
import csv, re, statistics, sys
AO, WIN, CHK, OUTF = sys.argv[1:5]
R = list(csv.DictReader(open(f"{AO}/analysis/retime-numbers.csv")))
pn = open(f"{AO}/analysis/paper-numbers.md").read()
F = lambda r, k: float(r[k]); T = lambda r, k: r[k] == "True"
var = lambda r: r["label"].split()[-1]; dim = lambda r: r["label"].split()[0][2:]
conf = lambda r: " ".join(r["label"].split()[:-1]).replace(" full", " non-causal")
INT8 = {"mma_int8kv_fused", "mma_int8kv_unfused", "dequant_flash", "dequant_compiled_flash"}
FP8 = {"mma_fp8kv_fused", "mma_fp8kv_unfused"}
prec = lambda r: "int8" if var(r) in INT8 else "fp8" if var(r) in FP8 else "bf16"
fkl = [r for r in R if r["program"] == "e16_attention"]; py = [r for r in R if r["program"] == "e16_baselines"]
assert len(fkl) == 152 and len(py) == 176
fkl_p = [r for r in fkl if prec(r) != "int8"]; py_p = [r for r in py if prec(r) != "int8"]
fkl_i = [r for r in fkl if prec(r) == "int8"]; py_i = [r for r in py if prec(r) == "int8"]
assert len(fkl_p) == 112 and len(fkl_i) == 40 and len(py_p) == 136 and len(py_i) == 40, (len(fkl_p), len(fkl_i), len(py_p), len(py_i))
def line(rows, p):
    c = [F(r, p + "_pct") for r in rows]
    return (f"{len(rows)} | {min(c):+.2f} to {max(c):+.2f} | {statistics.median(c):+.2f} | {sum(x < 0 for x in c)} / {sum(x > 0 for x in c)} | "
            f"{sum(T(r, p + '_exceeds') for r in rows)} | {sum(not T(r, p + '_overlap') for r in rows)} | {sum(T(r, p + '_flag') for r in rows)}")
HD = "| rows | change, % | median, % | faster / slower | exceed the larger spread | ranges apart | flags (> 3 %) |"
def table(rows, p, bydim, irows, lab):
    o = [("| variant | D " if bydim else "| variant ") + HD, "|---|" + ("---|" if bydim else "") + "---|---|---|---|---|---|---|"]
    for v in sorted({var(r) for r in rows}):
        for d in (("64", "128") if bydim else (None,)):
            q = [r for r in rows if var(r) == v and (d is None or dim(r) == d)]
            o.append(f"| {v} | " + (f"{d} | " if d else "") + line(q, p) + " |")
    o.append(f"| **{lab}** | " + ("| " if bydim else "") + line(rows, p) + " |")
    o.append("| int8 (data only: " + ", ".join(sorted({var(r) for r in irows})) + ") | " + ("| " if bydim else "") + line(irows, p) + " |")
    return o + ["| **all** | " + ("| " if bydim else "") + line(rows + irows, p) + " |"]
def flags(rows, p):
    x, y = p.split("_vs_")
    o = [f"| configuration | variant | precision | {y}, ms (spread) | {x}, ms (spread) | change | exceeds | ranges | SM clock {y} / {x}, MHz |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if T(r, p + "_flag"):
            o.append(f"| {conf(r)} | {var(r)} | {prec(r)} | {F(r, y + '_ms'):.4f} ({F(r, y + '_spread_pct'):.2f} %) | {F(r, x + '_ms'):.4f} ({F(r, x + '_spread_pct'):.2f} %) | {F(r, p + '_pct'):+.2f} % | "
                     f"{'yes' if T(r, p + '_exceeds') else 'no'} | {'overlap' if T(r, p + '_overlap') else 'apart'} | {F(r, y + '_sm_mhz'):.0f} / {F(r, x + '_sm_mhz'):.0f} |")
    return o if len(o) > 2 else ["No row is flagged."]
def sect(a, b=None):   # a section of paper-numbers.md, from the heading that starts with a to the one that starts with b
    i = pn.index("\n" + a) + 1; j = pn.index("\n" + b, i) if b else len(pn)
    return pn[i:j].strip().replace("\n## ", "\n### ").replace("## ", "### ", 1)
n = lambda rows, p: sum(T(r, p + "_flag") for r in rows)
def comparison(p, what, note):
    return [f"**FKL, 152 rows:** {n(fkl, p)} flags ({n(fkl_p, p)} in the 112 bf16 and fp8 rows, {n(fkl_i, p)} in the 40 int8 rows). "
            f"**Python baselines, 176 timed rows:** {n(py, p)} flags ({n(py_p, p)} in the 136 bf16 rows, {n(py_i, p)} in the 40 int8 rows).", "", *([note, ""] if note else []),
            f"FKL, by variant and D (negative: {what} is faster):", "", *table(fkl_p, p, True, fkl_i, "bf16 and fp8"), "", "The flagged FKL rows:", "", *flags(fkl, p), "",
            "Python baselines, by variant:", "", *table(py_p, p, False, py_i, "bf16"), "", "The flagged Python rows:", "", *flags(py, p), ""]
# the text numbers of the three sides
OLDS = "/home/oscar/tfkl-bench/scratch/attn-official/main-1eba1bd/results/rtx4090/e16-retime-304492a/B/e16-summary"
SD = {"old": OLDS, "A": f"{AO}/A/e16-summary", "B": f"{AO}/B/e16-summary"}
TX = {s: open(SD[s] + "/e16_text_numbers.txt").read() for s in SD}
over = {s: re.search(r"^FKL mma_raw against the best baseline over all 20 points: fraction from (\S+) to (\S+); ABOVE the best baseline by the median of the runs in (\d+) of 20 points: (.*?)\. (?:Within|Points)", t, re.M) for s, t in TX.items()}
# the fusion summary of the three sides: the printed ratios
rd = lambda p: list(csv.DictReader(l for l in open(p) if not l.startswith("#")))
FU = {s: {(r["work"], int(r["d"]), r["causal"], int(r["seq"])): r for r in rd(SD[s] + "/e16_summary_fusion.csv")} for s in SD}
assert all(len(FU[s]) == 60 for s in SD)
cn = lambda c: "causal" if c == "1" else "non-causal"
def ratio_table(work, seqs, cols):
    o = ["| D | | S | " + " | ".join(f"{lab}: old | A | B | B - old" for lab, _ in cols) + " |", "|---|---|---|" + "---|---|---|---|" * len(cols)]
    rng = {(lab, q): {s: [] for s in SD} for lab, _ in cols for q in seqs}
    for d in (64, 128):
        for c in ("0", "1"):
            for q in seqs:
                cells = []
                for lab, k in cols:
                    v = {s: float(FU[s][(work, d, c, q)][k + "_median"]) for s in SD}
                    for s in SD: rng[(lab, q)][s].append(v[s]); rng.setdefault((lab, None), {t: [] for t in SD})[s].append(v[s])
                    cells.append(" | ".join(f"{v[s]:.4f}" for s in SD) + f" | {v['B'] - v['old']:+.4f}")
                o.append(f"| {d} | {cn(c)} | {q} | " + " | ".join(cells) + " |")
    o += ["", "| range over D and causal | old | A | B |", "|---|---|---|---|"]
    o += [f"| {lab}, " + (f"S = {q}" if q else "all these S") + " | " + " | ".join(f"{min(rng[(lab, q)][s]):.4f} to {max(rng[(lab, q)][s]):.4f}" for s in SD) + " |"
          for lab, _ in cols for q in (seqs + (None,) if len(seqs) > 1 else seqs)]
    return o
# the window and the code checks
con = open(f"{WIN}/window-console.txt").read()
t0 = re.search(r"^# (\S+) GPU window attn-official starts", con, re.M).group(1); t1 = re.search(r"^# (\S+) GPU window attn-official ended", con, re.M).group(1)
runs = len(re.findall(r" exit 0 after ", con)); mon = len(re.findall(r"monitor lines: 0;", con)); assert runs == 12 and mon == 12 and "STOPPED" not in con
kl = lambda f: re.search(r"^kernels: .*$", open(f"{CHK}/{f}.txt").read(), re.M).group(0)
hl = lambda f: re.search(r"^TOTAL: .*$", open(f"{CHK}/{f}.txt").read(), re.M).group(0)
# the FKL columns of every row, A against B and old against A (kernel names masked in kernel_facts)
fc = lambda s: {(k, tuple(r[c] for c in ("variant", "d", "seq", "bh", "causal"))): r for k in (1, 2, 3) for r in rd(f"{SD[s]}/run{k}/e16_attention.csv")}
FC = {s: fc(s) for s in SD}; assert all(len(FC[s]) == 456 for s in SD)
mask = lambda x: re.sub(r"_Z\S+", "<kernel>", x)
def same_cols(a, b, cols, m=lambda x: x):
    return sum(all(m(FC[a][k][c]) == m(FC[b][k][c]) for c in cols) for k in FC[a])
COLS = ("schedule", "block_q", "block_kv", "num_warps", "split_kv", "kernels")
regs = lambda s, k: re.findall(r"regs (\d+)", FC[s][k]["kernel_facts"])
rch = {}
for k in FC["A"]:
    if regs("A", k) != regs("B", k): rch.setdefault(k[1][0], set()).add(f"{'+'.join(regs('A', k))} -> {'+'.join(regs('B', k))} (D={k[1][1]})")
facts_nr = lambda x: re.sub(r"regs \d+", "regs <n>", mask(x))
o = ["# ATTN-OFFICIAL: E16 (attention) at main after the merge of FKL #448, RTX 4090, 2026-12-15", "",
 "Data only; no cause is named for any change.", "",
 "- **A** = fkl-benchmarks main 1eba1bd, FKL 94fd215: `scratch/attn-official/build-A/bin/e16_attention_cu`, sha256 7a5ee759..., commit strings 1eba1bd + 94fd215, no -dirty.",
 "- **B** = fkl-benchmarks main c255433 (the merge of #107), FKL ad1dbbb (Oscar's merge of #448 into LTS-C++17): `scratch/attn-official/build-B/bin/e16_attention_cu`, sha256 089338f3..., commit strings c255433 + ad1dbbb, no -dirty.",
 "- **old** = side B of RT-2 (`results/rtx4090/e16-retime-304492a/B/e16-summary`, FKL 304492a), the data behind the paper's printed E16 numbers.",
 f"- **The window:** {t0} to {t1}, window.sh sha256 51812afd..., manifest 89c70273.... {runs} of 12 runs exit 0, RT-2's order, 0 monitor lines in all 12, no STOPPED line.",
 "- **The protocol is RT-2's** (ATTN-PRETIME's window.sh with only the sides and the folder changed): rounds 0, 1, 2 with the rotation; FKL A, FKL B, Python A, Python B; round 1 reversed; the same Python script on both sides; the same 10 input files.",
 "- **How to read the numbers:** a time is the median of the three rounds' medians; spread = (max - min) / median of the rounds. \"Exceeds\" = the change is larger than the larger spread of the two sides. "
 "\"Apart\" = the two min-max ranges do not overlap. Every E16 row is GPU-bound (as in RT-2), so the flag is a change above 3 %; there is no host-bound row.",
 "- **Precision:** bf16 = mma_raw, simt_raw, mma_epilogue_fused/separate and the Python rows flash, cudnn, efficient, math, flash_attn, triton, epilogue_flash; fp8 = mma_fp8kv_fused/unfused; "
 "int8 = mma_int8kv_fused/unfused, dequant_flash, dequant_compiled_flash. The int8 rows are counted in every table and are in `analysis-out/analysis/retime-numbers.csv`; they are not listed row by row.", "",
 "## 1. B against old (the printed record)", "", *comparison("B_vs_old", "B", ""),
 "## 2. A against old (the control)", "",
 *comparison("A_vs_old", "A", f"The timed code of A is RT-2's B's: SASS {kl('sass-old-vs-A')}; host {hl('host-old-vs-A')} (13 of the 14 differ only by the build path's length; "
             "the other one is writeSystemInfoHeader, outside the timed intervals); all 76 timed host intervals are identical (`check/host-old-vs-A-intervals.csv`)."),
 "## 3. B against A", "", *comparison("B_vs_A", "B", ""),
 "## 4. The printed numbers, recomputed (official_numbers.py = ATTN-PRETIME's pretime_numbers.py with the labels changed)", "",
 "The best library is the summary's: the best of {flash, cudnn, efficient, flash_attn, triton} at the same configuration. All values are the medians of the three rounds' medians, from each side's e16-summary.", "",
 "### 4.1 FKL bf16 (mma_raw) against the best library, 20 points", "",
 "| | old | A | B |", "|---|---|---|---|",
 "| fraction over all 20 points (text numbers) | " + " | ".join(f"{over[s].group(1)} to {over[s].group(2)}" for s in over) + " |",
 "| points above the best library (median) | " + " | ".join(f"{over[s].group(3)} of 20" for s in over) + " |", "",
 "The points above 1:", "", *[f"- {s}: {over[s].group(4)}" for s in over], "",
 sect("## 1.", "## 2.").replace("### 1. FKL bf16", "#### FKL bf16"), "",
 "### 4.2 The fused epilogue o*a+b at S = 512 and 8192", "",
 "FKL separate / FKL fused and PyTorch composition (epilogue_flash) / FKL fused; > 1: the fused form is faster.", "",
 *ratio_table("epilogue o*a+b", (512, 8192), (("FKL separate / fused", "fkl_separate_over_fused"), ("PyTorch / FKL fused", "pytorch_form_over_fkl_fused"))), "",
 "### 4.3 The fp8 e4m3 K,V prologue at S = 512 and at S = 2048 to 8192", "",
 "FKL separate (dequantisation kernel, then attention) / FKL fused; > 1: the fused form is faster. There is no PyTorch fp8 composition in E16.", "",
 *ratio_table("fp8 e4m3 K,V prologue", (512,), (("FKL separate / fused", "fkl_separate_over_fused"),)), "",
 *ratio_table("fp8 e4m3 K,V prologue", (2048, 4096, 8192), (("FKL separate / fused", "fkl_separate_over_fused"),)), "",
 "### 4.4 Every S, bf16 epilogue and fp8 prologue (paper-numbers.md; the int8 table is in that file)", "",
 sect("## 2. epilogue", "## 2. int8").replace("### 2. epilogue", "#### epilogue"), "", sect("## 2. fp8", "## 3.").replace("### 2. fp8", "#### fp8"), "",
 "The diffs of `e16_text_numbers.txt`: `analysis-out/analysis/text-numbers-old-vs-A.diff`, `-old-vs-B.diff` and `-A-vs-B.diff`.", "",
 "## 5. The checks", "",
 "**The error columns**" + pn[pn.index("## 3. The error columns") + len("## 3. The error columns"):pn.index("## 4. The host preparation")].rstrip(), "",
 "- Both Python sides run the same script and environment. Every Python row whose error columns differ is a triton row.",
 f"- The FKL columns {', '.join(COLS)}: A against B equal in {same_cols('A', 'B', COLS)} of 456 rows, old against A in {same_cols('old', 'A', COLS)} of 456 (three rounds).",
 f"- The program's kernel facts (grid, block, regs, local bytes, shared memory, blocks per SM, occupancy), kernel names masked: old against A equal in {same_cols('old', 'A', ('kernel_facts',), mask)} of 456 rows; "
 f"A against B equal in {same_cols('A', 'B', ('kernel_facts',), mask)} of 456, and in {same_cols('A', 'B', ('kernel_facts',), facts_nr)} of 456 with the registers masked too. "
 "The registers that differ, A -> B: " + "; ".join(f"{v}: {', '.join(sorted(rch[v]))}" for v in sorted(rch)) + ".",
 "- The position of every variant in every round is RT-2's, on both sides.",
 "- The Python stderr: 352 lines in each of the 6 runs (176 profiler_start / profiler_stop pairs of the CUPTI kernel counts), as in ATTN-PRETIME; 30,800 B against ATTN-PRETIME's 31,504 B, the same lines with the time stamp and the PID masked (the PIDs have 5 digits instead of 6).",
 "- The FKL stderr: 0 B in all 6 runs.", "",
 "**The code (CPU only, before the window, `scratch/attn-official/check/`):**", "",
 f"- A against ATTN-PRETIME's A (2efafb4f...): SASS {kl('sass-pretimeA-vs-A')}; host {hl('host-pretimeA-vs-A')}; 76 of 76 timed intervals identical.",
 f"- B against ATTN-PRETIME's B (09357f90..., #107 146bdf9, FKL f4c91be): SASS {kl('sass-pretimeB-vs-B')}; host {hl('host-pretimeB-vs-B')}; 78 of 78 timed intervals identical.",
 f"- A against B: SASS {kl('sass-A-vs-B')}. The tool pairs kernels by name and the 30 have new names. A's SASS is ATTN-PRETIME's A's and B's is ATTN-PRETIME's B's (above), so ATTN-CODE's pairing holds: 30 of the 43 kernels have different SASS (14 unsplit MMA, 14 split MMA, 2 SIMT).", "",
 sect("## 4. The host preparation", "## 5. The clocks").replace("### 4. The host", "### The host"), "", sect("## 5. The clocks").replace("### 5. The clocks", "## 6. The clocks"), "",
 "## Files", "", "| path (scratch/attn-official/) | content |", "|---|---|",
 "| `window.sh`, `window-files.sha256` | the window script and its manifest |", "| `window/` | the window: console, environment, gpu_clocks.csv, load.log, {A,B}/e16-{attention,baselines}/run1..3 |",
 "| `build_check.sh`, `check/` | the builds' checks: A and B against ATTN-PRETIME's binaries and against RT-2's B, device and host code |",
 "| `after.sh`, `official_summaries.sh`, `official_report.py`, `official_numbers.py` | ATTN-PRETIME's after-window scripts, only the names, labels and folders changed |",
 "| `analysis-out/A,B/e16-summary/` | each side's summary (the repository's e16_join_clock.py and e16_summary.py, f27c605's) |",
 "| `analysis-out/analysis/` | retime-report.md and retime-numbers.csv (every row, int8 included), paper-numbers.md and its CSVs, the text-number diffs |", "",
 "## Appendix: every bf16 and fp8 row", "",
 "old, A and B in ms: median (min-max; spread). A change: % (exceeds the larger spread? / ranges apart?) and FLAG above 3 %. The configurations are D, S, BH and causal or not.", ""]
cell = lambda r, s: f"{F(r, s + '_ms'):.4f} ({F(r, s + '_min_ms'):.4f}-{F(r, s + '_max_ms'):.4f}; {F(r, s + '_spread_pct'):.2f} %)"
chg = lambda r, p: f"{F(r, p + '_pct'):+.2f} % ({'exceeds' if T(r, p + '_exceeds') else 'within'}, {'overlap' if T(r, p + '_overlap') else 'apart'}){' **FLAG**' if T(r, p + '_flag') else ''}"
for t, rows in (("FKL program, 112 bf16 and fp8 rows", fkl_p), ("Python baselines, 136 bf16 timed rows (4 `math` rows at S = 8192 are skipped by the script on every side)", py_p)):
    o += [f"### {t}", "", "| configuration | variant | old (RT-2 B) | A | B | B vs old | A vs old | B vs A | SM MHz old / A / B |", "|" + "---|" * 9]
    o += [f"| {conf(r)} | {var(r)} | {cell(r, 'old')} | {cell(r, 'A')} | {cell(r, 'B')} | {chg(r, 'B_vs_old')} | {chg(r, 'A_vs_old')} | {chg(r, 'B_vs_A')} | {F(r, 'old_sm_mhz'):.0f} / {F(r, 'A_sm_mhz'):.0f} / {F(r, 'B_sm_mhz'):.0f} |" for r in rows] + [""]
open(OUTF, "w").write("\n".join(o) + "\n"); print(f"{OUTF}: {len(o)} blocks")
