#!/usr/bin/env python3
"""The official attention runs of 2026-12-26: one line per configuration and row, from the files of one window. CPU only, nothing runs. From bw1a_tables2.py (record e16-cudnn-autotune).
The ncu runs have one configuration only (D 64, not causal, S 512): the columns registers to ncu_kernel are empty in the other lines.

  tables.py <window folder> <e16_compose_tables.py> <e16_compose_clock.py's CSV of the timed runs> --out DIR [--programs a,b] [--no-ncu]

Reads, for the six programs: timed/<program>/run*/<csv>, nsys/<program>/{<csv>,<program>.sqlite}, ncu/<program>/{<csv>,raw.csv} (raw.csv = ncu --import <report> --csv --page raw
--print-units base --print-metric-instances details [--print-nvtx-rename kernel for the Python programs and e16-cudnn]).
Columns of rows.csv
  whole_ms            whole call: the median over the timed runs of each run's time_ms_median; whole_spread_pct = largest / smallest - 1 over the runs
  kernel_us           kernel only: median over the timed calls of the nsys run of the call's summed kernel durations (method and checks: e16_compose_tables.py, kernel_only)
  step_us             the part of the separate step's kernels (elementwise kernels before or after the attention)
  kernels             kernels per call (the program's own count in the timed runs; the nsys trace must agree)
  registers, occupancy_pct   ncu, of the row's kernel with the most matrix instructions: registers per thread; warps active in % of the peak while the SM is active
  matrix_instructions  ncu, the sum over the row's kernels, executed at warp level, by opcode; precision: what these opcodes compute in
  sm_mhz, power_w, temp_c, clock_flag   medians (temperature: maximum) of the timed runs' samples; flag = a run of the row that is more than 5 % below the window's median clock
  max_abs_err, mean_abs_err   the program's own check, which must be equal in all timed runs
plans.csv: what cuDNN's autotune() kept in every run (the AUTOTUNE lines of e16_cudnn_cu). A row *_autotune whose affine plan differs between the runs has a note; another ATTENTION
plan in the nsys or ncu run than in the timed runs is an error, because the numbers of one line would then come from two kernels.
Every row must be complete: a missing time, a kernel count that does not agree or an unassigned profiled kernel is an ERROR line and exit status 1."""
import argparse, collections, csv, importlib.util, os, re, statistics as st, sys

csv.field_size_limit(1 << 30)
PROGRAMS = [("e16-attention", "e16_attention.csv", False), ("e16-cudnn", "e16_cudnn.csv", True), ("e16-cutlass", "e16_cutlass.csv", False), ("e16-fp8", "e16_fp8.csv", False),
            ("e16-fp8-cutlass", "e16_fp8_cutlass.csv", False), ("e16-fp8-baselines", "e16_fp8_baselines.csv", True), ("e16-flashinfer", "e16_flashinfer.csv", True), ("e16-flashinfer-prims", "e16_flashinfer_prims.csv", True), ("e16-baselines", "e16_baselines.csv", True)]
PROFILED = (64, 512, 0)   # D, S, causal of the ncu runs
ap = argparse.ArgumentParser(); ap.add_argument("window"); ap.add_argument("tables"); ap.add_argument("clocks"); ap.add_argument("--out", required=True)
ap.add_argument("--programs", default=""); ap.add_argument("--no-ncu", action="store_true"); a = ap.parse_args()
if a.programs: PROGRAMS = [p for p in PROGRAMS if p[0] in a.programs.split(",")]
# e16_compose_tables.py with two changes in kernel_only, for rows with one call per block (long calls), where blocks and single calls look the same: the sequence must also lie inside the
# row's own [t_start_ms, t_end_ms] (the condition that the script checks afterwards) and start at its start, and it is searched in 2 s around it instead of 0.2 s
src = open(a.tables).read()
for old, new in (("lo, hi = t0 - 200_000_000, t1 + 200_000_000", "lo, hi = t0 - 2_000_000_000, t1 + 2_000_000_000"),
                 ("and all(c == reps * k for c in counts[i:i + blocks])]", "and all(c == reps * k for c in counts[i:i + blocks]) and t0 - 1_000_000 <= intervals[i][0] and intervals[i + blocks - 1][1] <= t1 + 1_000_000]\n        if reps == 1:   # the sequence that starts at the row's start\n            matches = sorted(matches, key=lambda i: abs(intervals[i][0] - t0))[:1]")):
    assert src.count(old) == 1, old; src = src.replace(old, new)
tb = importlib.util.module_from_spec(importlib.util.spec_from_loader("e16_compose_tables", loader=None)); exec(compile(src, a.tables, "exec"), tb.__dict__)
errors, notes = [], []


def rows_of(path):
    with open(path) as f: return list(csv.DictReader((l for l in f if not l.startswith("#")), skipinitialspace=True))


# the column schedule without the build time, which differs from run to run
def plan_text(x): return re.sub(r"; CPU time to start a call \d+ us", "", re.sub(r"plan\(\) [0-9.e+-]+ ms", "plan()", re.sub(r"graphs built in [0-9.e+-]+ s", "graphs built", x["schedule"])))


def attention_plan(x):   # cuDNN's plan of the attention graph; for the other programs the whole text
    m = re.search(r"\): sdpa (\S+) \(", x["schedule"]); return m[1] if m else plan_text(x)


def key(r): return int(r["d"]), int(r["seq"]), int(r["bh"]), int(r["causal"])


# ---- the timed runs
timed, order = collections.OrderedDict(), []
for d, c, _ in PROGRAMS:
    runs = sorted(x for x in os.listdir(f"{a.window}/timed/{d}") if x.startswith("run"))
    for run in runs:
        for r in rows_of(f"{a.window}/timed/{d}/{run}/{c}"):
            if r["blocks"] in ("", "0"):
                notes.append(f"not timed: {d}/{run} {r['variant']} {key(r)}: {r['note']}"); continue
            timed.setdefault((key(r), r["variant"]), []).append(dict(r, program=d))
        notes.append(f"timed {d}/{run} read")
nruns = {len(v) for v in timed.values()}
if len(nruns) != 1: errors.append(f"rows with different numbers of timed runs: {sorted(nruns)}")
for k, v in timed.items():
    for col in ("max_abs_err", "mean_abs_err", "kernels"):
        if len({x[col] for x in v}) != 1:   # Triton's error alternates between values that differ by up to 1 % in the older records too (e16-attention, e16-retime-ad1dbbb)
            small = k[1] == "triton" and col != "kernels" and max(float(x[col]) for x in v) < 1.02 * min(float(x[col]) for x in v)
            (notes if small else errors).append(f"{k}: {col} differs between the runs: {sorted({x[col] for x in v})}")
    texts = sorted({plan_text(x) for x in v})
    if len(texts) != 1: (notes if k[1].endswith("_autotune") and len({attention_plan(x) for x in v}) == 1 else errors).append(f"{k}: the plan differs between the runs: {texts}")

# ---- kernel only (nsys), with the method and the checks of the E16-COMPOSE record
STEPS = dict(tb.STEPS)
STEPS.update({"mma_int8kv_separate": (r"TransformDPP", 2), "mma_fp8kv_separate": (r"TransformDPP", 2), "cutlass_fp8in": (r"dequantQKVe4m3x16", 1), "flashattn4_fp8in": (r"direct_copy_kernel_cuda|MulFunctor", 6),
              "flashattn4_fp8in_compiled": (r"^triton_poi_fused", 3), "flashattn4_fp8in_alt": (r"direct_copy_kernel_cuda|MulFunctor", 6), "flashattn4_fp8in_compiled_alt": (r"^triton_poi_fused", 3),
              "mma_int8kv_unfused": (r"dequantKV<\(int\)\d+, \(bool\)0>", 1), "dequant_flash": (r"direct_copy_kernel_cuda|MulFunctor", None), "dequant_compiled_flash": (r"^triton_poi_fused", 2)})
for t in ("", "_autotune"): STEPS.update({f"cudnn_epilogue{t}": STEPS["cudnn_epilogue"], f"cudnn_fp8dequant{t}": STEPS["cudnn_fp8dequant"]})
for t in ("", "_alt"):
    STEPS.update({f"epilogue_flashattn4{t}": STEPS["epilogue_flashattn"], f"fp8dequant_flashattn4{t}": STEPS["fp8dequant_flashattn"], f"fp8dequant_compiled_flashattn4{t}": STEPS["fp8dequant_compiled_flashattn"]})
variants = {v for _, v in timed}
for v in variants: STEPS.setdefault(v, (None, 0))
kv = {v: {int(x["kernels"]) for (_, w), xs in timed.items() if w == v for x in xs} for v in variants}
STEPS["dequant_flash"] = (STEPS["dequant_flash"][0], min(kv.get("dequant_flash", {3})) - 1)
tb.STEPS, tb.WANTED = STEPS, variants
kern = {}
for d, c, _ in PROGRAMS:
    for x in rows_of(f"{a.window}/nsys/{d}/{c}"):
        if (key(x), x["variant"]) in timed and attention_plan(x) != attention_plan(timed[(key(x), x["variant"])][0]): errors.append(f"nsys {d} {key(x)} {x['variant']}: another plan than in the timed runs")
    kern.update(tb.kernel_only(f"{a.window}/nsys/{d}/{c}", f"{a.window}/nsys/{d}/{d}.sqlite", {k: int(v[0]["kernels"]) for k, v in timed.items()}, notes, errors))

# ---- registers, occupancy, matrix instructions (ncu, one untimed call per row)
MMA = re.compile(r"((?:[A-Z]*MMA)[A-Z0-9_.]*): ([\d,]+)")
first = lambda x: float(x.split("(")[0].replace(",", "").strip() or "nan")
prof = {}
for d, c, python in [] if a.no_ncu else PROGRAMS:
    with open(f"{a.window}/ncu/{d}/raw.csv") as f:
        r = csv.reader(f); h = next(r); next(r); ks = [dict(zip(h, x)) for x in r]
    rows = rows_of(f"{a.window}/ncu/{d}/{c}"); got = collections.OrderedDict()
    if python:
        for k in ks:
            m = re.match(r"E16 (\S+) D=(\d+) S=(\d+) causal=(\d)/(.*)$", k["Kernel Name"], re.S)
            if not m: errors.append(f"ncu {d}: a kernel without a row: {k['Kernel Name'][:90]}"); continue
            got.setdefault((int(m[2]), int(m[3]), int(m[4]), m[1]), []).append(k)
    else:
        i = 0
        for x in rows:
            kk = key(x); n = int(timed[(kk, x["variant"])][0]["kernels"]) if (kk, x["variant"]) in timed else 0
            if n == 0 and "check input" in x["note"]: n = next(int(v[0]["kernels"]) for (_, w), v in timed.items() if w == x["variant"])   # the check input of the FP8 programs: a call too, no row of the table
            if "check input" not in x["note"]: got[(kk[0], kk[1], kk[3], x["variant"])] = ks[i:i + n]
            i += n
        if i != len(ks): errors.append(f"ncu {d}: {len(ks)} kernels profiled, the rows have {i}")
    for x in rows:
        kk = key(x); k = (kk, x["variant"]); g = got.pop((kk[0], kk[1], kk[3], x["variant"]), [])
        if k not in timed: continue
        if x["schedule"] and attention_plan(x) != attention_plan(timed[k][0]): errors.append(f"ncu {d} {k}: another plan than in the timed runs")   # e16_attention_cu leaves the column empty in a profile run
        n = int(timed[k][0]["kernels"])
        if len(g) != n: errors.append(f"ncu {d} {k}: {len(g)} kernels profiled, {n} in the timed runs"); continue
        ops = [collections.Counter({op: int(v.replace(",", "")) for op, v in MMA.findall(z["sass__inst_executed_per_opcode_with_modifier_all"])}) for z in g]
        total = sum(ops, collections.Counter()); main = max(range(n), key=lambda i: (sum(ops[i].values()), first(g[i]["smsp__inst_executed.sum"])))
        types = {("fp8" if "E4M3" in o or "E5M2" in o else "bf16" if "BF16" in o else "fp16" if ".F16" in o or o == "HMMA.16816.F32" else o) for o in total}
        prof[k] = dict(registers=int(first(g[main]["launch__registers_per_thread"])), occupancy_pct=f"{first(g[main]['sm__warps_active.avg.pct_of_peak_sustained_active']):.1f}",
                       matrix_instructions="; ".join(f"{o} {n_:d}" for o, n_ in sorted(total.items())) or "none", precision="+".join(sorted(types)) or "no matrix instruction (fp32)",
                       ncu_kernel=re.sub(r"^E16 [^/]*/", "", g[main]["Kernel Name"])[:80])
    for k in got: errors.append(f"ncu {d}: kernels of {k}, which is not a row")

# ---- the clocks of the timed runs
clk = collections.defaultdict(list)
for r in rows_of(a.clocks): clk[(key(r), r["variant"])].append(r)

os.makedirs(a.out, exist_ok=False)
COLS = ["d", "seq", "bh", "causal", "variant", "program", "runs", "whole_ms", "whole_spread_pct", "kernel_us", "step_us", "kernels", "registers", "occupancy_pct", "precision", "matrix_instructions",
        "sm_mhz", "power_w", "temp_c", "clock_flag", "max_abs_err", "mean_abs_err", "schedule", "ncu_kernel"]
with open(f"{a.out}/rows.csv", "w", newline="") as f:
    w = csv.DictWriter(f, COLS); w.writeheader()
    for (k, v), xs in sorted(timed.items(), key=lambda z: (z[0][0], [p[0] for p in PROGRAMS].index(z[1][0]["program"]))):
        t = [float(x["time_ms_median"]) for x in xs]; n, p, c = kern.get((k, v)), prof.get((k, v)), clk.get((k, v))
        want = (k[0], k[1], k[3]) == PROFILED and not a.no_ncu
        if not (n and (p or not want) and c): errors.append(f"{k} {v}: missing {'nsys ' if not n else ''}{'ncu ' if want and not p else ''}{'clocks' if not c else ''}"); continue
        p = p or {}
        w.writerow(dict(zip(("d", "seq", "bh", "causal"), k), variant=v, program=xs[0]["program"], runs=len(t), whole_ms=f"{st.median(t):.6g}", whole_spread_pct=f"{100 * (max(t) / min(t) - 1):.2f}",
                        kernel_us=f"{n['call_us']:.3f}", step_us=f"{n['step_us']:.3f}", kernels=xs[0]["kernels"], sm_mhz=f"{st.median(float(x['span_median_mhz']) for x in c):.0f}",
                        power_w=f"{st.median(float(x['span_power_median_w']) for x in c):.1f}", temp_c=max(int(x["span_temp_max_c"]) for x in c), clock_flag="yes" if any(x["flag"] == "yes" for x in c) else "no",
                        max_abs_err=xs[0]["max_abs_err"], mean_abs_err=xs[0]["mean_abs_err"], schedule=" OR ".join(sorted({plan_text(x) for x in xs}))[:400], **p))
with open(f"{a.out}/plans.csv", "w", newline="") as f:   # the AUTOTUNE lines
    w = csv.writer(f); w.writerow(["run", "d", "seq", "causal", "graph", "plans", "own_choice", "kept"]); n = 0
    for run in ["timed/e16-cudnn/run1", "timed/e16-cudnn/run2", "timed/e16-cudnn/run3", "nsys/e16-cudnn", "ncu/e16-cudnn"]:
        if not os.path.exists(f"{a.window}/{run}/stdout.txt"): continue
        for l in open(f"{a.window}/{run}/stdout.txt"):
            m = re.match(r"AUTOTUNE D=(\d+) S=(\d+) causal=(\d) \| (.*)", l)
            for part in m[4].split(" | ") if m else []:
                g = re.match(r"(\w+), (\d+) in the list: own choice (.*?), (?:kept (.*)|no autotune\(\))$", part.strip()); w.writerow([run, m[1], m[2], m[3], g[1], g[2], g[3], g[4] or "not tuned"]); n += 1
notes.append(f"plans.csv: {n} lines")
notes.append(f"rows: {len(timed)} timed, {len(kern)} with a kernel-only time, {len(prof)} profiled; errors: {len(errors)}")
open(f"{a.out}/notes.txt", "w").write("\n".join(notes + ["ERROR " + e for e in errors]) + "\n")
print(notes[-1]); print("\n".join("ERROR " + e for e in errors[:15])); sys.exit(1 if errors else 0)
