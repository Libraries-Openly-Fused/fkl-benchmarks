#!/usr/bin/env python3
"""ATTN-OFFICIAL (ATTN-PRETIME's pretime_numbers.py, only the labels changed): the numbers behind what the paper prints, the error columns, the host preparation and the clocks (CPU only: reads CSVs).

  official_numbers.py <old e16-summary> <A e16-summary> <B e16-summary> <window folder> --out paper-numbers.md --csv-prefix <path prefix>

old = RT-2's side B (the paper's data), A and B = this window's sides (official_summaries.sh). Every ratio is read from the outputs of the repository's
scripts/e16_summary.py; nothing is computed again except the changes between sides and the counts.
 1. e16_summary_core.csv: FKL mma_raw / the best of {flash, cudnn, efficient, flash_attn, triton} at the 20 points (fraction_median [min-max], > 1: FKL faster).
 2. e16_summary_fusion.csv: separate time / fused time (> 1: the fused form is faster), median [min-max], at every D, causal and S, for the epilogue and the
    int8 and fp8 prologues; per D and causal, the first S at which the median ratio is below 1 (the fused form stops paying off).
 3. the error columns (max_abs_err, mean_abs_err), B against A and A against old, round by round and row by row, FKL and Python.
 4. prep_us_per_call of the FKL rows: the host time of building a call's argument set (outside the timed interval), median of the rounds.
 5. the clocks: gpu_clocks.csv of the window, and the rows' sm_mhz_median per side.
No cause is named."""
import argparse, collections, csv, os, re, statistics
from datetime import datetime
ap = argparse.ArgumentParser()
ap.add_argument("old"); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("window"); ap.add_argument("--out", required=True); ap.add_argument("--csv-prefix", required=True)
args = ap.parse_args()
D = {"old": args.old, "A": args.a, "B": args.b}; SIDES = ("old", "A", "B")
rd = lambda p: list(csv.DictReader(l for l in open(p) if not l.startswith("#")))
med = statistics.median
cname = lambda c: "causal" if c == "1" else "non-causal"
out = ["# ATTN-OFFICIAL: the numbers behind what the paper prints", "", "old = RT-2's side B (FKL 304492a, the paper's data); A = main 1eba1bd, FKL 94fd215; B = main c255433, FKL ad1dbbb.", ""]
def write(name, rows):
    with open(args.csv_prefix + name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# 1. the core
C = {s: {(int(r["d"]), r["causal"], int(r["seq"])): r for r in rd(f"{D[s]}/e16_summary_core.csv")} for s in SIDES}
keys = sorted(C["A"]); assert len(keys) == 20 and all(set(C[s]) == set(keys) for s in SIDES)
out += ["## 1. FKL bf16 (mma_raw) / best baseline, TFLOP/s ratio, 20 points (median [min-max] of the three rounds)", "", "| D | | S | old (best) | A (best) | B (best) | B - A |", "|---|---|---|---|---|---|---|"]
rows = []
for k in keys:
    f = {s: float(C[s][k]["fraction_median"]) for s in SIDES}
    cell = {s: f"{f[s]:.4f} [{float(C[s][k]['fraction_min']):.4f}-{float(C[s][k]['fraction_max']):.4f}] ({C[s][k]['best_baseline']})" for s in SIDES}
    out.append(f"| {k[0]} | {cname(k[1])} | {k[2]} | {cell['old']} | {cell['A']} | {cell['B']} | {f['B'] - f['A']:+.4f} |")
    rows.append(dict(d=k[0], causal=k[1], seq=k[2], **{f"{s}_{c}": C[s][k][c2] for s in SIDES for c, c2 in (("fraction", "fraction_median"), ("min", "fraction_min"), ("max", "fraction_max"), ("best", "best_baseline"))}))
write("core.csv", rows)
out += ["", "| | old | A | B |", "|---|---|---|---|"]
fr = {s: [float(C[s][k]["fraction_median"]) for k in keys] for s in SIDES}
out.append("| range over the 20 points | " + " | ".join(f"{min(fr[s]):.4f} to {max(fr[s]):.4f}" for s in SIDES) + " |")
out.append("| points above 1 (median) | " + " | ".join(f"{sum(x > 1 for x in fr[s])} of 20" for s in SIDES) + " |")
for d, c in ((64, "0"), (64, "1"), (128, "0"), (128, "1")):
    v = {s: [float(C[s][k]["fraction_median"]) for k in keys if k[0] == d and k[1] == c] for s in SIDES}
    out.append(f"| D={d} {cname(c)} | " + " | ".join(f"{min(v[s]):.4f} to {max(v[s]):.4f}" for s in SIDES) + " |")
out.append("")

# 2. the fusion ratios
F = {s: {(r["work"], int(r["d"]), r["causal"], int(r["seq"])): r for r in rd(f"{D[s]}/e16_summary_fusion.csv")} for s in SIDES}
works = [w for w in ("epilogue o*a+b", "int8 K,V prologue", "fp8 e4m3 K,V prologue")]
fk = sorted(F["A"], key=lambda k: (works.index(k[0]), k[1], k[2], k[3])); assert len(fk) == 60 and all(set(F[s]) == set(fk) for s in SIDES)
rows = []
for w in works:
    out += [f"## 2. {w}: separate time / fused time (> 1: fused faster), median [min-max] of the three rounds", "",
            "| D | | S | old | A | B | B - A | fused ms A -> B | separate ms A -> B |", "|---|---|---|---|---|---|---|---|---|"]
    for k in [k for k in fk if k[0] == w]:
        g = {s: F[s][k] for s in SIDES}; r = {s: float(g[s]["fkl_separate_over_fused_median"]) for s in SIDES}
        cell = {s: f"{r[s]:.4f} [{float(g[s]['fkl_separate_over_fused_min']):.4f}-{float(g[s]['fkl_separate_over_fused_max']):.4f}]" + (" *" if g[s]["different_clocks"] else "") for s in SIDES}
        ch = lambda c: f"{float(g['A'][c]):.4f} -> {float(g['B'][c]):.4f} ({(float(g['B'][c]) / float(g['A'][c]) - 1) * 100:+.2f} %)"
        out.append(f"| {k[1]} | {cname(k[2])} | {k[3]} | {cell['old']} | {cell['A']} | {cell['B']} | {r['B'] - r['A']:+.4f} | {ch('fused_ms_median')} | {ch('separate_ms_median')} |")
        rows.append(dict(work=w, d=k[1], causal=k[2], seq=k[3], **{f"{s}_{c}": g[s][c2] for s in SIDES for c, c2 in (("ratio", "fkl_separate_over_fused_median"), ("min", "fkl_separate_over_fused_min"),
                    ("max", "fkl_separate_over_fused_max"), ("fused_ms", "fused_ms_median"), ("separate_ms", "separate_ms_median"), ("different_clocks", "different_clocks"))}))
    out += ["", "(*: the summary marks the pair DIFFERENT CLOCKS, the SM clocks of its two members differ by more than 2 % in a round.)", ""]
    out += ["| first S at which the fused form is slower (median ratio < 1) | old | A | B |", "|---|---|---|---|"]
    for d, c in ((64, "0"), (64, "1"), (128, "0"), (128, "1")):
        x = {s: next((str(k[3]) for k in fk if k[0] == w and k[1] == d and k[2] == c and float(F[s][k]["fkl_separate_over_fused_median"]) < 1), "none up to 8192") for s in SIDES}
        out.append(f"| D={d} {cname(c)} | {x['old']} | {x['A']} | {x['B']} |")
    out.append("")
write("fusion.csv", rows)

# 3. the error columns
def runs(s, name): return [{(r["variant"], r["d"], r["seq"], r["bh"], r["causal"]): r for r in rd(f"{D[s]}/run{i}/{name}_clock.csv")} for i in (1, 2, 3)]
R = {(s, n): runs(s, n) for s in SIDES for n in ("e16_attention", "e16_baselines")}
out += ["## 3. The error columns (max_abs_err, mean_abs_err), row by row and round by round", ""]
rows = []
for n, t in (("e16_attention", "FKL"), ("e16_baselines", "Python")):
    for x, y in (("B", "A"), ("A", "old")):
        eq = tot = 0; df = []
        for i in range(3):
            for k, r in R[x, n][i].items():
                q = R[y, n][i][k]; tot += 1; same = all(r[c] == q[c] for c in ("max_abs_err", "mean_abs_err")); eq += same
                if not same: df.append((i + 1, k, q, r))
                rows.append(dict(program=n, pair=f"{x} vs {y}", round=i + 1, variant=k[0], d=k[1], seq=k[2], bh=k[3], causal=k[4], x_max=r["max_abs_err"], y_max=q["max_abs_err"], x_mean=r["mean_abs_err"], y_mean=q["mean_abs_err"], equal=same))
        out.append(f"- {t}, {x} against {y}: equal in {eq} of {tot} rows" + (f"; the rows that differ are of: {dict(collections.Counter(k[0] for _, k, _, _ in df))}" if df else ""))
        out += [f"  - round {i} {k[0]} D={k[1]} S={k[2]} causal={k[4]}: {y} {q['max_abs_err']} / {q['mean_abs_err']}, {x} {r['max_abs_err']} / {r['mean_abs_err']}" for i, k, q, r in df[:12]]
write("errors.csv", rows); out.append("")

# 4. prep_us_per_call
out += ["## 4. The host preparation of a call (prep_us_per_call, FKL; outside the timed interval), median of the three rounds, per variant the range over its rows", "", "| variant | rows | old, us | A, us | B, us |", "|---|---|---|---|---|"]
pk = {s: {k: med([float(R[s, "e16_attention"][i][k]["prep_us_per_call"]) for i in range(3)]) for k in R["A", "e16_attention"][0]} for s in SIDES}
for v in sorted({k[0] for k in pk["A"]}):
    ks = [k for k in pk["A"] if k[0] == v]
    out.append(f"| {v} | {len(ks)} | " + " | ".join(f"{min(pk[s][k] for k in ks):.4f} to {max(pk[s][k] for k in ks):.4f}" for s in SIDES) + " |")
out.append("")

# 5. the clocks
P = []
for l in open(os.path.join(args.window, "gpu_clocks.csv")):
    f = [x.strip() for x in l.split(",")]
    if len(f) < 7: continue
    P.append((datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").timestamp(), int(f[1].split()[0]), f[3], int(f[4].split()[0]), int(f[6])))
out += ["## 5. The clocks", "", f"- gpu_clocks.csv: {len(P)} readings; gpu_clocks.err {os.path.getsize(os.path.join(args.window, 'gpu_clocks.err'))} B; temperature {min(p[4] for p in P)} to {max(p[4] for p in P)} C"]
def dist(q):
    if not q: return "no reading"
    c = collections.Counter(p[1] for p in q)
    return f"{len(q)} readings with utilisation >= 50 %, P-states {dict(collections.Counter(p[2] for p in q))}; SM clock {min(c)} to {max(c)} MHz, median {med([p[1] for p in q]):.0f}, most often " + ", ".join(f"{m} MHz ({n})" for m, n in c.most_common(3))
out.append(f"- the whole window: {dist([p for p in P if p[3] >= 50])}")
for s in "AB":
    for n in ("attention", "baselines"):
        q = []
        for i in (1, 2, 3):
            t = open(os.path.join(args.window, s, f"e16-{n}", f"run{i}", "load.txt")).read()
            a = datetime.fromisoformat(re.search(r"start (\S+?);", t).group(1)).timestamp(); b = datetime.fromisoformat(re.search(r"end (\S+)", t).group(1)).timestamp()
            q += [p for p in P if a <= p[0] <= b and p[3] >= 50]
        out.append(f"- {s}, {'FKL' if n == 'attention' else 'Python'} runs: {dist(q)}")
out += ["", "| the rows' SM clock (sm_mhz_median, median of the rounds), MHz | old | A | B |", "|---|---|---|---|"]
for n, t in (("e16_attention", "FKL rows"), ("e16_baselines", "Python rows")):
    v = {s: [m for k in R[s, n][0] if (xs := [float(R[s, n][i][k]["sm_mhz_median"]) for i in range(3) if R[s, n][i][k].get("sm_mhz_median")]) and (m := med(xs)) is not None] for s in SIDES}
    out.append(f"| {t}: median (min to max), rows | " + " | ".join(f"{med(v[s]):.0f} ({min(v[s]):.0f} to {max(v[s]):.0f}), {len(v[s])}" for s in SIDES) + " |")
open(args.out, "w").write("\n".join(out) + "\n")
print(f"{args.out}: {len(out)} lines")
