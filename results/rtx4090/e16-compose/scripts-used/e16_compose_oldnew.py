#!/usr/bin/env python3
"""E16-COMPOSE: old/new of the existing E16 rows (CPU only: reads CSVs; nothing is run). ATTN-OFFICIAL's official_report.py
(results/rtx4090/e16-retime-ad1dbbb/scripts-used/) with two sides instead of three; the computations are unchanged.

  e16_compose_oldnew.py <old e16-summary folder> <new e16-summary folder> --out report.md --csv numbers.csv

old = side B of results/rtx4090/e16-retime-ad1dbbb (B/e16-summary/: main c255433, FKL ad1dbbb, the pin main still has): run1..3 with the joined
      *_clock.csv, and scripts/e16_summary.py's outputs;
new = this record's window/ (the 15 timed runs of 2026-12-21; main d4e5f624, FKL ad1dbbb): its FKL and existing-Python runs, laid out the same
      way by the repository's scripts/e16_join_clock.py and scripts/e16_summary.py (unchanged).
1. Every timed row of the FKL program (e16_attention, 152 rows a run) and of the existing Python rows (e16_baselines, 180 rows), keyed by
   (variant, d, seq, bh, causal): time_ms_median of each of the three rounds; per side the median, the min, the max and the spread
   ((max - min) / median, %). The change new against old in % of the medians; whether it exceeds the larger spread of the two sides, and
   whether the two min-max ranges overlap. Every E16 row is GPU-bound (RT-2's rule), so the flag is a change above 3 %. The SM clock of each
   row (sm_mhz_median of the _clock file, median over the rounds) is given per side. Rows without a time are listed apart.
2. The paper's summary: e16_summary_core.csv's fraction FKL mma_raw / best baseline, and e16_q2_compact.csv's ratio separate / fused, old / new.
3. The error columns of the FKL program (max_abs_err, mean_abs_err) and of the Python rows: new against old, round by round, row by row.
4. The order of the variants: the position column of each round, new against old.
5. The FKL columns schedule, block_q, block_kv, num_warps, split_kv and kernels: new against old.
No cause is named.
"""
import argparse, csv, os, statistics

ap = argparse.ArgumentParser()
ap.add_argument("old"); ap.add_argument("new")
ap.add_argument("--out", required=True); ap.add_argument("--csv", required=True)
args = ap.parse_args()
SIDES = {"old": args.old, "new": args.new}
KEY = ("variant", "d", "seq", "bh", "causal")
NROWS = {"e16_attention": 152, "e16_baselines": 180}


def rows_of(path):
    with open(path) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def runs(side, name):
    out = []
    for i in (1, 2, 3):
        p = os.path.join(SIDES[side], f"run{i}", f"{name}_clock.csv")
        rs = rows_of(p)
        out.append({tuple(r[k] for k in KEY): r for r in rs})
    return out


def stats(v):
    m = statistics.median(v)
    return dict(med=m, lo=min(v), hi=max(v), spread=(max(v) - min(v)) / m * 100.0 if m else 0.0)


def change(x, y):
    d = (x["med"] / y["med"] - 1) * 100.0
    sp = max(x["spread"], y["spread"])
    overlap = not (x["lo"] > y["hi"] or y["lo"] > x["hi"])
    return dict(pct=d, exceeds=abs(d) > sp, overlap=overlap, flag=abs(d) > 3.0)


def label(k):
    v, d, s, bh, c = k
    return f"D={d} S={s} BH={bh} {'causal' if c == '1' else 'full'} {v}"


rep = ["# E16-COMPOSE, the existing E16 rows: window/ of 2026-12-21 (new; main d4e5f624, FKL ad1dbbb) against e16-retime-ad1dbbb side B (old; main c255433, FKL ad1dbbb)", ""]
allrows, consistency = [], []
for name, title in (("e16_attention", "the FKL program"), ("e16_baselines", "the existing Python rows")):
    sets = {s: runs(s, name) for s in SIDES}
    for s, rs in sets.items():
        for i, r in enumerate(rs, 1):
            if len(r) != NROWS[name]:
                consistency.append(f"{name} {s} run{i}: {len(r)} rows, not {NROWS[name]}")
    keys = sorted(sets["old"][0], key=lambda k: (int(k[1]), k[4], int(k[2]), k[0]))
    for i, r in enumerate(sets["new"], 1):
        if set(r) != set(sets["old"][0]):
            consistency.append(f"{name} new run{i}: the rows differ from old's: only here {sorted(set(r) - set(sets['old'][0]))[:4]}, missing {sorted(set(sets['old'][0]) - set(r))[:4]}")
    timed, untimed = [], []
    for k in keys:
        if any(k not in r for s in SIDES for r in sets[s]):
            continue
        vals = {s: [r[k]["time_ms_median"] for r in sets[s]] for s in SIDES}
        if any(v == "" for s in SIDES for v in vals[s]):
            untimed.append((label(k), sorted({r[k]["note"] for s in SIDES for r in sets[s] if not r[k]["time_ms_median"]})))
            continue
        st = {s: stats([float(v) for v in vals[s]]) for s in SIDES}
        clk = {s: statistics.median([float(r[k]["sm_mhz_median"]) for r in sets[s] if r[k].get("sm_mhz_median")] or [0]) for s in SIDES}
        row = dict(program=name, label=label(k), bound="GPU")
        for s in SIDES:
            row.update({f"{s}_ms": st[s]["med"], f"{s}_min_ms": st[s]["lo"], f"{s}_max_ms": st[s]["hi"], f"{s}_spread_pct": st[s]["spread"], f"{s}_sm_mhz": clk[s]})
        c = change(st["new"], st["old"])
        row.update({"new_vs_old_pct": c["pct"], "new_vs_old_exceeds": c["exceeds"], "new_vs_old_overlap": c["overlap"], "new_vs_old_flag": c["flag"]})
        timed.append(row)
    allrows += timed
    rep += [f"## {title} ({name}): time per call, ms (median of the three rounds; min-max; spread)", "",
            "| configuration, variant | old | new | new / old | SM MHz old / new |", "|---|---|---|---|---|"]

    def cell(r, s):
        return f"{r[s + '_ms']:.4f} ({r[s + '_min_ms']:.4f}-{r[s + '_max_ms']:.4f}; {r[s + '_spread_pct']:.2f} %)"

    def chg(r, n):
        return (f"{r[n + '_pct']:+.2f} %" + (" **exceeds**" if r[n + "_exceeds"] else "") + ("" if r[n + "_overlap"] else " (apart)")
                + (" **FLAG**" if r[n + "_flag"] else ""))
    for r in timed:
        rep.append(f"| {r['label']} | {cell(r, 'old')} | {cell(r, 'new')} | {chg(r, 'new_vs_old')} | {r['old_sm_mhz']:.0f} / {r['new_sm_mhz']:.0f} |")
    rep.append("")
    n = "new_vs_old"
    v = [r[n + "_pct"] for r in timed]
    fl = [r for r in timed if r[n + "_flag"]]
    rep.append(f"- new against old: {min(v):+.2f} % to {max(v):+.2f} %; {sum(r[n + '_exceeds'] for r in timed)} of {len(timed)} exceed the larger "
               f"spread, {sum(not r[n + '_overlap'] for r in timed)} apart; flags (above 3 %): {len(fl)}"
               + ("".join(f"\n  - {r['label']}: {r[n + '_pct']:+.2f} % ({r['old_ms']:.4f} -> {r['new_ms']:.4f} ms; spreads {r['old_spread_pct']:.2f} %, {r['new_spread_pct']:.2f} %; "
                          f"SM MHz {r['old_sm_mhz']:.0f} / {r['new_sm_mhz']:.0f})" for r in fl)))
    if untimed:
        rep.append(f"- Not timed on either side (the scripts skip them): " + "; ".join(f"{l} ({', '.join(n)})" for l, n in untimed))
    rep.append("")


# 2. the paper's summary
def core(side):
    return {(r["d"], r["causal"], r["seq"], r["bh"]): r for r in csv.DictReader(open(os.path.join(SIDES[side], "e16_summary_core.csv")))}


C = {s: core(s) for s in SIDES}
rep += ["## The paper's summary: fraction FKL mma_raw / best baseline (e16_summary_core.csv; median [min-max] of the per-run fractions)", "",
        "| D | causal | S | BH | old | new | new - old |", "|---|---|---|---|---|---|---|"]
moves = []
for k in sorted(C["old"], key=lambda k: (int(k[0]), k[1], int(k[2]))):
    f = {s: float(C[s][k]["fraction_median"]) for s in SIDES}
    cell = {s: f"{f[s]:.4f} [{float(C[s][k]['fraction_min']):.4f}-{float(C[s][k]['fraction_max']):.4f}] {C[s][k]['best_baseline']}" for s in SIDES}
    rep.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {cell['old']} | {cell['new']} | {f['new'] - f['old']:+.4f} |")
    moves.append(abs(f["new"] - f["old"]))
above = {s: sum(float(C[s][k]["fraction_median"]) > 1.0 for k in C[s]) for s in SIDES}
rep += ["", f"- The fraction moves by at most {max(moves):.4f} (new - old). Points above the best library (median of the runs): old {above['old']} of {len(C['old'])}, "
        f"new {above['new']} of {len(C['new'])}.", ""]


def q2(side):
    return {(r["work"], r["d"], r["seq"], r["causal"]): r for r in csv.DictReader(open(os.path.join(SIDES[side], "e16_q2_compact.csv")))}


Q = {s: q2(s) for s in SIDES}
rep += ["## The paper's summary: ratio separate / fused (e16_q2_compact.csv; median [min-max])", "",
        "| work | D | S | causal | old | new |", "|---|---|---|---|---|---|"]
for k in Q["old"]:
    rep.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | " + " | ".join(
        f"{float(Q[s][k]['ratio_separate_over_fused']):.4f} [{float(Q[s][k]['ratio_min']):.4f}-{float(Q[s][k]['ratio_max']):.4f}]" if k in Q[s] else "(missing)" for s in SIDES) + " |")
rep.append("")

# 3. the error columns
rep += ["## Checks", ""]
for name in ("e16_attention", "e16_baselines"):
    E = {s: runs(s, name) for s in SIDES}
    eq = tot = 0
    diff, which = [], set()
    for i in range(3):
        for k, r in E["new"][i].items():
            if k not in E["old"][i]:
                continue
            tot += 1
            same = all(r[c] == E["old"][i][k][c] for c in ("max_abs_err", "mean_abs_err"))
            eq += same
            if not same:
                which.add(k[0])
                if len(diff) < 12:
                    diff.append(f"run{i + 1} {label(k)}: old {E['old'][i][k]['max_abs_err']} / {E['old'][i][k]['mean_abs_err']}, new {r['max_abs_err']} / {r['mean_abs_err']}")
    rep.append(f"- {name} error columns (max_abs_err, mean_abs_err), new against old: equal in {eq} of {tot} rows (three rounds)"
               + (f"; the rows that differ are of: {', '.join(sorted(which))}" if which else "") + ("".join(f"\n  - {d}" for d in diff)))
# 4. the order
for name in ("e16_attention", "e16_baselines"):
    S = {s: runs(s, name) for s in SIDES}
    same = all(S["new"][i][k]["position"] == S["old"][i][k]["position"] for i in range(3) for k in S["old"][i] if k in S["new"][i])
    rep.append(f"- {name}: the position of every variant in every round, new against old: {'the same' if same else 'DIFFERENT'}")
# 5. the FKL columns
E = {s: runs(s, "e16_attention") for s in SIDES}
cols = ("schedule", "block_q", "block_kv", "num_warps", "split_kv", "kernels")
eq = sum(all(E["new"][i][k][c] == E["old"][i][k][c] for c in cols) for i in range(3) for k in E["old"][i] if k in E["new"][i])
tot = sum(1 for i in range(3) for k in E["old"][i] if k in E["new"][i])
rep.append(f"- e16_attention columns {', '.join(cols)}, new against old: equal in {eq} of {tot} rows (three rounds)")
rep += ["", "## Consistency", ""] + (consistency or ["- every run of both sides has the expected rows (152 FKL, 180 Python) and the rows of old"])
open(args.out, "w").write("\n".join(rep) + "\n")
hdr = list(allrows[0].keys())
with open(args.csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=hdr); w.writeheader(); w.writerows(allrows)
print("\n".join(l for l in rep if l.startswith("- ") or l.startswith("  - ")))
