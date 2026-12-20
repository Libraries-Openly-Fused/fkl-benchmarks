#!/usr/bin/env python3
"""E3-LINEINFO: every compile of run.sh and run2.sh in the order it ran, and the difference with minus without -lineinfo within each pair.

  python3 -I pairs.py <scratch dir> <record e3_repeat_summary.csv> <out dir>

Per compile (from the sweep's CSV and its nvcc --time file, and the start and end lines of the console): GNU time (wall, user, sys, peak RSS), the nvcc
phases (every row of the --time file, and the columns cudafe++, cicc, ptxas, fatbinary (both rows), gcc (compiling) of the translation unit, all gcc rows (the
sweep's phase_gcc), nvlink, other), the cubin size and the code quantities. Per pair: L - N in seconds and in % of N, for the wall time and each phase, next to
the run-to-run spread of the record (repeat-pr423-9e20bd4e, e3_repeat_summary.csv: nvcc_s_spread_pct = (max - min) / median of its three compiles).
"""
import csv
import os
import re
import statistics
import sys

S, RECSUM, OUT = sys.argv[1:4]
# (sequence, run, console name, n, flag, pair, CSV path, --time file)
COMPILES = []
for seq, (n, k) in enumerate([(1000, "L"), (1000, "N"), (4000, "L"), (4000, "N")], 1):
    COMPILES.append((seq, "run.sh", f"{n}-{k}", n, k, 1, f"{S}/out/{k}/e3_lineinfo_{n}_{k}.csv", f"{S}/out/{k}/nvcc-time/ad1dbbb_A_{n}_rep0.time.csv"))
for seq, (n, k, p) in enumerate([(1000, "N", 2), (1000, "L", 2), (1000, "L", 3), (1000, "N", 3), (4000, "N", 2), (4000, "L", 2)], 5):
    d = f"{S}/out2/{n}-p{p}-{k}"
    COMPILES.append((seq, "run2.sh", f"{n}-p{p}-{k}", n, k, p, f"{d}/e3_lineinfo_{n}_{k}_p{p}.csv", f"{d}/nvcc-time/ad1dbbb_A_{n}_rep0.time.csv"))


def times(console):
    out = {}
    for line in open(console):
        m = re.match(r"# (\S+) (start|end) (\S+?)(:| \(exit (\d+)\))", line)
        if m:
            out.setdefault(m.group(3), {})[m.group(2)] = m.group(1)
            if m.group(2) == "end":
                out[m.group(3)]["exit"] = m.group(5)
    return out


def phases(path):
    rows = []
    for r in csv.reader(open(path), skipinitialspace=True):
        if len(r) == 8 and r[7].strip() == "ms" and r[6].strip().replace(".", "", 1).isdigit():
            rows.append((r[1].strip(), r[2].strip(), float(r[6]) / 1000.0))
    return rows


def main():
    os.makedirs(OUT)
    con = {"run.sh": times(f"{S}/out/console.txt"), "run2.sh": times(f"{S}/out2/console.txt")}
    rec = {int(r["n"]): r for r in csv.DictReader(line for line in open(RECSUM) if not line.startswith("#"))}
    data = []
    for seq, run, name, n, k, p, path, tf in COMPILES:
        rows = [x for x in csv.DictReader(line for line in open(path) if not line.startswith("#"))]
        assert len(rows) == 1 and rows[0]["status"] == "ok", path
        r = rows[0]
        ph = phases(tf)
        tu = os.path.basename(path)
        d = {"seq": seq, "run": run, "name": name, "n": n, "flag": k, "pair": p, "start": con[run][name]["start"], "end": con[run][name]["end"],
             "exit": con[run][name]["exit"], "wall": float(r["cuda_wall_s"]), "user": float(r["cuda_user_s"]), "sys": float(r["cuda_sys_s"]),
             "rss": int(r["cuda_peak_rss_mb"]),
             "cudafe": sum(s for nm, _, s in ph if nm == "cudafe++"), "cicc": sum(s for nm, _, s in ph if nm == "cicc"),
             "ptxas": sum(s for nm, _, s in ph if nm == "ptxas"), "fatbinary": sum(s for nm, _, s in ph if nm == "fatbinary"),
             "gcc_tu": sum(s for nm, inp, s in ph if nm == "gcc (compiling)" and "link.stub" not in inp),
             "gcc_all": sum(s for nm, _, s in ph if nm.split(" ")[0] == "gcc"), "nvlink": sum(s for nm, _, s in ph if nm == "nvlink"),
             "phase_sum": sum(s for _, _, s in ph), "phase_rows": ph,
             "cubin": int(r["cubin_bytes"]), "text": int(r["text_bytes"]), "sass": int(r["sass_instructions"]), "regs": int(r["registers"]),
             "cmem0": int(r["cmem0_bytes"]), "sweep_phase_gcc": float(r["phase_gcc_s"])}
        d["other"] = d["phase_sum"] - d["cudafe"] - d["cicc"] - d["ptxas"] - d["fatbinary"] - d["gcc_all"] - d["nvlink"]
        data.append(d)
    q = ["wall", "user", "sys", "cudafe", "cicc", "ptxas", "fatbinary", "gcc_tu", "gcc_all", "nvlink", "other"]
    with open(os.path.join(OUT, "compiles.csv"), "w", newline="") as f:
        f.write("# every E3-LINEINFO compile in the order it ran (run.sh, then run2.sh); seconds, MiB (rss), bytes; written by pairs.py\n")
        w = csv.writer(f)
        w.writerow(["seq", "script", "compile", "n", "lineinfo", "pair", "start", "end", "exit", "wall_s", "user_s", "sys_s", "peak_rss_mib", "cudafe_s", "cicc_s",
                    "ptxas_s", "fatbinary_s", "gcc_compiling_tu_s", "gcc_all_rows_s", "nvlink_s", "other_phases_s", "sum_of_phases_s", "cubin_bytes",
                    "text_bytes", "sass_instructions", "registers", "cmem0_bytes"])
        for d in data:
            w.writerow([d["seq"], d["run"], d["name"], d["n"], "yes" if d["flag"] == "L" else "no", d["pair"], d["start"], d["end"], d["exit"]]
                       + [f"{d[x]:.3f}" for x in ("wall", "user", "sys")] + [d["rss"]]
                       + [f"{d[x]:.3f}" for x in ("cudafe", "cicc", "ptxas", "fatbinary", "gcc_tu", "gcc_all", "nvlink", "other", "phase_sum")]
                       + [d["cubin"], d["text"], d["sass"], d["regs"], d["cmem0"]])
    with open(os.path.join(OUT, "nvcc-time-rows.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "compile", "phase", "phase_input_files", "s"])
        for d in data:
            for nm, inp, s in d["phase_rows"]:
                w.writerow([d["seq"], d["name"], nm, re.sub(r"\S*/", "", inp), f"{s:.4f}"])
    md = ["# E3-LINEINFO: compile times with (L) and without (N) -lineinfo (pairs.py)", "",
          "One compile at a time on core 8, nice 19 (the record's window script: nice 0), TMPDIR on disk; one compile per row, in the order they ran.", "",
          "| seq | compile | start | wall s | user s | sys s | peak MiB | cudafe++ s | cicc s | ptxas s | fatbinary s | gcc TU s | gcc all s | cubin B |",
          "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in data:
        md.append(f"| {d['seq']} | {d['name']} | {d['start'][11:19]} | {d['wall']:.3f} | {d['user']:.2f} | {d['sys']:.2f} | {d['rss']:,} | {d['cudafe']:.3f} | "
                  f"{d['cicc']:.3f} | {d['ptxas']:.3f} | {d['fatbinary']:.3f} | {d['gcc_tu']:.3f} | {d['gcc_all']:.3f} | {d['cubin']:,} |")
    md += ["", "## Pairs: L - N (seconds, and % of N)", "",
           "Record spread = e3_repeat_summary.csv of repeat-pr423-9e20bd4e, nvcc_s_spread_pct: (max - min) / median of its three compiles at that N.", "",
           "| N | pair (order) | L wall s | N wall s | L - N s | L - N % | record spread % | larger than the record spread? | cicc L - N s | ptxas L - N s | fatbinary L - N s | gcc TU L - N s | peak MiB L - N |",
           "|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    prs = []
    with open(os.path.join(OUT, "pairs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "pair", "order", "L_seq", "N_seq", "L_wall_s", "N_wall_s", "L_minus_N_s", "L_minus_N_pct", "record_spread_pct", "abs_pct_gt_record_spread"]
                   + [f"{x}_L_minus_N_s" for x in q[1:]] + ["peak_rss_L_minus_N_mib", "cubin_L_bytes", "cubin_N_bytes"])
        for n in (1000, 4000):
            for p in sorted({d["pair"] for d in data if d["n"] == n}):
                L = [d for d in data if d["n"] == n and d["pair"] == p and d["flag"] == "L"][0]
                N = [d for d in data if d["n"] == n and d["pair"] == p and d["flag"] == "N"][0]
                order = "L, N" if L["seq"] < N["seq"] else "N, L"
                diff = L["wall"] - N["wall"]
                pct = 100.0 * diff / N["wall"]
                spread = float(rec[n]["nvcc_s_spread_pct"])
                prs.append((n, p, pct))
                w.writerow([n, p, order, L["seq"], N["seq"], f"{L['wall']:.3f}", f"{N['wall']:.3f}", f"{diff:+.3f}", f"{pct:+.2f}", f"{spread:.2f}",
                            "yes" if abs(pct) > spread else "no"] + [f"{L[x] - N[x]:+.3f}" for x in q[1:]] + [L["rss"] - N["rss"], L["cubin"], N["cubin"]])
                md.append(f"| {n:,} | p{p} ({order}) | {L['wall']:.3f} | {N['wall']:.3f} | {diff:+.3f} | {pct:+.2f} | {spread:.2f} | {'yes' if abs(pct) > spread else 'no'} | "
                          f"{L['cicc'] - N['cicc']:+.3f} | {L['ptxas'] - N['ptxas']:+.3f} | {L['fatbinary'] - N['fatbinary']:+.3f} | {L['gcc_tu'] - N['gcc_tu']:+.3f} | {L['rss'] - N['rss']:+,} |")
    md += ["", "## Per N and flag", "",
           "| N | flag | compiles | wall s (each) | median s | (max - min) / median % | record median s | cubin bytes (each) |", "|---:|---|---:|---|---:|---:|---:|---|"]
    for n in (1000, 4000):
        for k in ("L", "N"):
            v = [d for d in data if d["n"] == n and d["flag"] == k]
            walls = [d["wall"] for d in v]
            med = statistics.median(walls)
            md.append(f"| {n:,} | {k} | {len(v)} | {' / '.join(f'{x:.3f}' for x in walls)} | {med:.3f} | {100 * (max(walls) - min(walls)) / med:.2f} | "
                      f"{float(rec[n]['nvcc_s_median']):.3f} | {' / '.join(f'{d['cubin']:,}' for d in v)} |")
    md += ["", "Pair differences, L - N in % of N: " + "; ".join(f"N = {n:,}: " + ", ".join(f"{pct:+.2f}" for nn, _, pct in prs if nn == n) for n in (1000, 4000))]
    open(os.path.join(OUT, "pairs.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
