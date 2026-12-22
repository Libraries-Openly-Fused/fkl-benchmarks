#!/usr/bin/env python3
"""PART E item 1: per TU, the three compiles of the window (window/part_e_compile.csv): wall time (perf_counter) per round, the median, the spread
(max - min) / median, user and system time, the peak RSS (GNU time -v, MiB), nvcc --time's phases (median), ptxas's registers; with the SASS check of
timed-check/timed-check.csv (instructions, identical). Writes summary.csv next to the window CSV and prints it as a table."""
import csv, statistics, sys
W = sys.argv[1] if len(sys.argv) > 1 else "window"
rows = [r for r in csv.DictReader(l for l in open(f"{W}/part_e_compile.csv") if not l.startswith("#"))]
chk = {r["object"]: r for r in csv.DictReader(open(sys.argv[2] if len(sys.argv) > 2 else "timed-check/timed-check.csv")) if r["label"] == "rounds"}
order = []
for r in rows:
    if r["tu"] not in order:
        order.append(r["tu"])
assert all(r["status"] == "ok" for r in rows) and len(rows) == 3 * len(order)
out = []
for tu in order:
    rs = sorted((r for r in rows if r["tu"] == tu), key=lambda r: int(r["round"]))
    wall = [float(r["wall_s"]) for r in rs]
    med = statistics.median(wall)
    rss = [float(r["peak_rss_mib"]) for r in rs]
    ph = {k: statistics.median(float(r[k]) for r in rs) for k in ("phase_cudafe_s", "phase_cicc_s", "phase_ptxas_s", "phase_gcc_s", "phase_other_s")}
    c = [chk[f"{tu}.r{r['round']}.o"] for r in rs]
    assert all(x["result"] == "yes" for x in c) and len({(x["B_sass_sha256_16"], x["kernels"]) for x in c}) == 1 and all(r["kernels"] == c[0]["kernels"] for r in rs)
    out.append(dict(tu=tu, wall_r1_s=f"{wall[0]:.3f}", wall_r2_s=f"{wall[1]:.3f}", wall_r3_s=f"{wall[2]:.3f}", wall_median_s=f"{med:.3f}",
                    wall_spread_pct=f"{100 * (max(wall) - min(wall)) / med:.2f}", user_median_s=f"{statistics.median(float(r['user_s']) for r in rs):.2f}",
                    sys_median_s=f"{statistics.median(float(r['sys_s']) for r in rs):.2f}", peak_rss_mib_min=f"{min(rss):.1f}", peak_rss_mib_max=f"{max(rss):.1f}",
                    **{k.replace("phase_", "").replace("_s", "_median_s"): f"{v:.3f}" for k, v in ph.items()},
                    kernels=c[0]["kernels"], tiles=c[0]["tiles"], registers=c[0]["B_registers"], sass_instructions=c[0]["B_instructions"], sass_sha256_16=c[0]["B_sass_sha256_16"],
                    object_bytes_median=int(statistics.median(int(r["object_bytes"]) for r in rs)), stderr_lines=",".join(sorted({r["stderr_lines"] for r in rs}))))
with open(f"{W}/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print(f"{'TU':42} {'r1':>6} {'r2':>6} {'r3':>6} {'median':>7} {'spread%':>7} {'user':>5} {'sys':>5} {'RSS MiB':>13} {'cudafe':>6} {'cicc':>6} {'ptxas':>6} {'gcc':>6} {'other':>6} {'kernels':>7} {'registers':>12} {'instructions':>16}")
for o in out:
    print(f"{o['tu']:42} {o['wall_r1_s']:>6} {o['wall_r2_s']:>6} {o['wall_r3_s']:>6} {o['wall_median_s']:>7} {o['wall_spread_pct']:>7} {o['user_median_s']:>5} {o['sys_median_s']:>5} "
          f"{o['peak_rss_mib_min']:>6}-{o['peak_rss_mib_max']:<6} {o['cudafe_median_s']:>6} {o['cicc_median_s']:>6} {o['ptxas_median_s']:>6} {o['gcc_median_s']:>6} {o['other_median_s']:>6} {o['kernels']:>7} {o['registers']:>12} {o['sass_instructions']:>16}")
