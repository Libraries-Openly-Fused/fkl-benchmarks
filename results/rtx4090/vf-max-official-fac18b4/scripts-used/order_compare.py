#!/usr/bin/env python3
"""VF-MAX-OFFICIAL, after the window (CPU only): the two orders side by side, as data, with the coordinator's 3 % flag (2026-12-20).

usage: order_compare.py <window folder> <out prefix>

Reads <window>/fused-first/ and <window>/unfused-first/ (vf_max_speedup_GPU_NVIDIA.csv and vf_max_speedup_speedup_GPU_NVIDIA.csv) and writes
<out prefix>.csv and <out prefix>.md:
  - per point and side: the median time (ms) and gbps_median in each order, the spread of each, and the change unfused-first / fused-first - 1;
  - per point and unfused side: the speedup (median / fused median) in each order with its range, and the change;
  - flag: |change| > 3 %. Nothing is averaged across the orders and no cause is claimed.
"""
import csv
import sys

ORDERS = ["fused-first", "unfused-first"]
SIDES = ["fused", "unfused", "opencv_unfused"]
FLAG = 0.03


def rows(path):
    return list(csv.DictReader(l for l in open(path) if not l.startswith("#")))


def main():
    win, prefix = sys.argv[1], sys.argv[2]
    t = {o: {(int(r["num_ops"]), r["side"]): r for r in rows(f"{win}/{o}/vf_max_speedup_GPU_NVIDIA.csv")} for o in ORDERS}
    s = {o: {(int(r["num_ops"]), r["against"]): r for r in rows(f"{win}/{o}/vf_max_speedup_speedup_GPU_NVIDIA.csv")} for o in ORDERS}
    points = sorted({n for n, _ in t[ORDERS[0]]})
    out = []
    for n in points:
        for side in SIDES:
            a, b = t[ORDERS[0]][(n, side)], t[ORDERS[1]][(n, side)]
            ma, mb = float(a["median_ms"]), float(b["median_ms"])
            ch = mb / ma - 1
            out.append({"num_ops": n, "quantity": f"median_ms {side}", "fused_first": f"{ma:.6g}", "unfused_first": f"{mb:.6g}",
                        "spread_fused_first": f"{float(a['spread']):.4%}", "spread_unfused_first": f"{float(b['spread']):.4%}",
                        "gbps_fused_first": f"{float(a['gbps_median']):.1f}", "gbps_unfused_first": f"{float(b['gbps_median']):.1f}",
                        "change": f"{ch:+.2%}", "flag_over_3pct": "FLAG" if abs(ch) > FLAG else ""})
        for side in SIDES[1:]:
            a, b = s[ORDERS[0]][(n, side)], s[ORDERS[1]][(n, side)]
            va, vb = float(a["speedup_median"]), float(b["speedup_median"])
            ch = vb / va - 1
            out.append({"num_ops": n, "quantity": f"speedup vs {side}", "fused_first": f"{va:.6g} ({float(a['speedup_low']):.6g}-{float(a['speedup_high']):.6g})",
                        "unfused_first": f"{vb:.6g} ({float(b['speedup_low']):.6g}-{float(b['speedup_high']):.6g})",
                        "spread_fused_first": "", "spread_unfused_first": "", "gbps_fused_first": "", "gbps_unfused_first": "",
                        "change": f"{ch:+.2%}", "flag_over_3pct": "FLAG" if abs(ch) > FLAG else ""})
    keys = list(out[0].keys())
    with open(f"{prefix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    flags = [r for r in out if r["flag_over_3pct"]]
    with open(f"{prefix}.md", "w") as f:
        f.write(f"# VF-MAX, RTX 4090: fused-first against unfused-first ({win})\n\n")
        f.write("change = unfused-first / fused-first - 1; FLAG = |change| > 3 % (the coordinator's flag). Data only; no cause is claimed.\n\n")
        f.write(f"Rows: {len(out)}; flagged: {len(flags)}.\n\n")
        f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
        for r in out:
            f.write("| " + " | ".join(str(r[k]) for k in keys) + " |\n")
    print(f"{len(out)} rows, {len(flags)} flagged (> 3 %): {prefix}.csv, {prefix}.md")


if __name__ == "__main__":
    main()
