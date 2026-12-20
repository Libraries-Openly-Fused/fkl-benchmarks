#!/usr/bin/env python3
"""VF-MAX-OFFICIAL, after the window (CPU only): the per-N summary the coordinator asked for (2026-12-20).

usage: summarize.py <window folder> <out prefix>

Reads <window>/{fused-first,unfused-first}/vf_max_speedup_GPU_NVIDIA.csv and vf_max_speedup_speedup_GPU_NVIDIA.csv, and
<window>/gpu_clocks.csv with the run times of <window>/window-console.txt. Writes <out prefix>.md and <out prefix>.csv:
  - per N and order: the median time of 5 repetitions (ms) of fused, unfused (FKL) and opencv_unfused, each with its spread
    ((max - min) / median, from the CSV), and gbps_median of each side;
  - per N and order: the speedup over unfused and over opencv_unfused, median and range (the CSV's speedup_low, speedup_high);
  - per side and order: the N with the largest median speedup;
  - the bandwidth of the one-operation calls (gbps_median of unfused and opencv_unfused, N >= 2) as a share of 1,010 GB/s;
  - per run: the clock samples (nvidia-smi, 100 ms) between the run's start and exit lines of the console.
Data only: nothing is averaged across the orders and no cause is claimed.
"""
import collections
import csv
import re
import statistics
import sys

ORDERS = ["fused-first", "unfused-first"]
PEAK = 1010.0


def rows(path):
    return list(csv.DictReader(l for l in open(path) if not l.startswith("#")))


def run_times(console):
    start, end = {}, {}
    for l in open(console):
        m = re.match(r"# \S+T(\d\d:\d\d:\d\d)\S* (fused-first|unfused-first) VFMAX_TIME", l)
        if m:
            start[m.group(2)] = m.group(1)
        m = re.match(r"# \S+T(\d\d:\d\d:\d\d)\S* (fused-first|unfused-first) exit (\d+)", l)
        if m:
            end[m.group(2)] = m.group(1)
    return {o: (start[o], end[o]) for o in ORDERS}


def clocks(path, times):
    samples = []
    for l in open(path):
        p = [x.strip() for x in l.split(",")]
        samples.append(dict(t=p[0].split()[1][:8], sm=int(p[1].split()[0]), mem=int(p[2].split()[0]), pstate=p[3],
                            util=int(p[4].split()[0]), power=float(p[5].split()[0]), temp=int(p[6])))
    out = {}
    for o, (a, b) in times.items():
        r = [s for s in samples if a <= s["t"] <= b]
        busy = [s for s in r if s["util"] >= 50]
        sm = [s["sm"] for s in busy]
        out[o] = dict(window=f"{a} to {b}", samples=len(r), busy=len(busy), pstates=sorted({s["pstate"] for s in busy}),
                      sm_median=statistics.median(sm), sm_min=min(sm), sm_max=max(sm),
                      sm_counts=collections.Counter(sm).most_common(),
                      mem=sorted({s["mem"] for s in busy}), temp=(min(s["temp"] for s in r), max(s["temp"] for s in r)),
                      power_median=statistics.median(s["power"] for s in busy),
                      power=(min(s["power"] for s in busy), max(s["power"] for s in busy)))
    return out


def main():
    win, prefix = sys.argv[1], sys.argv[2]
    t = {o: {(int(r["num_ops"]), r["side"]): r for r in rows(f"{win}/{o}/vf_max_speedup_GPU_NVIDIA.csv")} for o in ORDERS}
    s = {o: {(int(r["num_ops"]), r["against"]): r for r in rows(f"{win}/{o}/vf_max_speedup_speedup_GPU_NVIDIA.csv")} for o in ORDERS}
    points = sorted({n for n, _ in t[ORDERS[0]]})
    csv_rows = []
    md = ["# VF-MAX-OFFICIAL, RTX 4090: summary per N (window of 2026-12-20)", "",
          "Times: the median of 5 timed repetitions, ms, each side's total over its N calls (fused: 1 call); spread = (max - min) / median.",
          "Speedup: unfused median / fused median, range [speedup_low, speedup_high] of the CSV. Data only; no cause is claimed.", ""]
    for o in ORDERS:
        md += [f"## {o}", "", "| N | fused ms (spread) | unfused ms (spread) | opencv_unfused ms (spread) | speedup vs unfused [range] | speedup vs opencv_unfused [range] | GB/s fused / unfused / opencv |",
               "|---|---|---|---|---|---|---|"]
        for n in points:
            f, u, c = t[o][(n, "fused")], t[o][(n, "unfused")], t[o][(n, "opencv_unfused")]
            su, sc = s[o][(n, "unfused")], s[o][(n, "opencv_unfused")]
            cell = lambda r: f"{float(r['median_ms']):.6g} ({float(r['spread']):.2%})"
            sp = lambda r: f"{float(r['speedup_median']):.6g} [{float(r['speedup_low']):.6g}-{float(r['speedup_high']):.6g}]"
            md.append(f"| {n} | {cell(f)} | {cell(u)} | {cell(c)} | {sp(su)} | {sp(sc)} | "
                      f"{float(f['gbps_median']):.1f} / {float(u['gbps_median']):.1f} / {float(c['gbps_median']):.1f} |")
            csv_rows.append(dict(order=o, num_ops=n,
                                 fused_ms=f["median_ms"], fused_spread=f["spread"], fused_position=f["position"],
                                 unfused_ms=u["median_ms"], unfused_spread=u["spread"], unfused_position=u["position"],
                                 opencv_ms=c["median_ms"], opencv_spread=c["spread"], opencv_position=c["position"],
                                 speedup_unfused=su["speedup_median"], speedup_unfused_low=su["speedup_low"], speedup_unfused_high=su["speedup_high"],
                                 speedup_opencv=sc["speedup_median"], speedup_opencv_low=sc["speedup_low"], speedup_opencv_high=sc["speedup_high"],
                                 gbps_fused=f["gbps_median"], gbps_unfused=u["gbps_median"], gbps_opencv=c["gbps_median"]))
        md.append("")
    md += ["## The largest median speedup per side and order", "", "| order | against | N | speedup [range] |", "|---|---|---|---|"]
    for o in ORDERS:
        for side in ("unfused", "opencv_unfused"):
            n = max(points, key=lambda k: float(s[o][(k, side)]["speedup_median"]))
            r = s[o][(n, side)]
            md.append(f"| {o} | {side} | {n} | {float(r['speedup_median']):.6g} [{float(r['speedup_low']):.6g}-{float(r['speedup_high']):.6g}] |")
    md += ["", "## The one-operation calls: gbps_median as a share of 1,010 GB/s", "",
           "| order | side | N | GB/s min - max | share min - max |", "|---|---|---|---|---|"]
    for o in ORDERS:
        for side in ("unfused", "opencv_unfused"):
            for label, ns in (("2", [2]), ("102 to 15002", [n for n in points if n >= 102])):
                g = [float(t[o][(n, side)]["gbps_median"]) for n in ns]
                md.append(f"| {o} | {side} | {label} | {min(g):.1f} - {max(g):.1f} | {min(g) / PEAK:.2%} - {max(g) / PEAK:.2%} |")
    ck = clocks(f"{win}/gpu_clocks.csv", run_times(f"{win}/window-console.txt"))
    md += ["", "## The clocks during each run (nvidia-smi every 100 ms; between the run's start and exit lines of window-console.txt)", "",
           "| order | run | samples | util >= 50 % | P-states | SM MHz median [min-max] | SM MHz counts | memory MHz | temperature °C | power W median [min-max] (util >= 50 %) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for o in ORDERS:
        c = ck[o]
        md.append(f"| {o} | {c['window']} | {c['samples']} | {c['busy']} | {', '.join(c['pstates'])} | {c['sm_median']:g} [{c['sm_min']}-{c['sm_max']}] | "
                  f"{', '.join(f'{k}: {v}' for k, v in c['sm_counts'])} | {', '.join(map(str, c['mem']))} | {c['temp'][0]}-{c['temp'][1]} | "
                  f"{c['power_median']:.1f} [{c['power'][0]:.1f}-{c['power'][1]:.1f}] |")
    md += ["", "The CSVs' sclk/mclk columns are -1 on this GPU (they are the AMD clocks), so no clock is joined to a row: the samples are per run.", ""]
    open(prefix + ".md", "w").write("\n".join(md))
    with open(prefix + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"{len(csv_rows)} rows: {prefix}.md, {prefix}.csv")


if __name__ == "__main__":
    main()
