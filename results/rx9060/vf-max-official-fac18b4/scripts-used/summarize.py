#!/usr/bin/env python3
"""summarize.py WINDOW_DIR OUT_DIR: the VF-MAX RX 9060 summary, per N and run, from the window output (CPU only).

Writes OUT_DIR/summary.csv, OUT_DIR/order-compare.csv and OUT_DIR/summary.md:
- per N and run: the medians of 5 of fused and unfused, their spreads (max - min) / median, the speedup (median, low, high, as in
  the program's speedup CSV), the clocks the program read at the start of the timed repetitions and at the end of the side;
- per N: the change of each value between the orders, unfused-first / fused-first - 1, flagged above 3 %;
- the largest median speedup of each run; the one-operation bandwidth (unfused, gbps_median = calls x 8 B x 66,355,200 / median)
  as a share of 288 GB/s;
- per run: the graphics and memory clocks of gpu_clocks.csv (hwmon, sampled through the run), with the run's start and end
  from window-console.txt.
Nothing is averaged across the runs.
"""
import csv
import datetime
import statistics
import sys
from pathlib import Path

PEAK_GBPS = 288.0
FLAG = 0.03
RUNS = [("run1", "fused first"), ("run2", "unfused first (VFMAX_UNFUSED_FIRST=1)")]


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def run_times(console):
    """The start and the exit of each run, from the window's console lines."""
    times = {}
    for line in Path(console).read_text().splitlines():
        if not line.startswith("# "):
            continue
        parts = line[2:].split(" ", 2)
        if len(parts) < 3 or parts[1] not in ("run1", "run2"):
            continue
        t = datetime.datetime.fromisoformat(parts[0])
        key = "end" if parts[2].startswith("exit") else "start"
        times.setdefault(parts[1], {})[key] = t
    return times


def pct(v):
    return f"{100.0 * v:+.2f} %"


def main():
    window, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    for run, _ in RUNS:
        main_rows = rows(window / run / "vf_max_speedup_GPU_AMD.csv")
        speed_rows = rows(window / run / "vf_max_speedup_speedup_GPU_AMD.csv")
        per_n = {}
        for r in main_rows:
            per_n.setdefault(int(r["num_ops"]), {})[r["side"]] = r
        for r in speed_rows:
            per_n[int(r["num_ops"])]["speedup"] = r
        data[run] = per_n
    points = sorted(data["run1"])

    summary = []
    for run, order in RUNS:
        for n in points:
            d = data[run][n]
            fu, un, sp = d["fused"], d["unfused"], d["speedup"]
            summary.append({
                "run": run, "order": order, "num_ops": n,
                "unfused_median_ms": un["median_ms"], "unfused_spread": un["spread"],
                "fused_median_ms": fu["median_ms"], "fused_spread": fu["spread"],
                "speedup_median": sp["speedup_median"], "speedup_low": sp["speedup_low"], "speedup_high": sp["speedup_high"],
                "unfused_gbps_median": un["gbps_median"],
                "unfused_share_of_288": f"{float(un['gbps_median']) / PEAK_GBPS:.6f}",
                "fused_gbps_median": fu["gbps_median"],
                "fused_sclk_timed_start_mhz": fu["sclk_timed_start_mhz"], "fused_sclk_end_mhz": fu["sclk_end_mhz"],
                "fused_mclk_timed_start_mhz": fu["mclk_timed_start_mhz"], "fused_mclk_end_mhz": fu["mclk_end_mhz"],
                "unfused_sclk_timed_start_mhz": un["sclk_timed_start_mhz"], "unfused_sclk_end_mhz": un["sclk_end_mhz"],
            })
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    compare = []
    for n in points:
        a, b = data["run1"][n], data["run2"][n]
        for name, va, vb in [
            ("unfused_median_ms", a["unfused"]["median_ms"], b["unfused"]["median_ms"]),
            ("fused_median_ms", a["fused"]["median_ms"], b["fused"]["median_ms"]),
            ("speedup_median", a["speedup"]["speedup_median"], b["speedup"]["speedup_median"]),
        ]:
            change = float(vb) / float(va) - 1.0
            compare.append({"num_ops": n, "value": name, "fused_first": va, "unfused_first": vb,
                            "change": f"{change:.6f}", "flag": "FLAG" if abs(change) > FLAG else ""})
    with open(out / "order-compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(compare[0]))
        w.writeheader()
        w.writerows(compare)

    # the clocks of each run, from the hwmon sampler
    times = run_times(window / "window-console.txt")
    samples = rows(window / "gpu_clocks.csv")
    clocks = []
    for run, order in RUNS:
        t0, t1 = times[run]["start"].timestamp(), times[run]["end"].timestamp()
        s = [r for r in samples if t0 <= int(r["time_ns"]) / 1e9 <= t1]
        sclk = sorted(int(r["sclk_hz"]) / 1e6 for r in s)
        mclk = sorted(int(r["mclk_hz"]) / 1e6 for r in s)
        tj = [int(r["temp_junction_mc"]) / 1000 for r in s]
        power = [int(r["power_uw"]) / 1e6 for r in s]
        q = lambda v, p: v[int(p * (len(v) - 1))]
        clocks.append({
            "run": run, "start": times[run]["start"].isoformat(), "end": times[run]["end"].isoformat(), "samples": len(s),
            "sclk_median": statistics.median(sclk), "sclk_p5": q(sclk, 0.05), "sclk_p95": q(sclk, 0.95),
            "sclk_min": sclk[0], "sclk_max": sclk[-1],
            "mclk_median": statistics.median(mclk), "mclk_min": mclk[0], "mclk_max": mclk[-1],
            "mclk_at_max_share": sum(m >= mclk[-1] for m in mclk) / len(mclk),
            "tj_min": min(tj), "tj_max": max(tj), "power_median": statistics.median(power), "power_max": max(power),
            "runner_worker_samples": sum(int(r["runner_worker"]) for r in s),
        })

    md = ["# VF-MAX on the RX 9060: summary (from `scripts-used/summarize.py`)", ""]
    md += ["Medians of 5 timed repetitions; spread = (max - min) / median; speedup = unfused median / fused median, with the program's",
           "range (low = unfused min / fused max, high = unfused max / fused min). change = unfused-first / fused-first - 1; FLAG = |change| > 3 %.", ""]
    md += ["| N | run1 unfused ms (spread) | run1 fused ms (spread) | run1 speedup [range] | run2 unfused ms (spread) | run2 fused ms (spread) | run2 speedup [range] | change unfused | change fused | change speedup |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for n in points:
        a, b = data["run1"][n], data["run2"][n]
        def cell(d, side):
            return f"{float(d[side]['median_ms']):.4f} ({100 * float(d[side]['spread']):.2f} %)"
        def spc(d):
            s = d["speedup"]
            return f"{float(s['speedup_median']):.2f} [{float(s['speedup_low']):.2f}-{float(s['speedup_high']):.2f}]"
        ch = [c for c in compare if c["num_ops"] == n]
        chs = [pct(float(c["change"])) + (" FLAG" if c["flag"] else "") for c in ch]
        md.append(f"| {n} | {cell(a, 'unfused')} | {cell(a, 'fused')} | {spc(a)} | {cell(b, 'unfused')} | {cell(b, 'fused')} | {spc(b)} | {chs[0]} | {chs[1]} | {chs[2]} |")
    md.append("")
    for run, order in RUNS:
        best = max(points, key=lambda n: float(data[run][n]["speedup"]["speedup_median"]))
        s = data[run][best]["speedup"]
        md.append(f"- Largest median speedup, {run} ({order}): **{float(s['speedup_median']):.3f}** "
                  f"[{float(s['speedup_low']):.3f}-{float(s['speedup_high']):.3f}] at N = {best}.")
    md.append("")
    md += ["## The one-operation calls (unfused side)", "",
           "| N | run1 GB/s | share of 288 | run2 GB/s | share of 288 |", "|---|---|---|---|---|"]
    for n in points:
        ga, gb = float(data["run1"][n]["unfused"]["gbps_median"]), float(data["run2"][n]["unfused"]["gbps_median"])
        md.append(f"| {n} | {ga:.3f} | {100 * ga / PEAK_GBPS:.2f} % | {gb:.3f} | {100 * gb / PEAK_GBPS:.2f} % |")
    md.append("")
    md += ["## The clocks the program read (MHz; fused side, at the start of its timed repetitions and at its end)", "",
           "| N | run1 sclk start / end | run1 mclk start / end | run2 sclk start / end | run2 mclk start / end |", "|---|---|---|---|---|"]
    for n in points:
        a, b = data["run1"][n]["fused"], data["run2"][n]["fused"]
        md.append(f"| {n} | {a['sclk_timed_start_mhz']} / {a['sclk_end_mhz']} | {a['mclk_timed_start_mhz']} / {a['mclk_end_mhz']} | "
                  f"{b['sclk_timed_start_mhz']} / {b['sclk_end_mhz']} | {b['mclk_timed_start_mhz']} / {b['mclk_end_mhz']} |")
    md.append("")
    md += ["## The clocks of each run (`window/gpu_clocks.csv`, hwmon)", "",
           "| run | start | end | samples | sclk median (p5-p95; min-max) | mclk median (min-max; share at max) | junction °C | power W median (max) | samples with a Runner.Worker |",
           "|---|---|---|---|---|---|---|---|---|"]
    for c in clocks:
        md.append(f"| {c['run']} | {c['start']} | {c['end']} | {c['samples']} | {c['sclk_median']:.0f} ({c['sclk_p5']:.0f}-{c['sclk_p95']:.0f}; "
                  f"{c['sclk_min']:.0f}-{c['sclk_max']:.0f}) | {c['mclk_median']:.0f} ({c['mclk_min']:.0f}-{c['mclk_max']:.0f}; "
                  f"{100 * c['mclk_at_max_share']:.1f} %) | {c['tj_min']:.0f}-{c['tj_max']:.0f} | {c['power_median']:.1f} ({c['power_max']:.1f}) | {c['runner_worker_samples']} |")
    md.append("")
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
