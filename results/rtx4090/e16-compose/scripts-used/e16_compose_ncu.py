#!/usr/bin/env python3
"""E16-COMPOSE: the ncu run of cuDNN's TensorIR kernels, one line per profiled kernel, with its configuration (CPU only: reads files).

  e16_compose_ncu.py <ncu raw CSV, --page raw --csv --print-units base> <the run's e16_cudnn.csv> --csv out.csv --out out.txt

The ncu run (window2/ncu/cudnn-tensorir) ran e16_cudnn_cu with E16_PROFILE=1 (one call per row, rows not timed) and E16_ROTATE=0, with
--kernel-name regex:^graph_ : only kernels whose name starts with graph_ were profiled. The mapping to configurations comes from the order of the run:
- the run's CSV lists its 60 rows in the order they ran (the program writes each row after its call);
- the ncu IDs number the profiled kernels in the order they ran;
- so the i-th profiled kernel belongs to the i-th row that launches a graph_ kernel. That is cudnn_epilogue's second graph (the affine
  o*a+b), one kernel per call: the nsys run of the same binary (window2/nsys/e16-cudnn) shows graph_ kernels only inside cudnn_epilogue's
  timed calls, and none inside cudnn_sdpa's or cudnn_fp8dequant's (whose K+V dequant graph runs as cudnn_generated_pointwise_* kernels).
The number of profiled kernels must equal the number of cudnn_epilogue rows. The grid is then checked against D (it is not used for the mapping).
"""
import argparse, csv

ap = argparse.ArgumentParser()
ap.add_argument("raw"); ap.add_argument("runcsv")
ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
raw = list(csv.reader(open(a.raw)))
h, units, data = raw[0], raw[1], raw[2:]
rows = [r for r in csv.DictReader(l for l in open(a.runcsv) if not l.startswith("#"))]
epi = [(i, r) for i, r in enumerate(rows) if r["variant"] == "cudnn_epilogue"]
assert len(data) == len(epi), f"{len(data)} profiled kernels, {len(epi)} cudnn_epilogue rows"
data.sort(key=lambda r: int(r[h.index("ID")]))
M = [("duration_ns", "gpu__time_duration.sum"), ("sm_clock_hz", "gpc__cycles_elapsed.avg.per_second"),
     ("dram_clock_hz", "dram__cycles_elapsed.avg.per_second"),
     ("dram_read_bytes", "dram__bytes_read.sum"), ("dram_write_bytes", "dram__bytes_write.sum"),
     ("memory_throughput_pct", "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"),
     ("dram_read_pct_of_peak", "dram__bytes_read.sum.pct_of_peak_sustained_elapsed"),
     ("sm_throughput_pct", "sm__throughput.avg.pct_of_peak_sustained_elapsed"),
     ("achieved_occupancy_pct", "sm__warps_active.avg.pct_of_peak_sustained_active"),
     ("theoretical_occupancy_pct", "sm__maximum_warps_per_active_cycle_pct"),
     ("registers_per_thread", "launch__registers_per_thread"), ("grid", "launch__grid_size"), ("block", "launch__block_size"),
     ("shared_static_bytes", "launch__shared_mem_per_block_static"), ("shared_dynamic_bytes", "launch__shared_mem_per_block_dynamic")]
for _, m in M:
    assert m in h, m
out, txt = [], []
for (ri, r), k in zip(epi, data):
    o = dict(ncu_id=k[h.index("ID")], run_csv_row=ri + 1, cudnn_row=r["variant"], cudnn_graph="affine o*a+b (the epilogue graph after SDPA)",
             d=r["d"], seq=r["seq"], bh=r["bh"], causal=r["causal"], kernel_name=k[h.index("Kernel Name")])
    for n, m in M:
        o[n] = k[h.index(m)].replace(",", "")
    out.append(o)
with open(a.csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
grid_of = {}
for o in out:
    grid_of.setdefault(o["d"], set()).add(o["grid"])
txt.append(f"{len(out)} profiled graph_ kernels; {len(epi)} cudnn_epilogue rows of {len(rows)} in the run's CSV; mapped by order (the i-th kernel to the i-th cudnn_epilogue row)")
txt.append("grid by D (a check, not the mapping): " + "; ".join(f"D={d}: {sorted(g)}" for d, g in sorted(grid_of.items(), key=lambda x: int(x[0]))))
txt.append("units: " + ", ".join(f"{n} {units[h.index(m)]}" for n, m in M))
txt.append("")
txt.append("| ncu ID | CSV row | D | S | BH | causal | kernel | grid x block | regs | duration us | SM GHz | DRAM read / write MiB | memory throughput % | achieved / theoretical occupancy % |")
txt.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for o in out:
    txt.append(f"| {o['ncu_id']} | {o['run_csv_row']} | {o['d']} | {o['seq']} | {o['bh']} | {o['causal']} | {o['kernel_name']} | {o['grid']} x {o['block']} | {o['registers_per_thread']} | "
               f"{float(o['duration_ns']) / 1000:.2f} | {float(o['sm_clock_hz']) / 1e9:.3f} | {float(o['dram_read_bytes']) / 2**20:.2f} / {float(o['dram_write_bytes']) / 2**20:.2f} | "
               f"{o['memory_throughput_pct']} | {o['achieved_occupancy_pct']} / {o['theoretical_occupancy_pct']} |")
open(a.out, "w").write("\n".join(txt) + "\n")
print("\n".join(txt))
