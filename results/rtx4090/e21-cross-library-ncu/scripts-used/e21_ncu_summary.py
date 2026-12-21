#!/usr/bin/env python3
"""E21-NCU: a readable summary of e21_ncu.csv, one line per kernel (thrust_per_crop's N identical-name kernels on one line, with the range of
the values that differ). CPU only.  e21_ncu_summary.py <e21_ncu.csv>  (prints to stdout)"""
import collections
import csv
import re
import sys

rows = list(csv.DictReader(l for l in open(sys.argv[1]) if not l.startswith("#")))


def short(n):
    n = n.replace("void ", "")
    n = re.sub(r"\(.*$", "", n)          # drop the parameter list
    depth, out = 0, ""
    for ch in n:                         # drop template arguments
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif depth == 0:
            out += ch
    return out.split("::")[-1][:60] or n[:60]


g = collections.OrderedDict()
for r in rows:
    g.setdefault((r["row"], r["n"]), []).append(r)
print("Columns: row, N, kernel (launch order in the call), kernel (short name), grid, block, launch__registers_per_thread, "
      "launch__shared_mem_per_block_static / _dynamic (bytes), launch__stack_size, sm__maximum_warps_per_active_cycle_pct (theoretical occupancy, %), "
      "sm__warps_active.avg.pct_of_peak_sustained_active (achieved occupancy, %), occupancy limiter (the smallest launch__occupancy_limit_*; ties joined "
      "by +), nsys mean kernel time (us, official window, P0 calls), share of the call's kernel time (official window)")
for (row, n), ks in g.items():
    if row == "thrust_per_crop":
        def vals(k):
            return sorted(set(r[k] for r in ks))
        ach = [float(r["sm__warps_active.avg.pct_of_peak_sustained_active"]) for r in ks]
        sh = [float(r["nsys_share_of_call_kernel_time"]) for r in ks]
        us = [float(r["nsys_kernel_mean_us"]) for r in ks]
        print(f"{row:18s} {n:>3s} 0..{len(ks) - 1:<3d} {short(ks[0]['kernel_name'])} x {len(ks)} | grid {'/'.join(vals('grid'))} | block {'/'.join(vals('block'))} | "
              f"reg {'/'.join(vals('launch__registers_per_thread'))} | smem {'/'.join(vals('launch__shared_mem_per_block_static'))}/"
              f"{'/'.join(vals('launch__shared_mem_per_block_dynamic'))} | stack {'/'.join(vals('launch__stack_size'))} | theo "
              f"{'/'.join(f'{float(v):.1f}' for v in vals('sm__maximum_warps_per_active_cycle_pct'))} | achieved {min(ach):.1f}-{max(ach):.1f} | "
              f"limiter {'/'.join(vals('occupancy_limiter'))} | nsys {min(us):.3f}-{max(us):.3f} us each | share {min(sh):.4f}-{max(sh):.4f} each")
        continue
    for r in ks:
        print(f"{row:18s} {n:>3s} {r['kernel']:>3s} {short(r['kernel_name'])} | grid {r['grid']} | block {r['block']} | reg {r['launch__registers_per_thread']} | "
              f"smem {r['launch__shared_mem_per_block_static']}/{r['launch__shared_mem_per_block_dynamic']} | stack {r['launch__stack_size']} | theo "
              f"{float(r['sm__maximum_warps_per_active_cycle_pct']):.1f} | achieved {float(r['sm__warps_active.avg.pct_of_peak_sustained_active']):.1f} | "
              f"limiter {r['occupancy_limiter']} | nsys {r['nsys_kernel_mean_us']} us | share {r['nsys_share_of_call_kernel_time']}")
