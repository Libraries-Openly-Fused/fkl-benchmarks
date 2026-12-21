#!/usr/bin/env python3
"""E21-OCV-NPP: a readable summary of e21_ocv_npp_ncu.csv (the ncu table of opencv_percrop and npp), one line per (row, N, kernel name): how
many of the call's kernels have that name, the distinct values (or the range) of every launch and occupancy column over them, and their summed
share of the call's kernel time (nsys, this window's nsys-run1..3, P0). The kernel names are shortened (no template or parameter list).
CPU only.   e21_ocv_npp_ncu_summary.py <e21_ocv_npp_ncu.csv>   (prints to stdout)"""
import collections
import csv
import re
import sys

rows = list(csv.DictReader(l for l in open(sys.argv[1]) if not l.startswith("#")))


def short(n):
    n = re.sub(r"^void ", "", n)
    n = re.sub(r"\(.*$", "", n)
    depth, out = 0, ""
    for ch in n:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif depth == 0:
            out += ch
    return out


g = collections.OrderedDict()
for r in rows:
    g.setdefault((r["row"], r["n"]), collections.OrderedDict()).setdefault(r["kernel_mangled"], []).append(r)


def vals(ks, c, fmt=None):
    v = sorted(set(k[c] for k in ks), key=lambda x: float(x.replace(",", "")) if re.fullmatch(r"[-0-9.,]+", x) else 0)
    if fmt:
        v = sorted(set(fmt(k[c]) for k in ks))
    return "/".join(v)


def rng(ks, c):
    x = [float(k[c]) for k in ks]
    return f"{min(x):.1f}" if min(x) == max(x) else f"{min(x):.1f}-{max(x):.1f}"


print("Columns: row, N, kernels of that name in the call (first position), kernel (short name), grid, block, registers per thread, shared memory "
      "static/dynamic (bytes per block), launch__stack_size, cuobjdump STACK/LOCAL (the library's sm_89 cubin), theoretical occupancy %, achieved "
      "occupancy % (range), occupancy limiter, nsys mean time per kernel (us, range), summed share of the call's kernel time")
for (row, n), names in g.items():
    total = sum(len(v) for v in names.values())
    print(f"{row} N {n}: {total} kernels per call")
    for _m, ks in names.items():
        share = sum(float(k["nsys_share_of_call_kernel_time"]) for k in ks)
        us = [float(k["nsys_kernel_mean_us"]) for k in ks]
        print(f"  {len(ks):5d} x (first {ks[0]['kernel']:>4s}) {short(ks[0]['kernel_name'])[:48]:48s} | grid {vals(ks, 'grid')} | block {vals(ks, 'block')} | "
              f"reg {vals(ks, 'launch__registers_per_thread')} | smem {vals(ks, 'launch__shared_mem_per_block_static')}/"
              f"{vals(ks, 'launch__shared_mem_per_block_dynamic')} | stack {vals(ks, 'launch__stack_size')} | cuobjdump {vals(ks, 'cuobjdump_stack_bytes')}/"
              f"{vals(ks, 'cuobjdump_local_bytes')} | theo {rng(ks, 'sm__maximum_warps_per_active_cycle_pct')} | achieved "
              f"{rng(ks, 'sm__warps_active.avg.pct_of_peak_sustained_active')} | limiter {vals(ks, 'occupancy_limiter')} | nsys "
              f"{min(us):.3f}-{max(us):.3f} us | share {share:.4f}")
