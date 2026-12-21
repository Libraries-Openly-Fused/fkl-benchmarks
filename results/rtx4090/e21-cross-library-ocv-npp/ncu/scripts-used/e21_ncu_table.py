#!/usr/bin/env python3
"""E21-OCV-NPP: E21-NCU's e21_ncu_table.py (results/rtx4090/e21-cross-library-ncu/scripts-used/) for the rows opencv_percrop and npp only
(ORDER). E21-NCU's description follows.
E21-NCU: the table, one line per (row, N, kernel), from the ncu profiles and the official nsys shares (CPU only).
  e21_ncu_table.py --profiles <folder> --shares <shares CSV> --resource-usage <cuobjdump --dump-resource-usage of e21_cross_library_cu>
                   --commit <main commit> --fkl <FKL commit> --out <CSV>
Per profile folder <prog>-<row>-<N> (ncu_one.sh): raw.csv (ncu --import --page raw --csv: default units, full precision) and
raw-mangled.csv (the same with --print-kernel-base mangled). The table's units are UNITS; shared memory that ncu prints in Kbyte/block is
converted to bytes (FACTORS; ncu's prefixes are decimal). Any other unit stops the script. The kernels in ncu's order (its ID, the launch order of the profiled call). Columns: see HEADER and the README.
The nsys columns come from the shares CSV (e21_ncu_shares.py) at the same kernel position; nsys_name_match says whether nsys's mangled
name at that position is ncu's mangled name: yes, yes_except_anonymous_namespace_id (the same name once the
translation unit's id in _GLOBAL__N__<8 hex>_ is masked: the C++ binary of the official window was built from 145e6f0, this one from 721c9c9),
or no. cuobjdump_stack_bytes / cuobjdump_local_bytes: the STACK and LOCAL of the kernel in
e21_cross_library_cu (C++ rows only; empty elsewhere). Exit 1 if a profile lacks a column, if a kernel count differs from the shares',
or if a value is not a number.
"""
import argparse
import csv
import os
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--profiles", required=True)
ap.add_argument("--shares", required=True)
ap.add_argument("--resource-usage", required=True, nargs="+")   # E21-OCV-NPP: also the sm_89 resource usage of the OpenCV and NPP libraries
ap.add_argument("--commit", required=True)
ap.add_argument("--fkl", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

ORDER = ["opencv_percrop", "npp"]   # E21-OCV-NPP: the two new rows (E21-NCU's list held the 14 rows of E21)
NUM = ["launch__grid_size", "launch__block_size", "launch__registers_per_thread", "launch__shared_mem_per_block_static",
       "launch__shared_mem_per_block_dynamic", "launch__stack_size", "sm__maximum_warps_per_active_cycle_pct",
       "sm__warps_active.avg.pct_of_peak_sustained_active", "launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem",
       "launch__occupancy_limit_warps", "launch__occupancy_limit_blocks"]
UNITS = {"launch__grid_size": "", "launch__block_size": "", "launch__registers_per_thread": "register/thread",
         "launch__shared_mem_per_block_static": "byte/block", "launch__shared_mem_per_block_dynamic": "byte/block", "launch__stack_size": "",
         "sm__maximum_warps_per_active_cycle_pct": "%", "sm__warps_active.avg.pct_of_peak_sustained_active": "%",
         "launch__occupancy_limit_registers": "block", "launch__occupancy_limit_shared_mem": "block", "launch__occupancy_limit_warps": "block",
         "launch__occupancy_limit_blocks": "block"}   # the units of the table's columns
# ncu's raw page (default units, full precision) chooses a unit per report; the units it may use for each column, and the factor to the table's
# unit (ncu's prefixes are decimal: 1 Kbyte = 1,000 bytes)
FACTORS = {"byte/block": 1, "Kbyte/block": 1000, "Mbyte/block": 1000000}
LIMITS = {"launch__occupancy_limit_registers": "registers", "launch__occupancy_limit_shared_mem": "shared_mem",
          "launch__occupancy_limit_warps": "warps", "launch__occupancy_limit_blocks": "blocks"}
HEADER = ["commit", "fkl", "program", "row", "n", "kernel", "kernel_name", "kernel_mangled", "grid", "block"] + NUM + [
    "occupancy_limiter", "cuobjdump_stack_bytes", "cuobjdump_local_bytes", "nsys_kernel_mean_us", "nsys_share_of_call_kernel_time", "nsys_calls",
    "nsys_name_match", "profile"]

problems = []
shares = {}
for r in csv.DictReader(l for l in open(a.shares) if not l.startswith("#")):
    shares.setdefault((r["row"], int(r["n"])), []).append(r)

res = {}
res_src = {}
for path in a.resource_usage:
    cur = None
    for line in open(path):
        m = re.match(r"^\s*Function (\S+):\s*$", line)
        if m:
            cur = m.group(1)
            continue
        m = re.search(r"STACK:(\d+).*LOCAL:(\d+)", line)
        if m and cur:
            v = (int(m.group(1)), int(m.group(2)))
            if cur in res and res[cur] != v:   # one name in two files with different values: ambiguous, stop
                problems.append(f"{cur}: STACK/LOCAL {res[cur]} in {res_src[cur]} but {v} in {path}")
            res.setdefault(cur, v)
            res_src.setdefault(cur, path)
            cur = None


def number(v, what):
    s = v.replace(",", "")
    try:
        float(s)
    except ValueError:
        problems.append(f"{what}: '{v}' is not a number")
    return s


out = []
dirs = sorted(os.listdir(a.profiles))
for row in ORDER:
    for n in (10, 150):
        cand = [d for d in dirs if re.fullmatch(rf"[a-z]+-{re.escape(row)}-{n}", d)]
        if len(cand) != 1:
            problems.append(f"{row} N {n}: {len(cand)} profile folders")
            continue
        d = cand[0]
        prog = d.split("-")[0]
        raw = list(csv.reader(open(os.path.join(a.profiles, d, "raw.csv"))))
        rawm = list(csv.reader(open(os.path.join(a.profiles, d, "raw-mangled.csv"))))
        h, hm = raw[0], rawm[0]
        units = dict(zip(h, raw[1]))
        for c, u in UNITS.items():
            got = units.get(c)
            if got != u and not (u == "byte/block" and got in FACTORS):
                problems.append(f"{d}: {c} has the unit '{got}', not '{u}'")
        recs = [dict(zip(h, v)) for v in raw[2:]]
        recm = [dict(zip(hm, v)) for v in rawm[2:]]
        recs.sort(key=lambda x: int(x["ID"]))
        recm.sort(key=lambda x: int(x["ID"]))
        sh = shares.get((row, n), [])
        if len(sh) != len(recs):
            problems.append(f"{row} N {n}: {len(recs)} kernels profiled, {len(sh)} in the nsys shares")
        for k, (x, xm) in enumerate(zip(recs, recm)):
            for col in NUM + ["Kernel Name", "Grid Size", "Block Size", "ID"]:
                if col not in x:
                    problems.append(f"{d}: no column {col}")
            vals = [number(x[c], f"{d} {c}") for c in NUM]
            for i, c in enumerate(NUM):   # Kbyte (or Mbyte) to bytes, exactly: the decimal value times the factor, as an integer
                if UNITS[c] == "byte/block" and units.get(c) in FACTORS and units.get(c) != "byte/block":
                    q = float(vals[i]) * FACTORS[units[c]]
                    if abs(q - round(q)) > 1e-6:
                        problems.append(f"{d} {c}: {vals[i]} {units[c]} is not a whole number of bytes")
                    vals[i] = str(int(round(q)))
            lim = {LIMITS[c]: float(x[c].replace(",", "")) for c in LIMITS}
            low = min(lim.values())
            limiter = "+".join(sorted(k2 for k2, v in lim.items() if v == low))
            mangled = xm["Kernel Name"]
            st = res.get(mangled, ("", "")) if prog == "cpp" else ("", "")
            if prog == "cpp" and mangled not in res:
                problems.append(f"{d}: {mangled[:80]} not in the resource usage")
            s = sh[k] if k < len(sh) else {}
            anon = lambda t: re.sub(r"_GLOBAL__N__[0-9a-f]{8}_", "_GLOBAL__N__<tu>_", t or "")
            match = ("yes" if s.get("nsys_mangled_name") == mangled else
                     "yes_except_anonymous_namespace_id" if anon(s.get("nsys_mangled_name")) == anon(mangled) else "no")
            out.append([a.commit, a.fkl, prog, row, n, k, x["Kernel Name"], mangled, x["Grid Size"], x["Block Size"]] + vals + [
                limiter, st[0], st[1], s.get("kernel_mean_us", ""), s.get("share", ""), s.get("calls", ""), match, d])
with open(a.out, "w", newline="") as f:
    f.write(f"# experiment: E21-OCV-NPP (E21-NCU's method): Nsight Compute launch and occupancy values of one P0 call per E21 row and N (fkl-benchmarks {a.commit}, "
            f"FKL {a.fkl}); ncu durations not used; nsys columns from the official E21-OCV-NPP window (2026-12-21, main 9be801d, nsys-run1..3); "
            f"E21-OCV-NPP's copy of E21-NCU's script (rows opencv_percrop and npp; cuobjdump columns also from the OpenCV and NPP libraries' sm_89 cubins)\n")
    f.write("# units: " + "; ".join(f"{c} {u or '(none)'}" for c, u in UNITS.items()) + "\n")
    w = csv.writer(f, lineterminator="\n")
    w.writerow(HEADER)
    w.writerows(out)
import collections as _c
nm = _c.Counter(r[HEADER.index("nsys_name_match")] for r in out)
print(f"{len(out)} kernel lines, {len(set((r[3], r[4]) for r in out))} (row, N); nsys name match by position: {dict(nm)}")
print("problems: " + ("none" if not problems else "; ".join(problems[:10])))
sys.exit(1 if problems else 0)
