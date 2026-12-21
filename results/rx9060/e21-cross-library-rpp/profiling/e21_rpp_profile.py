#!/usr/bin/env python3
"""E21-RPP Part 2: per-kernel resources and occupancy of one P0 call per row, at N = 10 and 150, on gfx1200.

  e21_rpp_profile.py <trace dir> <out dir> --commit <sha> --notes <readelf --notes file> [--notes ...]

<trace dir>: one rocprofv3 run of e21_rpp_hip with --pmc SQ_WAVE_CYCLES SQ_BUSY_CYCLES GRBM_GUI_ACTIVE GRBM_COUNT SQ_WAVES --kernel-trace
--hip-runtime-trace --marker-trace --output-format csv (files e21rpp_*.csv). The call profiled for each (row, N) is the first range named
call:<row>:<N>:P0; its dispatches are those whose correlation id belongs to a HIP API call that starts inside the range.

Per kernel of that call: grid and workgroup (rocprofv3 kernel trace; grid in work-items), the registers, LDS and scratch from the code object
(llvm-readelf --notes: .vgpr_count, .agpr_count, .sgpr_count, .group_segment_fixed_size, .private_segment_fixed_size, spills), and the
values the kernel trace reports (allocation granules). Kernels with no shipped code object (ROCclr's blit kernels, compiled at run time)
get the kernel trace's values only.

Theoretical occupancy (waves per SIMD), gfx1200, wave32 (agent info: 28 CUs, 56 SIMDs, 2 SIMDs per CU, 16 waves per SIMD, 64 KiB LDS,
32 scratch slots per CU):
  vgpr limit    = min(16, floor(1536 / roundup(vgpr, 24)))   (the compiler's model for gfx12 wave32; the table is checked below)
  lds limit     = none if LDS = 0, else floor(65536 / LDS per workgroup) workgroups per CU x waves per workgroup / 2
  sgpr          = no limit on gfx10 and later (every wave gets its SGPRs)
  scratch limit = 32 scratch waves per CU / 2 = 16 per SIMD if scratch > 0
  workgroup     = waves per workgroup = ceil(threads / 32); whole workgroups per CU: floor(32 / waves) x waves / 2 per SIMD
  theoretical   = min of the above
  grid limit    = ceil(waves in the grid / 56): the most waves per SIMD the grid can hold if spread evenly

Achieved occupancy would be rocprofv3's derived metric OccupancyPercent = 100 * sum(SQ_WAVE_CYCLES) / max(GRBM_GUI_ACTIVE) / CU_NUM / 32
(waves per SIMD = 4 * sum(SQ_WAVE_CYCLES) / max(GRBM_GUI_ACTIVE) / 56, SQ_WAVE_CYCLES being in quad-cycles). The CSV reports the counters
as read.
"""
import argparse
import bisect
import collections
import csv
import math
import os
import re
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("out")
ap.add_argument("--commit", required=True)
ap.add_argument("--notes", action="append", required=True)
ap.add_argument("--cxxfilt", default="/opt/rocm/core-10.1/llvm/bin/llvm-cxxfilt")
a = ap.parse_args()

SIMDS, SIMD_PER_CU, MAX_WAVES, VGPRS, VGPR_GRANULE, LDS_CU, SCRATCH_SLOTS_CU, WAVE = 56, 2, 16, 1536, 24, 65536, 32, 32
# the compiler's table for gfx1200 (amdclang++ 24.0.0git, -Rpass-analysis=kernel-resource-usage on kernels that use exactly v registers)
COMPILER = {8: 16, 16: 16, 21: 16, 24: 16, 32: 16, 40: 16, 48: 16, 56: 16, 64: 16, 72: 16, 80: 16, 88: 16, 96: 16, 104: 12, 112: 12, 120: 12,
            128: 10, 136: 10, 144: 10, 152: 9, 160: 9, 168: 9, 176: 8, 184: 8, 192: 8, 200: 7, 208: 7, 216: 7, 224: 6, 232: 6, 240: 6, 248: 5, 256: 5}


def vgpr_limit(v):
    return min(MAX_WAVES, VGPRS // (math.ceil(v / VGPR_GRANULE) * VGPR_GRANULE))


assert all(vgpr_limit(v) == w for v, w in COMPILER.items()), "the VGPR formula differs from the compiler's table"

# code-object metadata, by demangled name
meta = {}
for f in a.notes:
    t = open(f).read()
    for ent in re.split(r"\n\s+- \.args:", t):
        m = re.search(r"\n\s+\.name:\s+(\S+)", ent)
        if not m:
            continue
        g = lambda k: (re.search(rf"\n\s+\.{k}:\s+(\S+)", ent) or [None, None])[1]
        rec = {k: g(k) for k in ("vgpr_count", "agpr_count", "sgpr_count", "group_segment_fixed_size", "private_segment_fixed_size",
                                 "vgpr_spill_count", "sgpr_spill_count", "wavefront_size", "max_flat_workgroup_size")}
        rec["source"] = os.path.basename(f)
        meta[m.group(1)] = rec
names = list(meta)
dem = subprocess.run([a.cxxfilt], input="\n".join(names), capture_output=True, text=True, check=True).stdout.split("\n")
norm = lambda x: re.sub(r"\s+>", ">", x.strip())   # rocprofv3 writes "> >", llvm-cxxfilt ">>"
bydem = {}
for mangled, d in zip(names, dem):
    bydem.setdefault(norm(d), []).append(mangled)

T = lambda n: os.path.join(a.trace, f"e21rpp_{n}.csv")
markers = sorted((r for r in csv.DictReader(open(T("marker_api_trace"))) if r["Function"].startswith("call:")), key=lambda r: int(r["Start_Timestamp"]))
api = sorted(csv.DictReader(open(T("hip_api_trace"))), key=lambda r: int(r["Start_Timestamp"]))
starts = [int(r["Start_Timestamp"]) for r in api]
kern = collections.defaultdict(list)
for r in csv.DictReader(open(T("kernel_trace"))):
    kern[r["Correlation_Id"]].append(r)
counters = collections.defaultdict(dict)
for r in csv.DictReader(open(T("counter_collection"))):
    counters[r["Dispatch_Id"]][r["Counter_Name"]] = float(r["Counter_Value"])
agent = [r for r in csv.DictReader(open(T("agent_info"))) if r["Name"] == "gfx1200"][0]
assert (int(agent["Simd_Count"]), int(agent["Simd_Per_Cu"]), int(agent["Max_Waves_Per_Simd"]), int(agent["Lds_Size_In_Kb"]) * 1024,
        int(agent["Max_Slots_Scratch_Cu"]), int(agent["Wave_Front_Size"])) == (SIMDS, SIMD_PER_CU, MAX_WAVES, LDS_CU, SCRATCH_SLOTS_CU, WAVE), agent

os.makedirs(a.out, exist_ok=True)
out = []
subset_k, subset_c = [], []
seen = set()
for mk in markers:
    _, row, n, p = mk["Function"].split(":")
    if p != "P0" or (row, n) in seen:
        continue
    seen.add((row, n))
    s, e = int(mk["Start_Timestamp"]), int(mk["End_Timestamp"])
    inside = api[bisect.bisect_left(starts, s):bisect.bisect_right(starts, e)]
    ks = sorted((k for x in inside for k in kern.get(x["Correlation_Id"], [])), key=lambda k: int(k["Start_Timestamp"]))
    subset_k += [dict(k, call=mk["Function"]) for k in ks]
    groups = collections.OrderedDict()
    for k in ks:
        key = (k["Kernel_Name"], k["Grid_Size_X"], k["Grid_Size_Y"], k["Grid_Size_Z"], k["Workgroup_Size_X"], k["Workgroup_Size_Y"], k["Workgroup_Size_Z"])
        groups.setdefault(key, []).append(k)
        for cn, cv in sorted(counters[k["Dispatch_Id"]].items()):
            subset_c.append({"call": mk["Function"], "Dispatch_Id": k["Dispatch_Id"], "Kernel_Name": k["Kernel_Name"], "Counter_Name": cn, "Counter_Value": cv})
    for order, (key, lst) in enumerate(groups.items(), 1):
        k = lst[0]
        name = k["Kernel_Name"]
        cands = bydem.get(norm(name), [])
        md = meta[cands[0]] if len(cands) == 1 else None
        if len(cands) > 1:
            raise SystemExit(f"{name}: {len(cands)} code-object entries")
        gx, gy, gz = (int(k[f"Grid_Size_{c}"]) for c in "XYZ")
        wx, wy, wz = (int(k[f"Workgroup_Size_{c}"]) for c in "XYZ")
        threads = wx * wy * wz
        wgs = math.ceil(gx / wx) * math.ceil(gy / wy) * math.ceil(gz / wz)
        wpg = math.ceil(threads / WAVE)
        waves = wgs * wpg
        vg = int(md["vgpr_count"]) if md else int(k["VGPR_Count"])
        lds = int(md["group_segment_fixed_size"]) if md else int(k["LDS_Block_Size"])
        scratch = int(md["private_segment_fixed_size"]) if md else int(k["Scratch_Size"])
        lim = {"vgpr": vgpr_limit(vg), "wave_slots": MAX_WAVES,
               "workgroup": (SIMD_PER_CU * MAX_WAVES // wpg) * wpg // SIMD_PER_CU,
               "lds": (LDS_CU // lds) * wpg // SIMD_PER_CU if lds else None,
               "scratch": SCRATCH_SLOTS_CU // SIMD_PER_CU if scratch else None}
        theo = min(v for v in lim.values() if v is not None)
        limiting = "+".join(x for x, v in lim.items() if v == theo)
        c = [counters[x["Dispatch_Id"]] for x in lst]
        csum = lambda nm: sum(x.get(nm, float("nan")) for x in c)
        wc, gui = csum("SQ_WAVE_CYCLES"), csum("GRBM_GUI_ACTIVE")
        out.append({
            "commit": a.commit, "n": n, "row": row, "call": mk["Function"], "kernel_order": order, "kernel": name.split("(")[0].replace("void ", ""),
            "kernel_full": name, "dispatches_in_call": len(lst),
            "grid_x": gx, "grid_y": gy, "grid_z": gz, "workgroup_x": wx, "workgroup_y": wy, "workgroup_z": wz,
            "workgroups": wgs, "waves_per_workgroup": wpg, "waves_in_grid": waves,
            "vgpr_arch": vg, "vgpr_accum": int(md["agpr_count"]) if md and md["agpr_count"] else 0,
            "sgpr": int(md["sgpr_count"]) if md else "", "lds_bytes_per_workgroup": lds, "scratch_bytes_per_workitem": scratch,
            "vgpr_spill": md["vgpr_spill_count"] if md else "", "sgpr_spill": md["sgpr_spill_count"] if md else "",
            "trace_vgpr_alloc": k["VGPR_Count"], "trace_accum_vgpr": k["Accum_VGPR_Count"], "trace_sgpr_alloc": k["SGPR_Count"],
            "trace_lds": k["LDS_Block_Size"], "trace_scratch": k["Scratch_Size"],
            "metadata_source": (f"code object ({md['source']}: {cands[0]})" if md else "rocprofv3 kernel trace only (ROCclr blit kernel, compiled at run time, no shipped code object)"),
            "limit_vgpr": lim["vgpr"], "limit_wave_slots": lim["wave_slots"], "limit_workgroup": lim["workgroup"],
            "limit_lds": lim["lds"] if lim["lds"] is not None else "none", "limit_scratch": lim["scratch"] if lim["scratch"] is not None else "none",
            "limit_sgpr": "none", "theoretical_waves_per_simd": theo, "theoretical_pct": round(100 * theo / MAX_WAVES, 1), "limited_by": limiting,
            "grid_limit_waves_per_simd": min(MAX_WAVES, math.ceil(waves / SIMDS)),
            "SQ_WAVES": csum("SQ_WAVES"), "SQ_WAVE_CYCLES": wc, "SQ_BUSY_CYCLES": csum("SQ_BUSY_CYCLES"),
            "GRBM_GUI_ACTIVE": gui, "GRBM_COUNT": csum("GRBM_COUNT"),
            "achieved_waves_per_simd": round(4 * wc / gui / SIMDS, 3) if gui else "",
            "achieved_note": "not measurable: SQ_WAVE_CYCLES reads 0 on gfx1200" if wc == 0 else "",
            "sq_waves_equals_grid": csum("SQ_WAVES") == waves * len(lst),
        })


def write(path, rows):
    with open(path, "w", newline="") as f:
        f.write(f"# E21-RPP Part 2 (profiling), from fkl-benchmarks {a.commit} (the program PR head; Oscar's exception, 2026-12-21)\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


write(os.path.join(a.out, "profiling.csv"), out)
write(os.path.join(a.out, "kernel-trace-profiled-calls.csv"), subset_k)
write(os.path.join(a.out, "counters-profiled-calls.csv"), subset_c)
for r in out:
    print(f"N {r['n']:>3} {r['row']:15} {r['kernel_order']} {r['kernel'][:45]:45} x{r['dispatches_in_call']:<3} grid {r['grid_x']}x{r['grid_y']}x{r['grid_z']} "
          f"wg {r['workgroup_x']}x{r['workgroup_y']}x{r['workgroup_z']} waves {r['waves_in_grid']} | vgpr {r['vgpr_arch']} agpr {r['vgpr_accum']} sgpr {r['sgpr']} "
          f"lds {r['lds_bytes_per_workgroup']} scratch {r['scratch_bytes_per_workitem']} | theo {r['theoretical_waves_per_simd']} ({r['limited_by']}) grid-limit "
          f"{r['grid_limit_waves_per_simd']} | SQ_WAVES ok {r['sq_waves_equals_grid']} WAVE_CYCLES {r['SQ_WAVE_CYCLES']:.0f} achieved {r['achieved_waves_per_simd']}")
