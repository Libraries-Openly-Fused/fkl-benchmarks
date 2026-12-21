#!/usr/bin/env python3
# Copyright 2026 Oscar Amoros Huguet
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""E21 cross-library pre-processing on the AMD GPU (rpp/e21_rpp.h): the GPU work of every timed call, from the rocprofv3 trace of one
process (CPU only). The AMD counterpart of e21_nsys_calls.py.

  e21_rocprof_calls.py <trace folder> <file prefix> --calls-csv <per-call CSV> --rows-csv <per-row CSV> [--expect <timing CSV>]

The trace: rocprofv3 --kernel-trace --memory-copy-trace --memory-allocation-trace --hip-runtime-trace --marker-trace --output-format csv
(the CSV files <prefix>_kernel_trace.csv, _memory_copy_trace.csv, _hip_api_trace.csv and _marker_api_trace.csv; rocprofv3 gives the host
and the GPU timestamps in one time base, ns).
The calls: every ROCTx range "call:<row>:<N>:P<p>" (the program pushes one around every timed call, before the clock starts, and pops it after
the clock stops; the call ends with hipDeviceSynchronize, so the calls do not overlap). A HIP runtime API call (any thread of the process)
belongs to the call when it STARTS inside the call's range; a GPU operation belongs to the call of the API call that launched it, joined by
correlation id.
The GPU operations, by kind. The HIP runtime of ROCm runs a device-to-device memory copy and a memory set as BLIT KERNELS of its own on the
stream's queue (the kernel trace names them __amd_rocclr_copy* and __amd_rocclr_fill*); a copy that the runtime gives to a DMA engine is in
the memory copy trace. So:
  kernels   the kernels that are not the runtime's blit kernels (the libraries' kernels)
  memcpy    the blit copy kernels (__amd_rocclr_copy*) plus the memory copy trace's records
  memset    the blit fill kernels (__amd_rocclr_fill*)
Per call:
  kernel_only_us   the sum of the durations of the call's GPU operations (kernels, memory copies, memory sets)
  span_us          from the start of its first GPU operation to the end of its last
  kernels, memcpy, memset                           the GPU operations above (memcpy_blit_kernels, memcpy_dma: the two parts of memcpy)
  api_kernel_launches, api_memcpy, api_memset, api_waits   the HIP API calls that launch kernels (hipLaunchKernel, hipExtLaunchKernel,
                   hipModuleLaunchKernel, hipLaunchCooperativeKernel and their variants), copy (hipMemcpy*), set (hipMemset*) or wait
                   (hipDeviceSynchronize, hipStreamSynchronize, hipEventSynchronize; the call's own final synchronisation included)
Per row and N: the number of calls, the mean, minimum and maximum of kernel_only_us and span_us, and the minimum and maximum of every count.
Exit 1 if --expect names a (row, N) whose ranges are not all in the trace (TIMED_CALLS, 100), if a call has no GPU operation, or if a GPU
operation of a call starts before the call's range or ends after it.
"""
import argparse
import collections
import csv
import os
import re
import statistics
import sys

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("prefix")
ap.add_argument("--calls-csv", required=True)
ap.add_argument("--rows-csv", required=True)
ap.add_argument("--expect", help="the process's timing CSV: every (row, N) of it must have its 100 calls in the trace")
ap.add_argument("--timed-calls", type=int, default=100)
a = ap.parse_args()
problems = []


def read(kind):
    path = os.path.join(a.folder, f"{a.prefix}_{kind}.csv")
    if not os.path.exists(path):
        if kind in ("kernel_trace", "hip_api_trace", "marker_api_trace"):
            sys.exit(f"missing {path}")
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


markers = [m for m in read("marker_api_trace") if m["Domain"] == "MARKER_CORE_RANGE_API" and m["Function"].startswith("call:")]
api = sorted(read("hip_api_trace"), key=lambda r: int(r["Start_Timestamp"]))
api_starts = [int(r["Start_Timestamp"]) for r in api]
ops_by_corr = collections.defaultdict(list)
for k in read("kernel_trace"):
    name = k["Kernel_Name"]
    kind = "memcpy_blit" if name.startswith("__amd_rocclr_copy") else ("memset" if name.startswith("__amd_rocclr_fill") else "kernel")
    ops_by_corr[k["Correlation_Id"]].append((kind, int(k["Start_Timestamp"]), int(k["End_Timestamp"])))
for c in read("memory_copy_trace"):
    ops_by_corr[c["Correlation_Id"]].append(("memcpy_dma", int(c["Start_Timestamp"]), int(c["End_Timestamp"])))

LAUNCH = re.compile(r"^hip(Ext)?(Module)?Launch(Cooperative)?Kernel")
WAIT = {"hipDeviceSynchronize", "hipStreamSynchronize", "hipEventSynchronize"}
COUNTS = ["kernels", "memcpy", "memset", "memcpy_blit_kernels", "memcpy_dma", "api_kernel_launches", "api_memcpy", "api_memset", "api_waits"]

import bisect

calls = collections.OrderedDict()   # (row, n) -> list of per-call dicts
seen = collections.Counter()
rows_out = []
for m in sorted(markers, key=lambda m: int(m["Start_Timestamp"])):
    _, row, n, p = m["Function"].split(":")
    n = int(n)
    start, end = int(m["Start_Timestamp"]), int(m["End_Timestamp"])
    lo, hi = bisect.bisect_left(api_starts, start), bisect.bisect_right(api_starts, end)
    inside = api[lo:hi]
    ops = [o for r in inside for o in ops_by_corr.get(r["Correlation_Id"], [])]
    v = collections.Counter()
    for kind, _, _ in ops:
        if kind == "kernel":
            v["kernels"] += 1
        elif kind == "memset":
            v["memset"] += 1
        else:
            v["memcpy"] += 1
            v["memcpy_blit_kernels" if kind == "memcpy_blit" else "memcpy_dma"] += 1
    for r in inside:
        f = r["Function"]
        if LAUNCH.match(f):
            v["api_kernel_launches"] += 1
        elif f.startswith("hipMemcpy"):
            v["api_memcpy"] += 1
        elif f.startswith("hipMemset"):
            v["api_memset"] += 1
        elif f in WAIT:
            v["api_waits"] += 1
    key = (row, n)
    if not ops:
        problems.append(f"call {m['Function']} #{seen[key]} has no GPU operation")
        busy = span = 0.0
    else:
        busy = sum(e - s for _, s, e in ops) / 1000.0
        first, last = min(s for _, s, _ in ops), max(e for _, _, e in ops)
        span = (last - first) / 1000.0
        if first < start or last > end:
            problems.append(f"call {m['Function']} #{seen[key]}: a GPU operation lies outside its range")
    rows_out.append([n, row, seen[key], p[1:], f"{busy:.3f}", f"{span:.3f}"] + [v[k] for k in COUNTS])
    calls.setdefault(key, []).append((busy, span, v))
    seen[key] += 1

with open(a.calls_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["n", "row", "call", "positions", "kernel_only_us", "span_us"] + COUNTS)
    w.writerows(rows_out)
with open(a.rows_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["n", "row", "calls", "kernel_only_mean_us", "kernel_only_min_us", "kernel_only_max_us", "span_mean_us", "span_min_us", "span_max_us"]
               + [f"{k}_{x}" for k in COUNTS for x in ("min", "max")])
    for (row, n), lst in calls.items():
        busy = [b for b, _, _ in lst]
        span = [s for _, s, _ in lst]
        w.writerow([n, row, len(lst), f"{statistics.mean(busy):.3f}", f"{min(busy):.3f}", f"{max(busy):.3f}", f"{statistics.mean(span):.3f}",
                    f"{min(span):.3f}", f"{max(span):.3f}"] + [x for k in COUNTS for x in (min(v[k] for _, _, v in lst), max(v[k] for _, _, v in lst))])
        print(f"N {n:3d} {row:16s}: {len(lst)} calls, kernel_only mean {statistics.mean(busy):9.2f} us, span mean {statistics.mean(span):9.2f} us, "
              + ", ".join(f"{k} {min(v[k] for _, _, v in lst)}" + (f"-{max(v[k] for _, _, v in lst)}" if min(v[k] for _, _, v in lst) != max(v[k] for _, _, v in lst) else "")
                          for k in COUNTS))
if a.expect:
    with open(a.expect, newline="") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    for r in rows:
        key = (r["row"], int(r["n"]))
        if len(calls.get(key, [])) != a.timed_calls:
            problems.append(f"{key}: {len(calls.get(key, []))} calls in the trace, not {a.timed_calls}")
for p in problems:
    print("PROBLEM:", p)
sys.exit(1 if problems else 0)
