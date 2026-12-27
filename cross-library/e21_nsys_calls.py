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
"""E21 cross-library pre-processing: the GPU work of every timed call, from the nsys trace of one process exported to SQLite (CPU only; the
database is opened read-only).

  e21_nsys_calls.py <process.sqlite> --program <cpp|torch|jax|tvm|triton|halide> --calls-csv <per-call CSV> --rows-csv <per-row CSV> [--expect <timing CSV>]

The calls: every NVTX range "call:<row>:<N>:P<p>" (the programs push one around every timed call, before the clock starts, and pop it after
the clock stops; the call ends with the row's full synchronisation, so the calls do not overlap). A host API call (CUDA runtime or driver,
ANY thread of the process: JAX launches from its own threads) belongs to the call when it STARTS inside the call's range; a GPU operation
(kernel, memory copy, memory set) belongs to the call of the host API call that launched it, joined by correlation id. Kernels of CUDA graphs
are traced as nodes (nsys --cuda-graph-trace=node), each with the correlation id of its graph launch.
Per call:
  kernel_only_us   the sum of the durations of the call's GPU operations (kernels, memory copies, memory sets)
  span_us          from the start of its first GPU operation to the end of its last
  kernels, memcpy, memset                       the GPU operations
  api_kernel_launches, api_graph_launches, api_memcpy, api_memset, api_waits   the host API calls that launch kernels (cudaLaunch*,
                   cuLaunch*), launch graphs (cudaGraphLaunch*, cuGraphLaunch*), copy (cudaMemcpy*, cuMemcpy*), set (cudaMemset*, cuMemset*) or
                   wait (cudaDeviceSynchronize, cudaStreamSynchronize, cudaEventSynchronize, cuCtxSynchronize, cuStreamSynchronize,
                   cuEventSynchronize; the call's own final synchronisation included)
  api_module_loads the host API calls that load device code (cuModuleLoad*, cuLibraryLoad*, cudaLibraryLoad*): a compilation inside a
                   timed call loads its new code (Triton's and Halide's JIT load their kernels this way; E21-TRITON-HALIDE)
Per row and N: the number of calls, the mean, minimum and maximum of kernel_only_us and span_us, and the minimum and maximum of every count.
Exit 1 if --expect names a (row, N) whose ranges are not all in the trace (TIMED_CALLS: --timed-calls), if a call has no GPU operation, if a GPU
operation of a call starts before the call's range or ends after it, or if the export reports dropped records (DIAGNOSTIC_EVENT).
"""
import argparse
import bisect
import collections
import csv
import re
import sqlite3
import statistics
import sys

ap = argparse.ArgumentParser()
ap.add_argument("db")
ap.add_argument("--program", required=True)
ap.add_argument("--calls-csv", required=True)
ap.add_argument("--rows-csv", required=True)
ap.add_argument("--expect", help="the process's timing CSV: every (row, N) of it must have its timed calls in the trace")
ap.add_argument("--timed-calls", type=int, default=20, help="the timed calls of a row in one process: 20 since 2026-12-27, 100 in the records before")
a = ap.parse_args()
c = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True).cursor()
tables = {r[0] for r in c.execute("select name from sqlite_master where type = 'table'")}
names = dict(c.execute("select id, value from StringIds"))
problems = []

RANGE = re.compile(r"^call:([a-z_]+):(\d+):P([01])$")
calls = []   # (start, end, row, n, p)
for text, tid, s, e in c.execute("select text, textId, start, end from NVTX_EVENTS where start is not null and end is not null order by start"):
    t = text if text is not None else names.get(tid)
    m = RANGE.match(t or "")
    if m:
        calls.append((s, e, m.group(1), int(m.group(2)), int(m.group(3))))
calls.sort()
for i in range(1, len(calls)):
    if calls[i][0] < calls[i - 1][1]:
        problems.append(f"the ranges of {calls[i - 1][2]} and {calls[i][2]} overlap")
STARTS = [x[0] for x in calls]


def call_of(t):
    i = bisect.bisect_right(STARTS, t) - 1
    return i if i >= 0 and calls[i][0] <= t <= calls[i][1] else None


def api_kind(name):
    n = name or ""
    if re.match(r"^(cudaGraphLaunch|cuGraphLaunch)", n):
        return "graph"
    if re.match(r"^(cudaLaunch|cuLaunch)", n):
        return "kernel"
    if re.match(r"^(cudaMemcpy|cuMemcpy)", n):
        return "memcpy"
    if re.match(r"^(cudaMemset|cuMemset)", n):
        return "memset"
    if re.match(r"^(cudaDeviceSynchronize|cudaStreamSynchronize|cudaEventSynchronize|cuCtxSynchronize|cuStreamSynchronize|cuEventSynchronize)", n):
        return "wait"
    if re.match(r"^(cuModuleLoad|cuLibraryLoad|cudaLibraryLoad)", n):
        return "module_load"
    return None


per_call = collections.defaultdict(lambda: {"kernel": 0, "graph": 0, "memcpy": 0, "memset": 0, "wait": 0, "module_load": 0, "ops": [], "gpu": collections.Counter()})
corr_call = {}
for tab in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
    if tab not in tables:
        continue
    for corr, nid, s, e in c.execute(f"select correlationId, nameId, start, end from {tab}"):
        i = call_of(s)
        if i is None:
            continue
        corr_call[corr] = i
        k = api_kind(names.get(nid))
        if k:
            per_call[i][k] += 1
ops = []
if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
    problems.append("the trace has no kernel table (CUPTI_ACTIVITY_KIND_KERNEL)")
for tab, kind in (("CUPTI_ACTIVITY_KIND_KERNEL", "kernels"), ("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
    if tab in tables:
        for s, e, corr in c.execute(f"select start, end, correlationId from {tab}"):
            ops.append((s, e, kind, corr))
for s, e, kind, corr in ops:
    i = corr_call.get(corr)
    if i is None:
        continue
    per_call[i]["ops"].append((s, e))
    per_call[i]["gpu"][kind] += 1
    if s < calls[i][0] or e > calls[i][1]:
        problems.append(f"a GPU operation of {calls[i][2]} N {calls[i][3]} starts before its call's range or ends after it")
if "DIAGNOSTIC_EVENT" in tables:
    cols = [r[1] for r in c.execute("pragma table_info(DIAGNOSTIC_EVENT)")]
    if "text" in cols:
        for (txt,) in c.execute("select text from DIAGNOSTIC_EVENT"):
            if txt and re.search(r"drop|lost|overflow|discard", txt, re.I):
                problems.append(f"the export's DIAGNOSTIC_EVENT reports: {txt[:200]}")
                break

COUNTS = ("kernels", "memcpy", "memset", "api_kernel_launches", "api_graph_launches", "api_memcpy", "api_memset", "api_waits", "api_module_loads")
rows = collections.defaultdict(list)
with open(a.calls_csv, "w", newline="") as f:
    f.write(f"# experiment: E21 cross-library pre-processing: the GPU work of every timed call, from {a.db}\n")
    w = csv.writer(f)
    w.writerow(["program", "n", "row", "call", "positions", "kernel_only_us", "span_us"] + list(COUNTS))
    seen = collections.Counter()
    for i, (s, e, row, n, p) in enumerate(calls):
        pc = per_call[i]
        if not pc["ops"]:
            problems.append(f"a call of {row} N {n} has no GPU operation")
            continue
        busy = sum(oe - os_ for os_, oe in pc["ops"]) / 1e3
        span = (max(oe for _, oe in pc["ops"]) - min(os_ for os_, _ in pc["ops"])) / 1e3
        v = {"kernels": pc["gpu"]["kernels"], "memcpy": pc["gpu"]["memcpy"], "memset": pc["gpu"]["memset"], "api_kernel_launches": pc["kernel"],
             "api_graph_launches": pc["graph"], "api_memcpy": pc["memcpy"], "api_memset": pc["memset"], "api_waits": pc["wait"],
             "api_module_loads": pc["module_load"]}
        w.writerow([a.program, n, row, seen[(row, n)], p, f"{busy:.3f}", f"{span:.3f}"] + [v[k] for k in COUNTS])
        seen[(row, n)] += 1
        rows[(row, n)].append((busy, span, v))
with open(a.rows_csv, "w", newline="") as f:
    f.write(f"# experiment: E21 cross-library pre-processing: kernel_only and the counts per call, per row and N, from {a.db}\n")
    w = csv.writer(f)
    w.writerow(["program", "n", "row", "calls", "kernel_only_mean_us", "kernel_only_min_us", "kernel_only_max_us", "span_mean_us", "span_min_us",
                "span_max_us"] + [f"{k}_{m}" for k in COUNTS for m in ("min", "max")])
    for (row, n), lst in rows.items():
        busy = [x[0] for x in lst]
        span = [x[1] for x in lst]
        w.writerow([a.program, n, row, len(lst), f"{statistics.mean(busy):.3f}", f"{min(busy):.3f}", f"{max(busy):.3f}", f"{statistics.mean(span):.3f}",
                    f"{min(span):.3f}", f"{max(span):.3f}"] + [x for k in COUNTS for x in (min(v[2][k] for v in lst), max(v[2][k] for v in lst))])
        print(f"{a.program} N {n:3d} {row:16s}: {len(lst)} calls, kernel_only mean {statistics.mean(busy):9.2f} us, span mean {statistics.mean(span):9.2f} us, "
              + ", ".join(f"{k} {min(v[2][k] for v in lst)}-{max(v[2][k] for v in lst)}" for k in COUNTS))
if a.expect:
    for r in csv.DictReader(l for l in open(a.expect) if not l.startswith("#")):
        k = (r["row"], int(r["n"]))
        if len(rows.get(k, [])) != a.timed_calls:
            problems.append(f"{k[0]} N {k[1]}: {len(rows.get(k, []))} calls in the trace, not {a.timed_calls}")
print("problems: " + ("none" if not problems else "; ".join(problems[:10])))
sys.exit(1 if problems else 0)
