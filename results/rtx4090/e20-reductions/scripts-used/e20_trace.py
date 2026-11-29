#!/usr/bin/env python3
"""WIN-4090: the GPU operations of every call of E20, and whether the spin covers the host's enqueue of every kernel_only call, from the nsys
trace of the window's nsys run (exported to SQLite; CPU only, the database is opened read-only). The method of the E19 crop sweep record
(results/rtx4090/e19-crop-sweep/scripts-used/spin_coverage.py), for E20's NVTX ranges "whole_call:<row>:<N>" and "kernel_only:<row>:<N>".

  e20_trace.py <e20-reductions.sqlite> --csv e20-trace.csv --out e20-trace.txt

A GPU operation belongs to the range in which the host call that launched it STARTED (kernels, memory copies and memory sets, joined to the
CUDA runtime or driver API call by correlation id). The range names are read from NVTX_EVENTS (text, or textId in StringIds); Thrust's own
ranges (CUB's, domain CCCL) are not ranges of the program and are not used.
  whole_call:<row>:<N>   fklb::timeIt: one warm-up call and ITERATIONS (100) calls in the range, so per call = the range's count / 101 for the
                         kernels, memory copies and memory sets; the host API calls that allocate (cudaMalloc*), free (cudaFree*) or wait
                         (cudaStreamSynchronize, cudaDeviceSynchronize) are counted from the range's first cudaEventRecord, so per timed call
                         = count / 100 (the warm-up and the harness's wait after it are left out); the harness's cudaEventSynchronize apart.
  kernel_only:<row>:<N>  fklb::timePreparedLaunch: one warm-up call without a spin, then 100 times gpuSpin + call. The calls are the operations
                         launched after each gpuSpin, up to the next one (the warm-up comes before the first spin and is not a call). A call is
                         covered when the host's launch API call of its LAST GPU operation returned before the spin ended on the GPU; the
                         margin is spin end - that return. Also the GPU gaps: spin end -> first operation, and between consecutive operations.
Output: one CSV row per range, and a text report with every range and the totals. Exit 1 if a range of the program is missing for a row and N
of the timing CSV given with --timing (optional), if a range holds no GPU operation, if a whole_call count is not a multiple of 101, if a
kernel_only range does not hold 100 calls behind a spin or its calls differ in their numbers of GPU operations, or if the export reports
dropped records (DIAGNOSTIC_EVENT).
"""
import argparse
import bisect
import collections
import csv
import re
import sqlite3
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--timing", help="the run's e20_reductions.csv: every (row, N, interval) of it must have its range in the trace")
ap.add_argument("--calls", type=int, default=101, help="calls in a whole_call range (the warm-up and the 100 timed calls)")
ap.add_argument("--crops", type=int, help="self-test on an E19 trace, whose ranges have no \":<N>\": N of the whole trace")
a = ap.parse_args()
c = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True).cursor()
tables = {r[0] for r in c.execute("select name from sqlite_master where type = 'table'")}
names = dict(c.execute("select id, value from StringIds"))
RANGE = re.compile(r"^(whole_call|kernel_only):([a-z_]+)(?::(\d+))?$")
ranges = []
for text, tid, s, e in c.execute("select text, textId, start, end from NVTX_EVENTS where start is not null and end is not null order by start"):
    t = text if text is not None else names.get(tid)
    m = RANGE.match(t or "")
    if m and (m.group(3) is not None or a.crops is not None):
        ranges.append((m.group(1), m.group(2), int(m.group(3)) if m.group(3) is not None else a.crops, s, e))
api = {}   # correlation id -> (api name, start, end)
for tab in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
    if tab in tables:
        for corr, nid, s, e in c.execute(f"select correlationId, nameId, start, end from {tab}"):
            api[corr] = (names.get(nid, "?"), s, e)
ops = []   # (gpu start, gpu end, kind, name, correlation id)
for s, e, nid, corr in c.execute("select start, end, shortName, correlationId from CUPTI_ACTIVITY_KIND_KERNEL"):
    ops.append((s, e, "kernel", names.get(nid, "?"), corr))
if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
    for s, e, corr, kind in c.execute("select start, end, correlationId, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY"):
        ops.append((s, e, "memcpy", f"copyKind {kind}", corr))
if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
    for s, e, corr in c.execute("select start, end, correlationId from CUPTI_ACTIVITY_KIND_MEMSET"):
        ops.append((s, e, "memset", "memset", corr))
ops.sort()
# dropped or lost records, as the export reports them
if "DIAGNOSTIC_EVENT" in tables:
    cols = [r[1] for r in c.execute("pragma table_info(DIAGNOSTIC_EVENT)")]
    tcol = "text" if "text" in cols else None
    if tcol:
        for (txt,) in c.execute(f"select {tcol} from DIAGNOSTIC_EVENT"):
            if txt and re.search(r"drop|lost|overflow|discard", txt, re.I):
                diag_problem = f"the export's DIAGNOSTIC_EVENT reports: {txt[:200]}"
                break
        else:
            diag_problem = None
    else:
        diag_problem = None
else:
    diag_problem = None
apis = sorted(api.values(), key=lambda x: x[1])
API_STARTS = [x[1] for x in apis]
# the GPU operations ordered by the start of the host call that launched them (those without a host call are left out), for bisect
BY_HOST = sorted((api[o[4]][1], o) for o in ops if o[4] in api)
HOST_STARTS = [h for h, o in BY_HOST]
ALLOC, FREE, WAIT = re.compile(r"^cu(da)?Mem?Alloc|^cudaMalloc"), re.compile(r"^cu(da)?(Mem)?Free"), re.compile(r"^cu(da)?(Stream|Device|Ctx)Synchronize")
EVENTSYNC = re.compile(r"^cu(da)?EventSynchronize")


def in_range(rs, re_):
    """the GPU operations whose host call started inside [rs, re_], in GPU order"""
    i, j = bisect.bisect_left(HOST_STARTS, rs), bisect.bisect_right(HOST_STARTS, re_)
    return sorted(o for h, o in BY_HOST[i:j])


def api_in_range(rs, re_):
    i, j = bisect.bisect_left(API_STARTS, rs), bisect.bisect_right(API_STARTS, re_)
    return collections.Counter(n.split("_v")[0] for n, s, e in apis[i:j])


rows, lines, problems = [], [], ([diag_problem] if diag_problem else [])
us = lambda ns: ns / 1000.0
for interval, row, n, rs, re_ in ranges:
    oo = in_range(rs, re_)
    if not oo:
        problems.append(f"{interval}:{row}:{n}: no GPU operation in the range")
    # the GPU operations of the calls (kernel_only: without its gpuSpin kernels)
    kinds = collections.Counter(o[2] for o in oo if not (o[2] == "kernel" and o[3] == "gpuSpin"))
    # the host calls of the timed calls only: from the range's first cudaEventRecord (the warm-up call and the harness's wait after it come
    # before it), so their counts are per one of the 100 timed calls
    i, j = bisect.bisect_left(API_STARTS, rs), bisect.bisect_right(API_STARTS, re_)
    t_ev = next((st for nm, st, en in apis[i:j] if nm.startswith("cudaEventRecord")), None)
    calls = collections.Counter()
    for nm, st, en in apis[i:j]:
        nm = nm.split("_v")[0]
        if EVENTSYNC.search(nm): calls["eventsync"] += 1
        if t_ev is None or st < t_ev:
            continue
        if ALLOC.search(nm): calls["alloc"] += 1
        if FREE.search(nm): calls["free"] += 1
        if WAIT.search(nm): calls["wait"] += 1
    if t_ev is None:
        problems.append(f"{interval}:{row}:{n}: no cudaEventRecord in the range")
    rec = dict(interval=interval, row=row, crops=n, range_ms=round(us(re_ - rs) / 1000.0, 3), kernels=kinds["kernel"], memcpys=kinds["memcpy"],
               memsets=kinds["memset"], allocs=calls["alloc"], frees=calls["free"], waits=calls["wait"], event_syncs=calls["eventsync"])
    timed = int(a.calls) - 1   # the timed calls (the warm-up excluded)
    for k in ("allocs", "frees", "waits"):
        rec[k + "_per_call"] = round(rec[k] / timed, 3)
    if interval == "whole_call":
        for k in ("kernels", "memcpys", "memsets"):
            rec[k + "_per_call"] = round(rec[k] / a.calls, 3)
            if rec[k] % a.calls:
                problems.append(f"{interval}:{row}:{n}: {rec[k]} {k}, not a multiple of the {a.calls} calls")
        top = collections.Counter(o[3] for o in oo if o[2] == "kernel").most_common(4)
        lines.append(f"{interval}:{row}:{n}: {rec['kernels']} kernels, {rec['memcpys']} copies, {rec['memsets']} sets in the range; per call (/{a.calls}) "
                     f"{rec['kernels_per_call']} kernels, {rec['memcpys_per_call']} copies, {rec['memsets_per_call']} sets; per timed call (/{timed}) host "
                     f"allocations {rec['allocs_per_call']}, frees {rec['frees_per_call']}, stream/device waits {rec['waits_per_call']} (event waits of "
                     f"the timing harness: {rec['event_syncs']} in the range); kernels {top}")
    else:
        cl, cur = [], None
        for o in oo:
            if o[2] == "kernel" and o[3] == "gpuSpin":
                if cur is not None:
                    cl.append(cur)
                cur = {"spinEnd": o[1], "ops": []}
            elif cur is not None:
                cur["ops"].append(o)
        if cur is not None:
            cl.append(cur)
        covered, margins, first, inner, per = 0, [], [], [], []
        for call in cl:
            oc = call["ops"]
            per.append(len(oc))
            if not oc:
                continue
            last = max(api[o[4]][2] for o in oc)
            margins.append(call["spinEnd"] - last)
            covered += last <= call["spinEnd"]
            first.append(oc[0][0] - call["spinEnd"])
            inner += [oc[j + 1][0] - oc[j][1] for j in range(len(oc) - 1)]
        rec.update(calls_behind_spin=len(cl), ops_per_call=" ".join(str(x) for x in sorted(set(per))), covered=covered,
                   margin_min_us=round(us(min(margins)), 1) if margins else "", margin_median_us=round(us(statistics.median(margins)), 1) if margins else "",
                   first_gap_max_us=round(us(max(first)), 2) if first else "", inner_gap_max_us=round(us(max(inner)), 2) if inner else "")
        if len(cl) != timed:
            problems.append(f"{interval}:{row}:{n}: {len(cl)} calls behind a spin, not {timed}")
        if len(set(per)) > 1:
            problems.append(f"{interval}:{row}:{n}: the calls have different numbers of GPU operations {sorted(set(per))}")
        lines.append(f"{interval}:{row}:{n}: {len(cl)} calls behind a spin; GPU operations per call {sorted(set(per))}; covered {covered} of {len(cl)}; "
                     f"margin (spin end - return of the last launch) min {rec['margin_min_us']} us, median {rec['margin_median_us']} us; "
                     f"gap spin end -> first operation max {rec['first_gap_max_us']} us; between operations max {rec['inner_gap_max_us'] or '-'} us")
    rows.append(rec)
if a.timing:
    want = set()
    for r in csv.DictReader(l for l in open(a.timing) if not l.startswith("#")):
        want.add((r["interval"], r["version"], int(r["crops"])))
    have = {(r["interval"], r["row"], r["crops"]) for r in rows}
    for w in sorted(want - have):
        problems.append(f"{w[0]}:{w[1]}:{w[2]}: in the timing CSV, no range in the trace")
    for h in sorted(have - want):
        problems.append(f"{h[0]}:{h[1]}:{h[2]}: a range in the trace, not in the timing CSV")
fields = ["interval", "row", "crops", "range_ms", "kernels", "memcpys", "memsets", "allocs", "frees", "waits", "event_syncs", "kernels_per_call", "memcpys_per_call",
          "memsets_per_call", "allocs_per_call", "frees_per_call", "waits_per_call", "calls_behind_spin", "ops_per_call", "covered", "margin_min_us",
          "margin_median_us", "first_gap_max_us", "inner_gap_max_us"]
with open(a.csv, "w", newline="") as f:
    w = csv.DictWriter(f, fields); w.writeheader()
    for r in sorted(rows, key=lambda r: (r["crops"], r["row"], r["interval"])):
        w.writerow({k: r.get(k, "") for k in fields})
ko = [r for r in rows if r["interval"] == "kernel_only"]
head = [f"trace {a.db}: {len(ranges)} ranges of the program ({sum(1 for r in rows if r['interval'] == 'whole_call')} whole_call, {len(ko)} kernel_only); "
        f"{len(ops)} GPU operations; {len(api)} API calls",
        f"kernel_only calls covered by the spin: {sum(r['covered'] for r in ko)} of {sum(r['calls_behind_spin'] for r in ko)}"]
for row in sorted({r["row"] for r in ko}):
    rr = [r for r in ko if r["row"] == row]
    nc = [r["crops"] for r in rr if r["covered"] < r["calls_behind_spin"]]
    head.append(f"  {row}: covered {sum(r['covered'] for r in rr)} of {sum(r['calls_behind_spin'] for r in rr)}; N with a call not covered: {nc or 'none'}")
text = "\n".join(head + [""] + lines + ([""] + ["PROBLEM: " + p for p in problems] if problems else []))
open(a.out, "w").write(text + "\n")
print("\n".join(head + (["PROBLEM: " + p for p in problems] if problems else [])))
raise SystemExit(1 if problems else 0)
