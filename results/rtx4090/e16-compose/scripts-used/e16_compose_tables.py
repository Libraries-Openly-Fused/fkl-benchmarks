#!/usr/bin/env python3
"""E16-COMPOSE record tables (the coordinator's two required tables, 2026-12-21).

Table 1 (table1_ratios.csv), per configuration: for each FKL fused variant, the time of every composition of the same kind divided by the fused variant's time
(composition / FKL fused; above 1 = the fused variant is faster), for the whole-call time and for the kernel-only time, with the same ratios to FKL's own separate row:
  mma_epilogue_fused (separate: mma_epilogue_separate) against cudnn_epilogue, cutlass_epilogue, epilogue_flash, epilogue_flashattn;
  mma_fp8kv_fused (separate: mma_fp8kv_unfused) against cudnn_fp8dequant, cutlass_fp8dequant, fp8dequant_flash, fp8dequant_compiled_flash, fp8dequant_flashattn,
  fp8dequant_compiled_flashattn.
Table 2 (table2_steps.csv), per configuration and separate form: the separate step's kernel time per call, the attention kernel's time in the same calls, the kernel-only
time of the call, and the step's share of the kernel-only call and of the whole call.

Whole-call time: the median over the timed runs (--timed CSVs, one per run and program) of each run's time_ms_median (E16's per-call time of its blocks).
Kernel-only time: from the nsys runs (--nsys CSV SQLITE: the CSV the program wrote in that nsys run and the nsys export of the same run). In each row the timed calls are
E16's blocks: the calls between the row's t_start_ms and t_end_ms in that run's CSV (the warm-up and the single calls are excluded). They are found from the host side
of the trace: E16's timing calls cudaEventRecord before and after every block, every single call and every warm-up group (CUPTI_ACTIVITY_KIND_RUNTIME; the trace's
CUDA_EVENT table has no timestamps without nsys's event trace), and every kernel is placed at the host time of the API call that launched it (joined by correlationId).
The kernel-containing intervals between consecutive cudaEventRecord calls near [t_start_ms, t_end_ms] are matched against E16's sequence "first call (k kernels),
`blocks` blocks of calls_per_block x k kernels, first single call (k kernels)", k = the row's kernels column; exactly one match is required, and its cudaEventRecord calls
must lie inside [t_start_ms - 1 ms, t_end_ms + 2 ms] (t_end_ms + 1 for the floor to whole ms, + 1 ms margin).
Each call is k consecutive kernels. The separate step's kernels are identified by name (STEPS: the row's pattern and its number of step kernels per call); every other
kernel of the call is the attention part (its time = the sum of those kernels: FKL's split-KV path, for example, is two kernels). In every call the number of step kernels
must be the row's number and the attention part must have k - that number >= 1 kernels (k = the kernels column of the row's own CSV line in the nsys run; where that is 0
- the Python script counts kernels with the PyTorch profiler, which gets no CUPTI data under nsys - k is the row's kernels column in the timed runs, which must agree with
each other and, where the nsys run's own value is not 0, with it); the number of calls that pass
must equal blocks x calls_per_block, or the row FAILS (and the script exits 1). The trace times are ns since the nsys session start; epoch ns = TARGET_INFO_SESSION_START_TIME.utcEpochNs + trace ns
(written to notes.txt per trace). Per row: the median over its calls of the step kernels' summed duration, of the attention part's summed duration and of the call's
summed kernel durations.
Usage: e16_compose_tables.py --timed CSV... --nsys CSV SQLITE [--nsys CSV SQLITE ...] --out DIR"""
import argparse
import csv
import os
import re
import sqlite3
import statistics
import sys

# the separate step's kernels per row: (name pattern, step kernels per call); the fused rows have none
STEPS = {
    "mma_epilogue_separate": (r"affineBf16\(", 1), "mma_fp8kv_unfused": (r"dequantKV<\(int\)\d+, \(bool\)1>", 1),
    "cudnn_epilogue": (r"^graph_", 1), "cudnn_fp8dequant": (r"^cudnn_generated_pointwise", 1),
    "cutlass_epilogue": (r"affineBf16x8\(", 1), "cutlass_fp8dequant": (r"dequantKVe4m3x16<", 1),
    "epilogue_flash": (r"addcmul_cuda_kernel", 1), "epilogue_flashattn": (r"addcmul_cuda_kernel", 1),
    "fp8dequant_flash": (r"direct_copy_kernel_cuda|MulFunctor", 4), "fp8dequant_flashattn": (r"direct_copy_kernel_cuda|MulFunctor", 4),
    "fp8dequant_compiled_flash": (r"^triton_poi_fused", 2), "fp8dequant_compiled_flashattn": (r"^triton_poi_fused", 2),
    "mma_epilogue_fused": (None, 0), "mma_fp8kv_fused": (None, 0),
}
KINDS = {
    "epilogue": ("mma_epilogue_fused", "mma_epilogue_separate", ["cudnn_epilogue", "cutlass_epilogue", "epilogue_flash", "epilogue_flashattn"]),
    "fp8": ("mma_fp8kv_fused", "mma_fp8kv_unfused", ["cudnn_fp8dequant", "cutlass_fp8dequant", "fp8dequant_flash", "fp8dequant_compiled_flash", "fp8dequant_flashattn",
                                                     "fp8dequant_compiled_flashattn"]),
}
WANTED = {v for fused, sep, comps in KINDS.values() for v in [fused, sep] + comps}
STEP_ROWS = [sep for _, sep, _ in KINDS.values()] + [c for _, _, comps in KINDS.values() for c in comps]


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader([line for line in f if not line.startswith("#")]))


def key(r):
    return (int(r["d"]), int(r["seq"]), int(r["bh"]), int(r["causal"]))


def whole_call(paths, failures):
    runs, kernels = {}, {}
    for p in paths:
        for r in read_csv(p):
            if r["variant"] in WANTED and r["blocks"] not in ("", "0"):
                runs.setdefault((key(r), r["variant"]), []).append(float(r["time_ms_median"]))
                kernels.setdefault((key(r), r["variant"]), set()).add(int(r["kernels"]))
    for k, v in kernels.items():
        if len(v) != 1:
            failures.append(f"timed runs disagree on the kernels of {k}: {sorted(v)}")
    return {k: (statistics.median(v), len(v)) for k, v in runs.items()}, {k: min(v) for k, v in kernels.items()}


def kernel_only(csv_path, db_path, timed_kernels, notes, failures):
    con = sqlite3.connect(db_path)
    epoch, utc = con.execute("SELECT utcEpochNs, utcTime FROM TARGET_INFO_SESSION_START_TIME").fetchone()
    notes.append(f"{db_path}: session start utcEpochNs {epoch} ({utc} UTC); epoch ns = {epoch} + trace ns; trace ns = t_ms x 1e6 - {epoch}")
    # every kernel at the host time of its launch call: (launch call start, kernel start, kernel end, kernel name)
    launches = con.execute("SELECT r.start, k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId = k.correlationId "
                           "JOIN StringIds s ON s.id = k.demangledName ORDER BY r.start").fetchall()
    n_kernels = con.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    if len(launches) != n_kernels:
        failures.append(f"{db_path}: {n_kernels} kernels but {len(launches)} joined to a launch call")
    events = [t for (t,) in con.execute("SELECT r.start FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId WHERE s.value LIKE 'cudaEventRecord%' ORDER BY r.start")]
    notes.append(f"{db_path}: {n_kernels} kernels, {len(events)} cudaEventRecord calls")
    out = {}
    for r in read_csv(csv_path):
        v = r["variant"]
        if v not in WANTED or r["blocks"] in ("", "0"):
            continue
        blocks, reps, k = int(r["blocks"]), int(r["calls_per_block"]), int(r["kernels"])
        tk = timed_kernels.get((key(r), v))
        if k == 0:
            if tk is None:
                failures.append(f"{os.path.basename(csv_path)} {v} {key(r)}: kernels is 0 in the nsys run and the row is in no timed run")
                continue
            k = tk
        elif tk is not None and tk != k:
            failures.append(f"{os.path.basename(csv_path)} {v} {key(r)}: kernels {k} in the nsys run, {tk} in the timed runs")
            continue
        t0 = int(r["t_start_ms"]) * 1_000_000 - epoch
        t1 = (int(r["t_end_ms"]) + 1) * 1_000_000 - epoch
        lo, hi = t0 - 200_000_000, t1 + 200_000_000   # a wide neighbourhood (200 ms) in which E16's sequence is searched
        ev = [t for t in events if lo <= t <= hi]
        intervals = []   # (start event, end event, kernels) with at least one kernel
        j = 0
        ks = [(x[1], x[2], None, x[3]) for x in launches if lo <= x[0] <= hi]   # (kernel start, kernel end, -, name), in launch order
        hosts = [x[0] for x in launches if lo <= x[0] <= hi]
        for a, b in zip(ev, ev[1:]):
            inside = []
            while j < len(ks) and hosts[j] < a:
                j += 1
            m = j
            while m < len(ks) and hosts[m] < b:
                inside.append(ks[m])
                m += 1
            if inside:
                intervals.append((a, b, inside))
        counts = [len(x[2]) for x in intervals]
        matches = [i for i in range(1, len(intervals) - blocks) if counts[i - 1] == k and counts[i + blocks] == k and all(c == reps * k for c in counts[i:i + blocks])]
        label = f"{os.path.basename(csv_path)} {v} D={r['d']} S={r['seq']} causal={r['causal']}"
        if len(matches) != 1:
            failures.append(f"{label}: {len(matches)} matches of E16's sequence (k {k}, {blocks} blocks of {reps} calls)")
            continue
        sel = intervals[matches[0]:matches[0] + blocks]
        first_ev, last_ev = sel[0][0], sel[-1][1]
        if not (t0 - 1_000_000 <= first_ev and last_ev <= t1 + 1_000_000):
            failures.append(f"{label}: the matched blocks ({first_ev}..{last_ev} trace ns) lie outside [t_start - 1 ms, t_end + 2 ms] ({t0}..{t1})")
            continue
        pattern, nstep = STEPS[v]
        calls = []
        for _, _, inside in sel:
            for c in range(reps):
                call = inside[c * k:(c + 1) * k]
                step = [x for x in call if pattern and re.search(pattern, x[3])]
                att = [x for x in call if not (pattern and re.search(pattern, x[3]))]
                if len(call) != k or len(step) != nstep or len(att) != k - nstep or not att:
                    continue
                calls.append((sum(x[1] - x[0] for x in step), sum(x[1] - x[0] for x in att), sum(x[1] - x[0] for x in call),
                              tuple(sorted({x[3][:120] for x in step})), tuple(sorted({x[3][:120] for x in att}))))
        if len(calls) != blocks * reps:
            failures.append(f"{label}: {len(calls)} calls with {nstep} step kernel(s) and {k - nstep} attention kernel(s) selected, E16 timed {blocks} x {reps} = {blocks * reps}")
            continue
        out[(key(r), v)] = {"calls": len(calls), "expected": blocks * reps, "step_us": statistics.median(c[0] for c in calls) / 1000.0,
                            "attention_us": statistics.median(c[1] for c in calls) / 1000.0, "call_us": statistics.median(c[2] for c in calls) / 1000.0,
                            "step_kernels": " ; ".join(sorted({n for c in calls for n in c[3]})), "attention_kernels": k - nstep,
                            "attention_names": " ; ".join(sorted({n for c in calls for n in c[4]})), "first_event_minus_t_start_ms": (first_ev - t0) / 1e6,
                            "t_end_minus_last_event_ms": (t1 - 1_000_000 - last_ev) / 1e6}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timed", nargs="+", required=True)
    ap.add_argument("--nsys", nargs=2, action="append", required=True, metavar=("CSV", "SQLITE"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    notes, failures = [], []
    whole, timed_kernels = whole_call(a.timed, failures)
    notes.append(f"whole-call time: median of time_ms_median over the timed runs: {len(a.timed)} CSVs: " + ", ".join(a.timed))
    kern = {}
    for c, s in a.nsys:
        kern.update(kernel_only(c, s, timed_kernels, notes, failures))
    configs = sorted({k for (k, _) in list(whole) + list(kern)})
    with open(os.path.join(a.out, "table1_ratios.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["d", "seq", "bh", "causal", "kind", "composition", "composition_ms", "fused_row", "fused_ms", "composition_over_fused", "separate_row", "separate_ms",
                    "composition_over_separate", "composition_kernel_us", "fused_kernel_us", "composition_over_fused_kernel", "separate_kernel_us",
                    "composition_over_separate_kernel", "timed_runs"])
        for cfg in configs:
            for kind, (fused, sep, comps) in KINDS.items():
                for comp in comps:
                    wc, wf, ws = whole.get((cfg, comp)), whole.get((cfg, fused)), whole.get((cfg, sep))
                    kc, kf, ksep = kern.get((cfg, comp)), kern.get((cfg, fused)), kern.get((cfg, sep))
                    fmt = lambda x: "" if x is None else f"{x:.6g}"
                    ratio = lambda x, y: None if x is None or y is None else x / y
                    w.writerow([*cfg, kind, comp, fmt(wc and wc[0]), fused, fmt(wf and wf[0]), fmt(ratio(wc and wc[0], wf and wf[0])), sep, fmt(ws and ws[0]),
                                fmt(ratio(wc and wc[0], ws and ws[0])), fmt(kc and kc["call_us"]), fmt(kf and kf["call_us"]), fmt(ratio(kc and kc["call_us"], kf and kf["call_us"])),
                                fmt(ksep and ksep["call_us"]), fmt(ratio(kc and kc["call_us"], ksep and ksep["call_us"])), wc[1] if wc else 0])
    with open(os.path.join(a.out, "table2_steps.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["d", "seq", "bh", "causal", "row", "step_kernels", "attention_kernels_per_call", "calls", "expected_calls", "step_us", "attention_us", "kernel_call_us",
                    "step_share_of_kernel_call",
                    "whole_call_ms", "step_share_of_whole_call", "first_event_minus_t_start_ms", "t_end_minus_last_event_ms"])
        for cfg in configs:
            for row in STEP_ROWS:
                kr, wr = kern.get((cfg, row)), whole.get((cfg, row))
                if kr is None:
                    continue
                w.writerow([*cfg, row, kr["step_kernels"], kr["attention_kernels"], kr["calls"], kr["expected"], f"{kr['step_us']:.3f}", f"{kr['attention_us']:.3f}", f"{kr['call_us']:.3f}",
                            f"{kr['step_us'] / kr['call_us']:.4f}", "" if wr is None else f"{wr[0]:.6g}", "" if wr is None else f"{kr['step_us'] / 1000.0 / wr[0]:.4f}",
                            f"{kr['first_event_minus_t_start_ms']:.3f}", f"{kr['t_end_minus_last_event_ms']:.3f}"])
    notes.append(f"kernel-only rows: {len(kern)} passed the count check (calls = blocks x calls_per_block); FAILED: {len(failures)}")
    multi = sorted((cfg, v, r["attention_kernels"], r["attention_names"]) for (cfg, v), r in kern.items() if r["attention_kernels"] > 1)
    notes.append(f"rows whose attention part is more than one kernel: {len(multi)}")
    notes.extend(f"  D={c[0]} S={c[1]} causal={c[3]} {v}: {n} kernels ({names})" for c, v, n, names in multi)
    notes.extend(f"FAILED {x}" for x in failures)
    with open(os.path.join(a.out, "notes.txt"), "w") as f:
        f.write("\n".join(notes) + "\n")
    print("\n".join(notes))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
