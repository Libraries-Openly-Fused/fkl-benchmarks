#!/usr/bin/env python3
"""make_tables.py <repository> <starts> <new output folder>: every table of this record from the ten starts (<starts> is the output folder of attention-rocm/run_starts.sh: call/run1 to run5, gpu/run1 to run5, window).

  comparisons.csv      the list of comparisons (make_list.py)
  tables/              the three tables of scripts/repetitions_tables.py for that list. old-and-new.csv has every comparison and point: a_row is the row that was the best one of a, new = time of a / time of b
  summary.txt          per comparison the smallest and the largest ratio, at how many points FKL needs less time, and how often each other row was the best one, for both times
  rows.csv             per row and point: whole call and GPU time (means of 100), the spread of the five starts, the errors against the fp32 attention, the GPU operations per call, the note
  facts_d64_c0_s512.csv  D 64, no mask, S 512: the kernels of a call with work-groups, registers, local memory and scratch memory (from the first start with the profiler)
  table_d64_c0_s512.md   the same configuration as a table: kernels per call, registers, both times, FKL's times against them, the statements of a user (../code-counts/counts.csv)
  fp8_check_input.csv  the fp8 rows with an input where one key is far above the others
  checks.txt           what was checked over all starts
It stops if a start is missing, if a start has other rows than the others, if a timed row does not have 5 x 20 values or if a row is wrong."""
import collections
import csv
import os
import re
import statistics as st
import subprocess
import sys

STARTS, REPETITIONS = 5, 20
FACTS = re.compile(r"grid (\S+) group (\S+) VGPRs (\d+) SGPRs (\d+) LDS_B (\d+) scratch_B (\d+) ms ([\d.]+)")
repo, starts, out = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(out)


def read(path):
    with open(path) as f:
        return list(csv.DictReader((line for line in f if not line.startswith("#")), skipinitialspace=True))


def head(path):
    with open(path) as f:
        return {k: v.strip() for k, _, v in (line[2:].partition(":") for line in f if line.startswith("# "))}


def write(name, columns, rows, comment):
    with open(os.path.join(out, name), "w", newline="") as f:
        f.write(f"# {comment}\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        w.writerows(rows)


# The shared tables
listed = os.path.join(out, "comparisons.csv")
subprocess.run([sys.executable, "-I", os.path.join(here, "make_list.py"), listed], check=True)
r = subprocess.run([sys.executable, "-I", os.path.join(repo, "scripts/repetitions_tables.py"), "--list", listed, "--records", os.path.join(repo, "results"), "--out", os.path.join(out, "tables"),
                    os.path.join(starts, "call"), os.path.join(starts, "gpu")], capture_output=True, text=True)
if r.returncode:
    sys.exit(r.stdout + r.stderr)

# The rows of the ten starts
runs = {(kind, i): os.path.join(starts, kind, f"run{i}") for kind in ("call", "gpu") for i in range(1, STARTS + 1)}
data = {k: read(os.path.join(p, "e16_attention_rocm.csv")) for k, p in runs.items()}
is_check = lambda x: "check input" in x["note"]   # the fp8 rows with one key far above the others: their own table, no time
checks = {k: sorted((x["variant"], x["max_abs_err"], x["note"].split("; got ")[1].split(" to ")[0]) for x in d if is_check(x)) for k, d in data.items()}
data = {k: [x for x in d if not is_check(x)] for k, d in data.items()}
point = lambda x: f"d{x['d']}_c{x['causal']}_s{x['seq']}"
order = lambda k: ([int(x) for x in re.findall(r"\d+", k[1])], k[0])
key = lambda x: (x["variant"], point(x))
first = [key(x) for x in data["call", 1]]
problems = [f"{k}: other rows than the first start" for k, d in data.items() if sorted(map(key, d)) != sorted(first)]
problems += [f"{p}: exit {open(os.path.join(p, 'exit.txt')).read().strip()}" for p in runs.values() if open(os.path.join(p, "exit.txt")).read().strip() not in ("0", "exit 0")]
if any(c != checks["call", 1] for c in checks.values()):
    problems.append("the rows with the check input differ between the starts")
if len(set(first)) != len(first):
    problems.append("a row is there twice")
values = {}
for (kind, i), p in runs.items():
    for x in read(os.path.join(p, "e16_attention_rocm" + ("_gpu" if kind == "gpu" else "") + "_repetitions.csv")):
        values.setdefault((kind, x["version"], x["point"]), {}).setdefault(i, []).append(float(x["time_ms"]))
rows, wrong = [], []
errors, operations, notes, overlap = (collections.defaultdict(set) for _ in range(4))
for (kind, i), d in data.items():
    for x in d:
        k = key(x)
        errors[k].add((x["max_abs_err"], x["mean_abs_err"]))
        notes[k].add(x["note"])
        if kind == "gpu" and x["time_ms_median"]:
            operations[k].add(x["kernels"])
            overlap[k].add("overlap" in x["note"])
timed = {k for k in set(first) if ("call", *k) in values}
if timed != {k for k in set(first) if ("gpu", *k) in values}:
    problems.append("the two kinds of starts timed other rows")
for k in sorted(set(first), key=order):
    if k not in timed:
        rows.append([k[0], k[1], "", "", "", "", "", "", *sorted(errors[k])[0], " / ".join(sorted(notes[k]))])
        continue
    m = []
    for kind in ("call", "gpu"):
        v = values[(kind, *k)]
        if sorted(v) != list(range(1, STARTS + 1)) or any(len(t) != REPETITIONS for t in v.values()):
            problems.append(f"{kind} {k}: not {STARTS} x {REPETITIONS} values")
            continue
        each = [st.fmean(t) for t in v.values()]
        m += [st.fmean(each), (max(each) / min(each) - 1) * 100]
    if len(operations[k]) != 1:
        problems.append(f"{k}: the GPU operations per call differ between the starts: {sorted(operations[k])}")
    if len(m) == 4:
        rows.append([k[0], k[1], repr(m[0]), repr(m[2]), f"{m[2] / m[0]:.4f}", f"{m[1]:.2f}", f"{m[3]:.2f}", "/".join(sorted(operations[k])), *sorted(errors[k])[0], " / ".join(sorted(n for n in notes[k] if n))])
if problems:
    sys.exit("STOPPED:\n  " + "\n  ".join(problems))
write("rows.csv", ["row", "point", "whole_call_ms", "gpu_time_ms", "gpu_over_whole", "whole_call_starts_spread_pct", "gpu_time_starts_spread_pct", "gpu_operations_per_call", "max_abs_err", "mean_abs_err", "note"], rows,
      "means of 100 repetitions (5 starts with 20). The two times are of different starts. Errors against the fp32 attention of the same values, heads 0 and BH - 1")

# The kernels at D 64, no mask, S 512
facts = []
for x in data["gpu", 1]:
    if point(x) == "d64_c0_s512":
        found = FACTS.findall(x["kernel_facts"])
        if len(found) != int(x["kernels"]) and not (x["kernels"] == "" and not found):
            print(f"{x['variant']}: {x['kernels']} operations, {len(found)} of them kernels")
        for n, f in enumerate(found, 1):
            facts.append([x["variant"], n, *f])
write("facts_d64_c0_s512.csv", ["row", "kernel", "threads_per_dimension", "work_group", "VGPRs", "SGPRs", "LDS_bytes", "scratch_bytes", "one_call_ms"], facts,
      "D 64, no mask, S 512, BH 512: the kernels of one call in their order. VGPRs and SGPRs as the profiler reports them (what the kernel allocates per thread and per wave)")

write("fp8_check_input.csv", ["row", "output", "error"], [[v, got, e] for v, e, got in checks["call", 1]],
      "fp8 products, D 64, S 4096, no mask, one key far above 4095 equal ones: every output element should be 0.57872 (fp32 attention of the same values)")

# The table for that configuration
counts = {x["row"]: x for x in read(os.path.join(here, "..", "code-counts", "counts.csv"))}
TILE = int(counts["ck_tile"]["statements"])   # the template of a tile that CK does not ship
schedule = {x["variant"]: x["schedule"] for x in data["gpu", 1] if point(x) == "d64_c0_s512"}
mean_of = {x[0]: (float(x[2]), float(x[3])) for x in rows if x[1] == "d64_c0_s512" and x[2]}
with open(os.path.join(out, "table_d64_c0_s512.md"), "w") as f:
    f.write("| row | kernels per call | registers | whole call, ms | GPU time, ms | whole call / FKL's | GPU time / FKL's | code lines | own GPU code |\n|---|--:|--:|--:|--:|--:|--:|--:|---|\n")
    for title, names in (("attention only", ("mma_raw", "ck_fmha", "ck_fmha_alt", "flash_attn", "flash", "triton", "aiter_triton", "migraphx", "migraphx_tuned")),
                         ("with the affine step", ("mma_epilogue_fused", "mma_epilogue_separate", "ck_epilogue", "migraphx_epilogue", "migraphx_epilogue_tuned")),
                         ("K and V in fp8", ("mma_fp8kv_fused", "mma_fp8kv_separate", "ck_fp8dequant", "migraphx_fp8kv", "migraphx_fp8kv_tuned", "migraphx_fp8kv_inputfusion")),
                         ("K and V in int8", ("mma_int8kv_fused", "mma_int8kv_separate", "ck_int8dequant", "migraphx_int8kv", "migraphx_int8kv_tuned", "migraphx_int8kv_inputfusion"))):
        f.write(f"| **{title}** | | | | | | | | |\n")
        for n in names:
            if n not in mean_of:
                continue
            c = counts.get(n.removesuffix("_alt").replace("migraphx_int8kv", "migraphx_fp8kv").removesuffix("_inputfusion"))
            lines = int(c["statements"]) + (TILE if "CK's template" in schedule[n] or "ck_fmha_alt" in schedule[n] else 0) if c else ""
            kernels = [x for x in facts if x[0] == n]
            t, base = mean_of[n], mean_of[names[0]]
            f.write(f"| `{n}` | {len(kernels)} | {', '.join(x[4] for x in kernels)} | {t[0]:.3f} | {t[1]:.3f} | {t[0] / base[0]:.2f} | {t[1] / base[1]:.2f} | {lines} | {c['gpu_code'] if c else ''} |\n")

# The summary
found = collections.OrderedDict()
for x in read(os.path.join(out, "tables", "old-and-new.csv")):
    if x["what"] == "ratio" and x["point"] not in ("smallest", "largest") and not x["label"].startswith("tab:"):
        found.setdefault(x["label"], {}).setdefault(x["experiment"], []).append((float(x["new"]), x["point"], x["a_row"], x["b_row"]))
with open(os.path.join(out, "summary.txt"), "w") as f:
    f.write("time of a / time of b, the mean of the 100 ratios; above 1: b needs less time. b is FKL's row, only for the two number formats (fp16, fp8 of the bf16 time) both are FKL's\n")
    for label, kinds in found.items():
        f.write(f"\n{label}\n")
        for kind, v in kinds.items():
            f.write(f"  {'whole call' if kind == 'attention' else 'GPU time  '} {min(v)[0]:.3f} ({min(v)[1]}) to {max(v)[0]:.3f} ({max(v)[1]}); b = {v[0][3]} needs less time at {sum(q[0] > 1 for q in v)} of {len(v)}; a = " +
                    ", ".join(f"{n} {c}" for n, c in collections.Counter(q[2] for q in v).most_common()) + "\n")
            behind = [(q[1], round(q[0], 4)) for q in v if q[0] <= 1]
            if behind and len(behind) < len(v):
                f.write(f"             not above 1: {', '.join(f'{p} {t}' for p, t in behind)}\n")

# The checks
heads = [head(os.path.join(p, "e16_attention_rocm.csv")) for p in runs.values()]
ratio = sorted(float(x[4]) for x in rows if x[4])
spread = [sorted(float(x[i]) for x in rows if x[i]) for i in (5, 6)]
with open(os.path.join(out, "checks.txt"), "w") as f:
    say = lambda *a: print(*a, file=f)
    say("fkl-benchmarks:", *{h.get("repo") for h in heads}, "; FKL:", *{h.get("fkl") for h in heads}, "; HIP:", *{h.get("hip") for h in heads})
    say(f"starts: {len(runs)}, every one with the same {len(first)} rows, {len(timed)} of them timed, exit 0; values: {sum(len(t) for v in values.values() for t in v.values())}")
    say(f"rows whose errors differ between the starts: {sum(len(v) > 1 for v in errors.values())}")
    say(f"rows with overlapping GPU operations: {sum(True in v for v in overlap.values())}")
    say(f"GPU time / whole call: {ratio[0]:.4f} to {ratio[-1]:.4f}, median {st.median(ratio):.4f}; GPU time longer than the whole call: {sum(q > 1 for q in ratio)} rows, by more than 1 %: {sum(q > 1.01 for q in ratio)}")
    for name, v in zip(("whole call", "GPU time"), spread):
        say(f"largest over smallest mean of the five starts, minus 1, {name}: median {st.median(v):.2f} %, 95 % of the rows below {v[int(0.95 * len(v))]:.2f} %, largest {v[-1]:.2f} %")
    say("rows without a time:")
    for x in rows:
        if not x[2]:
            say(f"  {x[0]} {x[1]}: {x[-1]}")
print(open(os.path.join(out, "summary.txt")).read())
print(open(os.path.join(out, "checks.txt")).read())
