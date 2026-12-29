#!/usr/bin/env python3
"""The tables of a timed step: times.csv and speedups.csv, made by scripts/repetitions_tables.py of fkl-benchmarks, which is not changed.

  python3 tables.py <record> <starts> <name of the GPU> <fkl-benchmarks>

<record> has the folders run1 to run<starts>, one for each start, and in each of them a folder for each program, with its exit_code.txt and its files *_repetitions.csv (monitor.txt and check.txt, where a step writes them, have to be empty). The result goes to <record>/tables:
  times.csv            for every row and point: the mean of all its repetitions, their standard deviation, the smallest, the largest, and the mean of each start
  speedups.csv         for every comparison and point: the mean of the ratios. A ratio is made of two values with the same start and the same number of the repetition
  old-and-new.csv      the same comparisons, one after the other, with the smallest and the largest of all points (the columns "old" are empty: there is no older record of this GPU)
  compared.csv         the list of these comparisons. The pipelines time their pairs in turn, so their files name them. For the attention, every row is compared with each row of FKL that does the same work
  gated.csv            only the attention: every row and point that had the pause before its calls (the gate, see run.sh) in at least one start, or where a program says that the pause did not work. A row whose CPU needs
                       about half of the call can have it in some starts and not in others: then its repetitions are of both kinds
  against-rtx4090.csv  only the pipelines: the same ratio of the official RTX 4090 run beside it
A program counts only if all its starts ended well and have the same rows with 20 repetitions each. Another one is left out completely, a line says why, and the script ends with 1. The other programs keep their
tables. In the attention a program has rows of more than one library, so there only the row and point goes out that had a wrong output (outputs.py) or not its 20 repetitions in any start. It is out of all tables,
a line names it, and the script ends with 1. The script of fkl-benchmarks reads folders results/<gpu>/...: so the files are copied into such a folder for its run, and the copy is removed. It prints its own problems and then writes nothing."""
import collections
import csv
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I leaves this folder out
import outputs

record, starts, gpu, benchmarks = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
REPETITIONS, out = 20, os.path.join(record, "tables")
gpu = re.sub(r"nvidia|geforce|[^a-z0-9]", "", gpu.lower()) or "gpu"   # NVIDIA GeForce RTX 5050: rtx5050


def table(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(x for x in f if not x.startswith("#")))


def read(path):
    return open(path, encoding="utf-8").read().strip() if os.path.exists(path) else None


def files_of(folder):
    return sorted(os.path.relpath(os.path.join(d, f), folder) for d, _, names in os.walk(folder) for f in names if f.endswith("_repetitions.csv"))


def outputs_of(folder):   # the rows and points of the attention in this start: {those with a wrong output}, {those with a right one}. A row that fails with the check input is wrong at every point, and
    # so are its rows with another plan: *_alt and *_autotune have no check input of their own
    mine = [(x["variant"], f"d{x['d']}_c{int(x['causal'] in ('1', 'True'))}_s{x['seq']}", *outputs.judge(x)[:2]) for x in outputs.rows(folder) if "mean_abs_err" in x]
    always = {row for row, _, bad, what in mine if bad and what == "check input"}
    wrong = {(row, point) for row, point, bad, _ in mine if bad or re.sub("_(alt|autotune)$", "", row) in always}
    return wrong, {(row, point) for row, point, _, what in mine if what == "timed"} - wrong


def program(name):
    """The files of a program, below the folder of a start, and its rows: {(experiment, version): points}. A ValueError says why it does not count. left[name]: its rows and points that are not in the tables, and why."""
    seen, out = [], collections.defaultdict(lambda: collections.defaultdict(list))   # out[row][point]: the reasons
    for r in range(1, starts + 1):
        folder = os.path.join(record, f"run{r}", name)
        code = read(os.path.join(folder, "exit_code.txt"))
        if code != "0":
            raise ValueError(f"run{r} " + ("is missing" if code is None else outputs.failure(folder)))
        if read(os.path.join(folder, "monitor.txt")):
            raise ValueError(f"run{r} does not count: another program ran beside it")
        if read(os.path.join(folder, "check.txt")):
            raise ValueError(f"run{r} did not pass its checks (check.txt)")
        files, count = files_of(folder), collections.Counter()
        for f in files:
            if "# INCOMPLETE" in read(os.path.join(folder, f)):
                raise ValueError(f"run{r}: {f} is not complete")
            for x in table(os.path.join(folder, f)):
                count[x["experiment"], x["point"], x["pair"], x["version"]] += 1
        try:
            wrong, right = outputs_of(folder)
        except Exception as e:   # whatever it is: without a check there is no table
            raise ValueError(f"run{r}: its outputs could not be checked ({type(e).__name__}: {e})")
        for row, point in sorted(wrong):
            out[row][point].append(f"wrong output in run{r}")
        for row, point in sorted({(k[3], k[1]) for k in count if k[0] == "attention"} - wrong - right):
            out[row][point].append(f"output not checked in run{r}")
        for key, n in count.items():
            if n != REPETITIONS and key[0] == "attention":
                out[key[3]][key[1]].append(f"{n} repetitions in run{r}, not {REPETITIONS}")
            elif n != REPETITIONS:
                raise ValueError(f"run{r} has {n} repetitions of {key[3]} at point {key[1]}, not {REPETITIONS}")
        seen.append((files, set(count)))
    everywhere = set.intersection(*(x[1] for x in seen))
    for r, (_, mine) in enumerate(seen, 1):
        for experiment, point, _, row in sorted(set.union(*(x[1] for x in seen)) - mine):
            if experiment == "attention":
                out[row][point].append(f"no time in run{r}")
    left[name] = {(row, point): why for row, points in out.items() for point, why in points.items()}
    seen = [(files, {k for k in mine if k[0] != "attention" or (k in everywhere and (k[3], k[1]) not in left[name])}) for files, mine in seen]
    for r, x in enumerate(seen, 1):
        if x != seen[0]:
            other = sorted(x[1] ^ seen[0][1]) or sorted(set(x[0]) ^ set(seen[0][0]))
            raise ValueError(f"run1 and run{r} do not have the same rows: {other[0]}")
    rows = collections.defaultdict(set)
    for experiment, point, _, version in seen[0][1]:
        rows[experiment, version].add(point)
    return seen[0][0], rows


def work(row):   # what a row of the attention computes, from its name. A row that converts K and V and then runs the attention in bf16 does the work of the FP8 cache
    for name, parts in (("the affine step", ("epilogue",)), ("K and V in fp8, products in bf16", ("dequant", "fp8kv")), ("K and V in int8, products in bf16", ("int8kv",)), ("Q, K and V in fp8", ("fp8",)),
                        ("products in fp16", ("fp16",))):
        if any(p in row for p in parts):
            return name
    return "Q, K and V in bf16"


def on_top(a, b):   # two rows of FKL: is it a / b? The variant is on top: the longer name (same length: the first one of the alphabet). But a row over the same row with _scalar, as in b4-day-tuning.md
    if a.replace("_scalar", "") == b.replace("_scalar", ""):
        return "_scalar" in b
    return (len(a), b) > (len(b), a)


def comparisons(rows):   # one line of the list for two rows of the same work: a / b, b is a row of FKL. Points: all where both are
    own = sorted((v for v in rows if v.startswith(("fkl_", "mma_"))), key=lambda v: (len(v), v))
    for b in own:
        for a in sorted(rows):
            points = sorted(rows[a] & rows[b], key=lambda p: [int(x) for x in re.findall(r"\d+", p)])
            if a != b and work(a) == work(b) and points and (a not in own or on_top(a, b)):
                yield [f"{work(a)}: {a} over {b}", "ratio", gpu, "attention", " ".join(points), a, b, "", "", ""]


def gated():   # how many rows and points had the pause. The fields are at the end of a row in the CSV of a program; an older program does not have them
    seen, known = collections.defaultdict(list), False
    for name in take:
        for r in range(1, starts + 1):
            for path in sorted(glob.glob(os.path.join(record, f"run{r}", name, "e16_*.csv"))):
                for x in () if path.endswith("_repetitions.csv") else table(path):
                    known |= x.get("start_us_per_call") is not None
                    if x.get("start_us_per_call") and float(x["time_ms_median"] or 0) and (x["variant"], f"d{x['d']}_c{int(x['causal'] in ('1', 'True'))}_s{x['seq']}") not in left[name]:
                        seen[name, x["variant"], int(x["d"]), int(x["causal"] in ("1", "True")), int(x["seq"])].append(x)
    if not known:
        return ""
    lines = []
    for (name, row, d, causal, seq), mine in sorted(seen.items()):
        had, failed = sum(float(x["gate_ms"] or 0) > 0 for x in mine), sum("NO GATE" in x["note"] for x in mine)
        if had or failed:
            start, call = [float(x["start_us_per_call"]) for x in mine], [1000 * float(x["time_ms_median"]) for x in mine]
            share = [a / b for a, b in zip(start, call)]
            lines.append([name, row, f"d{d}_c{causal}_s{seq}", had, failed, len(mine), f"{sum(start) / len(start):.3f}", f"{sum(call) / len(call):.3f}", f"{min(share):.3f}", f"{max(share):.3f}", f"{max(float(x['gate_ms'] or 0) for x in mine):g}",
                          sum(int(float(x["blocks_repeated"] or 0)) for x in mine)])
    with open(os.path.join(out, "gated.csv"), "w", newline="") as f:
        if not lines:
            f.write("# no row had the pause in any start\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow("program,row,point,starts_with_pause,starts_where_the_pause_did_not_work,starts,start_us_mean,call_us_mean,smallest_start_over_call,largest_start_over_call,longest_pause_ms,blocks_repeated".split(","))
        w.writerows(lines)
    part = sum(0 < x[3] < x[5] for x in lines)
    return f"  the pause: {len(lines)} rows and points in gated.csv" + (f", {part} of them with it in some starts and not in others" if part else "") if lines else "  the pause: no row had it"


def against_rtx4090():
    path = os.path.join(benchmarks, "results/rtx4090/repetitions-100/analysis/tables/speedups.csv")
    if not os.path.exists(path):
        return
    old = {(x["experiment"], x["point"], x["a"], x["b"]): x["mean_of_a_over_b"] for x in table(path)}
    new = [x for x in table(os.path.join(out, "speedups.csv")) if x["experiment"] != "attention"]
    if new:
        with open(os.path.join(out, "against-rtx4090.csv"), "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["experiment", "point", "a", "b", f"mean_of_a_over_b_{gpu}", "mean_of_a_over_b_rtx4090"])
            w.writerows([x["experiment"], x["point"], x["a"], x["b"], x["mean_of_a_over_b"], old.get((x["experiment"], x["point"], x["a"], x["b"]), "")] for x in new)


names = sorted({x.name for r in range(1, starts + 1) if os.path.isdir(os.path.join(record, f"run{r}")) for x in os.scandir(os.path.join(record, f"run{r}")) if x.is_dir()})
bad, take, rows, left = 0, {}, collections.defaultdict(set), {}


def without(name, path, to):   # a copy of a file with repetitions, without the rows and points that are not in the tables. No copy of a file that has none left
    if not left[name]:
        shutil.copyfile(path, to)
        return
    keep, head, count = [], None, 0
    for line in open(path, encoding="utf-8").read().splitlines():
        cells = [] if line.startswith("#") else next(csv.reader([line]), [])
        head = head or cells
        x = dict(zip(head, cells))
        if (x.get("version"), x.get("point")) not in left[name] or x["experiment"] != "attention":
            keep.append(line)
            count += bool(cells)
    if count > 1:
        with open(to, "w", encoding="utf-8") as f:
            f.write("\n".join(keep) + "\n")


for name in names:
    try:
        files, mine = program(name)
    except (ValueError, KeyError, csv.Error) as problem:
        print(f"  no tables for {name}: {problem}")
        bad = 1
        continue
    if left[name]:
        bad = 1
        by_row = collections.defaultdict(list)
        for (row, point), why in sorted(left[name].items()):
            by_row[row].append((point, why))
        for row, points in by_row.items():
            print(f"  NOT IN THE TABLES: {row} at {len(points)} point{'s' * (len(points) > 1)} ({', '.join(p for p, _ in points[:3])}{', ...' * (len(points) > 3)}): " + ", ".join(points[0][1][:5]))
    if not files or not mine:
        print(f"  {name} has no timed row" + (" left" if files else ""))
        continue
    take[name] = files
    for (experiment, version), points in mine.items():
        if experiment == "attention":
            rows[version] |= points
if not take:
    print(f"  no tables: the record has no program with {starts} complete starts")
    sys.exit(1)
if os.path.exists(out):
    shutil.rmtree(out)
os.mkdir(out)
with open(os.path.join(out, "compared.csv"), "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("label,what,gpu,experiment,points,a,b,old_record,old_a,old_b".split(","))
    w.writerows(comparisons(rows))
with tempfile.TemporaryDirectory() as t:
    copy = os.path.join(t, "results", gpu, "record")
    for name, files in take.items():
        for r in range(1, starts + 1):
            for f in files:
                to = os.path.join(copy, f"run{r}", name, f)
                os.makedirs(os.path.dirname(to), exist_ok=True)
                without(name, os.path.join(record, f"run{r}", name, f), to)
    said = subprocess.run([sys.executable, "-I", "-B", os.path.join(benchmarks, "scripts/repetitions_tables.py"), "--out", out, "--list", os.path.join(out, "compared.csv"), "--starts", str(starts), copy],
                          capture_output=True, text=True)
with open(os.path.join(out, "log.txt"), "w") as f:
    f.write((said.stdout + said.stderr).replace(t, ""))
if said.returncode:
    print("  no tables: " + " ".join(said.stderr.replace(t, "").split())[:400] + " (tables/log.txt)")
    sys.exit(1)
against_rtx4090()
pause = gated()
count = lambda name: len(table(os.path.join(out, name)))
print(f"  tables: {count('times.csv')} rows in times.csv, {count('speedups.csv')} in speedups.csv, from {', '.join(take)}: {starts} starts with {REPETITIONS} repetitions"
      + ("" if starts == 5 else ". A TRIAL: the paper's numbers need 5 starts"))
if pause:
    print(pause)
sys.exit(bad)
