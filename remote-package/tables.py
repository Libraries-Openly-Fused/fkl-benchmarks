#!/usr/bin/env python3
"""The tables of a timed step: times.csv and speedups.csv, made by scripts/repetitions_tables.py of fkl-benchmarks, which is not changed.

  python3 tables.py <record> <starts> <name of the GPU> <fkl-benchmarks>                               the whole calls: attention, pipelines
  python3 tables.py <record> <starts> <name of the GPU> <fkl-benchmarks> <record of the whole calls>   the starts with the GPU time: attention/gputime

<record> has the folders run1 to run<starts>, one for each start, and in each of them a folder for each program, with its exit_code.txt and its files *_repetitions.csv (monitor.txt and check.txt, where a step writes them, have to be empty). The result goes to <record>/tables:
  times.csv            for every row and point: the mean of all its repetitions, their standard deviation, the smallest, the largest, and the mean of each start
  speedups.csv         for every comparison and point: the mean of the ratios. A ratio is made of two values with the same start and the same number of the repetition
  old-and-new.csv      the same comparisons, one after the other, with the smallest and the largest of all points (the columns "old" are empty: there is no older record of this GPU)
  compared.csv         the list of these comparisons. The pipelines time their pairs in turn, so their files name them. For the attention, every row is compared with each row of FKL that does the same work
  start-times.csv      only the attention: the same for the time that the CPU needs to start a call
  against-rtx4090.csv  only the pipelines: the same ratio of the official RTX 4090 run beside it
and in a record with GPU times (from CUPTI: the time in which at least one GPU operation of the call runs. Without overlap it is the sum of their durations):
  gpu-times.csv, gpu-speedups.csv, gpu-compared.csv   as the three above
  every-row.csv        one line for every row and point: the whole call, the GPU time and the start of a call, each the mean of all its repetitions, the GPU operations in a call, and in how many of the starts the
                       library ran another plan than in the start of the whole calls with the same number (its choice can change from one start to the next). THE PAPER TAKES ITS TIMES FROM THIS
                       TABLE, AND ITS SPEEDUPS FROM speedups.csv AND gpu-speedups.csv: nobody may divide two means of this table, because the mean of the ratios is another number
ONE CASE, ONE RUN (the attention; its cases are in the first line of every table): a case that was measured in more than one run of the step counts from the latest one, with all its rows and libraries. The earlier run
stays in the record and is not used. This holds whatever the numbers are.
A program counts only if all its starts ended well and have the same rows with 20 repetitions each. Another one is left out completely, a line says why, and the script ends with 1. The other programs keep their
tables. In the attention a program has rows of more than one library, so there only the row and point goes out that had a wrong output (outputs.py) or not its 20 repetitions in any start. It is out of all tables,
a line names it, and the script ends with 1. A wrong output in the whole calls takes the row and point out of the tables of the GPU times too (a program that only crashed there keeps them). A wrong output only with the
GPU time takes it out of the tables of <record>, every-row.csv too, and leaves those of the whole calls as they are: a line says WRONG ONLY WITH THE GPU TIME, and the coordinator decides. The script of fkl-benchmarks reads folders results/<gpu>/...: so the files are copied into such a folder for its run, and the copy is removed. It prints its own problems and then writes nothing."""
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

record, starts, gpu, benchmarks, calls = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], "".join(sys.argv[5:6])
CALL, START, GPU = "", "attention-start", "attention-gpu"   # the kinds of times. The last two have an experiment and files of their own: <program>_start_repetitions.csv, <program>_gpu_repetitions.csv
REPETITIONS, out = 20, os.path.join(record, "tables")
gpu = re.sub(r"nvidia|geforce|[^a-z0-9]", "", gpu.lower()) or "gpu"   # NVIDIA GeForce RTX 5050: rtx5050


def table(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(x for x in f if not x.startswith("#")))


def read(path):
    return open(path, encoding="utf-8").read().strip() if os.path.exists(path) else None


def files_of(folder, kind):
    ends = {START: "_start_repetitions.csv", GPU: "_gpu_repetitions.csv"}
    return sorted(os.path.relpath(os.path.join(d, f), folder) for d, _, names in os.walk(folder) for f in names if (f.endswith(ends[kind]) if kind else f.endswith("_repetitions.csv") and not f.endswith(tuple(ends.values()))))


def point_of(x):
    return f"d{x['d']}_c{int(x['causal'] in ('1', 'True'))}_s{x['seq']}"


def outputs_of(rows):   # the rows and points of the attention in these rows of a start: {those with a wrong output}, {those with a right one}. A row that fails with the check input is wrong at every point, and
    # so are its rows with another plan: *_alt and *_autotune have no check input of their own
    mine = [(x["variant"], point_of(x), *outputs.judge(x)[:2]) for x in rows if "mean_abs_err" in x]
    always = {row for row, _, bad, what in mine if bad and what == "check input"}
    wrong = {(row, point) for row, point, bad, _ in mine if bad or re.sub("_(alt|autotune)$", "", row) in always}
    return wrong, {(row, point) for row, point, _, what in mine if what == "timed"} - wrong


def wrong_in(folder):   # {program: {(row, point): the starts with a wrong output}}, also for a program that did not end well later
    found = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in sorted(glob.glob(os.path.join(folder, "run*", "*/"))) if folder else ():
        run, name = path.split(os.sep)[-3:-1]
        for key in outputs_of(outputs.read(path)[0])[0]:
            found[name][key].append(run)
    return found


def program(name, kind):
    """The files of a program with this kind of times, below the folder of a start, its rows: {(experiment, version): points}, and its rows and points that are not in the tables, and why. A ValueError says why it does not count."""
    seen, out = [], collections.defaultdict(lambda: collections.defaultdict(list))   # out[row][point]: the reasons
    for r in range(1, starts + 1):
        folder = os.path.join(record, f"run{r}", name)
        code = read(os.path.join(folder, "exit_code.txt"))
        if code != "0" or outputs.failure(folder):
            raise ValueError(f"run{r} " + ("is missing" if code is None else outputs.failure(folder)))
        if read(os.path.join(folder, "monitor.txt")):
            raise ValueError(f"run{r} does not count: another program ran beside it")
        if read(os.path.join(folder, "check.txt")):
            raise ValueError(f"run{r} did not pass its checks (check.txt)")
        files, count = files_of(folder, kind), collections.Counter()
        for f in files:
            if "# INCOMPLETE" in read(os.path.join(folder, f)):
                raise ValueError(f"run{r}: {f} is not complete")
            for x in table(os.path.join(folder, f)):
                count[x["experiment"], x["point"], x["pair"], x["version"]] += 1
        try:
            wrong, right = outputs_of(outputs.rows(folder))
        except Exception as e:   # whatever it is: without a check there is no table
            raise ValueError(f"run{r}: its outputs could not be checked ({type(e).__name__}: {e})")
        for row, point in sorted(wrong):
            out[row][point].append(f"wrong output in run{r}")
        for row, point in sorted({(k[3], k[1]) for k in count if k[0].startswith("attention")} - wrong - right):
            out[row][point].append(f"output not checked in run{r}")
        for key, n in count.items():
            if n != REPETITIONS and key[0].startswith("attention"):
                out[key[3]][key[1]].append(f"{n} repetitions in run{r}, not {REPETITIONS}")
            elif n != REPETITIONS:
                raise ValueError(f"run{r} has {n} repetitions of {key[3]} at point {key[1]}, not {REPETITIONS}")
        seen.append((files, set(count)))
    everywhere = set.intersection(*(x[1] for x in seen))
    for r, (_, mine) in enumerate(seen, 1):
        for experiment, point, _, row in sorted(set.union(*(x[1] for x in seen)) - mine):
            if experiment.startswith("attention"):
                out[row][point].append(f"no time in run{r}")
    for (row, point), runs in wrong_before.get(name, {}).items():
        if not any(why.startswith("wrong output") for why in out[row][point]):
            out[row][point].insert(0, f"wrong output in the whole calls ({', '.join(runs)})")
    left = {(row, point): why for row, points in out.items() for point, why in points.items()}
    seen = [(files, {k for k in mine if not k[0].startswith("attention") or (k in everywhere and (k[3], k[1]) not in left)}) for files, mine in seen]
    for r, x in enumerate(seen, 1):
        if x != seen[0]:
            other = sorted(x[1] ^ seen[0][1]) or sorted(set(x[0]) ^ set(seen[0][0]))
            raise ValueError(f"run1 and run{r} do not have the same rows: {other[0]}")
    rows = collections.defaultdict(set)
    for experiment, point, _, version in seen[0][1]:
        rows[experiment, version].add(point)
    return seen[0][0], rows, left


def work(row):   # what a row of the attention computes, from its name. A row that converts K and V and then runs the attention in bf16 does the work of the FP8 cache
    for name, parts in (("the affine step", ("epilogue",)), ("K and V in fp8, products in bf16", ("dequant", "fp8kv")), ("K and V in int8, products in bf16", ("int8kv",)), ("Q, K and V in fp8", ("fp8",)),
                        ("products in fp16", ("fp16",))):
        if any(p in row for p in parts):
            return name
    return "Q, K and V in bf16"


def on_top(a, b):   # two rows of FKL: is it a / b? The variant is on top: the longer name (same length: the first one of the alphabet)
    return (len(a), b) > (len(b), a)


def comparisons(rows, experiment):   # one line of the list for two rows of the same work: a / b, b is a row of FKL. Points: all where both are
    own = sorted((v for v in rows if v.startswith(("fkl_", "mma_"))), key=lambda v: (len(v), v))
    for b in own:
        for a in sorted(rows):
            points = sorted(rows[a] & rows[b], key=lambda p: [int(x) for x in re.findall(r"\d+", p)])
            if a != b and work(a) == work(b) and points and (a not in own or on_top(a, b)):
                yield [f"{work(a)}: {a} over {b}", "ratio", gpu, experiment, " ".join(points), a, b, "", "", ""]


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


def without(left, path, to):   # a copy of a file with repetitions, without the rows and points that are not in the tables. No copy of a file that has none left
    if not left:
        shutil.copyfile(path, to)
        return
    keep, head, count = [], None, 0
    for line in open(path, encoding="utf-8").read().splitlines():
        cells = [] if line.startswith("#") else next(csv.reader([line]), [])
        head = head or cells
        x = dict(zip(head, cells))
        if (x.get("version"), x.get("point")) not in left or not x["experiment"].startswith("attention"):
            keep.append(line)
            count += bool(cells)
    if count > 1:
        with open(to, "w", encoding="utf-8") as f:
            f.write("\n".join(keep) + "\n")


def make(kind, names, known={}):
    """The tables of one kind of times. known: the rows and points that a line has named before. Returns (1 if something is missing, {program: files}, {program: its rows and points that are not in the tables}, the rows)."""
    first, what = {CALL: ("", "tables"), START: ("start-", "start times"), GPU: ("gpu-", "GPU times")}[kind]
    bad, take, rows, left = 0, {}, collections.defaultdict(set), {}
    for name in names:
        try:
            files, mine, left[name] = program(name, kind)
        except (ValueError, KeyError, csv.Error) as problem:
            print(f"  no {what} for {name}: {problem}")
            bad = 1
            continue
        by_row = collections.defaultdict(list)
        for (row, point), why in sorted(left[name].items()):
            if (row, point) not in known.get(name, {}):
                by_row[row].append((point, why))
        for row, points in by_row.items():
            bad = 1
            print(f"  NOT IN THE {what.upper()}: {row} at {len(points)} point{'s' * (len(points) > 1)} ({', '.join(p for p, _ in points[:3])}{', ...' * (len(points) > 3)}): " + ", ".join(points[0][1][:5]))
        if files and mine:
            take[name] = files
        elif kind != START:
            print(f"  {name} has no timed row" + (" left" if files else ""))
        for (experiment, version), points in mine.items():
            if experiment.startswith("attention"):
                rows[version] |= points
    if kind == START and take and set(names) - set(take):
        print(f"  no start times for {', '.join(sorted(set(names) - set(take)))}: no file")
        bad = 1
    if not take:
        return bad, take, left, rows
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        copy, made = os.path.join(t, "results", gpu, "record"), os.path.join(t, "tables")
        for name, files in take.items():
            for r in range(1, starts + 1):
                for f in files:
                    to = os.path.join(copy, f"run{r}", name, f)
                    os.makedirs(os.path.dirname(to), exist_ok=True)
                    without(left[name], os.path.join(record, f"run{r}", name, f), to)
        with open(os.path.join(t, "compared.csv"), "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow("label,what,gpu,experiment,points,a,b,old_record,old_a,old_b".split(","))
            w.writerows(comparisons(rows, kind or "attention") if kind != START else [])
        said = subprocess.run([sys.executable, "-I", "-B", os.path.join(benchmarks, "scripts/repetitions_tables.py"), "--out", made, "--list", os.path.join(t, "compared.csv"), "--starts", str(starts), copy],
                              capture_output=True, text=True)
        with open(os.path.join(out, first + "log.txt"), "w") as f:
            f.write((said.stdout + said.stderr).replace(t, ""))
        if said.returncode:
            print(f"  no {what}: " + " ".join(said.stderr.replace(t, "").split())[:400] + f" (tables/{first}log.txt)")
            if kind != START:
                sys.exit(1)
            return 1, {}, left, rows
        for f in {CALL: ("times.csv", "speedups.csv", "old-and-new.csv"), START: ("times.csv",), GPU: ("times.csv", "speedups.csv")}[kind]:
            shutil.copyfile(os.path.join(made, f), os.path.join(out, first + f))
        if kind != START:
            shutil.copyfile(os.path.join(t, "compared.csv"), os.path.join(out, first + "compared.csv"))
    return bad, take, left, rows


def every_row():
    """every-row.csv. Returns 1 if a row and point has a whole call and no GPU time."""
    def means(folder, name):
        path = os.path.join(folder, "tables", name)
        return {(x["version"], x["point"]): (x["mean_ms"], x["sd_ms"]) for x in table(path) if x["experiment"].startswith("attention")} if folder and os.path.exists(path) else {}

    def plan(text):   # the column schedule without what is no other plan: times of other things than the call, and what FlashInfer's program adds in one kind of start only
        text = re.sub(r"; \d+ kernels compiled in the first call[;,] before the warm-up|(; kernel \w+)?; \d+ copies per call", "", text)
        return re.sub(r"\d+(\.\d+)?(?= (ms|us|s)\b)", "#", text)

    def starts_of(folder):   # {(row, point): {start: (its plan, its GPU operations per call)}}. Only the starts with the GPU time count the operations of every program
        seen = collections.defaultdict(dict)
        for r in range(1, starts + 1) if folder else ():
            for path in glob.glob(os.path.join(folder, f"run{r}", "*/")):
                for x in outputs.read(path)[0]:
                    if float(x["time_ms_median"] or 0):
                        seen[x["variant"], point_of(x)][r] = plan(x["schedule"]), x["kernels"]
        return seen
    whole, begin, alone, before, now = means(calls, "times.csv"), means(calls, "start-times.csv"), means(record, "gpu-times.csv"), starts_of(calls), starts_of(record)
    lines, plans, none, only, longer = [], [], [], [], []
    for row, point in sorted({*whole, *alone} - only_with_gpu_time, key=lambda k: (k[0], [int(x) for x in re.findall(r"\d+", k[1])])):
        a, b, key = whole.get((row, point), ("", "")), alone.get((row, point), ("", "")), (row, point)
        other = sum(before[key][r][0] != now[key][r][0] for r in before[key] if r in now[key])
        plans += [row] * bool(other)
        none += [row] * (not b[0])
        only += [row] * (not a[0])
        if a[0] and b[0] and float(b[0]) > 1.01 * float(a[0]):
            longer.append((float(b[0]) / float(a[0]) - 1, row, point))
        d, causal, s = re.findall(r"\d+", point)
        lines.append([row, point, d, causal, s, *a, *b, *begin.get(key, ("", "")), "/".join(sorted({x[1] for x in now[key].values()})), other if before[key] and now[key] else ""])
    with open(os.path.join(out, "every-row.csv"), "w", newline="") as f:
        f.write(f"# times in ms, each one the mean of {starts * REPETITIONS} repetitions ({starts} starts with {REPETITIONS}), with their standard deviation. gpu_time: the time in which at least one GPU operation of the call runs, from CUPTI, in starts of their own. DO NOT DIVIDE TWO TIMES OF THIS TABLE: the speedups are in speedups.csv (whole calls) and gpu-speedups.csv, each one the mean of {starts * REPETITIONS} ratios\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow("row,point,d,causal,s,whole_call_ms,whole_call_sd_ms,gpu_time_ms,gpu_time_sd_ms,start_of_a_call_ms,start_of_a_call_sd_ms,gpu_operations_per_call,starts_with_another_plan".split(","))
        w.writerows(lines)
    named = lambda rows: ", ".join(f"{v} ({n})" for v, n in collections.Counter(rows).items())
    print(f"  every-row.csv: {len(lines)} rows and points" + ("" if whole else ", WITHOUT WHOLE CALLS: there is no record of them"))
    if none:
        print(f"  NO GPU TIME IN THE TABLE for these rows, with the number of points: {named(none)}. Ask the coordinator")
    if only and whole:
        print(f"  NO WHOLE CALL IN THE TABLE for these rows, with the number of points: {named(only)}")
    if longer:
        print(f"  THE GPU TIME IS MORE THAN 1 % LONGER THAN THE WHOLE CALL, no error, see the README: {named(x[1] for x in longer)}, by up to {100 * max(longer)[0]:.1f} % ({' '.join(max(longer)[1:])})")
    if plans:
        print(f"  ANOTHER PLAN in a start with the GPU time than in the start of the whole calls with the same number, no error: {named(plans)}")
    return int(bool(none))


names = sorted({x.name for r in range(1, starts + 1) if os.path.isdir(os.path.join(record, f"run{r}")) for x in os.scandir(os.path.join(record, f"run{r}")) if x.is_dir()})
if os.path.exists(out):
    shutil.rmtree(out)
kind = GPU if calls else CALL
wrong_before, only_with_gpu_time = wrong_in(calls), set()   # calls is empty in a record of whole calls
if calls:
    path = os.path.join(calls, "tables", "times.csv")
    whole = {(x["version"], x["point"]) for x in table(path)} if os.path.exists(path) else set()
    only_with_gpu_time = {key for found in wrong_in(record).values() for key in found} & whole
    if only_with_gpu_time:
        print("  WRONG ONLY WITH THE GPU TIME: " + ", ".join(f"{v} ({n})" for v, n in sorted(collections.Counter(row for row, _ in only_with_gpu_time).items()))
              + ". The whole calls of these rows are not used before the coordinator has decided")
bad, take, left, rows = make(kind, names)
bad |= bool(only_with_gpu_time)
if not take:
    print(f"  no {'GPU times' if calls else 'tables'}: the record has no program with {starts} complete starts")
    sys.exit(1)
first, count = "gpu-" if calls else "", lambda name: len(table(os.path.join(out, name)))
print(f"  {'GPU times' if calls else 'tables'}: {count(first + 'times.csv')} rows in {first}times.csv, {count(first + 'speedups.csv')} in {first}speedups.csv, from {', '.join(take)}: {starts} starts with {REPETITIONS} repetitions"
      + ("" if starts == 5 else ". A TRIAL: the paper's numbers need 5 starts"))
if calls:
    bad |= every_row()
else:
    against_rtx4090()
    missing, *_ = make(START, list(take), left)
    bad |= missing
    if rows:
        print(f"  the start of a call: {count('start-times.csv')} rows in start-times.csv" if os.path.exists(os.path.join(out, "start-times.csv")) else "  no start times: no program wrote them")
if rows and os.environ.get("CASES"):   # the attention
    for path in glob.glob(os.path.join(out, "*.csv")):
        text = open(path, encoding="utf-8").read()
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# The cases of this run: {os.environ['CASES']}. ONE CASE, ONE RUN: a case that is in more than one run of the step attention counts from the latest run, with all its rows and libraries. The earlier run is not used\n" + text)
sys.exit(bad)
