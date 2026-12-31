#!/usr/bin/env python3
"""Tests pipelines_check.py and tables.py with the official RTX 4090 record. Every one of its 20 starts of the pipelines must pass, and damaged copies must fail, each for its own reason. Then tables.py makes the
tables of a record again, of the pipelines and of the attention: every ratio that the official table has too must be the same, and a program with a missing, stopped, disturbed, unchecked or shorter start must be
left out while the others keep their tables. No GPU, under a minute.

  python3 pipelines_check_test.py <work folder>/fkl-benchmarks-pipelines"""
import csv
import os
import shutil
import subprocess
import sys
import tempfile

HERE, BENCHMARKS = os.path.dirname(os.path.abspath(__file__)), sys.argv[1]
OFFICIAL = os.path.join(BENCHMARKS, "results/rtx4090/repetitions-100")
RUNS = {"e4": "e4-preprocessing", "npp": "npp-batchresize", "e19": "e19-crop-sweep", "e20": "e20-reductions"}
ATTENTION = {"fkl": "e16-attention", "cudnn": "e16-cudnn", "cutlass": "e16-cutlass", "fp8": "e16-fp8"}
NPP = "test_npp_batchresize_x_split3D{}_agreement.csv"
failed = 0


def expect(name, good, said):
    global failed
    failed += not good
    print(f"{'right' if good else 'WRONG'}: {name}: {' '.join(said.split())[:230]}")


def lines(change):   # damage: the lines of a file, without its header, go through a function
    def of(name):
        def damage(folder):
            path = os.path.join(folder, name)
            text = open(path).read().splitlines()
            head = next(i for i, x in enumerate(text) if not x.startswith("#")) + 1
            open(path, "w").write("\n".join(text[:head] + change(text[head:])) + "\n")
        return damage
    return of


def cell(name, column, value):   # the first data row gets another value in this column
    def damage(folder):
        path = os.path.join(folder, name)
        text = open(path).read().splitlines()
        head = next(i for i, x in enumerate(text) if not x.startswith("#"))
        fields = text[head + 1].split(",")
        fields[[x.strip() for x in text[head].split(",")].index(column)] = value
        text[head + 1] = ",".join(fields)
        open(path, "w").write("\n".join(text) + "\n")
    return damage


def add(name, text):
    return lambda folder: open(os.path.join(folder, name), "a").write(text)


def change(path, line, only=""):   # every line of a file that starts with only goes through a function. No line: it is left out
    text = [line(x) if x.startswith(only) else x for x in open(path).read().splitlines()]
    open(path, "w").write("\n".join(x for x in text if x is not None) + "\n")


def error(path, row, d, seq, causal, value):   # another mean error for one row at one point
    text = open(path).read().splitlines()
    head = [x.strip() for x in next(x for x in text if not x.startswith("#")).split(",")]
    for i, x in enumerate(text):
        fields = x.split(",")
        if fields[head.index("variant"):][:3] == [row, d, seq] and fields[head.index("causal")] == causal and float(fields[head.index("time_ms_median")]):
            text[i] = ",".join(fields[:head.index("mean_abs_err")] + [value] + fields[head.index("mean_abs_err") + 1:])
    open(path, "w").write("\n".join(text) + "\n")


def missed(path, row):   # one more line: this row missed the check input, as with FP8 units that lose small products
    text = open(path).read().splitlines()
    x = dict.fromkeys(next(csv.reader(y for y in text if not y.startswith("#"))), "0") | {"variant": row, "d": "64", "seq": "4096", "note": "check input: every output element should be 0.57872; got 0.47 to 0.515625"}
    with open(path, "a", newline="") as f:
        csv.writer(f, lineterminator="\n").writerow(x.values())


def check(kind, folder):
    r = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "pipelines_check.py"), kind, folder], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def tables(record, benchmarks=BENCHMARKS, *calls):
    r = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "tables.py"), record, "5", "NVIDIA GeForce RTX 4090", benchmarks, *calls], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def speedups(path):
    with open(path) as f:
        return {(x["experiment"], x["point"], x["a"], x["b"]): x["mean_of_a_over_b"] for x in csv.DictReader(y for y in f if not y.startswith("#"))}


drop, swap, stop = lines(lambda x: x[1:]), lines(lambda x: [x[1], x[0]] + x[2:]), lines(lambda x: x[:len(x) // 2])
DAMAGE = [("e4", "a failed check", cell("e4_preprocessing_agreement.csv", "ok_own", "0"), "a check failed"),
          ("e4", "a missing repetition", drop("e4_preprocessing_repetitions.csv"), "has 39 values"),
          ("e4", "two repetitions not in turn", swap("e4_preprocessing_repetitions.csv"), "in turn"),
          ("e4", "a time that is not a number", cell("e4_preprocessing_repetitions.csv", "time_ms", "nan"), "not a time"),
          ("npp", "a check without a match", cell(NPP.format(""), "FastNPP_follows", "none"), "a check failed"),
          ("npp", "a file that ends early", stop("benchmark_npp_batchresize_x_split3D_repetitions.csv"), "has 0 values"),
          ("npp", "no word about the second test", lines(lambda x: [y for y in x if "No_CPU_Overhead passed" not in y])("stdout.txt"), "does not say"),
          ("e19", "a failed check at 30 crops", cell("N030/e19_batched_box_checks.csv", "ok", "no"), "a check failed"),
          ("e19", "a missing number of crops", lambda d: shutil.rmtree(os.path.join(d, "N110")), "N110"),
          ("e20", "a program that stopped", add("e20_reductions_repetitions.csv", "# INCOMPLETE\n"), "incomplete"),
          ("e20", "a time of zero", cell("e20_reductions_repetitions.csv", "time_ms", "0"), "not a time")]
with tempfile.TemporaryDirectory() as t:
    for kind, name in RUNS.items():
        for r in range(1, 6):
            code, said = check(kind, os.path.join(OFFICIAL, f"window/timed/{name}/run{r}"))
            if code or r == 5:
                expect(f"{kind}, the official run{r}", not code, said or "it passes, like the ones before it")
    for i, (kind, name, damage, reason) in enumerate(DAMAGE):
        folder = os.path.join(t, str(i))
        shutil.copytree(os.path.join(OFFICIAL, "window/timed", RUNS[kind], "run1"), folder)
        damage(folder)
        code, said = check(kind, folder)
        expect(f"{kind}, {name}", code == 1 and reason in said, said)
    official = speedups(os.path.join(OFFICIAL, "analysis/tables/speedups.csv"))
    records = {}
    for name, programs in (("pipelines", RUNS), ("attention", ATTENTION)):
        records[name] = record = os.path.join(t, name)
        for mine, theirs in programs.items():
            for r in range(1, 6):
                shutil.copytree(os.path.join(OFFICIAL, f"window/timed/{theirs}/run{r}"), os.path.join(record, f"run{r}", mine))
        if name == "attention":   # the check input of fkl_fp8 is 0.515625 there, which outputs.py accepts (0.4956 to 0.5987). A copy with a value outside of that: the row goes out
            copy = os.path.join(t, "low")
            shutil.copytree(record, copy)
            for r in range(1, 6):
                change(os.path.join(copy, f"run{r}/fp8/e16_fp8.csv"), lambda x: x.replace("got 0.515625 to 0.515625", "got 0.47 to 0.515625"))
            code, said = tables(copy)
            got = speedups(os.path.join(copy, "tables/speedups.csv"))
            expect("attention, a check input that is too low", code == 1 and "NOT IN THE TABLES: fkl_fp8 at 20 points" in said and got and not any("fkl_fp8" in k for k in got) and all(official[k] == got[k] for k in got if k in official), f"{len(got)} ratios. {said}")
        code, said = tables(record)
        got = speedups(os.path.join(record, "tables/speedups.csv")) if not code else {}
        same = [k for k in got if k in official]
        expect(f"{name}, the tables", not code and len(same) == {"pipelines": 140, "attention": 82}[name] and all(got[k] == official[k] for k in same), f"{len(same)} ratios as in the official table, of {len(got)}. {said}")
    record = records["pipelines"]
    good = open(os.path.join(record, "tables/speedups.csv")).read()
    with open(os.path.join(record, "tables/against-rtx4090.csv")) as f:
        both = list(csv.reader(f))[1:]
    expect("pipelines, the ratios of the RTX 4090 beside the new ones", len(both) == 140 and all(x[4] == x[5] != "" for x in both), f"{len(both)} ratios")

    def without(name, damage, program, reason):   # a damaged start: the program is left out, the others keep their numbers
        copy = os.path.join(t, "damaged")
        shutil.copytree(record, copy)
        damage(copy)
        code, said = tables(copy)
        rest = open(os.path.join(copy, "tables/speedups.csv")).read().splitlines() if os.path.exists(os.path.join(copy, "tables/speedups.csv")) else []
        missing = set(good.splitlines()[1:]) - set(rest)
        expect(f"tables, {name}", code == 1 and f"no tables for {program}" in said and reason in said and len(missing) == {"e4": 30, "npp": 30, "e19": 32, "e20": 48}[program], f"{len(missing)} ratios fewer. {said}")
        shutil.rmtree(copy)
    without("a missing start", lambda d: shutil.rmtree(os.path.join(d, "run4/e19")), "e19", "run4 is missing")
    without("a start with an error", lambda d: open(os.path.join(d, "run2/npp/exit_code.txt"), "w").write("124\n"), "npp", "exit code 124")
    without("another program beside a start", lambda d: open(os.path.join(d, "run3/e20/monitor.txt"), "w").write("on the GPU: x\n"), "e20", "another program ran beside it")
    without("a start with a failed check", lambda d: open(os.path.join(d, "run5/e4/check.txt"), "w").write("a check failed\n"), "e4", "did not pass its checks")
    without("a start with 19 repetitions", lambda d: drop("e4_preprocessing_repetitions.csv")(os.path.join(d, "run1/e4")), "e4", "19 repetitions")

    whole = speedups(os.path.join(records["attention"], "tables/speedups.csv"))

    def out(name, damage, gone, reason):   # a damaged start of the attention: only these rows and points are left out, all other ratios keep their numbers
        copy = os.path.join(t, "damaged")
        shutil.copytree(records["attention"], copy)
        damage(copy)
        code, said = tables(copy)
        got, want = speedups(os.path.join(copy, "tables/speedups.csv")), {k: v for k, v in whole.items() if not gone(k[2], k[1]) and not gone(k[3], k[1])}
        expect(f"attention, {name}", code == 1 and reason in said and got == want and len(want) < len(whole), f"{len(whole) - len(got)} ratios fewer. {said}")
        shutil.rmtree(copy)
    out("a wrong output at one point of one start", lambda d: error(os.path.join(d, "run3/fp8/e16_fp8.csv"), "fkl_bf16", "64", "1024", "1", "0.02"), lambda row, point: (row, point) == ("fkl_bf16", "d64_c1_s1024"), "wrong output in run3")
    out("an output that is not a number", lambda d: error(os.path.join(d, "run1/cudnn/e16_cudnn.csv"), "cudnn_sdpa", "128", "512", "0", "nan"), lambda row, point: (row, point) == ("cudnn_sdpa", "d128_c0_s512"), "wrong output in run1")
    out("a missed check input: also the row with another plan", lambda d: missed(os.path.join(d, "run2/cudnn/e16_cudnn.csv"), "cudnn_sdpa"), lambda row, point: row in ("cudnn_sdpa", "cudnn_sdpa_autotune"), "NOT IN THE TABLES: cudnn_sdpa_autotune at 20 points")
    out("half a line", lambda d: open(os.path.join(d, "run3/fp8/e16_fp8.csv"), "a").write("NVIDIA GeForce RTX 4090,fkl_"), lambda row, point: row in ("fkl_fp8", "fkl_fp16", "fkl_bf16"), "half a line in e16_fp8.csv")
    out("a row without a time in one start", lambda d: change(os.path.join(d, "run2/fp8/e16_fp8_repetitions.csv"), lambda x: None, "attention,d64_c0_s512,,fkl_bf16,"), lambda row, point: (row, point) == ("fkl_bf16", "d64_c0_s512"), "no time in run2")
    out("a start whose outputs nobody checked", lambda d: os.remove(os.path.join(d, "run4/fp8/e16_fp8.csv")), lambda row, point: row in ("fkl_fp8", "fkl_fp16", "fkl_bf16"), "output not checked in run4")
    out("outputs that cannot be read", lambda d: change(os.path.join(d, "run5/fp8/e16_fp8.csv"), lambda x: x.replace("mean_abs_err", "something")), lambda row, point: row in ("fkl_fp8", "fkl_fp16", "fkl_bf16"), "run5")
    # the same record as if CUPTI had measured it: every time times 0.9, and one row and point without a time in one start
    gpu = os.path.join(t, "gpu")
    shutil.copytree(records["attention"], gpu, ignore=shutil.ignore_patterns("tables"))
    for r in range(1, 6):
        for d, _, files in os.walk(os.path.join(gpu, f"run{r}")):
            for f in (f for f in files if f.endswith("_repetitions.csv")):
                change(os.path.join(d, f), lambda x: ",".join(("attention-gpu", *x.split(",")[1:5], repr(0.9 * float(x.split(",")[5])), *x.split(",")[6:])), "attention,")
                os.rename(os.path.join(d, f), os.path.join(d, f.replace("_repetitions", "_gpu_repetitions")))
    change(os.path.join(gpu, "run2/fp8/e16_fp8_gpu_repetitions.csv"), lambda x: None, "attention-gpu,d64_c0_s512,,fkl_bf16,")
    code, said = tables(gpu, BENCHMARKS, records["attention"])
    got = {("attention", *k[1:]): float(v) for k, v in speedups(os.path.join(gpu, "tables/gpu-speedups.csv")).items()}
    want = {k: float(v) for k, v in whole.items() if ("fkl_bf16" not in k) or k[1] != "d64_c0_s512"}
    expect("GPU times, the tables", code == 1 and "NOT IN THE GPU TIMES: fkl_bf16 at 1 point (d64_c0_s512): no time in run2" in said and got.keys() == want.keys() and all(abs(got[k] / want[k] - 1) < 1e-9 for k in want), f"{len(got)} ratios. {said}")
    with open(os.path.join(gpu, "tables/every-row.csv")) as f:
        rows = list(csv.DictReader(x for x in f if not x.startswith("#")))
    empty = [(x["row"], x["point"]) for x in rows if not x["gpu_time_ms"]]
    expect("GPU times, the table with every row", len(rows) == 380 and empty == [("fkl_bf16", "d64_c0_s512")] and all(abs(float(x["gpu_time_ms"]) / float(x["whole_call_ms"]) - 0.9) < 1e-9 for x in rows if x["gpu_time_ms"]), f"{len(rows)} rows and points, without a GPU time: {empty}")
print("ALL RIGHT" if not failed else f"{failed} WRONG")
sys.exit(1 if failed else 0)
