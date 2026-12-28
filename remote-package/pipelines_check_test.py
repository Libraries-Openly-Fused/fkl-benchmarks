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


def check(kind, folder):
    r = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "pipelines_check.py"), kind, folder], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def tables(record, benchmarks=BENCHMARKS):
    r = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "tables.py"), record, "5", "NVIDIA GeForce RTX 4090", benchmarks], capture_output=True, text=True)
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
print("ALL RIGHT" if not failed else f"{failed} WRONG")
sys.exit(1 if failed else 0)
