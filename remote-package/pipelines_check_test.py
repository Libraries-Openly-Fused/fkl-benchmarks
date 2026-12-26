#!/usr/bin/env python3
"""Tests pipelines_check.py: the printed RTX 4090 records must pass, and seven damaged copies of them must fail, each for its own reason. Then pipelines_ratios.py: it must give all
printed ratios, and must notice one changed time. No GPU, a few seconds.

  python3 pipelines_check_test.py <work folder>/fkl-benchmarks-pipelines/results/rtx4090"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RECORDS = sys.argv[1]
RUNS = {"e4": "e4-build-once/quiet-run1", "npp": "cleanup-window-a/cleaned/e0-npp/run1", "e19": "e19-crop-sweep-retime-94fd215/window/quiet-run1/N001", "e20": "e20-reductions/window/quiet-run1"}
NPP = "test_npp_batchresize_x_split3D{}_agreement.csv"


def cell(name, column, value):   # the first data row gets another value in this column
    def damage(folder):
        path = os.path.join(folder, name)
        lines = open(path).read().splitlines()
        head = next(i for i, x in enumerate(lines) if not x.startswith("#"))
        fields = lines[head + 1].split(",")
        fields[[x.strip() for x in lines[head].split(",")].index(column)] = value
        lines[head + 1] = ",".join(fields)
        open(path, "w").write("\n".join(lines) + "\n")
    return damage


def without(name, line):
    def damage(folder):
        path = os.path.join(folder, name)
        text = open(path).read()
        open(path, "w").write(text.replace(line + "\n", ""))
    return damage


def incomplete(folder):
    open(os.path.join(folder, "e20_reductions.csv"), "a").write("# INCOMPLETE\n")


CASES = [("e4", None, ""), ("npp", None, ""), ("e19", None, ""), ("e20", None, ""),
         ("e4", cell("e4_preprocessing_agreement.csv", "ok_own", "0"), "a check failed"),
         ("npp", cell(NPP.format("_No_CPU_Overhead"), "NPP_follows", "none"), "No_CPU_Overhead: a check failed"),
         ("npp", cell(NPP.format(""), "FastNPP_follows", "none"), "split3D: a check failed"),
         ("e19", lambda f: os.remove(os.path.join(f, "e19_batched_box_checks.csv")), "is missing"),
         ("e19", without("stdout.txt", "E19 batched box checks passed"), "does not say"),
         ("e20", cell("e20_reductions.csv", "mean_ms", "nan"), "mean_ms is"),
         ("e20", incomplete, "is incomplete")]
bad = 0
for kind, damage, expected in CASES:
    with tempfile.TemporaryDirectory() as t:
        folder = os.path.join(t, "run")
        shutil.copytree(os.path.join(RECORDS, RUNS[kind]), folder)
        if damage:
            damage(folder)
        r = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "pipelines_check.py"), kind, folder], capture_output=True, text=True)
    good = (r.returncode == 1 and expected in r.stdout) if damage else (r.returncode == 0 and not r.stdout)
    bad += not good
    print("ok  " if good else "BAD ", kind, "damaged:" if damage else "as printed", (r.stdout + r.stderr).strip().splitlines()[0][:150] if damage and r.stdout + r.stderr else "")
with tempfile.TemporaryDirectory() as t:
    for damage in (None, cell("e20_reductions.csv", "mean_ms", "1")):
        if damage:   # the other records as links, a copy of this one
            for x in ("e4-build-once", "cleanup-window-a", "e19-crop-sweep-retime-94fd215"):
                os.symlink(os.path.abspath(os.path.join(RECORDS, x)), os.path.join(t, x))
            shutil.copytree(os.path.join(RECORDS, "e20-reductions"), os.path.join(t, "e20-reductions"))
            damage(os.path.join(t, "e20-reductions/window/quiet-run1"))
        r = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "pipelines_ratios.py"), "--check", t if damage else RECORDS], capture_output=True, text=True)
        good = (r.returncode == 1 and "differs: e20" in r.stdout) if damage else (r.returncode == 0 and "376 ratios computed, 376 printed, 0 differ" in r.stdout)
        bad += not good
        print("ok  " if good else "BAD ", "ratios", "damaged:" if damage else "as printed:", ((r.stdout + r.stderr).strip().splitlines() or [""])[-1][:150])
sys.exit(1 if bad else 0)
