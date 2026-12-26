#!/usr/bin/env python3
"""Tests pipelines_check.py: the printed RTX 4090 records must pass, and six damaged copies of them must fail, each for its own reason. No GPU, a few seconds.

  python3 pipelines_check_test.py <work folder>/fkl-benchmarks-pipelines/results/rtx4090"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RECORDS = sys.argv[1]
RUNS = {"e4": "e4-build-once/quiet-run1", "npp": "cleanup-window-a/cleaned/e0-npp/run1", "e19": "e19-crop-sweep-retime-94fd215/window/quiet-run1/N001", "e20": "e20-reductions/window/quiet-run1"}
NPP = "test_npp_batchresize_x_split3D_No_CPU_Overhead_agreement.csv"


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
         ("npp", cell(NPP, "NPP_follows", "none"), "a check failed"),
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
sys.exit(1 if bad else 0)
