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
"""The tests of scripts/repetitions_tables.py. No compiler and no GPU.

  python3 -I scripts/repetitions_tables_test.py               made-up files, one test for every problem that must stop the script, and today's records
  python3 -I scripts/repetitions_tables_test.py table3 DIR    a trial with real data: writes the single calls of the three records of Table III on the RTX 4090 (three
                                                              starts with 100 calls) to DIR in the format of the repetitions, and runs the script on them
"""
import csv
import importlib.util
import random
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
SCRIPT = HERE / "repetitions_tables.py"
COLUMNS = "experiment,point,pair,version,repetition,time_ms,calls"
LIST = "label,what,gpu,experiment,points,a,b,old_record,old_a,old_b"
GPU_LINE = "# gpu: NVIDIA GeForce RTX 4090, cc 8.9"
TABLE3_RECORDS = {"table3": "e21-cross-library", "table3-triton-halide": "e21-cross-library-triton-halide", "table3-ocv-npp": "e21-cross-library-ocv-npp"}


def rows_of(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader((line for line in f if not line.startswith("#")), skipinitialspace=True))


def run(out, printed, *folders, options=()):
    return subprocess.run([sys.executable, "-I", str(SCRIPT), "--out", str(out), "--list", str(printed), *options, *map(str, folders)], capture_output=True, text=True)


# ---- Made-up files

class Made:
    """A window with 5 starts of 20 repetitions: a pair (slow|fast) at two points, three rows without a pair, and a row that is in two pairs."""

    def __init__(self, folder):
        self.window, self.out, self.list = folder / "results/rtx4090/made/window", folder / "out", folder / "printed.csv"
        rng, self.values, self.files = random.Random(1), {}, {}
        self.series = [("pipeline", p, "slow|fast", v) for p in ("10", "20") for v in ("slow", "fast")] + \
                      [("pipeline", p, "other|fast", v) for p in ("10", "20") for v in ("other", "fast")] + \
                      [("attention", p, "", v) for p in ("d64_c0_s512", "d64_c0_s4096") for v in ("lib1", "lib2", "fkl")] + [("table3", "150", "", "rpp")]
        for start in range(1, 6):
            lines = [GPU_LINE, COLUMNS]
            for r in range(20):
                for i, key in enumerate(self.series):
                    value = (1 + i) * (1 + 0.1 * rng.random()) * (0.7 if key[3] == "lib2" and key[1].endswith("4096") else 1) + (r % 2 if key[3] == "rpp" else 0)
                    self.values.setdefault(key, []).append(value)
                    lines.append(",".join((*key[:4], str(r), repr(value), "7")))
            self.files[start] = lines
        self.lines = [LIST]

    def write(self):
        for start, lines in self.files.items():
            path = self.window / f"prog/run{start}/prog_repetitions.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n")
        self.list.write_text("\n".join(self.lines) + "\n")

    def run(self, *more):
        self.write()
        return run(self.out, self.list, self.window, *more)

    def find(self, start, *key, r):
        return self.files[start].index(next(line for line in self.files[start] if line.startswith(",".join((*key, str(r))) + ",")))


def exact_mean(values):
    return float(sum(map(Fraction, values)) / len(values))


def exact_sd(values):
    m = sum(map(Fraction, values)) / len(values)
    return float(sum((Fraction(v) - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5


class TestNumbers(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.made = Made(Path(self.folder.name))

    def run_good(self):
        done = self.made.run()
        self.assertEqual((done.returncode, done.stderr), (0, ""), done.stdout)
        self.stdout = done.stdout
        return [rows_of(self.made.out / f) for f in ("times.csv", "speedups.csv", "old-and-new.csv")]

    def near(self, text, value):
        self.assertAlmostEqual(float(text) / value, 1.0, delta=1e-13)

    def test_times(self):
        times = self.run_good()[0]
        self.assertEqual(len(times), len(self.made.series))
        for row in times:
            v = self.made.values[row["experiment"], row["point"], row["pair"], row["version"]]
            self.assertEqual((row["gpu"], row["values"]), ("rtx4090", "100"))
            self.near(row["mean_ms"], exact_mean(v))
            self.near(row["sd_ms"], exact_sd(v))
            self.near(row["rsd_pct"], 100 * exact_sd(v) / exact_mean(v))
            self.assertEqual((float(row["min_ms"]), float(row["max_ms"])), (min(v), max(v)))
            for start in range(5):
                self.near(row[f"mean_run{start + 1}_ms"], exact_mean(v[20 * start:20 * start + 20]))
            self.near(row["first_half_over_second_half"], exact_mean([x for i, x in enumerate(v) if i % 20 < 10]) / exact_mean([x for i, x in enumerate(v) if i % 20 >= 10]))
            for column, turn in (("rsd_even_pct", 0), ("rsd_odd_pct", 1)):
                if row["experiment"] == "table3":
                    one = [x for i, x in enumerate(v) if i % 2 == turn]
                    self.near(row[column], 100 * exact_sd(one) / exact_mean(one))
                    self.assertLess(float(row[column]), float(row["rsd_pct"]))
                else:
                    self.assertEqual(row[column], "")

    def test_speedups_in_both_directions(self):
        self.made.lines.append("curve,ratio,rtx4090,pipeline,*,fast,slow,,,")          # the direction that the file does not have
        _, speedups, printed = self.run_good()
        self.assertEqual([(r["point"], r["a"], r["b"], r["timed"], r["printed"]) for r in speedups],
                         [(p, *s) for p in ("10", "20") for s in (("other", "fast", "in turn", ""), ("slow", "fast", "in turn", "b/a"))])
        for row in speedups:
            a, b = (self.made.values["pipeline", row["point"], f"{row['a']}|{row['b']}", row[side]] for side in "ab")
            for column, top, bottom in (("a_over_b", a, b), ("b_over_a", b, a)):
                ratios = [x / y for x, y in zip(top, bottom)]
                self.near(row[f"mean_of_{column}"], exact_mean(ratios))
                self.near(row[f"sd_of_{column}"], exact_sd(ratios))
            self.near(row["mean_a_over_mean_b"], exact_mean(a) / exact_mean(b))
            self.near(row["mean_b_over_mean_a"], exact_mean(b) / exact_mean(a))
        new = {r["point"]: float(r["new"]) for r in printed}
        self.assertEqual(new, {**{r["point"]: float(r["mean_of_b_over_a"]) for r in speedups if r["a"] == "slow"}, "smallest": min(new["10"], new["20"]),
                               "largest": max(new["10"], new["20"])})
        self.assertIn("complete: all 1 lines", self.stdout)

    def test_the_best_of_and_the_row_that_was_chosen(self):
        self.made.lines += ["best,ratio,rtx4090,attention,*,lib1 lib2,fkl,,,", "turned,ratio,rtx4090,attention,d64_c0_s512,fkl,lib1 lib2,,,"]
        _, speedups, printed = self.run_good()
        self.assertEqual([(r["point"], r["a_row"], r["b_row"], r["timed"], r["printed"]) for r in speedups if r["experiment"] == "attention"],
                         [("d64_c0_s512", "lib1", "fkl", "alone", "a/b b/a"), ("d64_c0_s4096", "lib2", "fkl", "alone", "a/b")])
        for r in printed:
            if r["point"] in ("smallest", "largest"):
                continue
            top, bottom = (self.made.values["attention", r["point"], "", r[c]] for c in ("a_row", "b_row"))
            self.near(r["new"], exact_mean([x / y for x, y in zip(top, bottom)]))
        self.assertEqual([r["note"] for r in printed if r["point"] in ("smallest", "largest")], ["new at point d64_c0_s4096", "new at point d64_c0_s512"])

    def test_a_time_of_the_list_and_what_the_script_reports(self):
        self.made.lines += ["# a comment", "one time,time,rtx4090,pipeline,10,fast,other,,,", "x,time,rx9060,pipeline,*,rpp,,,,"]
        printed = self.run_good()[2]
        self.assertEqual(len(printed), 1)
        self.near(printed[0]["new"], exact_mean(self.made.values["pipeline", "10", "other|fast", "fast"]))
        self.assertIn("NOT COMPLETE: 1 of 2 lines", self.stdout)
        self.assertIn("NOT IN THE INPUT: rx9060, pipeline (1 line(s) of the list)\n", self.stdout)
        self.assertIn("measured, but not in the list: rtx4090, attention, fkl, lib1, lib2 at d64_c0_s512 d64_c0_s4096", self.stdout)

    def test_a_row_that_may_be_absent(self):
        for start, lines in self.made.files.items():          # lib2, the best row at S = 4,096, is not there at S = 512
            self.made.files[start] = [line for line in lines if not line.startswith("attention,d64_c0_s512,,lib2,")]
        self.made.lines += ["best,ratio,rtx4090,attention,*,lib1 lib2?,fkl,,,", "turned,ratio,rtx4090,attention,*,fkl,lib2? lib1,,,"]
        _, speedups, printed = self.run_good()
        self.assertEqual([(r["point"], r["a"], r["a_row"]) for r in speedups if r["experiment"] == "attention" and "a/b" in r["printed"] and r["b"] == "fkl"],
                         [("d64_c0_s512", "lib1", "lib1"), ("d64_c0_s4096", "lib1 lib2", "lib2")])
        self.assertEqual([(r["point"], r["a_row"], r["b_row"], r["note"]) for r in printed if r["point"].startswith("d64")],
                         [("d64_c0_s512", "lib1", "fkl", "absent: lib2"), ("d64_c0_s4096", "lib2", "fkl", ""),
                          ("d64_c0_s512", "fkl", "lib1", "absent: lib2"), ("d64_c0_s4096", "fkl", "lib2", "")])
        for r in printed[:2]:
            self.near(r["new"], exact_mean([x / y for x, y in zip(self.made.values["attention", r["point"], "", r["a_row"]], self.made.values["attention", r["point"], "", "fkl"])]))
        self.assertIn("absent, as the list allows: rtx4090, attention, lib2 at 1 of 2 points: d64_c0_s512\n", self.stdout)

    def test_the_mark_changes_nothing_where_the_row_is_there(self):
        self.made.lines.append("best,ratio,rtx4090,attention,*,lib1 lib2,fkl,,,")
        before = self.run_good()
        self.made.lines[-1] = "best,ratio,rtx4090,attention,*,lib1 lib2?,fkl,,,"
        self.assertEqual(self.run_good(), before)
        self.assertNotIn("absent", self.stdout)

    def test_old_and_new(self):
        self.made.lines += ["x,ratio,rtx4090,pipeline,*,slow,fast,rtx4090/e20-reductions,opencv_cuda,fkl", "y,time,rtx4090,pipeline,10,slow,fast,rtx4090/e20-reductions,npp+thrust,"]
        printed = self.run_good()[2]
        old = {r["crops"]: float(r["median"]) for r in rows_of(RESULTS / "rtx4090/e20-reductions/analysis/e20-ratios.csv") if (r["interval"], r["pair"]) == ("whole_call", "opencv_cuda/fkl")}
        for r in printed[:2]:
            self.near(r["old"], old[r["point"]])
            self.assertEqual((r["old_a_row"], r["old_b_row"]), ("opencv_cuda", "fkl"))
        self.assertIn(f"NOT IN THE INPUT: rtx4090, pipeline, points that today's record has: 1 {' '.join(str(n) for n in range(30, 151, 10))} (1 line(s) of the list)\n", self.stdout)
        self.assertIn("NOT COMPLETE: 1 of 2 lines", self.stdout)
        self.assertEqual([(r["point"], r["old"]) for r in printed[2:4]], [("smallest", str(min(old["10"], old["20"]))), ("largest", str(max(old["10"], old["20"])))])
        self.assertRegex(printed[2]["note"], r"^old at point [12]0, new at point [12]0$")
        runs = [{r["version"]: float(r["mean_ms"]) for r in rows_of(RESULTS / f"rtx4090/e20-reductions/window/quiet-run{i}/e20_reductions.csv")
                 if (r["crops"], r["interval"]) == ("10", "whole_call")} for i in (1, 2, 3)]
        self.near(printed[4]["old"], median((r["npp"] + r["thrust"]) / 2 for r in runs))
        for r in printed:
            self.assertAlmostEqual(float(r["difference_pct"]), 100 * (float(r["new"]) - float(r["old"])) / float(r["old"]), delta=1e-9)

    def test_a_row_that_the_old_record_does_not_have(self):
        self.made.lines.append("x,ratio,rtx4090,attention,*,lib1 lib2,fkl,rtx5050/e16-fp8-libraries,cudnn_fp8_python cudnn_fp8_python_alt?,fkl_fp8")
        self.assertEqual([r["note"] for r in self.run_good()[2][:2]], ["absent in the old record: cudnn_fp8_python_alt"] * 2)       # it has this plan only with the causal mask

    def test_the_order_of_the_lines_does_not_matter(self):
        self.made.lines.append("curve,ratio,rtx4090,pipeline,*,slow,fast,,,")
        before = self.run_good()
        for start, lines in self.made.files.items():
            values = lines[2:]
            random.Random(start).shuffle(values)
            self.made.files[start] = lines[:2] + values
        self.assertEqual(self.run_good(), before)

    def test_halide_names_no_gpu(self):
        for lines in self.made.files.values():
            lines[0] = "# gpu: none (CPU back-end)"
        self.run_good()
        self.assertIn("the header of prog_repetitions.csv does not name the GPU (gpu: none (CPU back-end)), the folder says rtx4090 (5 files)\n", self.stdout)


class TestStops(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.made = Made(Path(self.folder.name))

    def stops(self, *texts, more=(), count=None):
        done = self.made.run(*more)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertNotIn("Traceback", done.stderr)
        self.assertFalse(self.made.out.exists(), "a table was written")
        for text in texts:
            self.assertIn(text, done.stderr)
        if count is not None:
            self.assertIn(f" {count} problem(s)", done.stderr)

    def change(self, start, key, r, column, value):
        at = self.made.find(start, *key, r=r)
        cells = self.made.files[start][at].split(",")
        cells[column] = value
        self.made.files[start][at] = ",".join(cells)

    KEY = ("pipeline", "10", "slow|fast", "slow")

    def test_a_start_is_missing(self):
        del self.made.files[4]
        self.stops("rtx4090, table3, point 150, rpp: run4 is missing", count=len(self.made.series))

    def test_a_row_is_missing_in_one_start(self):
        self.made.files[2] = [line for line in self.made.files[2] if not line.startswith("table3")]
        self.stops("rtx4090, table3, point 150, rpp: run2 is missing", count=1)

    def test_a_start_too_many(self):
        self.made.files[6] = self.made.files[1]
        self.stops("must be in exactly one folder run1 to run5, but is in run6", count=1)

    def test_a_repetition_is_missing(self):
        del self.made.files[3][self.made.find(3, *self.KEY, r=7)]
        self.stops("slow (pair slow|fast): run3 has only 19 of 20 repetitions, missing: 7", count=1)

    def test_a_repetition_is_there_twice(self):
        self.made.files[3].append(self.made.files[3][self.made.find(3, *self.KEY, r=7)])
        self.stops("slow (pair slow|fast): run3 has these repetitions more than once: 7; the first one in ", count=1)

    def test_a_repetition_too_many(self):
        at = self.made.find(3, *self.KEY, r=19)
        self.made.files[3].append(self.made.files[3][at].replace(",19,", ",20,"))
        self.stops("run3 has the repetitions 20, only 0 to 19 are allowed", count=1)

    def test_a_start_is_there_twice(self):
        other = self.made.window / "copy/run2/prog_repetitions.csv"
        other.parent.mkdir(parents=True)
        other.write_text("\n".join(self.made.files[2]) + "\n")
        self.stops("run2 has these repetitions more than once: 0, 1, 2, ", "copy/run2/prog_repetitions.csv:3, ", count=len(self.made.series))

    def test_a_folder_is_given_twice(self):
        self.stops("is in 2 of the given folders", more=[self.made.window / "prog"])

    def test_the_other_row_of_a_pair_is_missing(self):
        for start, lines in self.made.files.items():
            self.made.files[start] = [line for line in lines if not line.startswith("pipeline,10,slow|fast,fast,")]
        self.stops("rtx4090, pipeline, point 10, slow (pair slow|fast): the other row of the pair, fast, is missing", count=1)

    def test_a_row_of_the_list_is_missing(self):
        self.made.lines += ["x,ratio,rtx4090,attention,*,lib3,fkl,,,", "y,ratio,rtx4090,attention,d64_c0_s1024,lib1,fkl,,,", "z,time,rtx4090,table3,150,npp,,,,"]
        self.stops("attention, point d64_c0_s512: the row lib3 is missing", "point d64_c0_s1024: the row lib1 is missing", "table3, point 150: the row npp is missing", count=4)

    def test_a_row_that_may_be_absent_but_is_not_complete(self):
        del self.made.files[3][self.made.find(3, "attention", "d64_c0_s512", "", "lib2", r=7)]
        self.made.lines.append("best,ratio,rtx4090,attention,*,lib1 lib2?,fkl,,,")
        self.stops("attention, point d64_c0_s512, lib2: run3 has only 19 of 20 repetitions, missing: 7", count=1)
        self.made.files[3] = [line for line in self.made.files[3] if not line.startswith("attention,d64_c0_s512,,lib2,")]
        self.stops("attention, point d64_c0_s512, lib2: run3 is missing", count=1)

    def test_a_row_without_the_mark_must_be_there(self):
        for start, lines in self.made.files.items():
            self.made.files[start] = [line for line in lines if not line.startswith("attention,d64_c0_s512,,lib")]
        self.made.lines.append("best,ratio,rtx4090,attention,*,lib1 lib2?,fkl,,,")
        self.stops("attention, point d64_c0_s512: the row lib1 is missing", count=1)

    def test_a_marked_row_that_is_nowhere(self):
        self.made.lines.append("best,ratio,rtx4090,attention,d64_c0_s512,lib1 lib3?,fkl,,,")
        self.stops("rtx4090, attention: the row lib3? is at no point", count=1)

    def test_rows_that_were_not_timed_together(self):
        self.made.lines += ["x,ratio,rtx4090,pipeline,10,slow,other,,,", "y,time,rtx4090,pipeline,10,fast,,,,"]
        self.stops("slow is timed only in slow|fast, and not with other", "the row fast has a time in each of these pairs: other|fast, slow|fast", count=2)

    def test_times_that_are_not_positive_numbers(self):
        for r, bad in enumerate(("0", "-0.5", "nan", "inf", "", "fast")):
            self.change(1, self.KEY, r, 5, bad)
        self.stops(*(f"the time '{bad}' is not a positive number" for bad in ("0", "-0.5", "nan", "inf", "", "fast")), count=6)

    def test_other_fields(self):
        self.change(1, self.KEY, 0, 6, "0")
        self.change(1, self.KEY, 1, 4, "1.5")
        self.change(1, self.KEY, 2, 1, "")
        self.change(1, self.KEY, 3, 2, "slow")
        self.change(1, self.KEY, 4, 3, "other")
        self.change(1, self.KEY, 5, 3, " slow")
        self.stops("calls '0' must be", "repetition '1.5'", "experiment, point and version must not be empty", "the pair 'slow' must be A|B",
                   "the version 'other' one of them", "without blanks around them", "run1 has only 14 of 20 repetitions", count=7)

    def test_one_pair_with_two_texts(self):
        for start, lines in self.made.files.items():
            self.made.files[start] = lines + [line.replace("slow|fast", "fast|slow") for line in lines if line.startswith("pipeline,10,slow|fast")]
        self.stops("the same two rows have two pair texts, fast|slow, slow|fast", count=1)

    def test_files(self):
        self.made.files[1][1] = "experiment,point,version,repetition,time_ms,calls"
        self.made.files[2] = self.made.files[2][:2]
        self.made.files[3][0] = "# gpu: NVIDIA GeForce RTX 5050, cc 12.0"
        self.made.files[4][-1] = self.made.files[4][-1].rsplit(",", 1)[0]
        self.stops(f"the columns must be {COLUMNS}", "run2/prog_repetitions.csv: has no value", "is in the folder of rtx4090, but its header says 'gpu: NVIDIA GeForce RTX 5050",
                   "must have 7 fields")

    def test_a_file_that_was_cut(self):
        self.made.write()
        path = self.made.window / "prog/run5/prog_repetitions.csv"
        path.write_text(path.read_text()[:-3])
        done = run(self.made.out, self.made.list, self.made.window)
        self.assertEqual(done.returncode, 1)
        self.assertIn("the last line has no end", done.stderr)

    def test_a_file_of_a_program_that_stopped_with_an_error(self):
        self.made.files[2].append("# INCOMPLETE: the program stopped with an error after 220 rows; do not use this file")
        self.stops("run2/prog_repetitions.csv:303: INCOMPLETE: the program stopped with an error after 220 rows", count=1)

    def test_places(self):
        folder = Path(self.folder.name)
        for path in (folder / "results/rtx4090/b/run1/run2/a_repetitions.csv", folder / "results/rtx4090/c/warmup/a_repetitions.csv", folder / "elsewhere/run1/a_repetitions.csv"):
            path.parent.mkdir(parents=True)
            path.write_text("\n".join(self.made.files[1]) + "\n")
        (folder / "results/empty").mkdir()
        self.stops("but is in run1, run2", "warmup/a_repetitions.csv: must be in exactly one folder run1 to run5\n", "is not in a folder results/<gpu>/", "has no file *_repetitions.csv",
                   more=[folder / "results/rtx4090/b", folder / "results/rtx4090/c", folder / "elsewhere", folder / "results/empty"], count=4)

    def test_an_old_record_that_is_not_complete(self):
        records = Path(self.folder.name) / "records"
        name = "rtx4090/cleanup-window-a/cleaned/e0-npp/run1/test_npp_batchresize_x_split3D.csv"
        (records / name).parent.mkdir(parents=True)
        (records / name).write_text((RESULTS / name).read_text())          # the second file of the run is not there
        self.made.lines += ["x,ratio,rtx4090,pipeline,10,slow,fast,rtx4090/cleanup-window-a,npp,fastnpp", "y,time,rtx4090,pipeline,10,slow,fast,rtx4090/e20-reductions,npp,"]
        self.made.write()
        done = run(self.made.out, self.made.list, self.made.window, options=("--records", str(records)))
        self.assertEqual((done.returncode, done.stderr.count("has no file"), self.made.out.exists()), (1, 2, False), done.stderr)

    def test_the_list(self):
        for line, text in (("x,ratio,rtx4090,pipeline,*,slow,,,,", "a ratio needs a and b"), ("x,ratio,rtx4090,pipeline,*,slow other,fast fkl,,,", "only one of them may have several"),
                           ("x,ratio,rtx4090,pipeline,*,slow,slow,,,", "named twice"), ("x,mean,rtx4090,pipeline,*,slow,,,,", "what is time or ratio"),
                           ("x,time,rtx4090,pipeline,*,slow,,rtx4090/none,,", "does not know the record"), ("x,time,rtx4090,pipeline,*,slow,,,old,", "need an old_record"),
                           ("x,time,rtx4090,pipeline,*,slow", "has 6 fields, must have 10"), ("x,ratio,rtx4090,pipeline,*,slow?,fast,,,", "a needs a row without the mark ?"),
                           ("x,ratio,rtx4090,pipeline,10,slow,fast,rtx4090/e20-reductions,npp none?,fkl", "has the row none? at no point"),
                           ("x,ratio,rtx4090,pipeline,10,slow,fast,rtx4090/e20-reductions,,", "the record rtx4090/e20-reductions has no row slow at point 10")):
            self.made.lines = [LIST, line]
            with self.subTest(line):
                self.stops(text, "printed.csv:2", count=1)
        self.made.lines = ["label,what"]
        self.stops("the columns must be label,what,gpu", count=1)


# ---- Today's records: the old values against the summaries that were made with each record

class TestOldValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("repetitions_tables", SCRIPT)
        cls.tables = importlib.util.module_from_spec(spec)
        sys.dont_write_bytecode = True
        spec.loader.exec_module(cls.tables)

    def old(self, record, what, point, a, b="", old_a="", old_b="", **more):
        line = {"where": "test", "what": what, "old_record": record, "a": a.split(), "b": b.split(), "old_a": old_a.split(), "old_b": old_b.split(),
                "a_maybe": set(), "b_maybe": set(), "old_a_maybe": set(), "old_b_maybe": set(), **more}
        return self.tables.old_value(RESULTS, line, point)

    def near(self, value, text, digits=1e-9):
        self.assertAlmostEqual(value / float(text), 1.0, delta=digits)

    def test_every_record_can_be_read(self):
        for record, how in self.tables.OLD_RECORDS.items():
            with self.subTest(record):
                runs = self.tables.old_times(RESULTS, record)
                self.assertEqual(len(runs), 3)
                self.assertTrue(runs[0].keys() == runs[1].keys() == runs[2].keys() and runs[0])

    def test_the_whole_list_with_made_up_values(self):
        """Repetitions around the times of today's records for every row of the list: every line must get its old value and its new one, close to each other."""
        lines, times, absent = self.tables.read_list(HERE / "repetitions_printed.csv"), {}, set()
        for line in sorted(lines, key=lambda line: not line["old_record"]):
            runs = self.tables.old_times(RESULTS, line["old_record"]) if line["old_record"] else []
            points = line["points"].split()
            if points == ["*"]:
                points = sorted({p for p, _ in runs[0]} if runs else {p for gpu, e, p, _ in times if (gpu, e) == (line["gpu"], line["experiment"])} or {"1"})
            for point in points:
                for new, old in (("a", "old_a"), ("b", "old_b")):
                    for i, v in enumerate(line[new]):
                        key = (line["gpu"], line["experiment"], point or "50", v)
                        olds = (line[old][i] if len(line[old]) == len(line[new]) else v).split("+")
                        if runs and all((point, n) in run for run in runs for n in olds):
                            times.setdefault(key, sum(median(run[point, n] for run in runs) for n in olds) / len(olds))
                        elif v in line[f"{new}_maybe"]:
                            absent.add(key)
                        else:
                            times.setdefault(key, 1e6)          # a row that the record does not have: never the best one
        rng, names = random.Random(2), {"rtx4090": "NVIDIA GeForce RTX 4090", "rtx5050": "NVIDIA GeForce RTX 5050", "rx9060": "AMD Radeon RX 9060"}
        with tempfile.TemporaryDirectory() as folder:
            windows = [Path(folder) / "results" / gpu / "made/window" for gpu in sorted({key[0] for key in times})]
            for window in windows:
                for start in range(1, 6):
                    path = window / f"run{start}/all_repetitions.csv"
                    path.parent.mkdir(parents=True)
                    path.write_text("\n".join([f"# gpu: {names[window.parts[-3]]}", COLUMNS] + [
                        f"{e},{p},,{v},{i},{ms * (1 + 0.001 * rng.random())!r},1" for (gpu, e, p, v), ms in times.items() if gpu == window.parts[-3] for i in range(20)]) + "\n")
            done = run(Path(folder) / "out", HERE / "repetitions_printed.csv", *windows)
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            self.assertIn(f"complete: all {len(lines)} lines of the list have their value", done.stdout)
            self.assertNotIn("measured, but not in the list", done.stdout)
            rows = rows_of(Path(folder) / "out/old-and-new.csv")
            self.assertEqual({r["label"] for r in rows}, {line["label"] for line in lines})
            for r in rows:
                if r["old"]:
                    self.assertLess(abs(float(r["difference_pct"])), 3, r)
            self.assertEqual({(r["gpu"], r["experiment"], r["point"]) for r in rows if "absent: " in r["note"]}, {key[:3] for key in absent})

    def test_new_values_equal_to_the_old_ones_give_no_difference(self):
        """Every line of the list for itself, with constant times taken from its record. The test finds the run that gives the median on its own way, with time of a / time of b, and
        writes the times of that run. A difference of 0 at every point shows that the old side, the new side and the direction of the line fit together."""
        with open(HERE / "repetitions_printed.csv", encoding="utf-8") as f:
            lines = [r for r in csv.DictReader(line for line in f if not line.startswith("#")) if r["old_record"]]
        self.assertGreater(len(lines), 40)
        rows, printed = defaultdict(list), [LIST]
        for number, line in enumerate(lines):
            runs = self.tables.old_times(RESULTS, line["old_record"])
            points = sorted({p for p, _ in runs[0]}) if line["points"] == "*" else line["points"].split()
            for point in points:
                def times(column, run):
                    """new name -> time in this run, of the rows that the record has"""
                    new = line[column].replace("?", "").split()
                    old = line[f"old_{column}"].replace("?", "").split() or new
                    self.assertEqual(len(new), len(old), "this test needs an old name for every new one")
                    return {n: sum(run[point, x] for x in o.split("+")) / len(o.split("+")) for n, o in zip(new, old) if (point, o.split("+")[0]) in run}
                by_run = [(times("a", run), times("b", run)) for run in runs]
                if line["what"] == "time":
                    chosen = sorted(by_run, key=lambda ab: ab[0][line["a"]])[1]
                elif self.tables.OLD_RECORDS[line["old_record"]].get("ratio_of_medians"):
                    chosen = tuple({v: median(ab[side][v] for ab in by_run) for v in by_run[0][side]} for side in (0, 1))
                else:
                    speedup = f"{line['a']}/{line['b']}"
                    if (point, speedup) in runs[0]:          # the record has the speedup itself
                        by_run = [({line["a"]: run[point, speedup] * b[line["b"]]}, b) for run, (_, b) in zip(runs, by_run)]
                    chosen = sorted(by_run, key=lambda ab: min(ab[0].values()) / min(ab[1].values()))[1]
                rows[line["gpu"]] += [f"line{number},{point or '50'},,{v},{{}},{ms!r},1" for side in chosen for v, ms in side.items()]
            printed.append(",".join([f"line {number}", line["what"], line["gpu"], f"line{number}", *(line[c] for c in LIST.split(",")[4:])]))
        names = {"rtx4090": "NVIDIA GeForce RTX 4090", "rtx5050": "NVIDIA GeForce RTX 5050", "rx9060": "AMD Radeon RX 9060"}
        with tempfile.TemporaryDirectory() as folder:
            for gpu, texts in rows.items():
                for start in range(1, 6):
                    path = Path(folder) / f"results/{gpu}/made/run{start}/all_repetitions.csv"
                    path.parent.mkdir(parents=True)
                    path.write_text("\n".join([f"# gpu: {names[gpu]}", COLUMNS] + [t.replace("{}", str(i)) for t in texts for i in range(20)]) + "\n")
            (Path(folder) / "printed.csv").write_text("\n".join(printed) + "\n")
            done = run(Path(folder) / "out", Path(folder) / "printed.csv", *(Path(folder) / "results" / gpu for gpu in rows))
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            self.assertIn(f"complete: all {len(lines)} lines", done.stdout)
            found = rows_of(Path(folder) / "out/old-and-new.csv")
        self.assertEqual({r["label"] for r in found}, {f"line {number}" for number in range(len(lines))})
        for r in found:
            self.assertLess(abs(float(r["difference_pct"])), 1e-11, r)

    def test_pipeline(self):
        rows = [r for r in rows_of(RESULTS / "rtx4090/e4-build-once/e4-build-once-report.csv") if r["ratio"]]
        wanted = {"opencv_percrop / cvgs_fused_once": ("opencv_percrop", "cvgs_fused_once"), "npp / fkl_fused_half_pixel_once": ("npp", "fkl_fused_half_pixel_once"),
                  "hand_roi_once / mean(fkl_fused_once, fkl_fused_once_after)": ("hand_roi_once", "fkl_fused_once+fkl_fused_once_after")}
        rows = [r for r in rows if r["section"] in wanted]
        self.assertEqual(len(rows), 90)
        for r in rows:
            self.near(self.old("rtx4090/e4-build-once", "ratio", r["batch"], *wanted[r["section"]])[0], r["ratio"])

    def test_the_sentence_on_the_hand_written_kernel(self):
        values = [self.old("rtx4090/e4-build-once", "ratio", str(n), "fkl_fused_once", "hand_roi_once", "fkl_fused_once+fkl_fused_once_after")[0] for n in range(10, 151, 10)]
        self.assertEqual((f"{min(values):.2f}", f"{max(values):.2f}"), ("1.00", "1.05"))
        values = [self.old("rx9060/rpp-preprocessing-built-once", "ratio", str(n), "fkl_fused_halfpixel_once", "hand_roi_halfpixel_once")[0] for n in range(10, 151, 10)]
        self.assertEqual((f"{min(values):.2f}", f"{max(values):.2f}"), ("1.00", "1.04"))

    def test_npp(self):
        report = rows_of(RESULTS / "rtx4090/cleanup-window-a/cleanup-windows-ab-report.csv")
        for table, npp, fastnpp in (("NPP GPU program, No_CPU_Overhead", "npp", "fastnpp"), ("NPP GPU program, test_npp", "npp_of_every_call", "fastnpp_every_call")):
            rows = [r for r in report if r["table"].startswith(table)]
            self.assertEqual(len(rows), 45)
            for r in rows:
                point, row = r["number"].split()
                if row == "speedup":       # the program's own column, the mean of the ratios inside a run: this is what the paper prints
                    self.near(self.old("rtx4090/cleanup-window-a", "ratio", point, "npp", fastnpp)[0], r["cleaned_median"])
                else:
                    self.near(self.old("rtx4090/cleanup-window-a", "time", point, {"NPP": npp, "FastNPP": fastnpp}[row])[0], r["cleaned_median"])
        self.assertEqual([self.old("rtx4090/cleanup-window-a", "ratio", p, "npp", "fastnpp_every_call")[0] for p in ("10", "150")], [30.9455, 113.643])
        with self.assertRaisesRegex(self.tables.Stop, "has the speedup npp/fastnpp, and not fastnpp/npp"):
            self.old("rtx4090/cleanup-window-a", "ratio", "10", "fastnpp", "npp")

    def test_rpp(self):
        rows = [r for r in rows_of(RESULTS / "rx9060/rpp-preprocessing-fastrpp/comparison.csv") if r["what"] == "rpp_crop_batch_unsplit / fastrpp_shared_once"]
        self.assertEqual(len(rows), 30)
        for r in rows:
            self.near(self.old("rx9060/rpp-preprocessing-fastrpp", "ratio", r["batch"], "rpp_crop_batch_unsplit", "fastrpp_shared_once")[0], r["ratio_median"], 1e-5)

    def test_stencil(self):
        rows = [r for r in rows_of(RESULTS / "rtx4090/e19-crop-sweep-retime-94fd215/analysis/retime-summary.csv") if r["interval"] == "whole_call" and r["row"] in ("fkl_batch", "npp")]
        self.assertEqual(len(rows), 32)
        for r in rows:
            self.near(1000 * self.old("rtx4090/e19-crop-sweep-retime-94fd215", "time", r["crops"], r["row"])[0], r["new_us"])
        for r in rows_of(RESULTS / "rx9060/e19-crop-sweep-retime-94fd215/summary/ratios-retime.csv"):
            if r["interval"] == "whole_call":
                self.assertEqual(f"{self.old('rx9060/e19-crop-sweep-retime-94fd215', 'ratio', r['crops'], 'rpp', 'fkl_batch')[0]:.4f}", r["new_median"])

    def test_reduction(self):
        rows = [r for r in rows_of(RESULTS / "rtx4090/e20-reductions/analysis/e20-ratios.csv") if r["interval"] == "whole_call"]
        self.assertGreater(len(rows), 40)
        for r in rows:
            self.near(self.old("rtx4090/e20-reductions", "ratio", r["crops"], *r["pair"].split("/"))[0], r["median"])
        values = [self.old("rx9060/e20-reductions", "ratio", str(n), "rpp", "fkl")[0] for n in (1, *range(10, 151, 10))]
        self.assertEqual((f"{min(values):.1f}", f"{max(values):.1f}"), ("7.4", "12.8"))

    def test_table3_and_the_cross_library_kernel(self):
        for record in TABLE3_RECORDS.values():
            for r in rows_of(RESULTS / f"rtx4090/{record}/analysis/summary.csv"):
                self.assertAlmostEqual(1000 * self.old(f"rtx4090/{record}", "time", r["n"], r["row"])[0], float(r["whole_call_median_us"]), delta=0.00051)
        for r in rows_of(RESULTS / "rx9060/e21-cross-library-rpp/analysis/summary.csv"):
            self.assertAlmostEqual(1000 * self.old("rx9060/e21-cross-library-rpp", "time", r["n"], r["row"])[0], float(r["whole_call_us"]), delta=0.00051)
        self.assertEqual([f"{1000 * self.old('rtx4090/e9-cross-library', 'time', '50', v)[0]:.1f}" for v in ("M1", "R1")], ["5.9", "5.7"])

    def test_attention(self):
        rows = rows_of(RESULTS / "rtx4090/e16-retime-ad1dbbb/B/e16-summary/e16_summary_core.csv")
        self.assertEqual(len(rows), 20)
        values = []
        for r in rows:
            value, best, _, _ = self.old("rtx4090/e16-retime-ad1dbbb", "ratio", f"d{r['d']}_c{r['causal']}_s{r['seq']}", "flash cudnn flash_attn triton", "mma_raw")
            self.assertAlmostEqual(value, float(r["fraction_median"]), delta=0.0001)
            self.assertEqual(best, r["best_baseline"])
            values.append(value)
        self.assertEqual((f"{min(values):.2f}", f"{max(values):.2f}"), ("0.94", "1.04"))


    def test_the_records_of_2026_12_27(self):
        for record, count in (("rtx4090/e16-libraries", 480), ("rtx5050/e16-fp8-libraries", 240)):
            rows = [r for r in rows_of(RESULTS / record / "analysis/rows.csv") if r["whole_ms"]]
            self.assertGreaterEqual(len(rows), count)
            for r in rows:
                self.near(self.old(record, "time", f"d{r['d']}_c{r['causal']}_s{r['seq']}", r["variant"])[0], r["whole_ms"], 1e-5)

    def test_the_printed_ranges_of_the_attention_of_2026_12_27(self):
        """Smallest and largest ratio and the number of points above 1, as in the summaries of the two READMEs."""
        points = [f"d{d}_c{c}_s{s}" for d in (64, 128) for c in (0, 1) for s in (512, 1024, 2048, 4096, 8192)]
        for record, a, b, wanted in (("rtx4090/e16-libraries", "flash cudnn flash_attn triton flashinfer", "mma_raw", ("0.948", "1.044", 9)),
                                     ("rtx4090/e16-libraries", "fkl_fp16", "fkl_bf16", ("0.991", "1.007", 7)),
                                     ("rtx4090/e16-libraries", "fkl_fp8", "fkl_bf16", ("0.543", "0.616", 0)),
                                     ("rtx4090/e16-libraries", "cudnn_epilogue_autotune", "mma_epilogue_fused", ("1.025", "1.423", 20)),
                                     ("rtx4090/e16-libraries", "cutlass_epilogue", "mma_epilogue_fused", ("1.295", "1.570", 20)),
                                     ("rtx4090/e16-libraries", "flashinfer_epilogue_fused", "mma_epilogue_fused", ("0.960", "1.087", 15)),
                                     ("rtx4090/e16-libraries", "cudnn_fp8dequant_autotune", "mma_fp8kv_fused", ("0.930", "1.685", 17)),
                                     ("rtx4090/e16-libraries", "cutlass_fp8dequant", "mma_fp8kv_fused", ("1.251", "1.653", 20)),
                                     ("rtx4090/e16-libraries", "flashinfer_fp8kv", "mma_fp8kv_fused", ("0.880", "1.259", 12)),
                                     ("rtx5050/e16-fp8-libraries", "cudnn_fp8_python", "fkl_fp8", ("0.995", "1.321", 19)),
                                     ("rtx5050/e16-fp8-libraries", "flashinfer_prims_fp8", "fkl_fp8", ("0.948", "1.300", 14))):
            with self.subTest(a):
                values = [self.old(record, "ratio", p, a, b)[0] for p in points]
                self.assertEqual((f"{min(values):.3f}", f"{max(values):.3f}", sum(v > 1 for v in values)), wanted)

    def test_table4(self):
        """The three rows of Table IV as the paper prints them on 2026-12-27: us and, in brackets, the ratio to FKL."""
        for wanted, fkl, others in (("249.6 | 255.1 (1.02) | 312.7 (1.25) | 246.0 (0.99)", "mma_raw", ("cudnn_sdpa_autotune", "cutlass_fmha", "flashinfer")),
                                    ("251.1 | 292.9 (1.17) | 335.8 (1.34) | 242.1 (0.96)", "mma_epilogue_fused",
                                     ("cudnn_epilogue_autotune", "cutlass_epilogue", "flashinfer_epilogue_fused")),
                                    ("248.2 | 368.2 (1.48) | 380.9 (1.53) | 289.5 (1.17)", "mma_fp8kv_fused",
                                     ("cudnn_fp8dequant_autotune", "cutlass_fp8dequant", "flashinfer_fp8kv"))):
            time = {v: 1000 * self.old("rtx4090/e16-libraries", "time", "d64_c0_s512", v)[0] for v in (fkl, *others)}
            ratio = {v: self.old("rtx4090/e16-libraries", "ratio", "d64_c0_s512", v, fkl)[0] for v in others}
            self.assertEqual(" | ".join([f"{time[fkl]:.1f}", *(f"{time[v]:.1f} ({ratio[v]:.2f})" for v in others)]), wanted)

    def test_the_faster_plan_that_exists_only_at_some_points(self):
        record = "rtx5050/e16-fp8-libraries"
        points = [f"d{d}_c{c}_s{s}" for d in (64, 128) for c in (0, 1) for s in (512, 1024, 2048, 4096, 8192)]
        have = {(p, v) for run in self.tables.old_times(RESULTS, record) for p, v in run}
        found = [self.old(record, "ratio", p, "cudnn_fp8_python cudnn_fp8_python_alt", "fkl_fp8", a_maybe={"cudnn_fp8_python_alt"}) for p in points]
        self.assertEqual([not f[3] for f in found], [(p, "cudnn_fp8_python_alt") in have for p in points])
        self.assertEqual(sum(not f[3] for f in found), 10)
        self.assertEqual((f"{min(f[0] for f in found):.3f}", f"{max(f[0] for f in found):.3f}"), ("0.995", "1.252"))      # the README of the record
        runs = self.tables.old_times(RESULTS, record)
        time = runs[1].pop(("d64_c1_s512", "cudnn_fp8_python_alt"))
        try:
            with self.assertRaisesRegex(self.tables.Stop, "the row cudnn_fp8_python_alt[?] at point d64_c1_s512 in only 2 of 3 runs"):
                self.old(record, "ratio", "d64_c1_s512", "cudnn_fp8_python cudnn_fp8_python_alt", "fkl_fp8", a_maybe={"cudnn_fp8_python_alt"})
        finally:
            runs[1]["d64_c1_s512", "cudnn_fp8_python_alt"] = time
        best = [self.old(record, "ratio", p, "cudnn_fp8_python cudnn_fp8_python_alt flashinfer_prims_fp8", "fkl_fp8", a_maybe={"cudnn_fp8_python_alt"})[0] for p in points]
        self.assertEqual((f"{min(best):.3f}", sum(x > 1 for x in best)), ("0.948", 14))


# ---- A trial with real data: every single call of Table III

def table3(folder):
    """Writes the calls of the three records in the format of the repetitions, a list, and the tables. An experiment per record, because each one has its own row fkl."""
    lines = [LIST]
    for experiment, record in TABLE3_RECORDS.items():
        rows = {}
        for path in sorted((RESULTS / "rtx4090" / record).glob("window/quiet-run*/*/*_calls.csv")):
            run_name = path.parts[-3].removeprefix("quiet-")
            head = [line for line in path.read_text().splitlines() if line.startswith("#")]
            body = [f"{experiment},{r['n']},,{r['row']},{r['call']},{float(r['whole_call_us']) / 1000!r},1" for r in rows_of(path)]
            to = folder / "results/rtx4090" / record / run_name / path.name.replace("_calls.csv", "_repetitions.csv")
            to.parent.mkdir(parents=True, exist_ok=True)
            to.write_text("\n".join([*head, COLUMNS, *body]) + "\n")
            for r in rows_of(path.with_name(path.name.replace("_calls.csv", "_timing.csv"))):
                rows[r["row"]] = "" if r["pair"] == "-" else r["pair"]
        for row, other in rows.items():
            lines.append(f"Table III,time,rtx4090,{experiment},150,{row},,rtx4090/{record},,")
            if other:
                lines.append(f"Table III,ratio,rtx4090,{experiment},150,{row},{other},rtx4090/{record},,")
    (folder / "printed.csv").write_text("\n".join(lines) + "\n")
    return run(folder / "tables", folder / "printed.csv", folder / "results", options=("--starts", "3", "--repetitions", "100"))


class TestTable3(unittest.TestCase):
    def test_the_trial_gives_the_means_of_the_records(self):
        with tempfile.TemporaryDirectory() as folder:
            done = table3(Path(folder))
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            self.assertIn("A TRIAL, not the rule of the paper", done.stdout)
            times = {(r["experiment"], r["point"], r["version"]): r for r in rows_of(Path(folder) / "tables/times.csv")}
            count = 0
            for experiment, record in TABLE3_RECORDS.items():
                for i in (1, 2, 3):
                    for path in (RESULTS / "rtx4090" / record).glob(f"window/quiet-run{i}/*/*_timing.csv"):
                        for r in rows_of(path):
                            self.assertAlmostEqual(1000 * float(times[experiment, r["n"], r["row"]][f"mean_run{i}_ms"]) / float(r["mean_us"]), 1.0, delta=2e-6)
                            count += 1
            self.assertEqual(count, 3 * len(times))
            for r in rows_of(Path(folder) / "tables/old-and-new.csv"):
                if r["what"] == "time":
                    runs = [float(times[r["experiment"], "150", r["a_row"]][f"mean_run{i}_ms"]) for i in (1, 2, 3)]
                    self.assertAlmostEqual(float(r["new"]) / (sum(runs) / 3), 1.0, delta=1e-12)
                    self.assertAlmostEqual(float(r["old"]) / median(runs), 1.0, delta=2e-6)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "table3":
        finished = table3(Path(sys.argv[2]))
        print(finished.stdout + finished.stderr, end="")
        sys.exit(finished.returncode)
    unittest.main()
