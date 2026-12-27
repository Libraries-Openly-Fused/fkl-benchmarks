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
"""The numbers of the paper from the single repetitions: every program is started 5 times with 20 repetitions, and a printed number is a mean of these 100.

  python3 -I scripts/repetitions_tables.py --out DIR results/rtx4090/<record>/window results/rx9060/<record>/window ...

INPUT. Every file <program>_repetitions.csv in the given folders. Each one is in a folder run1 to run5 (the start), and the folder after results/ names the GPU.
Columns, one line per value, lines that start with # are the header:
  experiment   pipeline, npp, stencil, reduction, crosslib, table3, attention, ...
  point        the number of crops; in attention d64_c0_s512 (D, causal, S)
  pair         A|B if these two rows are timed in turn in one program, empty if not
  version      the row
  repetition   0 to 19 inside a start
  time_ms      per call
  calls        calls in the timed interval

THE LIST of what the paper prints (--list, scripts/repetitions_printed.csv if it is not given), lines that start with # are comments:
  label        free text: the figure, the table or the sentence
  what         time (mean of the 100 times of a) or ratio (mean of the 100 values time of a / time of b)
  gpu, experiment
  points       names with blanks between them, or * for all points of the experiment in the input. The output says which points of the old record are not in the input.
  a, b         rows. Several names with blanks between them: at every point the one with the smallest mean of its 100 times ("the best of").
               With what = time, b is empty, or the other row of the pair if a is in more than one pair.
               name? may be absent at a point, if another row on its side has no mark (cuDNN's faster plan exists only at some points). The output says where it was
               absent. Where it is there, it must be complete like every row.
  old_record   the record that the paper prints today, one of OLD_RECORDS below; empty if there is none
  old_a, old_b the rows in that record if they are not a and b, also with the mark ?. x+y is the mean of two rows.

OUTPUT in DIR, with all digits, times in ms:
  times.csv        per row and point: mean, standard deviation, smallest, largest, and the mean of each start.
                   first_half_over_second_half: the mean of the repetitions 0 to 9 of all starts / the mean of 10 to 19 (a clock that still moves shows here).
                   rsd_even_pct, rsd_odd_pct: only for table3, where the crops have two positions that take turns (even and odd repetitions).
  speedups.csv     per comparison and point: the mean and the standard deviation of the values a/b and of the values b/a, and as a control the ratios of the two means.
                   A value a/b is made of the same start and the same repetition. "printed" says which direction the list has.
  old-and-new.csv  per line of the list and point: the old value, the new one and the difference in %; with more than one point also the smallest and the largest.
                   Old value = what the paper prints today: the median of the three runs of the record. A ratio is formed inside each run, and then the median is taken;
                   only the two attention records of 2026-12-27 are printed as the ratio of the two medians (OLD_RECORDS, ratio_of_medians).
Standard deviations are those of a sample (n - 1).

THE SCRIPT WRITES NOTHING AND ENDS WITH 1 if a series does not have exactly 5 starts with 20 repetitions, if a value is there twice, if a or b is missing, if a time is
not a positive number, if a program marked its file INCOMPLETE, or if a file or the list breaks the format. It prints every problem that it finds. No value is ever left out.
"""
import argparse
import csv
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

COLUMNS = ["experiment", "point", "pair", "version", "repetition", "time_ms", "calls"]
LIST_COLUMNS = ["label", "what", "gpu", "experiment", "points", "a", "b", "old_record", "old_a", "old_b"]
STARTS, REPETITIONS = 5, 20

# Today's records (results/paper-facing-provenance.md). files: below results/<record>, {run} is the run; point, version: columns; time: the column with the time and its
# factor to ms; where: the rows that count. wide: for each file a column per version instead of a row, and "a/b": its column with the speedup, which is what the paper prints.
_ATTENTION = {"runs": (1, 2, 3), "point": "d{d}_c{causal}_s{seq}", "version": "variant", "time": ("time_ms_median", 1.0)}
_CROPS = {"runs": (1, 2, 3), "point": "{crops}", "version": "version", "time": ("mean_ms", 1.0), "where": {"interval": "whole_call"}}
_TABLE3 = {"files": "window/quiet-run{run}/*/*_timing.csv", "runs": (1, 2, 3), "point": "{n}", "version": "row", "time": ("mean_us", 0.001)}
_RPP = {"files": "noise/run{run}/benchmark_rpp_preprocessing_a_GPU_AMD.csv", "runs": (0, 1, 2), "point": "{batch}", "version": "variant", "time": ("median_ms", 1.0)}
OLD_RECORDS = {
    "rtx4090/e4-build-once": {"files": "quiet-run{run}/e4_preprocessing.csv", "runs": (1, 2, 3), "point": "{batch}", "version": "version", "time": ("gpu_mean_ms", 1.0),
                              "where": {"experiment": "E4a"}},
    # FastNPP computes its CPU part once before the timing (fastnpp) or on every call (fastnpp_every_call). NPP was timed again in the second program.
    "rtx4090/cleanup-window-a": {"files": "cleaned/e0-npp/run{run}/test_npp_batchresize_x_split3D*.csv", "runs": (1, 2, 3), "point": "{Batch size}", "wide": {
        "test_npp_batchresize_x_split3D_No_CPU_Overhead.csv": {"npp": "NPP MeanTime", "fastnpp": "FK MeanTime", "npp/fastnpp": "Mean Speedup"},
        "test_npp_batchresize_x_split3D.csv": {"npp_of_every_call": "NPP MeanTime", "fastnpp_every_call": "FK MeanTime", "npp/fastnpp_every_call": "Mean Speedup"}}},
    "rtx4090/e19-crop-sweep-retime-94fd215": {"files": "window/quiet-run{run}/N*/e19_batched_box.csv", **_CROPS},
    "rtx4090/e20-reductions": {"files": "window/quiet-run{run}/e20_reductions.csv", **_CROPS},
    "rtx4090/e9-cross-library": {"files": "run{run}/e9_timing.csv", "runs": (0, 1, 2), "point": "", "version": "variant", "time": ("graph_ms_median", 1.0)},
    "rtx4090/e21-cross-library": _TABLE3,
    "rtx4090/e21-cross-library-triton-halide": _TABLE3,
    "rtx4090/e21-cross-library-ocv-npp": _TABLE3,
    "rtx4090/e16-retime-ad1dbbb": {"files": "window/B/*/run{run}/e16_*.csv", **_ATTENTION},
    "rtx4090/e16-compose": {"files": "window/timed/*/run{run}/e16_*.csv", **_ATTENTION},
    "rtx4090/e16-libraries": {"files": "window/timed/*/run{run}/e16_*.csv", **_ATTENTION, "ratio_of_medians": True},
    "rtx5050/e16-fp8-libraries": {"files": "window/timed/*/run{run}/e16_*.csv", **_ATTENTION, "ratio_of_medians": True},
    "rx9060/rpp-preprocessing-fastrpp": _RPP,
    "rx9060/rpp-preprocessing-built-once": _RPP,
    "rx9060/e19-crop-sweep-retime-94fd215": {"files": "window/quiet-run{run}/n*/e19_batched_box_GPU_AMD.csv", **_CROPS},
    "rx9060/e20-reductions": {"files": "window/quiet-run{run}/e20_reductions_GPU_AMD.csv", **_CROPS},
    "rx9060/e21-cross-library-rpp": {**_TABLE3, "files": "window/runs/quiet-run{run}/e21_rpp_timing.csv"},
}


class Stop(Exception):
    """One problem with the input or the list."""


def natural(text):
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", text) if t]


def mean(values):
    return math.fsum(values) / len(values)


def rsd(values):
    return 100.0 * statistics.stdev(values) / mean(values)


def short(numbers):
    return ", ".join(map(str, numbers))


# ---- The repetitions

def place(path, starts):
    """The GPU and the start of a file, from its folders."""
    folders = path.resolve().parts[:-1]
    if "results" not in folders:
        raise Stop(f"{path}: is not in a folder results/<gpu>/")
    below = folders[len(folders) - folders[::-1].index("results"):]
    runs = [f for f in below[1:] if re.fullmatch(r"run\d+", f)]
    if len(runs) != 1 or not 1 <= int(runs[0][3:]) <= starts or runs[0] != f"run{int(runs[0][3:])}":
        raise Stop(f"{path}: must be in exactly one folder run1 to run{starts}" + (f", but is in {short(runs)}" if runs else ""))
    return below[0], int(runs[0][3:])


def read_file(path, gpu, start, series, problems, notes):
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        problems.append(f"{path}: the last line has no end, the file is not complete")
    lines = [(n, line) for n, line in enumerate(text.splitlines(), 1) if line.strip()]
    for n, line in lines:
        if line.startswith("# INCOMPLETE"):
            problems.append(f"{path}:{n}: {line.lstrip('# ')}")
    device = [line for _, line in lines if re.match(r"#\s*(gpu|device):", line)]
    if not any(gpu.lower() in re.sub(r"[^a-z0-9]", "", d.lower()) for d in device):
        if any(re.search(r"\d{4}", d) and "none" not in d.lower() for d in device):
            problems.append(f"{path}: is in the folder of {gpu}, but its header says '{device[0].lstrip('# ')}'")
        else:
            notes.append(f"the header of {path.name} does not name the GPU ({device[0].lstrip('# ') if device else 'no line gpu:'}), the folder says {gpu}")
    rows = [(n, next(csv.reader([line]))) for n, line in lines if not line.startswith("#")]
    if not rows or rows[0][1] != COLUMNS:
        problems.append(f"{path}: the columns must be {','.join(COLUMNS)}")
        return
    if len(rows) == 1:
        problems.append(f"{path}: has no value")
    for n, cells in rows[1:]:
        where = f"{path}:{n}"
        if len(cells) != len(COLUMNS) or any(c != c.strip() for c in cells):
            problems.append(f"{where}: must have {len(COLUMNS)} fields without blanks around them")
            continue
        experiment, point, pair, version, repetition, time_ms, calls = cells
        sides = pair.split("|") if pair else []
        if not (experiment and point and version) or " " in point or " " in version:
            problems.append(f"{where}: experiment, point and version must not be empty, and point and version have no blanks")
        elif pair and (len(sides) != 2 or not all(sides) or sides[0] == sides[1] or version not in sides):
            problems.append(f"{where}: the pair '{pair}' must be A|B with two different rows, and the version '{version}' one of them")
        elif not repetition.isdigit() or not calls.isdigit() or int(calls) == 0:
            problems.append(f"{where}: repetition '{repetition}' and calls '{calls}' must be whole numbers, calls at least 1")
        else:
            try:
                value = float(time_ms)
            except ValueError:
                value = math.nan
            if not (math.isfinite(value) and value > 0):
                problems.append(f"{where}: the time '{time_ms}' is not a positive number")
            # A bad time stays in the series, so that it is not reported as missing too. Nothing is written when there is a problem.
            series[gpu, experiment, point, pair, version][start, int(repetition)].append((value, where))


def name(key):
    gpu, experiment, point, pair, version = key
    return f"{gpu}, {experiment}, point {point}, {version}" + (f" (pair {pair})" if pair else "")


def check_series(series, starts, repetitions, problems):
    for key, values in sorted(series.items()):
        for start in range(1, starts + 1):
            twice = [r for (s, r), found in sorted(values.items()) if s == start and len(found) > 1]
            if twice:
                problems.append(f"{name(key)}: run{start} has these repetitions more than once: {short(twice)}; the first one in {short(w for _, w in values[start, twice[0]])}")
            beyond = [r for s, r in sorted(values) if s == start and r >= repetitions]
            if beyond:
                problems.append(f"{name(key)}: run{start} has the repetitions {short(beyond)}, only 0 to {repetitions - 1} are allowed ({values[start, beyond[0]][0][1]})")
            missing = [r for r in range(repetitions) if (start, r) not in values]
            if len(missing) == repetitions:
                problems.append(f"{name(key)}: run{start} is missing")
            elif missing:
                problems.append(f"{name(key)}: run{start} has only {repetitions - len(missing)} of {repetitions} repetitions, missing: {short(missing)}")
    texts = defaultdict(set)
    for gpu, experiment, point, pair, version in series:
        if pair:
            texts[gpu, experiment, point, frozenset(pair.split("|"))].add(pair)
            other = next(s for s in pair.split("|") if s != version)
            if (gpu, experiment, point, pair, other) not in series:
                problems.append(f"{name((gpu, experiment, point, pair, version))}: the other row of the pair, {other}, is missing")
    for (gpu, experiment, point, _), pairs in sorted(texts.items(), key=str):
        if len(pairs) > 1:
            problems.append(f"{gpu}, {experiment}, point {point}: the same two rows have two pair texts, {short(sorted(pairs))}")


# ---- The list and the comparisons

def read_list(path):
    rows = [(n, next(csv.reader([line]))) for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if line.strip() and not line.startswith("#")]
    if not rows or [c.strip() for c in rows[0][1]] != LIST_COLUMNS:
        raise Stop(f"{path}: the columns must be {','.join(LIST_COLUMNS)}")
    out = []
    for n, cells in rows[1:]:
        where = f"{path}:{n}"
        if len(cells) != len(LIST_COLUMNS):
            raise Stop(f"{where}: has {len(cells)} fields, must have {len(LIST_COLUMNS)}")
        line = {**dict(zip(LIST_COLUMNS, (c.strip() for c in cells))), "where": where}
        for column in ("a", "b", "old_a", "old_b"):
            names = line[column].split()
            line[column] = [v.removesuffix("?") for v in names]
            line[f"{column}_maybe"] = {v.removesuffix("?") for v in names if v.endswith("?")}
            if names and all(v.endswith("?") for v in names):
                raise Stop(f"{where}: {column} needs a row without the mark ?")
        a, b = line["a"], line["b"]
        if line["what"] not in ("time", "ratio") or not (line["label"] and line["gpu"] and line["experiment"] and line["points"]):
            raise Stop(f"{where}: label, gpu, experiment and points must not be empty, and what is time or ratio")
        if len(set(a)) != len(a) or len(set(b)) != len(b) or set(a) & set(b):
            raise Stop(f"{where}: a row is named twice in a and b")
        if (line["what"] == "time" and (len(a) != 1 or len(b) > 1)) or (line["what"] == "ratio" and (not a or not b or min(len(a), len(b)) > 1)):
            raise Stop(f"{where}: a time needs one row in a and at most one in b; a ratio needs a and b, and only one of them may have several rows")
        if line["old_record"] and line["old_record"] not in OLD_RECORDS:
            raise Stop(f"{where}: the script does not know the record '{line['old_record']}'")
        if not line["old_record"] and (line["old_a"] or line["old_b"]):
            raise Stop(f"{where}: old_a and old_b need an old_record")
        out.append(line)
    return out


class Repetitions:
    """All series: values[gpu, experiment, point, pair, version] = the times in the order of start and repetition."""

    def __init__(self, series):
        self.values = {key: [found[0][0] for _, found in sorted(v.items())] for key, v in series.items()}
        self.pairs = defaultdict(set)     # (gpu, experiment, point, version) -> pair texts
        self.points = defaultdict(set)    # (gpu, experiment) -> points
        for gpu, experiment, point, pair, version in self.values:
            self.pairs[gpu, experiment, point, version].add(pair)
            self.points[gpu, experiment].add(point)

    def there(self, gpu, experiment, point, names, maybe):
        """The names without the ones that may be absent and are absent at this point."""
        for v in maybe:
            if not any((gpu, experiment, p, v) in self.pairs for p in self.points[gpu, experiment]):
                raise Stop(f"{gpu}, {experiment}: the row {v}? is at no point. Correct its name, or take it out of the list")
        return [v for v in names if v not in maybe or (gpu, experiment, point, v) in self.pairs]

    def row(self, gpu, experiment, point, version, other=None):
        """The times of a row: from its pair with the other row if they are timed in turn, else from its series without a pair."""
        have = self.pairs.get((gpu, experiment, point, version), set())
        at = f"{gpu}, {experiment}, point {point}"
        if not have:
            raise Stop(f"{at}: the row {version} is missing")
        if other is None:
            if len(have) > 1:
                raise Stop(f"{at}: the row {version} has a time in each of these pairs: {short(sorted(p or 'none' for p in have))}. Name the other row in b")
            return self.values[gpu, experiment, point, next(iter(have)), version], "alone" if have == {""} else "in turn"
        for pair in have:
            if pair and other in pair.split("|"):
                return self.values[gpu, experiment, point, pair, version], "in turn"
        if "" not in have:
            raise Stop(f"{at}: {version} is timed only in {short(sorted(have))}, and not with {other}")
        return self.values[gpu, experiment, point, "", version], "alone"

    def compare(self, gpu, experiment, point, a, b):
        """The comparison of the best of a with the best of b (one of them is a single row)."""
        candidates = []
        for va in a:
            for vb in b:
                (ta, how_a), (tb, how_b) = self.row(gpu, experiment, point, va, vb), self.row(gpu, experiment, point, vb, va)
                candidates.append((mean(ta if len(a) > 1 else tb), va, vb, ta, tb, how_a if how_a == how_b else "alone"))
        _, va, vb, ta, tb, how = min(candidates, key=lambda c: c[0])
        ab, ba = [x / y for x, y in zip(ta, tb)], [y / x for x, y in zip(ta, tb)]
        return {"gpu": gpu, "experiment": experiment, "point": point, "a": " ".join(a), "b": " ".join(b), "a_row": va, "b_row": vb, "timed": how, "values": len(ab),
                "mean_of_a_over_b": mean(ab), "sd_of_a_over_b": statistics.stdev(ab), "mean_a_over_mean_b": mean(ta) / mean(tb),
                "mean_of_b_over_a": mean(ba), "sd_of_b_over_a": statistics.stdev(ba), "mean_b_over_mean_a": mean(tb) / mean(ta)}


# ---- The records that the paper prints today

def old_times(results, record, cache={}):
    """The runs of a record: for each run, (point, version) -> ms."""
    if (results, record) in cache:
        return cache[results, record]
    how, runs = OLD_RECORDS[record], []
    for run in how["runs"]:
        files, times = sorted((results / record).glob(how["files"].format(run=run))), {}
        if "wide" in how:
            files = [f for f in files if f.name in how["wide"]]
        if len(files) < len(how.get("wide", [1])):
            raise Stop(f"{results / record}: has no file {how['files'].format(run=run)}, or not all")
        for path in files:
            with open(path, encoding="utf-8") as f:
                for r in csv.DictReader((line for line in f if not line.startswith("#")), skipinitialspace=True):
                    if any(r[c] != v for c, v in how.get("where", {}).items()):
                        continue
                    point = how["point"].format(**r)
                    if "wide" in how:
                        found = {version: r[column] for version, column in how["wide"][path.name].items()}
                    else:
                        found = {r[how["version"]]: r[how["time"][0]]}
                    for version, value in found.items():
                        value = float(value or "nan") * (1.0 if "wide" in how else how["time"][1])
                        if value > 0:            # attention: rows that are only checked and not timed have 0 or nothing here
                            if (point, version) in times:
                                raise Stop(f"{path}: {version} at point {point or '-'} is there twice")
                            times[point, version] = value
        runs.append(times)
    cache[results, record] = runs
    return runs


def old_value(results, line, point):
    """The median of the runs, the rows (for "the best of" the one that was the best in most runs), and the rows with the mark ? that the record does not have here."""
    record = line["old_record"]
    runs = old_times(results, record)
    key = "" if OLD_RECORDS[record]["point"] == "" else point

    def time(run, version):
        parts = version.split("+")
        for p in parts:
            if (key, p) not in run:
                raise Stop(f"{line['where']}: the record {record} has no row {p} at point {point}")
        return mean([run[key, p] for p in parts])

    absent = []

    def side(column):
        column = f"old_{column}" if line[f"old_{column}"] else column
        for v in line[f"{column}_maybe"]:
            times = sum((key, v) in run for run in runs)
            if not any(v == version for run in runs for _, version in run):
                raise Stop(f"{line['where']}: the record {record} has the row {v}? at no point")
            if 0 < times < len(runs):
                raise Stop(f"{line['where']}: the record {record} has the row {v}? at point {point} in only {times} of {len(runs)} runs")
            if not times:
                absent.append(v)
        return [v for v in line[column] if v not in absent]

    a, b = side("a"), side("b")
    if line["what"] == "time":
        return statistics.median(time(run, a[0]) for run in runs), a[0], "", absent
    if OLD_RECORDS[record].get("ratio_of_medians"):
        medians = {v: statistics.median(time(run, v) for run in runs) for v in (*a, *b)}
        va, vb = min(a, key=medians.get), min(b, key=medians.get)
        return medians[va] / medians[vb], va, vb, absent
    values, rows = [], []
    for run in runs:
        va, vb = min(a, key=lambda v: time(run, v)), min(b, key=lambda v: time(run, v))
        if (key, f"{vb}/{va}") in run:
            raise Stop(f"{line['where']}: the record {record} has the speedup {vb}/{va}, and not {va}/{vb}")
        values.append(run.get((key, f"{va}/{vb}")) or time(run, va) / time(run, vb))
        rows.append((va, vb))
    return (statistics.median(values), *Counter(rows).most_common(1)[0][0], absent)


# ---- The three tables

def times_table(data, starts, repetitions):
    out = []
    for key in sorted(data.values, key=lambda k: (k[0], k[1], natural(k[2]), k[3], k[4])):
        v = data.values[key]
        by_start = [v[i * repetitions:(i + 1) * repetitions] for i in range(starts)]
        first = [x for s in by_start for x in s[:repetitions // 2]]
        second = [x for s in by_start for x in s[repetitions // 2:]]
        two_positions = key[1].startswith("table3")
        out.append({**dict(zip(("gpu", "experiment", "point", "pair", "version"), key)), "values": len(v), "mean_ms": mean(v), "sd_ms": statistics.stdev(v), "rsd_pct": rsd(v),
                    "rsd_even_pct": rsd([x for s in by_start for x in s[0::2]]) if two_positions else "",
                    "rsd_odd_pct": rsd([x for s in by_start for x in s[1::2]]) if two_positions else "",
                    "min_ms": min(v), "max_ms": max(v), **{f"mean_run{i}_ms": mean(s) for i, s in enumerate(by_start, 1)},
                    "first_half_over_second_half": mean(first) / mean(second)})
    return out


def printed_tables(data, lines, results, problems, notes):
    """speedups: every pair of the files and every ratio of the list. old_new: every line of the list."""
    speedups, old_new, used, absent_at, gaps = {}, [], set(), defaultdict(set), defaultdict(set)

    def comparison(gpu, experiment, point, a, b):
        """The entry of these two sides, in the direction that came first, and whether that is a/b."""
        key, turned = (gpu, experiment, point, tuple(a), tuple(b)), (gpu, experiment, point, tuple(b), tuple(a))
        if key not in speedups and turned not in speedups:
            speedups[key] = {**data.compare(gpu, experiment, point, a, b), "printed": ""}
        return (speedups[key], True) if key in speedups else (speedups[turned], False)

    for gpu, experiment, point, pair, version in data.values:
        if pair and version == pair.split("|")[0]:
            comparison(gpu, experiment, point, [version], [pair.split("|")[1]])

    for line in lines:
        gpu, experiment = line["gpu"], line["experiment"]
        have = data.points.get((gpu, experiment))
        if not have:
            gaps[gpu, experiment].add(line["where"])
            continue
        points = sorted(have, key=natural) if line["points"] == "*" else line["points"].split()
        if line["points"] == "*" and line["old_record"] and OLD_RECORDS[line["old_record"]]["point"]:
            missing = {p for p, _ in old_times(results, line["old_record"])[0]} - have
            if missing:
                gaps[gpu, experiment, " ".join(sorted(missing, key=natural))].add(line["where"])
        rows = []
        for point in points:
            try:
                a, b = (data.there(gpu, experiment, point, line[side], line[f"{side}_maybe"]) for side in ("a", "b"))
                if line["what"] == "time":
                    new, a_row, b_row = mean(data.row(gpu, experiment, point, line["a"][0], *line["b"])[0]), line["a"][0], ""
                else:
                    entry, same = comparison(gpu, experiment, point, a, b)
                    direction = "a/b" if same else "b/a"
                    new = entry["mean_of_a_over_b" if same else "mean_of_b_over_a"]
                    a_row, b_row = (entry["a_row"], entry["b_row"]) if same else (entry["b_row"], entry["a_row"])
                    if direction not in entry["printed"].split():
                        entry["printed"] = " ".join(sorted([*entry["printed"].split(), direction]))
                old, old_a_row, old_b_row, old_absent = old_value(results, line, point) if line["old_record"] else ("", "", "", [])
            except Stop as problem:
                problems.append(f"{problem} (asked for by {line['where']})" if line["where"] not in str(problem) else str(problem))
                continue
            used |= {(gpu, experiment, point, v) for v in (*a, *b)}
            absent = [v for v in (*line["a"], *line["b"]) if v not in (*a, *b)]
            for v in absent:
                absent_at[gpu, experiment, v].add(point)
            note = [f"{word}: {short(names)}" for word, names in (("absent", absent), ("absent in the old record", old_absent)) if names]
            rows.append({**{c: line[c] for c in ("label", "what", "gpu", "experiment")}, "point": point, "a_row": a_row, "b_row": b_row, "old": old, "new": new,
                         "old_a_row": old_a_row, "old_b_row": old_b_row, "old_record": line["old_record"], "note": "; ".join(note)})
        if len(rows) > 1:
            extremes = []
            for word, pick in (("smallest", min), ("largest", max)):
                new, old = pick(rows, key=lambda r: r["new"]), pick(rows, key=lambda r: r["old"])       # without a record every old is empty
                note = (f"old at point {old['point']}, " if line["old_record"] else "") + f"new at point {new['point']}"
                extremes.append({**new, "point": word, **{c: old[c] for c in ("old", "old_a_row", "old_b_row")}, "note": note})
            rows += extremes
        for r in rows:
            r["difference_pct"] = 100.0 * (r["new"] / r["old"] - 1.0) if r["old"] != "" else ""
        old_new += rows

    for (gpu, experiment, *points), where in gaps.items():
        notes.append(f"NOT IN THE INPUT: {gpu}, {experiment}" + (f", points that today's record has: {points[0]}" if points else "") + f" ({len(where)} line(s) of the list)")
    for (gpu, experiment, v), points in absent_at.items():
        notes.append(f"absent, as the list allows: {gpu}, {experiment}, {v} at {len(points)} of {len(data.points[gpu, experiment])} points: {' '.join(sorted(points, key=natural))}")
    unused, groups = defaultdict(set), defaultdict(list)
    for gpu, experiment, point, _, version in data.values:
        if (gpu, experiment, point, version) not in used:
            unused[gpu, experiment, version].add(point)
    for (gpu, experiment, version), points in sorted(unused.items()):
        groups[gpu, experiment, tuple(sorted(points, key=natural))].append(version)
    for (gpu, experiment, points), versions in groups.items():
        notes.append(f"measured, but not in the list: {gpu}, {experiment}, {short(versions)} at {' '.join(points)}")
    return sorted(speedups.values(), key=lambda r: (r["gpu"], r["experiment"], natural(r["point"]), r["a"], r["b"])), old_new, len(set().union(*gaps.values()))


OLD_NEW_COLUMNS = ["label", "what", "gpu", "experiment", "point", "a_row", "b_row", "old", "new", "difference_pct", "old_a_row", "old_b_row", "old_record", "note"]
SPEEDUP_COLUMNS = ["gpu", "experiment", "point", "a", "b", "a_row", "b_row", "timed", "values", "mean_of_a_over_b", "sd_of_a_over_b", "mean_a_over_mean_b",
                   "mean_of_b_over_a", "sd_of_b_over_a", "mean_b_over_mean_a", "printed"]


def write(path, columns, rows, header):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.writelines(f"# {h}\n" for h in header)
        out = csv.DictWriter(f, columns, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)          # floats are written with all digits (the shortest text that gives the same number)


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+", type=Path, help="folders below results/<gpu>/ with run1 to run5")
    p.add_argument("--out", required=True, type=Path, help="folder for the three tables")
    p.add_argument("--list", type=Path, default=here / "repetitions_printed.csv", help="what the paper prints")
    p.add_argument("--records", type=Path, default=here.parent / "results", help="the folder results/ with today's records")
    p.add_argument("--starts", type=int, default=STARTS, help="only for trials with other data: the starts per program")
    p.add_argument("--repetitions", type=int, default=REPETITIONS, help="only for trials with other data: the repetitions per start, an even number")
    args = p.parse_args()
    if args.starts < 1 or args.repetitions < 4 or args.repetitions % 2:
        p.error("--starts must be at least 1, and --repetitions an even number of at least 4")
    trial = (args.starts, args.repetitions) != (STARTS, REPETITIONS)

    problems, notes, series, files = [], [], defaultdict(lambda: defaultdict(list)), []
    for folder in args.folders:
        found = sorted(folder.rglob("*_repetitions.csv"))
        if not found:
            problems.append(f"{folder}: has no file *_repetitions.csv")
        files += found
    for path, times in Counter(f.resolve() for f in files).items():
        if times > 1:
            problems.append(f"{path}: is in {times} of the given folders")
    for path in files:
        try:
            gpu, start = place(path, args.starts)
            read_file(path, gpu, start, series, problems, notes)
        except (Stop, UnicodeDecodeError, csv.Error) as problem:
            problems.append(str(problem) if isinstance(problem, Stop) else f"{path}: {problem}")
    check_series(series, args.starts, args.repetitions, problems)
    lines = []
    try:
        lines = read_list(args.list)
    except (Stop, OSError, csv.Error) as problem:
        problems.append(str(problem))

    if not problems:
        data = Repetitions(series)
        speedups, old_new, missing = printed_tables(data, lines, args.records, problems, notes)
    if problems:
        print(f"STOPPED, nothing is written. {len(problems)} problem(s):", file=sys.stderr)
        print(*(f"  {problem}" for problem in problems), sep="\n", file=sys.stderr)
        return 1

    times = times_table(data, args.starts, args.repetitions)
    header = [f"made by scripts/repetitions_tables.py from {len(files)} files: {args.starts} starts with {args.repetitions} repetitions; no value is left out"]
    if trial:
        header.append(f"A TRIAL, not the rule of the paper ({STARTS} starts with {REPETITIONS} repetitions)")
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "times.csv", list(times[0]), times, header)
    write(args.out / "speedups.csv", SPEEDUP_COLUMNS, speedups, header)
    write(args.out / "old-and-new.csv", OLD_NEW_COLUMNS, old_new, header)
    print(*header, sep="\n")
    print(f"{args.out}: times.csv {len(times)} rows, speedups.csv {len(speedups)} rows, old-and-new.csv {len(old_new)} rows")
    for note, count in Counter(notes).items():
        print(f"  {note}" + (f" ({count} files)" if count > 1 else ""))
    print(f"NOT COMPLETE: {missing} of {len(lines)} lines of the list lack data in the input" if missing else f"complete: all {len(lines)} lines of the list have their values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
