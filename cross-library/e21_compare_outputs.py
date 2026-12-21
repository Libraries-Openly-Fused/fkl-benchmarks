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
"""E21 cross-library pre-processing: the pair comparison of the check pass (CPU only).

  e21_compare_outputs.py <dump CSV>... --csv <pairs CSV> --out <report> [--expect <row>,<row>...]

The dump CSVs are the check pass's e21_cpp_dump.csv, e21_torch_dump.csv, e21_jax_dump.csv and e21_tvm_dump.csv (and e21_triton_dump.csv,
e21_halide_dump.csv of the Triton and Halide rows, E21-TRITON-HALIDE; e21_cpp_dump.csv also holds opencv_percrop and npp, E21-OCV-NPP): one line per output (N, P,
row, sampling, pair, file, bytes, sha256). Every file is read, its sha256 checked against its line, and every row that has a pair is compared
element by element with its pair's output of the same N and P (float32 -> float64): the largest |difference| in output units, whether the
two files are bitwise equal, the number of elements whose difference is above the flag threshold (1e-4, E4's tolerance), and the flag.
A flag is not a verdict (the coordinator, 2026-12-04: the paper decides what is comparable). The pairs: hand_cuda, thrust_per_crop,
thrust_batch, thrust_batch_table, triton, halide and opencv_percrop with fkl (ASYMMETRIC); torch_slices, torch_gather, compile_slices,
compile_gather, jax, tvm and npp with fkl_half_pixel (HALF_PIXEL).
--expect: the rows whose outputs must be there (default: the ten rows of the E21 record, hand_cuda ... tvm); a window that runs only some
rows names them.
Exit 1 if a file is missing or its sha256 differs, if a pair's output is missing, if the samplings of a pair differ, or if an output has NaN.
"""
import argparse
import csv
import hashlib
import sys

import numpy as np

FLAG = 1e-4
EXPECTED_PAIRS = {"hand_cuda": "fkl", "thrust_per_crop": "fkl", "thrust_batch": "fkl", "thrust_batch_table": "fkl", "torch_slices": "fkl_half_pixel",
                  "torch_gather": "fkl_half_pixel", "compile_slices": "fkl_half_pixel", "compile_gather": "fkl_half_pixel",
                  "jax": "fkl_half_pixel", "tvm": "fkl_half_pixel", "triton": "fkl", "halide": "fkl", "opencv_percrop": "fkl",
                  "npp": "fkl_half_pixel"}
RECORD_ROWS = ("hand_cuda", "thrust_per_crop", "thrust_batch", "thrust_batch_table", "torch_slices", "torch_gather", "compile_slices",
               "compile_gather", "jax", "tvm")

ap = argparse.ArgumentParser()
ap.add_argument("dumps", nargs="+")
ap.add_argument("--csv", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--expect", help="comma-separated rows whose outputs must be there (default: the ten rows of the E21 record)")
a = ap.parse_args()
expect = a.expect.split(",") if a.expect else list(RECORD_ROWS)
for r in expect:
    if r not in EXPECTED_PAIRS:
        raise SystemExit(f"--expect: {r} has no pair")

entries = {}   # (row, n, p) -> (sampling, pair, file, bytes, sha256)
problems = []
for path in a.dumps:
    lines = [l for l in open(path) if not l.startswith("#")]
    if any(l.startswith("# INCOMPLETE") for l in open(path)):
        problems.append(f"{path} is INCOMPLETE")
    for r in csv.DictReader(lines):
        entries[(r["row"], int(r["n"]), int(r["positions"]))] = (r["sampling"], r["pair"], r["file"], int(r["bytes"]), r["sha256"])


def load(key):
    sampling, pair, f, nbytes, sha = entries[key]
    data = open(f, "rb").read()
    if len(data) != nbytes or hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit(f"{f}: its size or sha256 is not the dump CSV's")
    n = key[1]
    out = np.frombuffer(data, dtype="<f4").reshape(n, 3, 224, 224)
    if np.isnan(out).any():
        problems.append(f"{f} has NaN")
    return out


rows_out = []
report = []
for (row, n, p) in sorted(entries, key=lambda k: (k[1], k[2], list(EXPECTED_PAIRS).index(k[0]) if k[0] in EXPECTED_PAIRS else -1)):
    pair = entries[(row, n, p)][1]
    if not pair or pair == "-":
        continue
    if EXPECTED_PAIRS.get(row) != pair:
        problems.append(f"{row}: its pair is {pair}, not {EXPECTED_PAIRS.get(row)}")
    if (pair, n, p) not in entries:
        problems.append(f"{row} N {n} P{p}: the output of its pair {pair} is missing")
        continue
    if entries[(pair, n, p)][0] != entries[(row, n, p)][0]:
        problems.append(f"{row} N {n} P{p}: the sampling {entries[(row, n, p)][0]} is not its pair's {entries[(pair, n, p)][0]}")
    x, y = load((row, n, p)), load((pair, n, p))
    d = np.abs(x.astype(np.float64) - y.astype(np.float64))
    m = float(d.max())
    bitwise = x.tobytes() == y.tobytes()
    above = int((d > FLAG).sum())
    flagged = "yes" if not m <= FLAG else "no"
    rows_out.append((n, p, row, pair, entries[(row, n, p)][0], m, "yes" if bitwise else "no", above, d.size, FLAG, flagged))
    report.append(f"N {n:3d} P{p}  {row:16s} vs {pair:15s}: max |diff| {m:.3e} output units, bitwise {'yes' if bitwise else 'no '}, "
                  f"{above} of {d.size} elements above {FLAG:g}{'  FLAGGED' if flagged == 'yes' else ''}")
for row in expect:
    for n in sorted({k[1] for k in entries}):
        for p in (0, 1):
            if (row, n, p) not in entries:
                problems.append(f"{row} N {n} P{p}: no output in the dump CSVs")

with open(a.csv, "w", newline="") as f:
    f.write("# experiment: E21 cross-library pre-processing: every row against its pair, from the check pass's outputs\n")
    f.write(f"# sources: {' '.join(a.dumps)}\n")
    w = csv.writer(f)
    w.writerow(["n", "positions", "row", "pair", "sampling", "max_abs_diff", "bitwise_equal", "elements_above_flag", "elements", "flag_threshold", "flagged"])
    w.writerows(rows_out)
with open(a.out, "w") as f:
    f.write("E21 check pass: every row against its pair (output units)\n" + "\n".join(report) + "\n")
    f.write("problems: " + ("none" if not problems else "\n  " + "\n  ".join(problems)) + "\n")
print("\n".join(report))
print("problems: " + ("none" if not problems else "; ".join(problems)))
sys.exit(1 if problems else 0)
