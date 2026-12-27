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
"""E21 cross-library pre-processing: the harness of the Python programs (e21_torch.py, e21_jax.py, e21_tvm.py, e21_triton.py).

It holds what every Python program of E21 does the same way, and NO call of a library that a row measures:
  - the frame: the file of the run (E21_FRAME, written by e21_cross_library_cu), read as bytes, checked against E21_FRAME_SHA256 (required);
  - the positions: P0 = the first N of E20's table of 150, P1 = P0 moved by (-7, -5), every crop inside the frame (as the C++ program),
    and P2 = P0 moved by (-3, -2), the first call of every row at every N (never checked or timed: torch.compile's graph specialised on
    the first positions is then specialised on P2, whose guards fail for P0 and P1);
  - the host references in double (numpy): the half-pixel bilinear resize of every crop (fklb::resizeBilinear's HALF_PIXEL), then the chain;
    and the same with ASYMMETRIC sampling (fklb::resizeBilinear's ASYMMETRIC, FKL's default; the rows paired with fkl, e21_triton.py);
  - the timing loop of rule 6: untimed calls of the row for at least 0.5 s, then 20 calls alternating P0 and P1 (P0 first), each the host
    steady clock (time.perf_counter_ns) around ONE call plus the row's full synchronisation; the NVTX range of the call is pushed BEFORE the
    clock starts and popped AFTER it stops;
  - NVTX: nvtxRangePushA and nvtxRangePop of libnvtx3interop.so.1 of the CUDA 13.4.3 toolkit, through ctypes (no package in any venv);
  - the CSV files: "# key: value" header lines (the experiment, the notes, the versions, the pip freeze of the venv), one header row, the rows;
    a program that stops with an exception leaves "# INCOMPLETE ..." as the last line of every open file;
  - the check pass (E21_DUMP_DIR): the outputs as .f32 files (float32, little endian, N x 3 x 224 x 224) with their sha256.
Every row is a function of its own program; this module only calls it.
"""
import ctypes
import hashlib
import importlib.metadata
import os
import platform
import subprocess
import sys
import time

import numpy as np

SRC_W, SRC_H, CROP, OUT, MAX_CROPS = 3840, 2160, 280, 224, 150
SHIFT = (-7, -5)                     # P1 = P0 + SHIFT, (dx, dy)
FIRST = (-3, -2)                     # P2 = P0 + FIRST: the first call of every row at every N, never checked or timed
ALPHA = 0.3                          # E4's constants, as float32 values in every row
SUBV = (1.0, 4.0, 3.2)
DIVV = (3.2, 0.6, 11.8)
CROP_COUNTS = (10, 150)
TIMED_CALLS = 20                     # in one start of the program: 5 starts make the 100 repetitions of a row
WARM_UP_S = 0.5
FLAG = 1e-4                          # output units: a difference above it is flagged (E4's tolerance); a flag is not a verdict
NVTX_LIB = "/home/oscar/tfkl-bench/toolchains/cuda-13.4.3/targets/x86_64-linux/lib/libnvtx3interop.so.1"
HERE = os.path.dirname(os.path.abspath(__file__))


def position_sets():
    """P0 (E20's table of 150), P1 = P0 + SHIFT and P2 = P0 + FIRST, as lists of (x, y) host integers; every crop must lie inside the frame."""
    sx, sy = (0, 320, 0, 320, 192), (0, 0, 200, 200, 100)
    p0 = []
    for i in range(MAX_CROPS):
        c, r, k = i % 6, (i // 6) % 5, i // 30
        p0.append((64 + 600 * c + sx[k], 64 + 400 * r + sy[k]))
    p1 = [(x + SHIFT[0], y + SHIFT[1]) for x, y in p0]
    p2 = [(x + FIRST[0], y + FIRST[1]) for x, y in p0]
    for s, p in enumerate((p0, p1, p2)):
        for i, (x, y) in enumerate(p):
            if x < 0 or y < 0 or x + CROP > SRC_W or y + CROP > SRC_H:
                raise SystemExit(f"crop {i} of P{s} is not inside the frame")
    return p0, p1, p2


def read_frame():
    """The frame of the run: E21_FRAME, whose sha256 must be E21_FRAME_SHA256. Returns (2160 x 3840 x 3 uint8 array, sha256)."""
    path, want = os.environ.get("E21_FRAME"), os.environ.get("E21_FRAME_SHA256")
    if not path or not want:
        raise SystemExit("E21_FRAME and E21_FRAME_SHA256 must be set")
    data = open(path, "rb").read()
    sha = hashlib.sha256(data).hexdigest()
    if sha != want:
        raise SystemExit(f"the frame {path} has sha256 {sha}, not E21_FRAME_SHA256 {want}")
    if len(data) != SRC_W * SRC_H * 3:
        raise SystemExit(f"the frame {path} has {len(data)} bytes, not {SRC_W * SRC_H * 3}")
    return np.frombuffer(data, dtype=np.uint8).reshape(SRC_H, SRC_W, 3).copy(), sha


def listed(env, value):
    e = os.environ.get(env)
    return e is None or str(value) in e.split(",")


def validate_list(env, allowed):
    """A value of a list variable that names nothing stops the program (exit 2)."""
    e = os.environ.get(env)
    if e is None:
        return
    for v in e.split(","):
        if v not in [str(a) for a in allowed]:
            print(f"{env}: '{v}' is not one of {list(allowed)}", file=sys.stderr)
            sys.exit(2)


class Nvtx:
    """nvtxRangePushA / nvtxRangePop of the toolkit's NVTX interop library (a no-op unless a tool such as nsys is attached)."""

    def __init__(self):
        self.lib = ctypes.CDLL(NVTX_LIB)
        self.lib.nvtxRangePushA.argtypes = [ctypes.c_char_p]
        self.lib.nvtxRangePushA.restype = ctypes.c_int
        self.lib.nvtxRangePop.restype = ctypes.c_int

    def push(self, name):
        self.lib.nvtxRangePushA(name.encode())

    def pop(self):
        self.lib.nvtxRangePop()


def driver_cuda_version():
    """cuDriverGetVersion of libcuda.so.1 (no cuInit, no context)."""
    v = ctypes.c_int()
    ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(v))
    return f"{v.value // 1000}.{v.value % 1000 // 10} ({v.value})"


def gpu_name():
    """The name of the first visible GPU (cuDeviceGetName of libcuda.so.1; cuInit makes no context)."""
    cuda, device, name = ctypes.CDLL("libcuda.so.1"), ctypes.c_int(), ctypes.create_string_buffer(256)
    if cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device), 0) or cuda.cuDeviceGetName(name, len(name), device):
        return "none"
    return name.value.decode()


def header_lines(experiment, notes, versions):
    """The '# key: value' lines of every CSV file of a Python program."""
    lines = [f"# experiment: {experiment}", f"# notes: {notes}"]
    try:
        commit = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", HERE, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
        lines.append(f"# repo: fkl-benchmarks {commit}{'-dirty' if dirty else ''}")
    except OSError:
        lines.append("# repo: unknown")
    script = os.path.abspath(sys.argv[0])
    lines.append(f"# script: {script} sha256 {hashlib.sha256(open(script, 'rb').read()).hexdigest()}")
    lines.append(f"# harness: {os.path.abspath(__file__)} sha256 {hashlib.sha256(open(__file__, 'rb').read()).hexdigest()}")
    lines.append(f"# python: {platform.python_version()} ({sys.executable})")
    lines.append(f"# gpu: {gpu_name()}")
    lines.append(f"# cuda driver api: {driver_cuda_version()}")
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.machine())
    lines.append(f"# cpu: {cpu}; os: {platform.platform()}")
    for k, v in versions.items():
        lines.append(f"# {k}: {v}")
    # the venv's installed distributions (what pip freeze lists; read with importlib.metadata, since a uv venv need not hold pip)
    for d in sorted(importlib.metadata.distributions(), key=lambda d: d.metadata["Name"].lower()):
        lines.append(f"# pip freeze: {d.metadata['Name']}=={d.version}")
    return lines


def package_versions(names):
    out = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = "not installed"
    return out


class Csv:
    """One CSV file: the header lines, the header row, then rows. Left with '# INCOMPLETE ...' when the program stops with an exception."""

    open_files = []

    def __init__(self, path, header, columns):
        if os.path.exists(path):
            raise SystemExit(f"{path} exists: nothing is overwritten")
        self.f = open(path, "w")
        self.columns = columns
        self.rows = 0
        for line in header:
            self.f.write(line + "\n")
        self.f.write(",".join(columns) + "\n")
        self.f.flush()
        Csv.open_files.append(self)

    def row(self, *values):
        if len(values) != len(self.columns):
            raise RuntimeError("Csv.row: the number of values is not the number of columns")
        self.f.write(",".join(repr(v) if isinstance(v, float) else str(v) for v in values) + "\n")
        self.f.flush()
        self.rows += 1

    @staticmethod
    def mark_incomplete():
        for c in Csv.open_files:
            if not c.f.closed:
                c.f.write(f"# INCOMPLETE: the program stopped with an error after {c.rows} rows; do not use this file\n")
                c.f.close()


class Repetitions:
    """<program>_repetitions.csv: every timed call of the program's rows in the format of all the experiments (common/repetitions_csv.h). A row of
    E21 is timed alone, so the column pair is empty, and an interval is one call. The file is made with the first values: a run that times nothing
    leaves none."""

    def __init__(self, path, header):
        self.path, self.header, self.csv = path, header, None

    def alone(self, point, version, times_ms):
        if self.csv is None:
            self.csv = Csv(self.path, self.header, ["experiment", "point", "pair", "version", "repetition", "time_ms", "calls"])
        for i, ms in enumerate(times_ms):
            self.csv.row("table3", point, "", version, i, float(ms), 1)


def half_pixel_reference(frame, pos):
    """The scalar half-pixel bilinear resize of every crop in double (fklb::resizeBilinear with HALF_PIXEL: (x + 0.5) * 1.25 - 0.5, not less
    than 0; the second neighbour not beyond the last pixel), then RGB to BGR, * 0.3, - sub, / div in double with the float32 constants.
    Returns N x 3 x 224 x 224 float64."""
    scale = CROP / OUT
    f = np.maximum((np.arange(OUT) + 0.5) * scale - 0.5, 0.0)
    i1 = np.floor(f).astype(np.int64)
    a = f - i1
    last = i1 >= CROP - 1
    i1[last], a[last] = CROP - 1, 0.0
    i2 = np.minimum(i1 + 1, CROP - 1)
    alpha = float(np.float32(ALPHA))
    sub = np.array(SUBV, np.float32).astype(np.float64)
    div = np.array(DIVV, np.float32).astype(np.float64)
    out = np.empty((len(pos), 3, OUT, OUT))
    for n, (x, y) in enumerate(pos):
        c = frame[y:y + CROP, x:x + CROP].astype(np.float64)
        rows = c[i1] * (1 - a)[:, None, None] + c[i2] * a[:, None, None]
        r = rows[:, i1] * (1 - a)[None, :, None] + rows[:, i2] * a[None, :, None]   # 224 x 224 x 3, RGB
        out[n] = ((r[..., ::-1] * alpha - sub) / div).transpose(2, 0, 1)
    return out


def asymmetric_reference(frame, pos):
    """The scalar ASYMMETRIC bilinear resize of every crop in double (fklb::resizeBilinear with ASYMMETRIC: x * 1.25, not less than 0; the
    second neighbour not beyond the last pixel), then RGB to BGR, * 0.3, - sub, / div in double with the float32 constants (the C++ program's
    reference of the rows paired with fkl). Returns N x 3 x 224 x 224 float64."""
    scale = CROP / OUT
    f = np.maximum(np.arange(OUT) * scale, 0.0)
    i1 = np.floor(f).astype(np.int64)
    a = f - i1
    last = i1 >= CROP - 1
    i1[last], a[last] = CROP - 1, 0.0
    i2 = np.minimum(i1 + 1, CROP - 1)
    alpha = float(np.float32(ALPHA))
    sub = np.array(SUBV, np.float32).astype(np.float64)
    div = np.array(DIVV, np.float32).astype(np.float64)
    out = np.empty((len(pos), 3, OUT, OUT))
    for n, (x, y) in enumerate(pos):
        c = frame[y:y + CROP, x:x + CROP].astype(np.float64)
        rows = c[i1] * (1 - a)[:, None, None] + c[i2] * a[:, None, None]
        r = rows[:, i1] * (1 - a)[None, :, None] + rows[:, i2] * a[None, :, None]   # 224 x 224 x 3, RGB
        out[n] = ((r[..., ::-1] * alpha - sub) / div).transpose(2, 0, 1)
    return out


def max_abs_diff(out, ref):
    d = np.abs(out.astype(np.float64) - ref)
    return float("nan") if np.isnan(d).any() else float(d.max())


def dump_output(dump_dir, row, n, s, pair, out, dump_csv, sampling="HALF_PIXEL"):
    """The check pass: one output as <dump_dir>/<row>_N<n>_P<s>.f32 (float32, N x 3 x 224 x 224) and its line in the dump CSV (with the
    row's sampling: HALF_PIXEL for the rows paired with fkl_half_pixel, ASYMMETRIC for those paired with fkl)."""
    path = os.path.join(dump_dir, f"{row}_N{n}_P{s}.f32")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists: nothing is overwritten")
    a = np.ascontiguousarray(out, dtype="<f4")
    if a.shape != (n, 3, OUT, OUT):
        raise SystemExit(f"{row}: the output has the shape {a.shape}, not {(n, 3, OUT, OUT)}")
    a.tofile(path)
    dump_csv.row(n, s, row, sampling, pair, path, a.nbytes, hashlib.sha256(open(path, "rb").read()).hexdigest())


def time_row(name, n, call, sync, positions, nvtx, calls_csv, repetitions):
    """Rule 6: untimed calls of the row for at least WARM_UP_S, then TIMED_CALLS calls alternating P0 and P1 (P0 first), each timed with
    the host steady clock around ONE call plus the row's full synchronisation, inside an NVTX range pushed before the clock and popped after.
    call(pos) returns the output; sync(output) waits for it. After the last call, repetitions (a Repetitions) gets every time.
    Returns (mean_us, min_us, max_us, warmup_calls, warmup_ms)."""
    warm = 0
    w0 = time.perf_counter_ns()
    while time.perf_counter_ns() - w0 < WARM_UP_S * 1e9:
        sync(call(positions[warm % 2]))
        warm += 1
    warm_ms = (time.perf_counter_ns() - w0) / 1e6
    times, times_ms = [], []
    for c in range(TIMED_CALLS):
        s = c % 2
        p = positions[s]
        nvtx.push(f"call:{name}:{n}:P{s}")      # before the clock starts
        t0 = time.perf_counter_ns()
        out = call(p)
        sync(out)
        t1 = time.perf_counter_ns()
        nvtx.pop()                               # after the clock stops
        del out
        us = (t1 - t0) / 1e3
        times.append(us)
        times_ms.append((t1 - t0) / 1e6)
        calls_csv.row(n, name, c, s, us)
    repetitions.alone(n, name, times_ms)
    return sum(times) / len(times), min(times), max(times), warm, warm_ms
