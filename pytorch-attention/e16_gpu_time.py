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
"""E16: the two kinds of starts of the Python programs, the counterpart of common/gpu_time.h (which describes them): the whole call, or, with E16_GPU_TIME=<libe16_gpu_time.so>, the GPU time from CUPTI
(common/gpu_time.cpp). E16_GPU_TIME_MODE: concurrent (the default) or serial.

EVERY PROGRAM IMPORTS THIS MODULE BEFORE TORCH. The library is linked to the CUPTI of the toolkit, libcupti.so.13; after torch it would get the one of torch's wheel, which has the same name, and it stops if
the version is another one. torch still opens the one of its wheel, by its path: then both are in the process, and nothing uses that one. For the same reason no program may use torch.profiler in a start for the
GPU time."""
import ctypes
import os
import sys

USED = bool(os.environ.get("E16_GPU_TIME"))
ATTEMPTS = 3   # GpuTime::ATTEMPTS
MODE = os.environ.get("E16_GPU_TIME_MODE", "concurrent")
LINE = ("# WHOLE CALL: time_ms_* = the time per call of blocks of back-to-back calls between two CUDA events; if the CPU needs longer to start a call than the GPU to run it, this is the time of the CPU; "
        "single_ms_median = one synchronised call; start_us_per_call = CPU time to start one call (the median of the blocks; every block is in the file "
        "*_start_repetitions.csv). No profiler runs in this process, so the columns kernels and kernel_facts are empty: the starts for the GPU time count the operations")

if USED:
    if "torch" in sys.modules:
        raise SystemExit("e16_gpu_time.py must be imported before torch")
    if MODE not in ("serial", "concurrent"):
        raise SystemExit(f"E16_GPU_TIME_MODE is {MODE}, not serial or concurrent")
    _library = ctypes.CDLL(os.environ["E16_GPU_TIME"])
    for _name in ("open", "on", "block", "off", "names"):
        getattr(_library, "e16_gpu_time_" + _name).restype = ctypes.c_char_p
    _library.e16_gpu_time_overlap.restype = ctypes.c_double


def _check(problem):
    if problem:
        raise RuntimeError("GPU time: " + problem.decode())


if USED:
    _check(_library.e16_gpu_time_open(int(MODE == "concurrent")))
    LINE = (f"# GPU TIME (CUPTI {_library.e16_gpu_time_version()}, {MODE}): time_ms_* = the time in which at least one GPU operation of a call (kernels, copies, sets) runs, in the records of CUPTI, not the "
            "time of its block (without overlap the sum of their durations; an overlap is in the column note); single_ms_median and start_us_per_call are empty; kernels = GPU operations per call, "
            "kernel_facts = their names; max_abs_err and mean_abs_err are the larger ones of two checks: a call before the tracing and the last traced call")


def on():
    """Before the warm-up of a row, with an idle GPU."""
    _check(_library.e16_gpu_time_on())


def block():
    """Before the first call of a block, with an idle GPU."""
    _check(_library.e16_gpu_time_block())


def off(calls, blocks, failed):
    """After the last block, with an idle GPU: (the GPU time of every block of `calls` calls in ms, or nothing; the names of the operations of one call: Memcpy, Memset, or the full name of the kernel;
    the text for the column note). Nothing: the records of CUPTI are not complete, and the reason is appended to `failed`, the list of the attempts before. Then the row is measured again at once, warm-up and
    blocks, ATTEMPTS times at most (GpuTime::off of common/gpu_time.h)."""
    ms = (ctypes.c_double * blocks)()
    why = _library.e16_gpu_time_off(calls, ms)
    if why:
        failed.append(f"attempt {len(failed) + 1}: {why.decode()}")
        return [], [], f"NO GPU TIME in {len(failed)} attempts ({'; '.join(failed)})"
    overlap = _library.e16_gpu_time_overlap()
    note = [f"GPU time from attempt {len(failed) + 1} ({'; '.join(failed)})"] if failed else []
    flushes = _library.e16_gpu_time_flushes()
    note += [f"the last records came with flush {flushes}"] if flushes > 1 else []
    note += [f"the GPU operations overlap: in {100 * overlap:.3g} % of the GPU time another one ran too"] if overlap >= 0.001 else []
    return list(ms), _library.e16_gpu_time_names().decode().split("\n"), "; ".join(note)
