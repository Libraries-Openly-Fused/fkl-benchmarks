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
"""E16 on the B300 (compute capability 10.3): FlashInfer 0.7.8 with its own choice of a back-end and with its own kernels on tensor memory, in bf16 and in FP8. On an H200 (9.0): its own choice in FP8.

  python -W ignore pytorch-attention/e16_flashinfer_b300.py --compile-only [--rows ...] [--dims 64,128] [--causal 0,1] [--keep-kernels DIR]                             (before the timed runs)
  python -W ignore pytorch-attention/e16_flashinfer_b300.py --out e16_flashinfer_b300.csv --input-dir <E16_INPUT_DIR of an E16 program> --fp8-input-dir <E16_FP8_INPUT_DIR of e16_fp8_cu>
      [--rows ...] [--tokens 262144] [--rotate 0] [--profile]
  python -W ignore pytorch-attention/e16_flashinfer_b300.py --own-choice-test ...     (on any GPU: only the rows flashinfer_bf16 and flashinfer_fp8; the CSV says TEST)

On compute capability 9.0, which has no tensor memory, the same commands run flashinfer_fp8: there the library has a kernel for it (back-end fa3, both products in FP8), which it compiles with nvcc.
flashinfer_bf16 runs there only if --rows names it: it is the row flashinfer of e16_flashinfer.py, whose three rows need no change on that GPU. The rows with tmem in their names do not exist there.

The environment is the one of e16_flashinfer.md; nothing is added to its 56 packages. Rows, all with Q, K and V of one type:
  flashinfer_bf16                       backend="auto": the library chooses. In 0.7.8 on 10.3 that is cuDNN for D = 128, if its version takes the lengths as they are (9.24 does), and fa2 for D = 64
  flashinfer_fp8                        backend="auto" with Q, K and V in e4m3 and one scale each. In 0.7.8 that is fa2, which has no such kernel: the row then has the library's message. On 9.0 it
                                        is fa3, which has it
  flashinfer_tmem_bf16                  backend="cute-dsl", the library's kernels on tensor memory. The wrapper has two: "fmha" (cute_dsl/attention/fmha) for D = 128, "modular" (cute_dsl/attention/prefill.py) else
  flashinfer_tmem_fp8                   the same with Q, K and V in e4m3, always with the kernel fmha. For D = 64 the wrapper refuses scales, so the row calls the library's function cute_dsl_fmha_ragged_prefill
Three more rows, that run only if --rows names them:
  flashinfer_tmem_bf16@fmha             the kernel that the wrapper does not take for this D, through the library's function under it (fmha) or its other wrapper BatchPrefillCuteDSLWrapper (modular). A name that
  flashinfer_tmem_bf16@modular          is the wrapper's own choice for a D is left out there, because flashinfer_tmem_bf16 is that row: @fmha runs for D = 64 and @modular for D = 128
  flashinfer_tmem_bf16_epilogue_fused   O * a + b inside the modular kernel, for both D: a variant of the user (AffineAttention below). Its counterpart is the same kernel without the step: flashinfer_tmem_bf16 for
                                        D = 64, flashinfer_tmem_bf16@modular for D = 128. a and b are CONSTANTS OF THE KERNEL: the prefill kernel of 0.7.8 does not hand the values of a call to this hook

Inputs, scales, references and the FP8 check input are those of e16_flashinfer.py and e16_flashinfer_prims.py; timing, repetitions, columns and errors those of e16_baselines.py.

A TIMED CALL NEVER COMPILES. The modules that nvcc makes (fa2) have to be in the library's cache: --compile-only makes them, and a timed run stops if one is missing. The kernels of cute-dsl have no such cache:
every process compiles them again, before its first timed row, with one small call of every selected row. Kernels are counted before and after every timed row, and the program stops if one was added. The CSV has
the checksum of every kernel: the same package versions give the same file for the same architecture.

NO DOWNLOAD. For D = 128 cute-dsl first asks NVIDIA's server for a ready kernel. FLASHINFER_DSL_FMHA_LOCAL_DIR, set by this program to an empty folder, makes it look there instead, find nothing and compile its
own source. It looks again in every call; the CPU time of a call is in the column start_us_per_call.
"""
import e16_gpu_time   # before torch

import argparse
import atexit
import csv
import datetime
import math
import os
import shutil
import tempfile
import time

SCRATCH = tempfile.mkdtemp(prefix="e16_flashinfer_b300_")
atexit.register(shutil.rmtree, SCRATCH, ignore_errors=True)
KERNELS, NO_KERNELS = os.path.join(SCRATCH, "kernels"), os.path.join(SCRATCH, "no_ready_kernels")
os.mkdir(KERNELS)
os.mkdir(NO_KERNELS)
# before the imports: the CuTe DSL keeps a copy of every kernel that it compiles, for its checksum, and finds no ready kernel
os.environ.update(CUTE_DSL_KEEP="cubin", CUTE_DSL_DUMP_DIR=KERNELS, FLASHINFER_DSL_FMHA_LOCAL_DIR=NO_KERNELS)

import cutlass.cute as cute  # noqa: E402
import flashinfer  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from flashinfer.attention.cute_dsl.fmha import cute_dsl_fmha_ragged_prefill  # noqa: E402
from flashinfer.cute_dsl.attention import AttentionVariant, BatchPrefillCuteDSLWrapper  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

from e16_baselines import COLUMNS, Repetitions, check_and_measure, clean, cpu_limit, errors, file_sha256, flops, reference  # noqa: E402
from e16_flashinfer import cached_libraries, header_lines, message_of, module_facts, nvcc_options, tile_of, why_compile  # noqa: E402
from e16_flashinfer_prims import program_commit  # noqa: E402
from e16_fp8_baselines import PEAKED, PEAKED_OUTPUT, name_of  # noqa: E402

E4M3, BF16 = torch.float8_e4m3fn, torch.bfloat16
OWN_CHOICE = ["flashinfer_bf16", "flashinfer_fp8"]   # the rows for every GPU
HOPPER_ROWS = ["flashinfer_fp8"]   # the default of --rows on compute capability 9.0
ROWS = OWN_CHOICE + ["flashinfer_tmem_bf16", "flashinfer_tmem_fp8"]   # the default of --rows
MORE_ROWS = ["flashinfer_tmem_bf16@fmha", "flashinfer_tmem_bf16@modular", "flashinfer_tmem_bf16_epilogue_fused"]   # only if --rows names them
WORKSPACE = 128 * 1024 * 1024   # bytes, the size that the library's documentation recommends


class AffineAttention(AttentionVariant):
    """The variant that the user writes for the fused o * a + b (GPU code): the library's own last step, output * scale / (sum of the row), then a and b, in fp32 and before the output is rounded to bf16."""

    has_output_transform = True

    def __init__(self, a, b):
        self.a, self.b = a, b

    @cute.jit
    def transform_output(self, output, batch_idx, qo_idx, qo_head_idx, m, rcp_d, scale):
        return output * rcp_d * scale * self.a + self.b


def own_kernel(d):
    """Which of its two kernels on tensor memory the wrapper takes for this D, without a window and a variant (_cute_dsl_use_fmha in plan(), flashinfer/prefill.py)."""
    return "fmha" if d == 128 else "modular"


def rows_for(selected, d, peaked=False):
    """The selected rows that run for this D: without the @ row that is the wrapper's own choice, and for the check input only the FP8 rows."""
    return [name for name in selected if name != f"flashinfer_tmem_bf16@{own_kernel(d)}" and (name.endswith("_fp8") or not peaked)]


def new_kernels():
    """How many kernels the CuTe DSL has compiled since the last question, for whichever library, from the copies that it keeps. The copies are removed."""
    files = os.listdir(KERNELS)
    for file in files:
        os.remove(os.path.join(KERNELS, file))
    return len(files)


def compiled_kernels():
    """How many kernels cute-dsl has compiled in this process, from the counters of the library's own caches."""
    from flashinfer.cute_dsl.attention.fmha.compile import compile_cute_dsl_fmha_kernel
    from flashinfer.cute_dsl.attention.wrappers.batch_prefill import _get_compiled_prefill_kernel
    return compile_cute_dsl_fmha_kernel.cache_info().misses + _get_compiled_prefill_kernel.cache_info().misses


def nvcc_modules(rows, dev):
    """(row, D) -> the library's description (JitSpec) of the module that nvcc compiles for the row, for those of `rows` with the library's own choice that need one. Nothing is compiled or loaded: with
    FLASHINFER_DISABLE_JIT the call that would do it raises MissingJITCacheError with the description. cuDNN needs none, and a refusal is no error here: the row will have the library's message."""
    from flashinfer.jit import MissingJITCacheError
    if shutil.which("ninja") is None:
        raise SystemExit("ninja is not in PATH, and the library compiles with it: add the bin folder of the environment with FlashInfer")
    if "FLASHINFER_DISABLE_JIT" in os.environ:
        raise SystemExit("unset FLASHINFER_DISABLE_JIT: with it the library refuses the modules of its own cache too")
    workspace, offsets, modules = torch.empty(WORKSPACE, dtype=torch.uint8, device=dev), torch.tensor([0, 512], dtype=torch.int32, device=dev), {}
    os.environ["FLASHINFER_DISABLE_JIT"] = "1"
    for name, d in [(name, d) for name, d in rows if name in OWN_CHOICE]:
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD")
        kind = E4M3 if name.endswith("_fp8") else BF16
        try:
            wrapper.plan(offsets, offsets, 1, 1, d, q_data_type=kind, kv_data_type=kind, o_data_type=BF16)
        except MissingJITCacheError as e:
            modules[name, d] = e.spec
        except Exception as e:  # noqa: BLE001
            print(f"{name} D={d}: plan() refuses it: {message_of(e)}", flush=True)
        else:
            if wrapper._backend != "cudnn":
                raise SystemExit(f"{name}, D={d}: the library has the module of {wrapper._backend} already compiled (package flashinfer-jit-cache?). The kernels of this program must come from its own "
                                 "compilation: remove that package")
    del os.environ["FLASHINFER_DISABLE_JIT"]
    return modules


def prepare(name, workspace, offsets, d, seq, causal, q, k, v, o, scales, a, b):
    """What the user writes for one row: the objects and plan(), once per configuration, and the timed call as a function. Returns (call, what it is)."""
    sq, sk, sv = scales
    # one wrapper of the library per row; its default for enable_pdl is True on this GPU, and the function under it gets the same
    if name == "flashinfer_bf16":
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD")
        wrapper.plan(offsets, offsets, 1, 1, d, causal=causal, q_data_type=BF16, kv_data_type=BF16)
        return lambda: wrapper.run(q, k, v, out=o), f'backend="auto", which takes {wrapper._backend}'
    if name == "flashinfer_fp8":
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD")
        wrapper.plan(offsets, offsets, 1, 1, d, causal=causal, q_data_type=E4M3, kv_data_type=E4M3, o_data_type=BF16)
        if wrapper._backend == "fa3":   # 0.7.8 hands the scales to this kernel only as further arguments, one per head (as in its tests/attention/test_hopper_fp8_attention.py). The keywords do not reach it
            sq, sk, sv = (torch.tensor([x], dtype=torch.float32, device=q.device) for x in scales)
            return lambda: wrapper.run(q, k, v, sq, sk, sv, out=o), 'backend="auto", which takes fa3'
        return lambda: wrapper.run(q, k, v, q_scale=sq, k_scale=sk, v_scale=sv, out=o), f'backend="auto", which takes {wrapper._backend}'
    if name == "flashinfer_tmem_bf16":
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD", backend="cute-dsl")
        wrapper.plan(offsets, offsets, 1, 1, d, causal=causal, q_data_type=BF16, kv_data_type=BF16)
        return lambda: wrapper.run(q, k, v, out=o), 'backend="cute-dsl"'
    if name == "flashinfer_tmem_fp8" and own_kernel(d) == "fmha":
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD", backend="cute-dsl")
        wrapper.plan(offsets, offsets, 1, 1, d, causal=causal, q_data_type=E4M3, kv_data_type=E4M3, o_data_type=BF16)
        return lambda: wrapper.run(q, k, v, q_scale=sq, k_scale=sk, v_scale=sv, out=o), 'backend="cute-dsl"'
    if name in ("flashinfer_tmem_fp8", "flashinfer_tmem_bf16@fmha"):

        def call():   # max_qo_len and max_kv_len: without them the function reads the offsets back from the GPU in every call
            cute_dsl_fmha_ragged_prefill(q, k, v, o, offsets, offsets, is_causal=causal, scale_q=sq, scale_k=sk, scale_v=sv, max_qo_len=seq, max_kv_len=seq, enable_pdl=True)
            return o

        return call, "cute-dsl, the library's function cute_dsl_fmha_ragged_prefill" + (", because its wrapper refuses the scales for this D" if name == "flashinfer_tmem_fp8" else "")
    if name == "flashinfer_tmem_bf16@modular":
        wrapper = BatchPrefillCuteDSLWrapper(workspace)
        wrapper.plan(offsets, offsets, 1, 1, d, causal=causal, q_data_type=BF16, kv_data_type=BF16)
        return lambda: wrapper.run(q, k, v, out=o), "cute-dsl, the library's wrapper BatchPrefillCuteDSLWrapper"
    if name == "flashinfer_tmem_bf16_epilogue_fused":
        wrapper = BatchPrefillCuteDSLWrapper(workspace)
        wrapper.plan(offsets, offsets, 1, 1, d, causal=causal, q_data_type=BF16, kv_data_type=BF16, variant=AffineAttention(a, b))
        return lambda: wrapper.run(q, k, v, out=o), f"cute-dsl, the library's wrapper BatchPrefillCuteDSLWrapper with the variant AffineAttention; a = {a} and b = {b} are constants of the kernel"
    raise ValueError(name)


def first_calls(selected, configs, dev, a, b, keep):
    """One small call of every row, D and mask: cute-dsl compiles its kernels here. Returns (one line for each, with the checksum of a new kernel or the library's message; (row, D, mask) -> that message for the
    refused ones, which the run does not try again: a kernel that does not compile would be compiled in every call). keep: a folder for the kernels."""
    lines, refused, seq, bh = [], {}, 512, 2
    workspace, offsets = torch.empty(WORKSPACE, dtype=torch.uint8, device=dev), torch.arange(0, bh + 1, dtype=torch.int32, device=dev) * seq
    for d, causal, name in dict.fromkeys((d, causal, name) for d, _, _, causal, peaked in configs for name in rows_for(selected, d, peaked)):
        kind = E4M3 if name.endswith("_fp8") else BF16
        q, k, v = (torch.randn(bh * seq, 1, d, device=dev).to(kind) for _ in range(3))
        o, label, t = torch.empty(bh * seq, 1, d, dtype=BF16, device=dev), f"{name} D={d} causal={int(causal)}", time.perf_counter()
        try:
            call, what = prepare(name, workspace, offsets, d, seq, causal, q, k, v, o, (1.0, 1.0, 1.0), a, b)
            call()
            torch.cuda.synchronize()
            text = f"first call after {time.perf_counter() - t:.2f} s; {what}"
        except Exception as e:  # noqa: BLE001
            refused[name, d, causal] = message_of(e)
            text = f"REFUSED: {refused[name, d, causal]}"
        for file in sorted(os.listdir(KERNELS)):
            path, arch = os.path.join(KERNELS, file), file.split(".")[-2]   # <function>.<architecture>.cubin
            if "_tmem_" in name and arch != "sm_103a":   # the CuTe DSL takes sm_100 without a word if it cannot ask the GPU. Not for cuDNN, which can compile with the same DSL and chooses its own target
                raise SystemExit(f"{label}: the CuTe DSL compiled for {arch} and not for sm_103a; CUTE_DSL_ARCH is {os.environ.get('CUTE_DSL_ARCH', 'not set')}")
            text += f"; new kernel for {arch}, {os.path.getsize(path)} bytes sha256 {file_sha256(path)}"
            if keep:
                shutil.copyfile(path, os.path.join(keep, f"{name}_d{d}_{'causal' if causal else 'dense'}.cubin"))
            os.remove(path)
        lines.append(f"kernel {label}: {clean(text)}")
        print(lines[-1], flush=True)
    return lines, refused


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    ap.add_argument("--input-dir", help="the bf16 files e16_input_d<D>_s<S>_bh<BH>.bin of an FKL E16 program (rows in bf16)")
    ap.add_argument("--fp8-input-dir", help="E16_FP8_INPUT_DIR of e16_fp8_cu (rows in FP8)")
    ap.add_argument("--compile-only", action="store_true", help="compile the nvcc modules into the library's cache and call every selected row once; no timing, no CSV, no input files")
    ap.add_argument("--keep-kernels", help="with --compile-only: a folder for the kernels of cute-dsl (cubin files)")
    ap.add_argument("--own-choice-test", action="store_true", help="any GPU: only the rows " + " and ".join(OWN_CHOICE) + ". The CSV says TEST in its first line and in every row")
    ap.add_argument("--rows", help=f"default: {','.join(ROWS)}. {', '.join(MORE_ROWS)} run only if they are named here")
    ap.add_argument("--dims", default="64,128")
    ap.add_argument("--seqs", default="512,1024,2048,4096,8192")
    ap.add_argument("--tokens", type=int, default=262144, help="BH x S of every configuration")
    ap.add_argument("--min-bh", type=int, default=4)
    ap.add_argument("--causal", default="0,1")
    ap.add_argument("--iters", type=int, default=15, help="blocks, and single calls")
    ap.add_argument("--block-ms", type=float, default=20.0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--warmup-ms", type=float, default=300.0)
    ap.add_argument("--rotate", type=int, default=0, help="offset of the order of the rows")
    ap.add_argument("--profile", action="store_true", help="no timing, one call per row in an NVTX range 'E16 <variant> D=<d> S=<seq> causal=<0|1>', for Nsight Compute")
    ap.add_argument("--epi-a", type=float, default=1.25)
    ap.add_argument("--epi-b", type=float, default=0.5)
    a = ap.parse_args()
    dims, seqs, masks = [int(x) for x in a.dims.split(",")], [int(x) for x in a.seqs.split(",")], [bool(int(x)) for x in a.causal.split(",")]
    dev = torch.device("cuda", 0)
    capability = ".".join(str(x) for x in torch.cuda.get_device_capability(dev))
    hopper = capability == "9.0"
    selected = (a.rows or ",".join(OWN_CHOICE if a.own_choice_test else HOPPER_ROWS if hopper else ROWS)).split(",")
    allowed = OWN_CHOICE if a.own_choice_test or hopper else ROWS + MORE_ROWS
    if not set(selected) <= set(allowed) or len(set(selected)) != len(selected):
        raise SystemExit(f"--rows: every name once, from {', '.join(allowed)}")
    if a.keep_kernels and not a.compile_only:
        ap.error("--keep-kernels goes with --compile-only")
    if capability not in ("10.3", "9.0") and not a.own_choice_test:
        raise SystemExit(f"This program needs compute capability 10.3 (B300) or 9.0 (H200), and {torch.cuda.get_device_name(0)} has {capability}. --own-choice-test tries the rows {' and '.join(OWN_CHOICE)} on any GPU")
    for name in ("FLASHINFER_RAGGED_AUTO_BACKEND_ORDER", "FLASHINFER_CUTE_PREFILL_PERSISTENT"):
        if name in os.environ:
            raise SystemExit(f"unset {name}: with it the library does not make its own choice")
    fp8, bf16 = any(n.endswith("_fp8") for n in selected), any(not n.endswith("_fp8") for n in selected)
    if not a.compile_only and not (a.out and (a.input_dir or not bf16) and (a.fp8_input_dir or not fp8)):
        ap.error("a run needs --out, --input-dir for the rows in bf16 and --fp8-input-dir for the rows in FP8")
    test = f"TEST on compute capability {capability}, NO RESULT" if a.own_choice_test else ""
    configs = [(*PEAKED, False, True)] if fp8 else []   # D, S, BH, causal, is it the check input
    configs += [(d, s, max(a.min_bh, a.tokens // s), c, False) for d in dims for s in seqs for c in masks]

    # ---- the modules of nvcc: --compile-only makes them; every other run only goes on if the cache has all of them
    options = nvcc_options()
    modules = nvcc_modules(list(dict.fromkeys((name, d) for d, _, _, _, peaked in configs for name in rows_for(selected, d, peaked))), dev)
    if a.compile_only:
        for (name, d), spec in modules.items():
            why, t = why_compile(spec), time.perf_counter()
            spec.build_and_load()   # the library's own function, which plan() calls: nothing to compile if the module is up to date
            print(f"{name} D={d}: {f'compiled in {time.perf_counter() - t:.0f} s ({why})' if why else 'was in the cache'}; {module_facts(spec)}", flush=True)
        if a.keep_kernels:
            os.makedirs(a.keep_kernels, exist_ok=True)
        first_calls(selected, configs, dev, a.epi_a, a.epi_b, a.keep_kernels)
        return
    missing = {key: why for key, why in ((key, why_compile(spec)) for key, spec in modules.items()) if why}
    if missing:
        raise SystemExit("A timed run must not compile with nvcc. Run --compile-only first, with the same --rows, --dims and environment; the library would compile now:\n"
                         + "\n".join(f"  {name} D={d}: module {modules[name, d].name}: {why}" for (name, d), why in missing.items()))
    files = []   # every input file is checked and hashed before the CSV is opened: a missing file must not leave a partial CSV
    for d, seq, bh, peaked in dict.fromkeys((d, s, bh, p) for d, s, bh, _, p in configs):
        n = bh * seq * d
        wanted = [(os.path.join(a.fp8_input_dir, name_of(d, seq, bh, peaked)), 3 * n + 12, "e16_fp8_cu with E16_FP8_INPUT_DIR")] if fp8 else []
        wanted += [(os.path.join(a.input_dir, f"e16_input_d{d}_s{seq}_bh{bh}.bin"), 10 * n + 16 * bh * seq, "an FKL E16 program with E16_INPUT_DIR")] if bf16 and not peaked else []
        for path, size, maker in wanted:
            if not os.path.isfile(path) or os.path.getsize(path) != size:
                raise SystemExit(f"{path}: missing or not {size} bytes (run {maker} first)")
            files.append((path, size, file_sha256(path)))
    facts, libraries = {key: module_facts(spec) for key, spec in modules.items()}, cached_libraries()
    kernels, refused = first_calls(selected, configs, dev, a.epi_a, a.epi_b, None)
    ready, gpu = compiled_kernels(), torch.cuda.get_device_name(0)
    # the facts about the machine, FlashInfer, its packages and the modules of nvcc as in e16_flashinfer.csv
    common = [x for x in header_lines([], options, facts, True) if not x.startswith(("# experiment", "# date", "# environment", "# --probe-fp8", "# controls"))]
    header = [*([f"# {test}"] if test else []),
              "# experiment: E16, FlashInfer: its own choice (auto), in bf16 and with Q, K and V in e4m3" if hopper else
              "# experiment: E16 on the B300, FlashInfer: its own choice (auto) and its kernels on tensor memory (cute-dsl), in bf16 and with Q, K and V in e4m3", f"# date: {datetime.datetime.now().isoformat(timespec='seconds')}",
              f"# program: fkl-benchmarks {program_commit()}", *common,
              "# environment: " + "; ".join(f"{n}={v}" for n, v in sorted(os.environ.items()) if n.startswith(("FLASHINFER_", "CUTE_DSL_"))),
              *([] if hopper else [
                "# no download: FLASHINFER_DSL_FMHA_LOCAL_DIR, set by this program, is an empty folder. The library looks there for a ready kernel and not on NVIDIA's server, finds none and compiles its own source. It "
                "looks again in every call of the kernel fmha: this is part of the CPU time in the column start_us_per_call",
                "# kernels of cute-dsl: compiled by this process before its first timed row, by the CuTe DSL of the package nvidia-cutlass-dsl; none is compiled later (counted before and after every timed row). "
                "cuDNN can compile with the same DSL, also in the first call of a row, which comes before the warm-up: the column schedule then says so"]),
              *(f"# {line}" for line in kernels),
              "# input: the files of the FKL programs (bf16 Q, K, V; e4m3 Q, K, V with one fp32 scale each); every row reads views of (BH, S, D) contiguous tensors; the times: see the line WHOLE CALL "
              "or GPU TIME; warm-up before; fp32 accumulation inside the kernels; bf16 output",
              e16_gpu_time.LINE,
              "# preparation: outside the timed call and not in prep_us_per_call: workspace, wrapper and plan() (together in the column schedule) and the compilation; the output buffer exists before timing",
              *([] if hopper else [
                "# the modular kernel (flashinfer_tmem_bf16 for D = 64, @modular, _epilogue_fused) writes into a buffer of its wrapper, and run() then copies this buffer into the output: a copy of the library inside every "
                "timed call. The other kernels write into the output",
                "# enable_pdl is left at the library's default, which is True on this GPU, for fa2 and for the kernel fmha: the GPU may launch the next call before this one has ended, in the blocks of "
                "back-to-back calls but not in the single calls. The modular kernel does not have it"])]
    if "flashinfer_tmem_bf16_epilogue_fused" in selected:
        header.append(f"# flashinfer_tmem_bf16_epilogue_fused: o * {a.epi_a} + {a.epi_b}; a and b are constants of the kernel. As values of the call (extra_params, self.params) the variant does not compile in 0.7.8: "
                      "TypeError: 'NoneType' object is not subscriptable, at self.params[0], because the prefill kernel hands them to the hooks of the softmax and not to transform_output")
    header += ["# ORDER: the rows of a D, in the order of --rows, are rotated by (configuration index + --rotate) mod their number; the check input comes first and is not timed",
               *(f"# input file: {p} {size} bytes sha256 {h}" for p, size, h in files)]

    with open(a.out, "w", newline="") as f, Repetitions(a.out) as repetitions:
        for line in header:
            f.write(line + "\n")
        w = csv.writer(f)
        w.writerow(COLUMNS)
        workspace = torch.empty(WORKSPACE, dtype=torch.uint8, device=dev)
        for index, (d, seq, bh, causal, peaked) in enumerate(configs):
            n, heads = bh * seq * d, [0, bh - 1]   # the errors of the first and the last head, as in the FKL programs
            offsets = torch.arange(0, bh + 1, dtype=torch.int32, device=dev) * seq   # where every request starts: each of the BH heads is a request of S tokens with one head
            o, x8, x16, scales, ref8, ref16 = torch.empty(bh * seq, 1, d, dtype=BF16, device=dev), None, None, None, None, None
            if fp8:
                raw = torch.from_file(os.path.join(a.fp8_input_dir, name_of(d, seq, bh, peaked)), shared=False, size=3 * n + 12, dtype=torch.uint8)
                x8, scales = [raw[t * n:(t + 1) * n].view(E4M3).reshape(bh * seq, 1, d).to(dev) for t in range(3)], raw[3 * n:].view(torch.float32).tolist()
                with sdpa_kernel(SDPBackend.MATH):
                    ref8 = F.scaled_dot_product_attention(*(x.view(1, bh, seq, d)[:, heads].float() * s for x, s in zip(x8, scales)), is_causal=causal)
            if bf16 and not peaked:
                raw = torch.from_file(os.path.join(a.input_dir, f"e16_input_d{d}_s{seq}_bh{bh}.bin"), shared=False, size=10 * n + 16 * bh * seq, dtype=torch.uint8)
                x16 = [raw[2 * t * n:2 * (t + 1) * n].view(BF16).reshape(bh * seq, 1, d).to(dev) for t in range(3)]
                ref16 = reference(*(x.view(1, bh, seq, d) for x in x16), causal, heads)
            names = rows_for(selected, d, peaked)
            shift = 0 if peaked else (index - int(fp8) + a.rotate) % len(names)
            for position, name in enumerate(names[shift:] + names[:shift], 1):
                in8 = name.endswith("_fp8")
                row = {"gpu": gpu, "variant": name, "d": d, "seq": seq, "bh": bh, "causal": int(causal), "position": position, "blocks": 0}
                text, note, call = f"both products in {'fp8' if in8 else 'bf16'}; fp32 accumulation; FlashInfer {flashinfer.__version__}", "", None
                if (name, d, causal) in refused:
                    row.update(schedule=clean(text), note=clean("; ".join(x for x in (test, "not run: " + refused[name, d, causal]) if x)))
                    w.writerow([row.get(c, "") for c in COLUMNS])
                    print(" ".join(str(row.get(c, "")) for c in COLUMNS[:19] + ["note"]), flush=True)
                    continue
                try:
                    t0 = time.perf_counter()
                    call, what = prepare(name, workspace, offsets, d, seq, causal, *(x8 if in8 else x16), o, scales if in8 else (1.0, 1.0, 1.0), a.epi_a, a.epi_b)
                    torch.cuda.synchronize()
                    text += f"; {what}; preparation {(time.perf_counter() - t0) * 1e3:.2f} ms, once"
                    o.zero_()
                    ref = ref8 if in8 else ref16 * a.epi_a + a.epi_b if name.endswith("_epilogue_fused") else ref16
                    mx, mean = errors(call().view(1, bh, seq, d), ref, heads)
                    row.update(max_abs_err=f"{mx:.6g}", mean_abs_err=f"{mean:.6g}")
                    if count := new_kernels():   # cuDNN, which can need another kernel for another shape
                        text += f"; {count} kernels compiled in the first call, before the warm-up"
                    if peaked:
                        note = (f"check input (one key far above 4095 equal ones; not timed): every output element should be {PEAKED_OUTPUT:.6f}; "
                                f"got {o.float().min().item():.6g} to {o.float().max().item():.6g}")
                    elif a.profile:
                        torch.cuda.synchronize()
                        with torch.cuda.nvtx.range(f"E16 {name} D={d} S={seq} causal={int(causal)}"):
                            call()
                            torch.cuda.synchronize()
                        note = "profile run: one call in an NVTX range, not timed"
                    else:
                        timing, mx, mean = check_and_measure(call, o, lambda x: errors(x.view(1, bh, seq, d), ref, heads), a.warmup, a.iters, a.block_ms, a.warmup_ms)
                        if count := new_kernels():
                            raise RuntimeError(f"{count} kernels were compiled during the timing")
                        if ran := timing.names:   # only in a start for the GPU time
                            kernel = "modular" if any("attentionprefill" in x for x in ran) else "fmha" if any("attentionfmha" in x for x in ran) else ""   # parts of the names of the two kernels of cute-dsl
                            tile_q, tile_kv, warps = (128, 128, "") if kernel else tile_of(ran)
                            text += f"{f'; kernel {kernel}' if kernel else ''}; {ran.count('Memcpy')} copies per call"
                            row.update(block_q=tile_q, block_kv=tile_kv, num_warps=warps)
                        row.update(max_abs_err=f"{mx:.6g}", mean_abs_err=f"{mean:.6g}", **timing.columns(flops(bh, seq, d, causal)))
                        note = "; ".join(x for x in (row["note"], cpu_limit(timing)) if x)
                except Exception as e:  # noqa: BLE001
                    row["blocks"], note = 0, "not run: " + message_of(e)
                    torch.cuda.empty_cache()
                row.update(schedule=clean(text), note=clean("; ".join(x for x in (test, note) if x)))
                w.writerow([row.get(c, "") for c in COLUMNS])
                f.flush()
                print(" ".join(str(row.get(c, "")) for c in COLUMNS[:19] + ["note"]), flush=True)
                if compiled_kernels() != ready:
                    raise SystemExit(f"{a.out}: {name} D={d} S={seq} causal={int(causal)} compiled a kernel after the first timed row, so the times of this run do not count")
                if row["blocks"]:
                    repetitions.write(name, d, seq, causal, timing)
                del call   # the wrapper and its buffers
            del o, x8, x16, ref8, ref16
            torch.cuda.empty_cache()
    if cached_libraries() != libraries:
        raise SystemExit(f"{a.out}: nvcc compiled a module during this run, so its times do not count")


if __name__ == "__main__":
    main()
