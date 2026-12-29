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
"""E16: forward attention baselines, the counterpart of fkl-self/attention/e16_attention.cu (same configurations, same columns).

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python pytorch-attention/e16_baselines.py --out e16_baselines.csv --input-dir DIR
      [--dims 64,128] [--seqs 512,1024,2048,4096,8192] [--tokens 262144] [--bh 0] [--causal 0,1] [--backends flash,cudnn,efficient,math,flash_attn,triton,dequant_flash,dequant_compiled_flash,epilogue_flash]
  the E16-COMPOSE rows, in their own invocation (the script refuses a --backends that mixes them with the rows above, so that the groups, the rotation and the per-configuration
  work of the rows above stay those of the earlier records):
  ... --backends epilogue_flashattn,fp8dequant_flash,fp8dequant_compiled_flash,fp8dequant_flashattn,fp8dequant_compiled_flashattn
  the rows of flash-attention 4 and of cuDNN's Python engines (RTX 5050, 2026-12-25), in a third invocation for the same reason:
  ... --backends rows4        (all of ROWS4)

The same configurations and the same input bytes as the C++ program: the file e16_input_d<D>_s<S>_bh<BH>.bin of --input-dir, written by whichever FKL program runs first (fkl-self/attention/
e16_attention.cu or e16_query_tile.cu; raw bytes in the native little-endian order: Q, K, V in bf16, then K and V
in int8, each followed by its fp32 per-token scales, then K and V in e4m3 with their scales; the fp8dequant_* rows use the e4m3 data). bf16 Q, K, V of shape (BH, S, D) (contiguous, the memory layout of the FKL program;
PyTorch sees them as (1, BH, S, D), flash-attn as the view (1, S, BH, D)),
BH = max(min_bh, tokens / S) heads so that BH x S is the same for every S (or --bh heads for every S), causal or not, fp32 accumulation inside every kernel. Per variant and configuration: the time per call from
`--iters` blocks of back-to-back calls between two CUDA events (each block about `--block-ms` long: the GPU time of the call, with no gap for the host between calls) and the median of `--iters` single synchronised
calls (the launch latency of the call is in it), TFLOP/s = 4 BH S^2 D (halved for causal) / time, the largest and mean absolute error of the output against an fp32 attention of the same inputs on the same GPU (the
math backend in fp32, for the first and the last head, the heads the FKL program checks). Every block is also written on its own (class Repetitions). A second kind of start, with E16_GPU_TIME, times
and counts the GPU operations of a call with CUPTI (e16_gpu_time.py); no profiler runs in the others. Variants:
  flash           torch.nn.functional.scaled_dot_product_attention with SDPBackend.FLASH_ATTENTION (FlashAttention-2)
  cudnn           the same with SDPBackend.CUDNN_ATTENTION
  efficient       the same with SDPBackend.EFFICIENT_ATTENTION
  math            the same with SDPBackend.MATH (materialises S x S; skipped when it would take more than --max-math-gb)
  flash_attn      flash_attn.flash_attn_func of the flash-attn package
  triton          the forward kernel of triton/e16_fused_attention_fwd.py (the fused-attention tutorial kernel of Triton, forward only, its autotuner as shipped)
  dequant_flash   the unfused alternative of the compressed KV cache: K and V are int8 with one fp32 scale per token (those of the FKL program), dequantised by one PyTorch elementwise kernel each
                  (int8 * fp32, rounded to bf16 in the same kernel: the arithmetic of the FKL program's dequantisation kernel), then flash
  dequant_compiled_flash   the same with the dequantisation of K and V compiled by torch.compile (TorchInductor), then flash; its kernel count is the CUPTI count of the row
  epilogue_flash  the unfused alternative of the epilogue o * a + b: flash, then one PyTorch elementwise kernel (torch.addcmul with the scalars as 0-dim tensors)
  E16-COMPOSE rows (2026-12-21), the same compositions with the e4m3 K and V of the FKL program and with flash-attn:
  epilogue_flashattn       flash_attn, then the elementwise kernel of epilogue_flash (torch.addcmul)
  fp8dequant_flash         K and V are e4m3 with one fp32 scale per token (those of the FKL program, read from its file), dequantised eagerly: .to(torch.bfloat16) (exact for e4m3) and then
                           torch.mul by the scales with a bf16 output (fp32 arithmetic, rounded once to bf16: the arithmetic of the FKL program's dequantisation kernel), two elementwise
                           kernels per tensor because PyTorch refuses fp8 x fp32 ("Promotion for Float8 Types is not supported"); then flash
  fp8dequant_compiled_flash   the e4m3 dequantisation of K and V compiled by torch.compile (TorchInductor; fp8 -> fp32, times the scale, -> bf16), then flash
  fp8dequant_flashattn     the eager e4m3 dequantisation of fp8dequant_flash, then flash_attn
  fp8dequant_compiled_flashattn   the compiled e4m3 dequantisation of fp8dequant_compiled_flash, then flash_attn
  rows of flash-attention 4 and of cuDNN's Python engines (2026-12-25):
  flash_attn4              flash_attn.cute.flash_attn_func of the flash-attn-4 package, the kernel that it chooses for the GPU, compiled at the first call (CuTe DSL). The package only has the
                           folder flash_attn/cute, so it lives in one environment with flash-attn 2
  cudnn_python             cuDNN's Python graph API, one scaled dot product attention node on bf16 Q, K, V, with the plan that cuDNN puts first: on compute capability 12.0 it is its own Python
                           engine, ahead of the engine built into the cuDNN library that the C++ program (attention-libraries/e16_cudnn.cu) uses. The column schedule has the plan that ran
  cudnn_fp8kv_python, cudnn_fp8kv_bi_python   cuDNN's own kernels for K and V stored in e4m3 (with those rows named in --backends; only on compute capability 10.0 and 10.3): one attention node with
                           bf16 Q and O, e4m3 K and V and one fp32 scale per token for each (descale_k, descale_v). The kernel converts K and V to bf16 itself and computes both products in bf16,
                           as fp8dequant_* do with a separate step. cudnn_fp8kv_python is what cuDNN chooses for this graph by itself: an engine for D = 128 (20532), none for D = 64 (frontend 1.35.1).
                           cudnn_fp8kv_bi_python asks for the numerical note BATCH_INVARIANT, which cuDNN only follows on request: its engine 20572 has both D, and its results do not depend on the batch
  *_alt                    the same row with another plan of the library than its own choice. Before the timed rounds, a check times the other choices (--plans all: rows <row>@<number>),
                           scripts/e16_plan_choices.py writes the fastest one of every configuration into a file, and the timed rounds read it (--plan-choices): the row is only there
                           where another plan was faster. cuDNN: the plans of its own list, which a user takes with select_plan(). flash-attention 4 has no list (its tuner,
                           flash_attn/cute/autotune.py, takes the candidates from the caller), so the check offers its own choice with other tiles (64, 128 or 256 queries, 64 or 128 keys), with and
                           without two-CTA instructions, and with its three schedulers (individual, static persistent, CLC): what the package accepts, through the argument config
  epilogue_flashattn4      flash_attn4, then the elementwise kernel of epilogue_flash
  fp8dequant_flashattn4    the eager e4m3 dequantisation of fp8dequant_flash, then flash_attn4
  fp8dequant_compiled_flashattn4   the compiled e4m3 dequantisation of fp8dequant_compiled_flash, then flash_attn4
COMPUTE PRECISION: the rows of flash-attn 2, of flash-attention 4 and of cuDNN's Python engine compute both matrix products in bf16 with fp32 accumulation (HMMA.16816.F32.BF16, counted on an
RTX 5050). The fp8dequant_* rows store K and V in e4m3 and convert them to bf16 first: no row computes in fp8.
dequant_flash, dequant_compiled_flash, epilogue_flash and the E16-COMPOSE rows are compositions of off-the-shelf pieces that a user has today (elementwise kernels around the flash kernel). They are NOT a hand-fused quantised-cache attention
kernel such as the ones in serving systems, and not the best that could be written for these two cases.
A variant that cannot run a configuration (not supported on the GPU, out of memory) writes a row with its message in `note` and no time.
Preparation: none (column prep_us_per_call = "none"). The tensors exist before timing, and torch.compile and Triton's autotuner run once before timing (the probe, the first call of every variant).
"""
import e16_gpu_time   # before torch

import argparse
import contextlib
import csv
import dataclasses
import datetime
import hashlib
import itertools
import importlib.metadata
import math
import os
import platform
import statistics
import subprocess
import sys
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "triton"))

# the rows of flash-attention 4 and of cuDNN's Python engine: they run in their own invocation (--backends rows4 selects them all)
ROWS4 = ["flash_attn4", "cudnn_python", "epilogue_flashattn4", "fp8dequant_flashattn4", "fp8dequant_compiled_flashattn4"]
FP8KV = ["cudnn_fp8kv_python", "cudnn_fp8kv_bi_python"]   # on request, next to rows4: only GPUs with tensor memory have these kernels

COLUMNS = ["gpu", "variant", "d", "seq", "bh", "causal", "position", "blocks", "calls_per_block", "t_start_ms", "t_end_ms", "time_ms_median", "time_ms_min", "time_ms_max", "single_ms_median", "tflops_median",
           "max_abs_err", "mean_abs_err", "kernels", "schedule", "block_q", "block_kv", "num_warps", "split_kv", "kernel_facts", "note", "prep_us_per_call", "start_us_per_call"]


class Repetitions:
    """The files with every block of every timed row, next to the CSV, in the order of measurement and in the columns of common/repetitions_csv.h, for the two kinds of starts (common/gpu_time.h):
    <name of --out>_repetitions.csv (attention) and <name>_start_repetitions.csv (attention-start), or <name>_gpu_repetitions.csv (attention-gpu). time_ms is the time of the block divided by its calls, with
    all its digits; pair is empty, because every row is timed alone. As there, a file is made when its first values are written, and a run that stops with an error ends it with an INCOMPLETE line."""

    def __init__(self, out):
        self.out, self.files = out, {}

    def _write(self, ending, experiment, what, version, point, values, calls):
        if ending not in self.files:
            self.files[ending] = f = open(f"{os.path.splitext(self.out)[0]}{ending}", "w", newline="")
            f.write(f"# experiment: {experiment}: every single repetition\n"
                    f"# notes: a repetition = {what} one block of `calls` calls enqueued back to back, in the order of measurement, after the warm-up of its row; the rows and the facts about the machine are in "
                    f"{os.path.basename(self.out)}\n"
                    f"# gpu: {torch.cuda.get_device_name(0)}\n"
                    "experiment,point,pair,version,repetition,time_ms,calls\n")
        for i, ms in enumerate(values):
            self.files[ending].write(f"{experiment},{point},,{version},{i},{ms!r},{calls}\n")
        self.files[ending].flush()

    def write(self, variant, d, seq, causal, timing):
        point = f"d{d}_c{int(causal)}_s{seq}"
        if e16_gpu_time.USED:
            if timing.per_call:
                self._write("_gpu_repetitions.csv", "attention-gpu", "the GPU time (the time in which at least one kernel, copy or set runs) of", variant, point, timing.per_call, timing.reps)
        else:
            self._write("_repetitions.csv", "attention", "the time between two CUDA events around", variant, point, timing.per_call, timing.reps)
            self._write("_start_repetitions.csv", "attention-start", "the CPU time to start one call, the mean over", variant, point, timing.starts, timing.reps)

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        for f in self.files.values():
            if kind is not None:
                f.write("# INCOMPLETE: the program stopped with an error; do not use this file\n")
            f.close()


def flops(bh, seq, d, causal):
    return 4.0 * bh * seq * seq * d * (0.5 if causal else 1.0)


@dataclasses.dataclass
class Timing:
    """What measure() found, times in ms."""
    per_call: list   # of every block, in the order of measurement: its time divided by its calls; in a start for the GPU time nothing, if the row has none
    starts: list     # of every block: the CPU time to start one call; empty in a start for the GPU time
    singles: list    # single calls, each synchronised; empty in a start for the GPU time
    names: list      # the GPU operations of one call (Memcpy, Memset, or the full name of the kernel); empty in a start for the whole call
    reps: int        # calls per block
    start: int       # wall clock of the start of the first block and of the end of the last one, ms since the epoch
    end: int
    note: str        # for the column note
    output: object   # what the last timed call returned, in a start for the GPU time; otherwise None

    def columns(self, work):
        """The columns of the row that come from the timing. work: the floating-point operations of a call."""
        out = {"blocks": len(self.per_call) or len(self.starts), "calls_per_block": self.reps, "t_start_ms": self.start, "t_end_ms": self.end, "prep_us_per_call": "none", "note": clean(self.note)}
        if self.per_call:
            median = statistics.median(self.per_call)
            out.update(time_ms_median=f"{median:.5f}", time_ms_min=f"{min(self.per_call):.5f}", time_ms_max=f"{max(self.per_call):.5f}", tflops_median=f"{work / (median * 1e-3) / 1e12:.3f}")
        if self.singles:
            out["single_ms_median"] = f"{statistics.median(self.singles):.5f}"
        if self.starts:
            out["start_us_per_call"] = f"{1000 * statistics.median(self.starts):.1f}"
        if self.names:
            out.update(kernels=len(self.names), kernel_facts=clean(" ; ".join(self.names)))
        return out


def check_and_measure(fn, out, errors_of, *how):
    """(the Timing of the row, its largest and its mean absolute error). out: what a call returned, errors_of(out): its two errors. In a start for the GPU time the output is cleared before the warm-up and the
    one of the last traced call is checked too, because a kernel could be wrong only under CUPTI; the larger errors count."""
    if not e16_gpu_time.USED:
        timing = measure(fn, *how)
        return timing, *errors_of(out)
    first = errors_of(out)
    out.zero_()
    timing = measure(fn, *how)
    return timing, *(math.nan if math.isnan(a) or math.isnan(b) else max(a, b) for a, b in zip(first, errors_of(timing.output)))


def cpu_limit(timing):
    """The mark of a row whose time is the one of the CPU (FlashInfer's programs), for the column note."""
    slow = timing.starts and statistics.median(timing.starts) > 0.8 * statistics.median(timing.per_call)
    return "THE CPU IS THE LIMIT: starting a call takes longer than 0.8 of its time" if slow else ""


def measure(fn, warmup, blocks, block_ms, warmup_ms=300.0):
    """The Timing of a row: `blocks` blocks of back-to-back calls between two CUDA events, each about block_ms long, then as many single calls. The warm-up lasts at least `warmup` calls and at least warmup_ms
    of GPU time (the clock of the GPU must be back at its boost before the first block). In a start for the GPU time (e16_gpu_time.py) the warm-up and the blocks are the same, CUPTI times the operations of
    the blocks, and there are no single calls."""
    start_ms, output = 0.0, None   # of the last block: CPU time to start one of its calls; what its last call returned

    def elapsed(calls):
        nonlocal start_ms, output
        output = None   # its memory is free again before the next call, as after every other call
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        t = time.perf_counter()
        for _ in range(calls - 1):
            fn()
        output = fn()
        start_ms = (time.perf_counter() - t) / calls * 1e3
        e.record()
        e.synchronize()
        return s.elapsed_time(e)

    failed = []   # why the attempts before had no GPU time
    while True:   # a second attempt only in a start for the GPU time, see e16_gpu_time.off
        if e16_gpu_time.USED:
            torch.cuda.synchronize()   # the tracing starts with an idle GPU
            e16_gpu_time.on()
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        spent = 0.0
        while spent < warmup_ms:
            spent += elapsed(4)
        first = max(elapsed(1), 1e-3)
        reps = max(1, min(200, math.ceil(block_ms / first)))
        t_start = int(time.time() * 1000)
        per_call, starts = [], []
        for _ in range(blocks):
            if e16_gpu_time.USED:
                e16_gpu_time.block()
            per_call.append(elapsed(reps) / reps)
            starts.append(start_ms)
        t_end = int(time.time() * 1000)
        if not e16_gpu_time.USED:
            return Timing(per_call, starts, [elapsed(1) for _ in range(blocks)], [], reps, t_start, t_end, "", None)
        gpu_ms, names, note = e16_gpu_time.off(reps, blocks, failed)
        if gpu_ms or len(failed) == e16_gpu_time.ATTEMPTS:
            return Timing([ms / reps for ms in gpu_ms], [], [], names, reps, t_start, t_end, note, output)


@contextlib.contextmanager
def flash_attn4_choices(interface):
    """The list of the configurations that flash-attention 4 selects for the calls inside the block (for the column schedule; no timed call is inside)."""
    chosen, select = [], interface.select_fwd_config

    def recorded(*args, **kwargs):
        chosen.append(select(*args, **kwargs))
        return chosen[-1]

    interface.select_fwd_config = recorded
    try:
        yield chosen
    finally:
        interface.select_fwd_config = select


def flash_attn4_name(config):
    return " ".join(f"{field}={getattr(config, field)}" for field in ("tile_m", "tile_n", "use_2cta_instrs", "use_clc_scheduler", "is_static_persistent"))


def flash_attn4_others(own):
    """The choices that the check offers next to the package's own one; the package refuses those that its kernels do not support."""
    tiles_and_schedulers = itertools.product((64, 128, 256), (64, 128), (False, True), ((False, False), (True, False), (False, True)))
    configs = [dataclasses.replace(own, tile_m=m, tile_n=n, use_2cta_instrs=two, use_clc_scheduler=clc, is_static_persistent=static) for m, n, two, (clc, static) in tiles_and_schedulers]
    return [config for config in configs if config != own]


def read_plan_choices(path):
    """(row, D, S, causal) -> the plan that was faster than the library's own choice, from the file of scripts/e16_plan_choices.py."""
    with open(path) as f:
        rows = [line.rstrip("\n").split("\t") for line in f if not line.startswith("#")]
    return {(row[0], *map(int, row[1:4])): row[4] for row in rows}


def _sdpa_call(backend, q, k, v, causal):
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def reference(q, k, v, causal, heads):
    """fp32 attention of the heads `heads` (a list of indices) from the bf16 inputs (the math backend, fp32)."""
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q[:, heads].float(), k[:, heads].float(), v[:, heads].float(), is_causal=causal)


def errors(out, ref, heads):
    diff = (out[:, heads].float() - ref).abs()
    return diff.max().item(), diff.mean().item()


def clean(text):
    return str(text).replace(",", ";").replace("\n", " ").replace("\r", " ")


def first_line(e):
    text = str(e).strip().splitlines()
    return f"{type(e).__name__}: {text[0][:160] if text else ''}"


def probe(dev, calls):
    """One tiny call of every baseline (D = 64 and 128, causal and not, 2 heads of 128 tokens): {name: 'ok' or the error text}. Every baseline fails on its own, whatever the others do."""
    gen = torch.Generator(device=dev).manual_seed(1)
    out = {}
    for name, call in calls.items():
        problems = []
        for d in (64, 128):
            for causal in (False, True):
                q, k, v = (torch.randn(1, 2, 128, d, device=dev, dtype=torch.bfloat16, generator=gen) for _ in range(3))
                try:
                    call(q, k, v, causal)
                    torch.cuda.synchronize()
                except Exception as e:  # noqa: BLE001
                    problems.append(f"D={d} causal={int(causal)}: {first_line(e)}")
                    try:
                        torch.cuda.synchronize()
                    except Exception:  # noqa: BLE001
                        pass
                    torch.cuda.empty_cache()
        out[name] = "ok" if not problems else clean(problems[0] + (f" (and {len(problems) - 1} more)" if len(problems) > 1 else ""))
    return out


def os_kernel_lines():
    """The os and kernel comment lines of every file of a run, as common/system_info.h writes them, read at run time."""
    try:
        name = platform.freedesktop_os_release()["PRETTY_NAME"]
    except (OSError, KeyError, AttributeError):
        name = "unavailable"
    u = os.uname()
    return [f"# os: {name}", f"# kernel: {u.sysname} {u.release}"]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def header_lines(probes, unavailable, inputs, rows4, plan_choices_file):
    lines = ["# experiment: E16 forward attention baselines (PyTorch SDPA backends, flash-attn, Triton)", f"# date: {datetime.datetime.now().isoformat(timespec='seconds')}"]
    props = torch.cuda.get_device_properties(0)
    lines += os_kernel_lines()
    lines.append(f"# gpu: {props.name}, cc {props.major}.{props.minor}, {props.multi_processor_count} SMs, {props.total_memory // 2**20} MiB")
    lines.append(f"# torch: {torch.__version__}, cuda {torch.version.cuda}, cudnn {torch.backends.cudnn.version()}")
    try:
        import flash_attn
        lines.append(f"# flash-attn: {flash_attn.__version__}")
    except Exception as e:  # noqa: BLE001
        lines.append(f"# flash-attn: not importable ({type(e).__name__}: {clean(e)})")
    try:
        import triton
        lines.append(f"# triton: {triton.__version__}; TRITON_PTXAS_PATH={os.environ.get('TRITON_PTXAS_PATH', '(unset)')}")
    except Exception as e:  # noqa: BLE001
        lines.append(f"# triton: not importable ({type(e).__name__}: {clean(e)})")
    try:
        smi = subprocess.run(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0], "--query-gpu=driver_version,clocks.sm,clocks.max.sm,power.limit", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        lines.append(f"# nvidia-smi driver: {smi.split(',')[0].strip()}")
        lines.append(f"# nvidia-smi (driver, sm clock now, max sm clock, power limit): {smi}")
    except Exception:  # noqa: BLE001
        pass
    for name, result in probes.items():
        lines.append(f"# probe {name}: {result}")
    for name, why in unavailable.items():
        lines.append(f"# unavailable {name}: {why}")
    lines.append("# note: dequant_flash, dequant_compiled_flash, epilogue_flash and the E16-COMPOSE rows (epilogue_flashattn, fp8dequant_*) are compositions of off-the-shelf PyTorch pieces that a user has today (elementwise kernels around the flash kernel); they are not a hand-fused "
                 "quantised-cache attention kernel such as the ones in serving systems, and not the best that could be written for these two cases")
    lines.append("# input: the files e16_input_d<D>_s<S>_bh<BH>.bin written by whichever FKL program runs first (the bytes of the FKL program: bf16 Q, K, V, int8 and e4m3 K and V with fp32 per-token scales); "
                 "layout (BH, S, D) contiguous; the times: see the line WHOLE CALL or GPU TIME; warm-up before; fp32 accumulation inside the kernels")
    lines.append(e16_gpu_time.LINE)
    lines.append("# preparation: none (prep_us_per_call = none): the tensors exist before timing, and torch.compile and Triton's autotuner run once before timing")
    lines.append("# fp8dequant_* (eager): .to(bfloat16), exact for e4m3, then torch.mul by the fp32 scales into bf16: two elementwise kernels per tensor (PyTorch refuses fp8 x fp32); the result is "
                 "bf16(float(e4m3) * scale), the arithmetic of the FKL program; the E16-COMPOSE rows run in their own invocation, never with the other rows; their ORDER: the groups {epilogue_flashattn}, "
                 "{fp8dequant_flash, fp8dequant_compiled_flash}, {fp8dequant_flashattn, fp8dequant_compiled_flashattn}, rotated by (configuration index + --rotate) mod 3")
    if rows4:
        versions = []
        for name in ("flash-attn-4", "nvidia-cutlass-dsl", "quack-kernels", "nvidia-cudnn-frontend", "nvidia-cudnn-cu13"):
            try:
                versions.append(f"{name} {importlib.metadata.version(name)}")
            except importlib.metadata.PackageNotFoundError:
                versions.append(f"{name} not installed")
        lines.append(f"# versions of the rows flash_attn4*, cudnn_python* and *_flashattn4: {'; '.join(versions)}")
        lines.append("# flash_attn4* and cudnn_python*: compiled at the first call and before the timed calls (CuTe DSL), one kernel per call; cudnn_python* writes into an output buffer allocated "
                     "before timing, as the C++ cuDNN program does; the plan is the first one of cuDNN's own order (heuristic mode A), see the column schedule; their ORDER: the groups "
                     "{flash_attn4*}, {cudnn_python*}, {epilogue_flashattn4*}, {fp8dequant_flashattn4*, fp8dequant_compiled_flashattn4*}, {cudnn_fp8kv_*} (those of the run), rotated by (configuration index + --rotate) mod their number")
        lines.append("# rows *_alt: the same calls with another plan than the library's own choice, where the check before the timed rounds found a faster one (see the docstring): "
                     + (f"{plan_choices_file} sha256 {file_sha256(plan_choices_file)}" if plan_choices_file else "--plan-choices not given: no such rows"))
        lines.append("# compute precision: both matrix products of every row in bf16, fp32 accumulation; the fp8dequant_* rows store K and V in e4m3 and convert them to bf16 first")
    for path, size, digest in inputs:
        lines.append(f"# input file: {path} {size} bytes sha256 {digest}")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dims", default="64,128")
    ap.add_argument("--seqs", default="512,1024,2048,4096,8192")
    ap.add_argument("--tokens", type=int, default=262144, help="BH x S of every configuration")
    ap.add_argument("--bh", type=int, default=0, help="fixed number of heads for every S (0: tokens / S)")
    ap.add_argument("--min-bh", type=int, default=4)
    ap.add_argument("--causal", default="0,1")
    ap.add_argument("--backends", default="flash,cudnn,efficient,math,flash_attn,triton,dequant_flash,dequant_compiled_flash,epilogue_flash",
                    help="the E16-COMPOSE rows (epilogue_flashattn, fp8dequant_flash, fp8dequant_compiled_flash, fp8dequant_flashattn, fp8dequant_compiled_flashattn) run in their own invocation")
    ap.add_argument("--iters", type=int, default=15, help="blocks, and single calls")
    ap.add_argument("--block-ms", type=float, default=20.0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--warmup-ms", type=float, default=300.0, help="the warm-up lasts at least this much GPU time")
    ap.add_argument("--rotate", type=int, default=0, help="offset of the order of the groups of variants (the long runs use 0, 1, 2)")
    ap.add_argument("--profile", action="store_true", help="no timing, one call per row in an NVTX range 'E16 <variant> D=<d> S=<seq> causal=<0|1>', for Nsight Compute (ncu --nvtx --nvtx-include 'regex:E16.*/')")
    ap.add_argument("--max-math-gb", type=float, default=2.0)
    ap.add_argument("--epi-a", type=float, default=1.25)
    ap.add_argument("--epi-b", type=float, default=0.5)
    ap.add_argument("--input-dir", required=True, help="the folder of the input files e16_input_d<D>_s<S>_bh<BH>.bin of the FKL program")
    ap.add_argument("--plans", choices=("own", "all"), default="own", help="all: the check before the timed rounds: flash_attn4 and cudnn_python with every other choice too, as rows <row>@<number>")
    ap.add_argument("--plan-choices", default="", help="the file of scripts/e16_plan_choices.py: adds the rows *_alt")
    a = ap.parse_args()
    backends = ROWS4 if a.backends == "rows4" else a.backends.split(",")
    compose = [name for name in backends if name in ("epilogue_flashattn", "fp8dequant_flash", "fp8dequant_compiled_flash", "fp8dequant_flashattn", "fp8dequant_compiled_flashattn")]
    if compose and len(compose) != len(backends):
        raise SystemExit(f"--backends mixes the E16-COMPOSE rows ({', '.join(compose)}) with other rows ({', '.join(n for n in backends if n not in compose)}): they run in their own invocation")
    rows4 = [name for name in backends if name in ROWS4 + FP8KV]
    if rows4 and len(rows4) != len(backends):
        raise SystemExit(f"--backends mixes the flash-attention 4 and cuDNN Python rows ({', '.join(rows4)}) with other rows ({', '.join(n for n in backends if n not in rows4)}): "
                         "they run in their own invocation")
    plan_choices = read_plan_choices(a.plan_choices) if a.plan_choices else {}
    dev = torch.device("cuda", 0)
    gpu = torch.cuda.get_device_name(0)
    unavailable = {}
    triton_fwd = None
    if "triton" in backends:
        try:
            from e16_fused_attention_fwd import attention_forward as triton_fwd
        except Exception as e:  # noqa: BLE001
            unavailable["triton"] = clean(f"import failed, {first_line(e)}")
            print(f"triton backend unavailable: {unavailable['triton']}")
    flash_attn_func = None
    flashattn_rows = [name for name in ("flash_attn", "epilogue_flashattn", "fp8dequant_flashattn", "fp8dequant_compiled_flashattn") if name in backends]
    if flashattn_rows:
        try:
            from flash_attn import flash_attn_func
        except Exception as e:  # noqa: BLE001
            for name in flashattn_rows:
                unavailable[name] = clean(f"import failed, {first_line(e)}")
            print(f"flash_attn unavailable ({', '.join(flashattn_rows)}): {clean(f'import failed, {first_line(e)}')}")
    flash_attn4_func = None
    flashattn4_rows = [name for name in rows4 if not name.startswith("cudnn_")]
    if flashattn4_rows:
        try:
            from flash_attn.cute import flash_attn_func as flash_attn4_func
            from flash_attn.cute import interface as flash_attn4_interface
        except Exception as e:  # noqa: BLE001
            for name in flashattn4_rows:
                unavailable[name] = clean(f"import failed, {first_line(e)}")
            print(f"flash-attention 4 unavailable ({', '.join(flashattn4_rows)}): {clean(f'import failed, {first_line(e)}')}")
    cudnn = None
    cudnn_rows = [name for name in rows4 if name in ["cudnn_python", *FP8KV]]
    if cudnn_rows:
        try:
            import cudnn
        except Exception as e:  # noqa: BLE001
            for name in cudnn_rows:
                unavailable[name] = clean(f"import failed, {first_line(e)}")
            print(f"cuDNN's Python frontend unavailable ({', '.join(cudnn_rows)}): {clean(f'import failed, {first_line(e)}')}")
    deq_compiled = None
    if "dequant_compiled_flash" in backends:
        try:
            from torch import _dynamo   # not "import torch._dynamo": inside a function that would make `torch` a local name of main()
            _dynamo.config.cache_size_limit = 256   # one compiled graph per configuration (the default of 8 would silently fall back to eager)
            _dynamo.config.accumulated_cache_size_limit = 1024
            deq_compiled = torch.compile(lambda k8_, ks_, v8_, vs_: ((k8_ * ks_[..., None]).to(torch.bfloat16), (v8_ * vs_[..., None]).to(torch.bfloat16)), dynamic=False)
        except Exception as e:  # noqa: BLE001
            unavailable["dequant_compiled_flash"] = clean(f"torch.compile failed, {first_line(e)}")
            print(f"dequant_compiled_flash unavailable: {unavailable['dequant_compiled_flash']}")
    # the e4m3 dequantisation compiled by TorchInductor (E16-COMPOSE): e4m3 -> fp32 (exact), times the per-token scale, -> bf16 (one rounding)
    deq8_compiled = None
    deq8_rows = [name for name in ("fp8dequant_compiled_flash", "fp8dequant_compiled_flashattn", "fp8dequant_compiled_flashattn4") if name in backends]
    if deq8_rows:
        try:
            from torch import _dynamo
            _dynamo.config.cache_size_limit = 256
            _dynamo.config.accumulated_cache_size_limit = 1024
            deq8_compiled = torch.compile(lambda k8_, ks_, v8_, vs_: ((k8_.to(torch.float32) * ks_[..., None]).to(torch.bfloat16), (v8_.to(torch.float32) * vs_[..., None]).to(torch.bfloat16)),
                                          dynamic=False)
        except Exception as e:  # noqa: BLE001
            for name in deq8_rows:
                unavailable[name] = clean(f"torch.compile failed, {first_line(e)}")
            print(f"{', '.join(deq8_rows)} unavailable: torch.compile failed, {clean(first_line(e))}")
    sdpa = {"flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH}
    calls = {name: (lambda q, k, v, c, name=name: _sdpa_call(sdpa[name], q, k, v, c)) for name in ("flash", "cudnn", "efficient", "math") if name in backends}
    if flash_attn_func is not None and "flash_attn" in backends:
        calls["flash_attn"] = lambda q, k, v, c: flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=c)
    if flash_attn4_func is not None and "flash_attn4" in backends:
        calls["flash_attn4"] = lambda q, k, v, c: flash_attn4_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=c)[0]
    if triton_fwd is not None:
        calls["triton"] = lambda q, k, v, c: triton_fwd(q, k, v, c)
    if deq_compiled is not None:
        calls["dequant_compiled_flash"] = lambda q, k, v, c: deq_compiled(torch.ones_like(k, dtype=torch.int8), torch.ones(k.shape[:-1], device=k.device, dtype=torch.float32),
                                                                             torch.ones_like(v, dtype=torch.int8), torch.ones(v.shape[:-1], device=v.device, dtype=torch.float32))
    if deq8_compiled is not None:
        calls["fp8dequant_compiled"] = lambda q, k, v, c: deq8_compiled(torch.zeros_like(k, dtype=torch.uint8).view(torch.float8_e4m3fn), torch.ones(k.shape[:-1], device=k.device, dtype=torch.float32),
                                                                          torch.zeros_like(v, dtype=torch.uint8).view(torch.float8_e4m3fn), torch.ones(v.shape[:-1], device=v.device, dtype=torch.float32))
    # every configuration's input file is checked and hashed before the CSV is opened: a missing file must not leave a partial CSV
    inputs = []
    for d in [int(x) for x in a.dims.split(",")]:
        for seq in [int(x) for x in a.seqs.split(",")]:
            bh = a.bh if a.bh > 0 else max(a.min_bh, a.tokens // seq)
            path = os.path.join(a.input_dir, f"e16_input_d{d}_s{seq}_bh{bh}.bin")
            size = 10 * bh * seq * d + 16 * bh * seq
            if not os.path.isfile(path) or os.path.getsize(path) != size:
                raise SystemExit(f"{path}: missing or not {size} bytes (run an FKL E16 program with E16_INPUT_DIR={a.input_dir} first)")
            inputs.append((path, size, file_sha256(path)))
    probes = probe(dev, calls)
    for name, result in probes.items():
        print(f"probe {name}: {result}", flush=True)
    with open(a.out, "w", newline="") as f, Repetitions(a.out) as repetitions:
        for line in header_lines(probes, unavailable, inputs, rows4, a.plan_choices):
            f.write(line + "\n")
        w = csv.writer(f)
        w.writerow(COLUMNS)
        config_index = 0
        for d in [int(x) for x in a.dims.split(",")]:
            for seq in [int(x) for x in a.seqs.split(",")]:
                bh = a.bh if a.bh > 0 else max(a.min_bh, a.tokens // seq)
                # the inputs of the FKL program: Q, K, V (bf16) and K and V in int8 with their fp32 per-token scales, read from its file (the layout is in the docstring)
                path = os.path.join(a.input_dir, f"e16_input_d{d}_s{seq}_bh{bh}.bin")
                n, tokens = bh * seq * d, bh * seq
                raw = torch.from_file(path, shared=False, size=10 * n + 16 * tokens, dtype=torch.uint8)
                offsets = {}
                at = 0
                for name, size in (("q", 2 * n), ("k", 2 * n), ("v", 2 * n), ("k8", n), ("ks", 4 * tokens), ("v8", n), ("vs", 4 * tokens), ("kf8", n), ("kf8s", 4 * tokens), ("vf8", n), ("vf8s", 4 * tokens)):
                    offsets[name] = (at, at + size)
                    at += size
                part = lambda name: raw[offsets[name][0]:offsets[name][1]]
                q = part("q").view(torch.bfloat16).reshape(1, bh, seq, d).to(dev)
                k = part("k").view(torch.bfloat16).reshape(1, bh, seq, d).to(dev)
                v = part("v").view(torch.bfloat16).reshape(1, bh, seq, d).to(dev)
                k8 = part("k8").view(torch.int8).reshape(1, bh, seq, d).to(dev)
                v8 = part("v8").view(torch.int8).reshape(1, bh, seq, d).to(dev)
                ks = part("ks").view(torch.float32).reshape(1, bh, seq).to(dev)
                vs = part("vs").view(torch.float32).reshape(1, bh, seq).to(dev)
                fp8_rows = any(name in backends for name in (*FP8KV, "fp8dequant_flash", "fp8dequant_compiled_flash", "fp8dequant_flashattn", "fp8dequant_compiled_flashattn",
                                                             "fp8dequant_flashattn4", "fp8dequant_compiled_flashattn4"))
                kf8 = part("kf8").view(torch.float8_e4m3fn).reshape(1, bh, seq, d).to(dev) if fp8_rows else None    # the e4m3 K and V of the FKL program (e4m3fn: NVIDIA's E4M3)
                vf8 = part("vf8").view(torch.float8_e4m3fn).reshape(1, bh, seq, d).to(dev) if fp8_rows else None
                kf8s = part("kf8s").view(torch.float32).reshape(1, bh, seq).to(dev) if fp8_rows else None
                vf8s = part("vf8s").view(torch.float32).reshape(1, bh, seq).to(dev) if fp8_rows else None
                del raw
                # the 0-dim tensors of the epilogue
                epi_a = torch.tensor(a.epi_a, device=dev, dtype=torch.bfloat16)
                epi_b = torch.tensor(a.epi_b, device=dev, dtype=torch.bfloat16)
                for causal in [bool(int(x)) for x in a.causal.split(",")]:
                    heads = [0, bh - 1] if bh > 1 else [0]   # the first and the last head, as the FKL program
                    ref = reference(q, k, v, causal, heads)
                    ref_deq = ref_epi = None
                    if "dequant_flash" in backends or deq_compiled is not None:
                        kd32 = k8[:, heads].float() * ks[:, heads, :, None]
                        vd32 = v8[:, heads].float() * vs[:, heads, :, None]
                        with sdpa_kernel(SDPBackend.MATH):
                            ref_deq = F.scaled_dot_product_attention(q[:, heads].float(), kd32, vd32, is_causal=causal)
                    if "epilogue_flash" in backends or "epilogue_flashattn" in backends or "epilogue_flashattn4" in backends:
                        ref_epi = ref * a.epi_a + a.epi_b
                    ref_deq8 = None
                    if fp8_rows:
                        kd32 = kf8[:, heads].float() * kf8s[:, heads, :, None]
                        vd32 = vf8[:, heads].float() * vf8s[:, heads, :, None]
                        with sdpa_kernel(SDPBackend.MATH):
                            ref_deq8 = F.scaled_dot_product_attention(q[:, heads].float(), kd32, vd32, is_causal=causal)

                    def emit(name, position=0, **values):
                        row = {"gpu": gpu, "variant": name, "d": d, "seq": seq, "bh": bh, "causal": int(causal), "position": position}
                        row.update(values)
                        w.writerow([row.get(c, "") for c in COLUMNS])
                        f.flush()
                        print(" ".join(str(row.get(c, "")) for c in COLUMNS[:19] + ["note"]), flush=True)   # without the kernel names (long), with the note (the reason of a failure)

                    def run(name, fn, ref_for, position, schedule=""):
                        try:
                            out = fn()
                            if a.profile:   # a second call, inside an NVTX range that names the row: PyTorch launches other kernels too (reference, conversions)
                                torch.cuda.synchronize()
                                with torch.cuda.nvtx.range(f"E16 {name} D={d} S={seq} causal={int(causal)}"):
                                    fn()
                                    torch.cuda.synchronize()
                                emit(name, position, blocks=0, schedule=clean(schedule), note="profile run: one call in an NVTX range, not timed")
                                return
                            timing, mx, mean = check_and_measure(fn, out, lambda o: errors(o.reshape(1, bh, seq, d), ref if ref_for is None else ref_for, heads), a.warmup, a.iters, a.block_ms, a.warmup_ms)
                            timing.names = [n[:70] for n in timing.names]
                            emit(name, position, max_abs_err=f"{mx:.6g}", mean_abs_err=f"{mean:.6g}", schedule=clean(schedule), **timing.columns(flops(bh, seq, d, causal)))
                            repetitions.write(name, d, seq, causal, timing)
                        except Exception as e:  # noqa: BLE001
                            emit(name, position, blocks=0, note=clean(first_line(e)))
                            torch.cuda.empty_cache()

                    for name, why in unavailable.items():
                        emit(name, 0, blocks=0, note=f"unavailable: {why}")

                    def sdpa_variant(name):
                        def fn():
                            with sdpa_kernel(sdpa[name]):
                                return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
                        return fn

                    def fn_deq():
                        kk = torch.mul(k8, ks[..., None], out=torch.empty_like(k))    # int8 * fp32, rounded to bf16 in the same elementwise kernel
                        vv = torch.mul(v8, vs[..., None], out=torch.empty_like(v))
                        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                            return F.scaled_dot_product_attention(q, kk, vv, is_causal=causal)

                    def fn_deq_compiled():
                        kk, vv = deq_compiled(k8, ks, v8, vs)    # compiled by TorchInductor
                        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                            return F.scaled_dot_product_attention(q, kk, vv, is_causal=causal)

                    def fn_epi():
                        with sdpa_kernel(sdpa["flash"]):
                            o = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
                        return torch.addcmul(epi_b, o, epi_a)    # b + o * a in one elementwise kernel

                    # E16-COMPOSE rows: the e4m3 dequantisation, eager (two elementwise kernels per tensor: .to(bfloat16), exact for e4m3, then the multiplication by the fp32 scales into bf16)
                    # or compiled, then flash or flash_attn; and flash_attn with the separate epilogue
                    def fn_fp8deq():
                        kk = torch.mul(kf8.to(torch.bfloat16), kf8s[..., None], out=torch.empty_like(k))
                        vv = torch.mul(vf8.to(torch.bfloat16), vf8s[..., None], out=torch.empty_like(v))
                        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                            return F.scaled_dot_product_attention(q, kk, vv, is_causal=causal)

                    def fn_fp8deq_compiled():
                        kk, vv = deq8_compiled(kf8, kf8s, vf8, vf8s)
                        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                            return F.scaled_dot_product_attention(q, kk, vv, is_causal=causal)

                    def fn_epi_flashattn():
                        o = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal).transpose(1, 2)
                        return torch.addcmul(epi_b, o, epi_a)

                    def fn_fp8deq_flashattn():
                        kk = torch.mul(kf8.to(torch.bfloat16), kf8s[..., None], out=torch.empty_like(k))
                        vv = torch.mul(vf8.to(torch.bfloat16), vf8s[..., None], out=torch.empty_like(v))
                        return flash_attn_func(q.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2), causal=causal).transpose(1, 2)

                    def fn_fp8deq_compiled_flashattn():
                        kk, vv = deq8_compiled(kf8, kf8s, vf8, vf8s)
                        return flash_attn_func(q.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2), causal=causal).transpose(1, 2)

                    # the rows of flash-attention 4 (the package's cute folder), with the same separate steps as the rows of flash-attn 2: with the configuration that the package chooses for
                    # this call (config=None), and with another one (rows *_alt; the check has the rows flash_attn4@<number>). own is the package's choice, read back from a first call
                    schedules, fa4_plain, fa4_epilogue, fa4_fp8 = {}, [], [], []
                    if flash_attn4_func is not None:
                        with flash_attn4_choices(flash_attn4_interface) as choices:
                            flash_attn4_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal)
                        own, chosen = choices[0], plan_choices.get(("flash_attn4", d, seq, int(causal)))
                        fa4_configs = [("", None, own)]
                        if a.plans == "all":
                            fa4_configs += [(f"@{i}", config, config) for i, config in enumerate(flash_attn4_others(own), 1)]
                        elif chosen:
                            fa4_configs += [("_alt", config, config) for config in flash_attn4_others(own) if flash_attn4_name(config) == chosen]
                            if len(fa4_configs) != 2:
                                raise SystemExit(f"{a.plan_choices}: flash-attention 4 has no choice {chosen} next to its own, {flash_attn4_name(own)}")
                        for suffix, config, used in fa4_configs:
                            def fn_flashattn4(config=config):
                                return flash_attn4_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal, config=config)[0].transpose(1, 2)

                            def fn_epi_flashattn4(config=config):
                                o = flash_attn4_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal, config=config)[0].transpose(1, 2)
                                return torch.addcmul(epi_b, o, epi_a)

                            def fn_fp8deq_flashattn4(config=config):
                                kk = torch.mul(kf8.to(torch.bfloat16), kf8s[..., None], out=torch.empty_like(k))
                                vv = torch.mul(vf8.to(torch.bfloat16), vf8s[..., None], out=torch.empty_like(v))
                                return flash_attn4_func(q.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2), causal=causal, config=config)[0].transpose(1, 2)

                            def fn_fp8deq_compiled_flashattn4(config=config):
                                kk, vv = deq8_compiled(kf8, kf8s, vf8, vf8s)
                                return flash_attn4_func(q.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2), causal=causal, config=config)[0].transpose(1, 2)

                            fa4_plain.append(("flash_attn4" + suffix, fn_flashattn4, None))
                            if a.plans == "own":   # the check times the attention alone: it is the same in the four rows
                                fa4_epilogue.append(("epilogue_flashattn4" + suffix, fn_epi_flashattn4, None))
                                fa4_fp8.append(("fp8dequant_flashattn4" + suffix, fn_fp8deq_flashattn4, None))
                                if deq8_compiled is not None:
                                    fa4_fp8.append(("fp8dequant_compiled_flashattn4" + suffix, fn_fp8deq_compiled_flashattn4, None))
                            for name in ("flash_attn4", "epilogue_flashattn4", "fp8dequant_flashattn4", "fp8dequant_compiled_flashattn4"):
                                schedules[name + suffix] = f"flash-attention 4 with {'its own choice' if config is None else 'another choice than its own'}: {used} | plan {flash_attn4_name(used)}"

                    # cuDNN's Python graph of this configuration, its calls written out: bf16 Q, K, V of dimensions (BH, 1, S, D), contiguous, as in the C++ cuDNN program -> bf16 O.
                    # cudnn_python: the plans in cuDNN's own order (heuristic mode A), the first one that builds runs. Then another plan of that list, on a graph of its own: the one chosen for
                    # this configuration (cudnn_python_alt) or, in the check, every other one (cudnn_python@<place in the list>). A graph that cannot be built writes its message in the row
                    # K and V in e4m3 (cudnn_fp8kv_*): the same node, with their scales as two more tensors, and for cudnn_fp8kv_bi_python the note that asks for the batch-invariant class
                    cudnn_calls, cudnn_fp8kv_calls, cudnn_graphs = [], [], [(name, None) for name in cudnn_rows] if cudnn is not None else []
                    for cudnn_row, place in cudnn_graphs:
                        base = cudnn_row.partition("@")[0].removesuffix("_alt")
                        try:
                            dims, strides = [bh, 1, seq, d], [seq * d, seq * d, d, 1]
                            kv_type = cudnn.data_type.FP8_E4M3 if base in FP8KV else cudnn.data_type.BFLOAT16
                            graph = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
                            qt = graph.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.BFLOAT16, name="Q")
                            kt = graph.tensor(dim=dims, stride=strides, data_type=kv_type, name="K")
                            vt = graph.tensor(dim=dims, stride=strides, data_type=kv_type, name="V")
                            scales = {}
                            if base in FP8KV:
                                scales = {name: graph.tensor(dim=[bh, 1, seq, 1], stride=[seq, seq, 1, 1], data_type=cudnn.data_type.FLOAT, name=name) for name in ("descale_k", "descale_v")}
                            ot, _ = graph.sdpa(qt, kt, vt, attn_scale=1.0 / math.sqrt(d), generate_stats=False, use_causal_mask=causal, **scales)
                            ot.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_dim(dims).set_stride(strides)
                            if base == "cudnn_fp8kv_bi_python":
                                graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
                            graph.validate()
                            graph.build_operation_graph()
                            graph.create_execution_plans([cudnn.heur_mode.A])
                            if place is not None:
                                graph.select_plan(place)   # strict: build_plans() stops if this plan does not build
                            graph.check_support()
                            graph.build_plans()
                            names = [clean(graph.get_plan_name_at_index(i)) for i in range(graph.get_execution_plan_count())]
                            if place is None:
                                place, chosen = getattr(graph, "_plan_index", 0), plan_choices.get((cudnn_row, d, seq, int(causal)))
                                if a.plans == "all":
                                    cudnn_graphs += [(f"{cudnn_row}@{i}", i) for i in range(len(names)) if i != place]
                                elif chosen:
                                    if chosen not in names or chosen == names[place]:
                                        raise SystemExit(f"{a.plan_choices}: cuDNN has no plan {chosen} next to its own choice, {names[place]}")
                                    cudnn_graphs.append((cudnn_row + "_alt", names.index(chosen)))
                            what = {"cudnn_python": "", "cudnn_fp8kv_python": "K and V from e4m3 to bf16 inside the kernel, both products in bf16; ",
                                    "cudnn_fp8kv_bi_python": "K and V from e4m3 to bf16 inside the kernel, both products in bf16; asked for with the numerical note BATCH_INVARIANT; "}[base]
                            schedules[cudnn_row] = (f"{what}cuDNN {cudnn.backend_version()} frontend {cudnn.__version__}; engine id {graph.get_engine_and_knobs_at_index(place)[0]}; "
                                                    f"{'a Python engine' if graph.selected_engine is not None else 'an engine of the cuDNN library'}; plan {place} of 0 to {len(names) - 1} | plan {names[place]}")
                            workspace = torch.empty(max(graph.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
                            o_cudnn = torch.empty(dims, device=dev, dtype=torch.bfloat16)
                            pack = {qt: q.view(dims), kt: (kf8 if base in FP8KV else k).view(dims), vt: (vf8 if base in FP8KV else v).view(dims), ot: o_cudnn}
                            if base in FP8KV:
                                pack.update({scales["descale_k"]: kf8s.view(bh, 1, seq, 1), scales["descale_v"]: vf8s.view(bh, 1, seq, 1)})

                            def fn_cudnn_python(graph=graph, pack=pack, workspace=workspace, o_cudnn=o_cudnn):
                                graph.execute(pack, workspace)
                                return o_cudnn
                            (cudnn_fp8kv_calls if base in FP8KV else cudnn_calls).append((cudnn_row, fn_cudnn_python, ref_deq8 if base in FP8KV else None))
                        except Exception as e:  # noqa: BLE001
                            emit(cudnn_row, 0, blocks=0, note=clean(first_line(e)))

                    # the variants of this configuration in GROUPS; a group is measured together (its members are adjacent): {flash, epilogue_flash, dequant_flash, dequant_compiled_flash}, then one group per other baseline.
                    # ORDER: the groups are rotated by (configuration index + --rotate) mod (number of groups) and the members of the first group are reversed when that shift is odd.
                    quad = []
                    if "flash" in backends:
                        quad.append(("flash", sdpa_variant("flash"), None))
                    if "epilogue_flash" in backends:
                        quad.append(("epilogue_flash", fn_epi, ref_epi))
                    if "dequant_flash" in backends:
                        quad.append(("dequant_flash", fn_deq, ref_deq))
                    if deq_compiled is not None:
                        quad.append(("dequant_compiled_flash", fn_deq_compiled, ref_deq))
                    groups = [quad] if quad else []
                    for name in ("cudnn", "efficient", "math"):
                        if name not in backends:
                            continue
                        if name == "math" and bh * seq * seq * 2 / 2**30 > a.max_math_gb:
                            emit(name, 0, blocks=0, note=f"skipped: S x S scores of {bh * seq * seq * 2 / 2**30:.1f} GiB")
                            continue
                        groups.append([(name, sdpa_variant(name), None)])
                    if flash_attn_func is not None and "flash_attn" in backends:
                        qf, kf, vf = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)   # (1, S, BH, D) views of the same memory
                        groups.append([("flash_attn", (lambda qf=qf, kf=kf, vf=vf: flash_attn_func(qf, kf, vf, causal=causal).transpose(1, 2)), None)])
                    if triton_fwd is not None:
                        groups.append([("triton", (lambda: triton_fwd(q, k, v, causal)), None)])
                    # E16-COMPOSE: the new rows in their own groups (they run in their own invocation, so these are the only groups then)
                    if flash_attn_func is not None and "epilogue_flashattn" in backends:
                        groups.append([("epilogue_flashattn", fn_epi_flashattn, ref_epi)])
                    pair = []
                    if "fp8dequant_flash" in backends:
                        pair.append(("fp8dequant_flash", fn_fp8deq, ref_deq8))
                    if deq8_compiled is not None and "fp8dequant_compiled_flash" in backends:
                        pair.append(("fp8dequant_compiled_flash", fn_fp8deq_compiled, ref_deq8))
                    if pair:
                        groups.append(pair)
                    pair = []
                    if flash_attn_func is not None and "fp8dequant_flashattn" in backends:
                        pair.append(("fp8dequant_flashattn", fn_fp8deq_flashattn, ref_deq8))
                    if flash_attn_func is not None and deq8_compiled is not None and "fp8dequant_compiled_flashattn" in backends:
                        pair.append(("fp8dequant_compiled_flashattn", fn_fp8deq_compiled_flashattn, ref_deq8))
                    if pair:
                        groups.append(pair)
                    # flash-attention 4 and cuDNN's Python engine (their own invocation: these are the only groups then)
                    for group in ([x for x in fa4_plain if x[0].partition("@")[0].removesuffix("_alt") in backends], cudnn_calls, [(name, fn, ref_epi) for name, fn, _ in fa4_epilogue if name.removesuffix("_alt") in backends],
                                  [(name, fn, ref_deq8) for name, fn, _ in fa4_fp8 if name.removesuffix("_alt") in backends], cudnn_fp8kv_calls):
                        if group:
                            groups.append(group)
                    if groups:
                        shift = (config_index + a.rotate) % len(groups)
                        groups = groups[shift:] + groups[:shift]
                        position = 0
                        for gi, group in enumerate(groups):
                            members = list(group)
                            if len(members) > 1 and shift % 2 == 1:
                                members.reverse()
                            for name, fn, ref_for in members:
                                position += 1
                                run(name, fn, ref_for, position, schedules.get(name, ""))
                    config_index += 1
                del q, k, v, k8, v8, ks, vs, kf8, vf8, kf8s, vf8s
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
