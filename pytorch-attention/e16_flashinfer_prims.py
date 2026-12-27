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
"""E16 with FP8 inputs (Q, K and V in e4m3, both products on FP8 tensor cores): FlashInfer 0.7.8 with its back-end cute-dsl-prims. Compute capability 12.0 only.

  python pytorch-attention/e16_flashinfer_prims.py --compile-only --tiles all                        (before the timed runs; the kernels go into the library's cache)
  python pytorch-attention/e16_flashinfer_prims.py --tiles all --out e16_flashinfer_prims.csv --input-dir <E16_FP8_INPUT_DIR of e16_fp8_cu> [--tokens 65536] [--rotate 0] [--profile]
  python pytorch-attention/e16_flashinfer_prims.py --refusals                                        (what the back-end does not take, with its own messages; prints lines, no CSV)

The environment, the commands and the facts about the back-end are in e16_flashinfer.md; nothing is added to its 56 packages. Rows:
  flashinfer_prims_fp8               the wrapper that a user calls, BatchPrefillWithRaggedKVCacheWrapper(backend="cute-dsl-prims"); the three scales are arguments of run(); tile 128 x 128, its only one
  flashinfer_prims_fp8@q<Q>kv<K>     --tiles all: the library's function under it, sm120_fmha_fp8_ragged_prefill, with the other tiles that it has (64 or 128 queries, 64 or 128 keys)
Inputs, scales, reference and the check input are those of e16_fp8_baselines.py; timing, columns and errors those of e16_baselines.py.

A TIMED OR PROFILED RUN NEVER COMPILES. It sets FLASHINFER_DISABLE_JIT, with which the library loads these kernels from its cache and refuses to compile. If one is missing, or made by other package
versions, the program names it and stops before the CSV is opened. The CSV names every kernel with its checksum.
"""
import argparse
import csv
import datetime
import math
import os
import subprocess
import time
from importlib.metadata import version

import flashinfer
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from e16_baselines import COLUMNS, Repetitions, clean, errors, file_sha256, flops, measure
from e16_flashinfer import header_lines, kernels_of, message_of
from e16_fp8_baselines import PEAKED, PEAKED_OUTPUT, name_of

E4M3, BF16, FP16 = torch.float8_e4m3fn, torch.bfloat16, torch.float16
BACKEND = "cute-dsl-prims"
OWN, OTHERS = (128, 128), [(128, 64), (64, 128), (64, 64)]   # (queries, keys)
WORKSPACE = 128 * 1024 * 1024   # bytes, the size in FlashInfer's examples


def load_kernels(dims, masks, tiles, dev, may_compile):
    """Loads every kernel of the run from the library's cache, with the library's own function, which plan() calls. Only --compile-only compiles the missing ones. Returns one line per kernel for the CSV."""
    from flashinfer.cute_dsl.attention.fmha.sm120 import compile_sm120_fmha_fp8_ragged_kernel
    from flashinfer.jit import MissingJITCacheError, env
    from flashinfer.jit.cute_dsl_core import _get_compile_arch, cute_dsl_cache_disabled
    if cute_dsl_cache_disabled() or (may_compile and "FLASHINFER_DISABLE_JIT" in os.environ):
        raise SystemExit("unset FLASHINFER_CUTE_DSL_DISABLE_CACHE and FLASHINFER_DISABLE_JIT: with the first the library compiles in every run, with the second --compile-only cannot compile")
    if not may_compile:
        os.environ["FLASHINFER_DISABLE_JIT"] = "1"   # until the end of the program, so plan() and run() cannot compile either
    folder, lines, missing = env.FLASHINFER_JIT_DIR / f"sm120_prims_fmha_fp8_{_get_compile_arch()}_cute_dsl", [], []
    for d in dims:
        for causal in masks:
            for tile_q, tile_kv in tiles:
                path = folder / f"ragged_float8_e4m3fn_bfloat16_hq1_hkv1_d{d}_causal{int(causal)}_kt{tile_kv}_qt{tile_q}_lse0_balanced{int(causal)}_skip0.o"
                before, t = path.stat().st_mtime_ns if path.is_file() else None, time.perf_counter()
                try:
                    compile_sm120_fmha_fp8_ragged_kernel(in_dtype=E4M3, out_dtype=BF16, num_qo_heads=1, num_kv_heads=1, head_dim=d, is_causal=causal, kv_tile=tile_kv, q_tile=tile_q, device=dev,
                                                         with_lse=False, balanced_scheduler=causal, enable_skip_softmax=False)
                except MissingJITCacheError:
                    missing.append(f"  D={d} causal={int(causal)} tile {tile_q}x{tile_kv}: {path}")
                    continue
                how = f"{'loaded from the cache' if path.stat().st_mtime_ns == before else 'compiled'} in {time.perf_counter() - t:.2f} s"
                lines.append(f"kernel D={d} causal={int(causal)} tile {tile_q}x{tile_kv}: {how}; {path.name} {path.stat().st_size} bytes sha256 {file_sha256(path)}")
                print(lines[-1], flush=True)
    if missing:
        raise SystemExit("A timed run must not compile. Run --compile-only first, with the same --dims, --causal and --tiles. Not in the library's cache, or made by other package versions:\n" + "\n".join(missing))
    return lines


def program_commit():
    """The commit of fkl-benchmarks that this program belongs to, '-dirty' if a file of the checkout differs from it."""
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"], cwd=os.path.dirname(os.path.abspath(__file__)), capture_output=True, text=True).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def refusals(dims, dev):
    """What a user could also ask for, one call each: the library's own message, or 'accepted'. Without a GPU of compute capability 12.0 only the first line means something."""
    seq, bh = 512, 2
    offsets = torch.arange(0, bh + 1, dtype=torch.int32, device=dev) * seq
    workspace = torch.empty(WORKSPACE, dtype=torch.uint8, device=dev)

    def ask(d, q=E4M3, kv=E4M3, o=BF16, layout="NHD", backend=BACKEND, extra=(), plan=None, **run):
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout=layout, backend=backend)
        wrapper.plan(offsets, offsets, 1, 1, d, q_data_type=q, kv_data_type=kv, o_data_type=o, **(plan or {}))
        x, y = (torch.randn(bh * seq, 1, d, device=dev).to(t) for t in (q, kv))
        wrapper.run(x, y, y, *extra, out=torch.empty(bh * seq, 1, d, dtype=o, device=dev), **run)

    for d in dims:
        s = torch.full((1,), 0.01, device=dev)
        for text, call in [
            ("as the timed row", lambda: ask(d, q_scale=0.01, k_scale=0.01, v_scale=0.01)),
            ("fp16 output", lambda: ask(d, o=FP16)),
            ("e4m3 output", lambda: ask(d, o=E4M3)),
            ("the scales as tensors of one element", lambda: ask(d, q_scale=s, k_scale=s, v_scale=s)),
            ("one scale of V per token", lambda: ask(d, v_scale=torch.ones(bh * seq, 1, device=dev))),
            ("a scale of the output (o_scale)", lambda: ask(d, o_scale=2.0)),
            ("more arguments of run(), as jit_args needs them", lambda: ask(d, extra=(1.0, 1.25, 0.5))),
            ("Q in bf16, K and V in e4m3", lambda: ask(d, q=BF16)),
            ("Q, K and V in bf16", lambda: ask(d, q=BF16, kv=BF16)),
            ("Q, K and V in float8_e5m2", lambda: ask(d, q=torch.float8_e5m2, kv=torch.float8_e5m2)),
            ("kv_layout HND", lambda: ask(d, layout="HND")),
            ("fp16 accumulation (use_fp16_qk_reduction)", lambda: ask(d, plan=dict(use_fp16_qk_reduction=True))),
            ("a sliding window (window_left)", lambda: ask(d, plan=dict(window_left=64))),
            ("the default back-end (auto)", lambda: ask(d, backend="auto")),
        ]:
            try:
                call()
                answer = "accepted"
            except Exception as e:  # noqa: BLE001
                answer = "REFUSED: " + message_of(e)
            print(f"D={d}; {text}: {answer}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    ap.add_argument("--input-dir", help="E16_FP8_INPUT_DIR of the FKL program")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--refusals", action="store_true")
    ap.add_argument("--tiles", choices=("own", "all"), default="own")
    ap.add_argument("--dims", default="64,128")
    ap.add_argument("--seqs", default="512,1024,2048,4096,8192")
    ap.add_argument("--tokens", type=int, default=65536, help="BH x S of every configuration")
    ap.add_argument("--min-bh", type=int, default=4)
    ap.add_argument("--causal", default="0,1")
    ap.add_argument("--iters", type=int, default=15, help="blocks, and single calls")
    ap.add_argument("--block-ms", type=float, default=20.0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--warmup-ms", type=float, default=300.0)
    ap.add_argument("--rotate", type=int, default=0, help="offset of the order of the rows")
    ap.add_argument("--profile", action="store_true", help="no timing, one call per row in an NVTX range 'E16 <variant> D=<d> S=<seq> causal=<0|1>', for Nsight Compute")
    a = ap.parse_args()
    dims, seqs, masks = [int(x) for x in a.dims.split(",")], [int(x) for x in a.seqs.split(",")], [bool(int(x)) for x in a.causal.split(",")]
    dev = torch.device("cuda", 0)
    if a.refusals:
        return refusals(dims, dev)
    from flashinfer.attention.cute_dsl import sm120_fmha_fp8_ragged_prefill
    tiles = [OWN] + (OTHERS if a.tiles == "all" else [])
    kernels = load_kernels(sorted({PEAKED[0], *dims}), sorted({False, *masks}), tiles, dev, a.compile_only)
    if a.compile_only:
        return
    if not (a.out and a.input_dir):
        ap.error("--out and --input-dir are required for a run")
    configs = [(*PEAKED, False, True)] + [(d, s, max(a.min_bh, a.tokens // s), c, False) for d in dims for s in seqs for c in masks]
    files = []
    for d, seq, bh, peaked in dict.fromkeys((d, s, b, p) for d, s, b, _, p in configs):
        path = os.path.join(a.input_dir, name_of(d, seq, bh, peaked))
        if not os.path.isfile(path) or os.path.getsize(path) != 3 * bh * seq * d + 12:
            raise SystemExit(f"{path}: missing or not {3 * bh * seq * d + 12} bytes (run e16_fp8_cu with E16_FP8_INPUT_DIR={a.input_dir} first)")
        files.append((path, file_sha256(path)))
    gpu = torch.cuda.get_device_name(0)
    # the facts about the machine, FlashInfer and its packages as in e16_flashinfer.csv, without the lines about nvcc, which compiles nothing here
    common = [x for x in header_lines([], [], {}, True) if not x.startswith(("# experiment", "# date", "# compilers set now", "# nvcc options", "# environment", "# modules", "# --probe-fp8", "# controls"))]
    header = ["# experiment: E16 with FP8 inputs (Q, K and V in e4m3), FlashInfer's back-end cute-dsl-prims", f"# date: {datetime.datetime.now().isoformat(timespec='seconds')}",
              f"# program: fkl-benchmarks {program_commit()}", *common,
              f"# compiler of the kernels: the CuTe DSL of the package nvidia-cutlass-dsl {version('nvidia-cutlass-dsl')}, which brings its own; the nvcc of CUDA_HOME is not used",
              "# environment: " + "; ".join(f"{n}={v}" for n, v in sorted(os.environ.items()) if n.startswith(("FLASHINFER_", "CUTE_DSL_", "PRIMS_"))),
              "# kernels: compiled before this run (--compile-only); FLASHINFER_DISABLE_JIT, set by this program, forbids the library to compile during it", *(f"# {line}" for line in kernels),
              "# input: the files e16_fp8_*.bin of e16_fp8_cu (e4m3 Q, K, V and one fp32 scale for each); every row reads views of (BH, S, D) contiguous tensors, no copy; time = per call from blocks of "
              "back-to-back calls between two CUDA events, single = one synchronised call; warm-up before",
              "# preparation: outside the timed call and not in prep_us_per_call: workspace, wrapper and plan() (together in the column schedule) and the compilation; the output buffer exists before timing",
              "# ORDER: the rows are rotated by (configuration index + --rotate) mod the number of rows; the check input comes first and is not timed",
              *(f"# input file: {p} {os.path.getsize(p)} bytes sha256 {h}" for p, h in files)]

    with open(a.out, "w", newline="") as f, Repetitions(a.out) as repetitions:
        for line in header:
            f.write(line + "\n")
        w = csv.writer(f)
        w.writerow(COLUMNS)
        workspace = torch.empty(WORKSPACE, dtype=torch.uint8, device=dev)
        for index, (d, seq, bh, causal, peaked) in enumerate(configs):
            n = bh * seq * d
            raw = torch.from_file(os.path.join(a.input_dir, name_of(d, seq, bh, peaked)), shared=False, size=3 * n + 12, dtype=torch.uint8)
            q, k, v = (raw[t * n:(t + 1) * n].view(E4M3).reshape(bh * seq, 1, d).to(dev) for t in range(3))   # (tokens, heads, D): each of the BH heads is a request of S tokens with one head
            sq, sk, sv = raw[3 * n:].view(torch.float32).tolist()
            o = torch.empty(bh * seq, 1, d, dtype=BF16, device=dev)
            heads = [0, bh - 1]
            with sdpa_kernel(SDPBackend.MATH):
                ref = F.scaled_dot_product_attention(*(x.view(1, bh, seq, d)[:, heads].float() * s for x, s in ((q, sq), (k, sk), (v, sv))), is_causal=causal)

            # ---- what a user writes: the wrapper and plan() once, run() per call
            t0 = time.perf_counter()
            offsets = torch.arange(0, bh + 1, dtype=torch.int32, device=dev) * seq
            wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD", backend=BACKEND)
            wrapper.plan(offsets, offsets, 1, 1, d, causal=causal, q_data_type=E4M3, kv_data_type=E4M3, o_data_type=BF16)
            torch.cuda.synchronize()
            plan_ms = (time.perf_counter() - t0) * 1e3

            def fn_wrapper():
                return wrapper.run(q, k, v, q_scale=sq, k_scale=sk, v_scale=sv, out=o)

            rows = [("flashinfer_prims_fp8", OWN, fn_wrapper)]
            for tile_q, tile_kv in tiles[1:]:

                def fn_direct(tile_q=tile_q, tile_kv=tile_kv):
                    sm120_fmha_fp8_ragged_prefill(q, k, v, o, offsets, offsets, max_seqlen_q=seq, is_causal=causal, sm_scale=sq * sk / math.sqrt(d), v_scale=sv, q_tile=tile_q, kv_tile=tile_kv)
                    return o

                rows.append((f"flashinfer_prims_fp8@q{tile_q}kv{tile_kv}", (tile_q, tile_kv), fn_direct))
            shift = 0 if peaked else (index - 1 + a.rotate) % len(rows)
            for position, (name, (tile_q, tile_kv), fn) in enumerate(rows[shift:] + rows[:shift], 1):
                row = {"gpu": gpu, "variant": name, "d": d, "seq": seq, "bh": bh, "causal": int(causal), "position": position, "blocks": 0, "block_q": tile_q, "block_kv": tile_kv}
                text = f"both products in fp8; fp32 accumulation; FlashInfer {flashinfer.__version__} {BACKEND}; tile {tile_q}x{tile_kv}; wrapper and plan() {plan_ms:.2f} ms, once"
                try:
                    o.zero_()
                    mx, mean = errors(fn().view(1, bh, seq, d), ref, heads)
                    row.update(max_abs_err=f"{mx:.6g}", mean_abs_err=f"{mean:.6g}")
                    if peaked:
                        row["note"] = (f"check input (one key far above 4095 equal ones; not timed): every output element should be {PEAKED_OUTPUT:.6f}; "
                                       f"got {o.float().min().item():.6g} to {o.float().max().item():.6g}")
                    elif a.profile:
                        torch.cuda.synchronize()
                        with torch.cuda.nvtx.range(f"E16 {name} D={d} S={seq} causal={int(causal)}"):
                            fn()
                            torch.cuda.synchronize()
                        row["note"] = "profile run: one call in an NVTX range, not timed"
                    else:
                        ms, lo, hi, single, reps, start, end, per_call = measure(fn, a.warmup, a.iters, a.block_ms, a.warmup_ms)
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        for _ in range(20):
                            fn()
                        host_us = (time.perf_counter() - t0) / 20 * 1e6   # the time of the CPU to start one call; the block time is a GPU time only while this is below it
                        torch.cuda.synchronize()
                        names = kernels_of(fn)
                        row.update(blocks=a.iters, calls_per_block=reps, t_start_ms=start, t_end_ms=end, time_ms_median=f"{ms:.5f}", time_ms_min=f"{lo:.5f}", time_ms_max=f"{hi:.5f}",
                                   single_ms_median=f"{single:.5f}", tflops_median=f"{flops(bh, seq, d, causal) / (ms * 1e-3) / 1e12:.3f}", kernels=len(names), kernel_facts=clean(" ; ".join(names)),
                                   prep_us_per_call="none")
                        text += f"; CPU time to start a call {host_us:.0f} us"
                        row["note"] = "THE CPU IS THE LIMIT: starting a call takes longer than 0.8 of its time" if host_us > 800 * ms else ""
                except Exception as e:  # noqa: BLE001
                    row["note"] = clean("not run: " + message_of(e))
                    torch.cuda.empty_cache()
                row["schedule"] = clean(text)
                w.writerow([row.get(c, "") for c in COLUMNS])
                f.flush()
                if row["blocks"]:
                    repetitions.write(name, d, seq, causal, per_call, reps)
                print(" ".join(str(row.get(c, "")) for c in COLUMNS[:19] + ["note"]), flush=True)
            del q, k, v, o, ref, raw, wrapper, rows
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
