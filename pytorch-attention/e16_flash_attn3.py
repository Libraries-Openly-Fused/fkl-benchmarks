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
"""E16 with FlashAttention-3 (the folder hopper of the official repository), for GPUs of compute capability 9.0: forward attention on the inputs of the FKL programs.

  python pytorch-attention/e16_flash_attn3.py --library <folder> --out e16_flash_attn3.csv --input-dir <E16_INPUT_DIR> --fp8-input-dir <E16_FP8_INPUT_DIR> [--rows ...] [--rotate r] [--profile]

--library is the --build-lib folder of FlashAttention-3's own `setup.py build`: the package flash_attn_3 is in it. No package with ready kernels is used.
Rows, with the precision in which both matrix products are COMPUTED (the column schedule has it too):
  flash_attn3        bf16. flash_attn_func(q, k, v, causal=...) on E16's bf16 files
  flash_attn3_fp8    FP8. The same call on the FP8 files (e4m3, one fp32 scale for each of Q, K and V, the same value for every head), with q_descale, k_descale and v_descale; bf16 output
The library chooses its tile and its cluster itself, and nothing is forced. In a start for the GPU time the column kernel_facts has the name of the kernel, which has both in it.
Configurations, timing, checks and columns are those of e16_baselines.py, whose functions this program uses. The error is against an fp32 attention (math backend) of the same inputs (dequantised for the FP8
row), first and last head. The FP8 row has one more line with blocks = 0, the check input (one key far above 4095 equal ones; attention-libraries/e16_fp8_common.h): its note has the output range.
A call that the library refuses leaves its message in the row, and the other rows go on.
"""
import e16_gpu_time   # before torch

import argparse
import csv
import datetime
import math
import os
import platform
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e16_baselines import COLUMNS, Repetitions, check_and_measure, clean, errors, file_sha256, first_line, flops, os_kernel_lines, reference  # noqa: E402

PEAKED = (64, 4096, 4)   # D, S, BH of the check input
PEAKED_OUTPUT = 4095 * math.exp(-8) / (1 + 4095 * math.exp(-8))
ROWS = ["flash_attn3", "flash_attn3_fp8"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True, help="the --build-lib folder of FlashAttention-3's setup.py build")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dims", default="64,128")
    ap.add_argument("--seqs", default="512,1024,2048,4096,8192")
    ap.add_argument("--tokens", type=int, default=262144, help="BH x S of every configuration")
    ap.add_argument("--min-bh", type=int, default=4)
    ap.add_argument("--causal", default="0,1")
    ap.add_argument("--rows", default=",".join(ROWS))
    ap.add_argument("--iters", type=int, default=15, help="blocks, and single calls")
    ap.add_argument("--block-ms", type=float, default=20.0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--warmup-ms", type=float, default=300.0)
    ap.add_argument("--rotate", type=int, default=0, help="offset of the order of the rows")
    ap.add_argument("--profile", action="store_true", help="no timing, one call per row in an NVTX range 'E16 <variant> D=<d> S=<seq> causal=<0|1>', for Nsight Compute")
    ap.add_argument("--input-dir", required=True, help="E16_INPUT_DIR of the FKL programs")
    ap.add_argument("--fp8-input-dir", help="E16_FP8_INPUT_DIR of the FKL programs, for the row flash_attn3_fp8")
    a = ap.parse_args()
    selected = a.rows.split(",")
    if not set(selected) <= set(ROWS):
        raise SystemExit(f"--rows: {', '.join(sorted(set(selected) - set(ROWS)))} is not one of {', '.join(ROWS)}")
    fp8 = "flash_attn3_fp8" in selected
    if fp8 and not a.fp8_input_dir:
        raise SystemExit("the row flash_attn3_fp8 needs --fp8-input-dir")

    sys.path.insert(0, os.path.abspath(a.library))
    from flash_attn_3 import flash_attn_interface
    from flash_attn_config import CONFIG
    flash_attn_func = flash_attn_interface.flash_attn_func
    binary = sys.modules["flash_attn_3._C"].__file__
    if not os.path.realpath(binary).startswith(os.path.realpath(a.library) + os.sep):
        raise SystemExit(f"flash_attn_3 comes from {binary}, not from --library")

    dev = torch.device("cuda", 0)
    gpu, props = torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0)
    configs = [(d, s, max(a.min_bh, a.tokens // s), bool(int(c)), False) for d in map(int, a.dims.split(",")) for s in map(int, a.seqs.split(",")) for c in a.causal.split(",")]

    def bf16_file(d, seq, bh):
        return os.path.join(a.input_dir, f"e16_input_d{d}_s{seq}_bh{bh}.bin"), 10 * bh * seq * d + 16 * bh * seq

    def fp8_file(d, seq, bh, peaked=False):
        return os.path.join(a.fp8_input_dir, f"e16_fp8_{'peaked_' if peaked else ''}d{d}_s{seq}_bh{bh}.bin"), 3 * bh * seq * d + 12
    files = [bf16_file(*x) for x in dict.fromkeys(c[:3] for c in configs)] if "flash_attn3" in selected else []
    files += [fp8_file(*PEAKED, True), *(fp8_file(*x) for x in dict.fromkeys(c[:3] for c in configs))] if fp8 else []
    for path, size in files:
        if not os.path.isfile(path) or os.path.getsize(path) != size:
            raise SystemExit(f"{path}: missing or not {size} bytes (the FKL programs write it)")

    with open(a.out, "w", newline="") as f, Repetitions(a.out) as repetitions:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,clocks.max.sm,power.limit", "--format=csv,noheader", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0")], capture_output=True, text=True).stdout
        for line in ["# experiment: E16 with FlashAttention-3 (the folder hopper of the official repository), in bf16 and with Q, K and V in fp8",
                     f"# date: {datetime.datetime.now().isoformat(timespec='seconds')}", *os_kernel_lines(),
                     f"# gpu: {props.name}, cc {props.major}.{props.minor}, {props.multi_processor_count} SMs, {props.total_memory // 2**20} MiB", f"# driver, max sm clock, power limit: {smi.strip()}",
                     f"# python: {platform.python_version()}; torch {torch.__version__}, cuda {torch.version.cuda}",
                     f"# library: {binary} sha256 {file_sha256(binary)}",
                     f"# switches of its setup.py: {'; '.join(f'{k}={v}' for k, v in CONFIG['build_flags'].items())}",
                     "# compute precision: flash_attn3 computes both matrix products in bf16 on E16's bf16 inputs, flash_attn3_fp8 in fp8 on the e4m3 inputs, each with its error against the fp32 attention of its inputs",
                     "# rows, inputs, scales, reference and the check input: see the docstring of pytorch-attention/e16_flash_attn3.py; timing as in e16_baselines.py, see the line WHOLE CALL or GPU TIME",
                     e16_gpu_time.LINE,
                     "# ORDER: the rows in the order of --rows, reversed when configuration index + --rotate is odd",
                     f"# rows selected with --rows: {a.rows}",
                     *(f"# input file: {p} {size} bytes sha256 {file_sha256(p)}" for p, size in files)]:
            f.write(line + "\n")
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for index, (d, seq, bh, causal, peaked) in enumerate(([(*PEAKED, False, True)] if fp8 else []) + configs):
            n, heads, rows = bh * seq * d, [0, bh - 1], []

            def emit(name, position, **values):
                row = {"gpu": gpu, "variant": name, "d": d, "seq": seq, "bh": bh, "causal": int(causal), "position": position, **values}
                w.writerow([row.get(c, "") for c in COLUMNS])
                f.flush()
                print(" ".join(str(row.get(c, "")) for c in COLUMNS[:19] + ["note"]), flush=True)

            def run(name, fn, position, schedule, ref):
                try:
                    out = fn()
                    mx, mean = errors(out.reshape(1, bh, seq, d), ref, heads)
                    facts = dict(max_abs_err=f"{mx:.6g}", mean_abs_err=f"{mean:.6g}", schedule=clean(schedule))
                    if peaked:
                        emit(name, position, blocks=0, **facts, note=clean(f"check input (one key far above 4095 equal ones; not timed): every output element should be {PEAKED_OUTPUT:.6f}; "
                                                                          f"got {out.float().min().item():.6g} to {out.float().max().item():.6g}"))
                        return
                    if a.profile:   # the call inside an NVTX range that names the row: PyTorch launches other kernels too (the reference)
                        torch.cuda.synchronize()
                        with torch.cuda.nvtx.range(f"E16 {name} D={d} S={seq} causal={int(causal)}"):
                            fn()
                            torch.cuda.synchronize()
                        emit(name, position, blocks=0, **facts, note="profile run: one call in an NVTX range, not timed")
                        return
                    timing, mx, mean = check_and_measure(fn, out, lambda o: errors(o.reshape(1, bh, seq, d), ref, heads), a.warmup, a.iters, a.block_ms, a.warmup_ms)
                    timing.names = [x[:400] for x in timing.names]   # the tile and the cluster are at the beginning of the name
                    emit(name, position, max_abs_err=f"{mx:.6g}", mean_abs_err=f"{mean:.6g}", schedule=clean(schedule), **timing.columns(flops(bh, seq, d, causal)))
                    repetitions.write(name, d, seq, causal, timing)
                except Exception as e:  # noqa: BLE001
                    emit(name, position, blocks=0, schedule=clean(schedule), note=clean(f"not run, FlashAttention-3 stopped: {first_line(e)}"))
                    torch.cuda.empty_cache()

            # both calls written out. Q, K and V are (1, BH, S, D) in memory, and the library takes and gives (batch, S, heads, D): the transposes are views, without a copy
            if "flash_attn3" in selected and not peaked:
                raw = torch.from_file(bf16_file(d, seq, bh)[0], shared=False, size=6 * n, dtype=torch.uint8)
                q, k, v = (raw[2 * t * n:2 * (t + 1) * n].view(torch.bfloat16).reshape(1, bh, seq, d).to(dev) for t in range(3))

                def fn_bf16(q=q, k=k, v=v):
                    return flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal).transpose(1, 2)

                rows.append(("flash_attn3", fn_bf16, "both products in bf16; FlashAttention-3 with its own choice | plan own", reference(q, k, v, causal, heads)))
            if fp8:
                raw = torch.from_file(fp8_file(d, seq, bh, peaked)[0], shared=False, size=3 * n + 12, dtype=torch.uint8)
                q8, k8, v8 = (raw[t * n:(t + 1) * n].view(torch.float8_e4m3fn).reshape(1, bh, seq, d).to(dev) for t in range(3))
                sq, sk, sv = (torch.full((1, bh), x, device=dev, dtype=torch.float32) for x in raw[3 * n:].view(torch.float32).tolist())   # one value per batch and head: the library takes no other form

                def fn_fp8(q=q8, k=k8, v=v8, sq=sq, sk=sk, sv=sv):
                    return flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal, q_descale=sq, k_descale=sk, v_descale=sv).transpose(1, 2)

                rows.append(("flash_attn3_fp8", fn_fp8, "both products in fp8; FlashAttention-3 with its own choice | plan own",
                             reference(q8.float() * sq[0, 0], k8.float() * sk[0, 0], v8.float() * sv[0, 0], causal, heads)))
            rows.sort(key=lambda x: selected.index(x[0]), reverse=not peaked and (index - fp8 + a.rotate) % 2 == 1)
            for position, row in enumerate(rows, 1):
                run(*row[:2], position, *row[2:])
            q = k = v = q8 = k8 = v8 = rows = None
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
