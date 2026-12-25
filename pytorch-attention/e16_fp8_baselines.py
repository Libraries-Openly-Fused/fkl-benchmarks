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
"""E16 with FP8 inputs, the Python baselines: forward attention on the Q, K and V of the FKL program fkl-self/attention/e16_fp8.cu (e4m3, one fp32 scale for each of the three).

  python pytorch-attention/e16_fp8_baselines.py --out e16_fp8_baselines.csv --input-dir <E16_FP8_INPUT_DIR of the FKL program, which writes the files> [--rotate r] [--profile]

Rows, with the precision in which both matrix products are COMPUTED (the column schedule has it too):
  cudnn_fp8_python                FP8. cuDNN's FP8 attention node (sdpa_fp8) through its Python frontend, with the plan that cuDNN puts first; on compute capability 12.0 a Python engine (id 20542) with its
                                  tiles of 128 x 128, which are also its fastest of the four choices (RTX 5050, 2026-12-25). It takes the three scales as descale_q, descale_k, descale_v; bf16 output
  flashattn_fp8in                 bf16. flash-attn 2 has no FP8 operands, so the row converts first: .to(bfloat16) (exact) and a multiplication by the scale into bf16 for each of the three, eager
  flashattn_fp8in_compiled        bf16. The same conversion compiled by torch.compile, then flash-attn 2
  flashattn4_fp8in, flashattn4_fp8in_compiled   bf16. The same two with flash-attention 4, whose FP8 path does not run on this GPU
  flashattn4_fp8in_64x64, flashattn4_fp8in_compiled_64x64   the same with tiles of 64 x 64, where the package chooses others (its fastest choice at D = 64, causal)
With --rows native, for GPUs with tensor memory (sm_100, sm_103), where both packages have FP8 kernels of their own (--bf16-input-dir: E16's bf16 files):
  cudnn_fp8_python, cudnn_bf16_python   cuDNN's first plan through its Python frontend, on the e4m3 and on the bf16 inputs. The column schedule has the list of all its plans
  flashattn4_fp8                  FP8. flash-attention 4 on the e4m3 inputs, with one scale per head for Q, K and V (TensorwiseScales; the same value for every head here); bf16 output
  flashattn4_bf16                 bf16. flash-attention 4 on the bf16 inputs
Configurations, timing, order rule, checks and columns are those of e16_baselines.py, whose functions this program uses. The error is against an fp32 attention (math backend) of the dequantised inputs, first
and last head. One more row per variant, with blocks = 0, is the check input (one key far above 4095 equal ones; attention-libraries/e16_fp8_common.h): its note has the output range.
"""
import argparse
import csv
import dataclasses
import datetime
import importlib.metadata
import math
import os
import platform
import subprocess
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e16_baselines import COLUMNS, clean, errors, file_sha256, first_line, flash_attn4_choices, flops, kernels_of, measure, os_kernel_lines  # noqa: E402

PEAKED = (64, 4096, 4)   # D, S, BH of the check input
PEAKED_OUTPUT = 4095 * math.exp(-8) / (1 + 4095 * math.exp(-8))
FP8, CONVERTS = "both products in fp8", "both products in bf16 after a conversion of the e4m3 inputs"


def name_of(d, seq, bh, peaked=False):
    return f"e16_fp8_{'peaked_' if peaked else ''}d{d}_s{seq}_bh{bh}.bin"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dims", default="64,128")
    ap.add_argument("--seqs", default="512,1024,2048,4096,8192")
    ap.add_argument("--tokens", type=int, default=262144, help="BH x S of every configuration")
    ap.add_argument("--min-bh", type=int, default=4)
    ap.add_argument("--causal", default="0,1")
    ap.add_argument("--iters", type=int, default=15, help="blocks, and single calls")
    ap.add_argument("--block-ms", type=float, default=20.0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--warmup-ms", type=float, default=300.0)
    ap.add_argument("--rotate", type=int, default=0, help="offset of the order of the groups of rows")
    ap.add_argument("--profile", action="store_true", help="no timing, one call per row in an NVTX range 'E16 <variant> D=<d> S=<seq> causal=<0|1>', for Nsight Compute")
    ap.add_argument("--input-dir", required=True, help="E16_FP8_INPUT_DIR of the FKL program")
    ap.add_argument("--rows", choices=("fp8in", "native"), default="fp8in", help="native: the rows for GPUs with tensor memory, see the docstring")
    ap.add_argument("--bf16-input-dir", help="E16_INPUT_DIR of the FKL program, for --rows native")
    a = ap.parse_args()

    native = a.rows == "native"
    if native and not a.bf16_input_dir:
        raise SystemExit("--rows native needs --bf16-input-dir")
    import cudnn
    if not native:
        import flash_attn
        from flash_attn import flash_attn_func
    from flash_attn.cute import flash_attn_func as flash_attn4_func
    from flash_attn.cute import interface as flash_attn4_interface
    dev = torch.device("cuda", 0)
    gpu = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    configs = [(d, s, max(a.min_bh, a.tokens // s), bool(int(c)), False) for d in map(int, a.dims.split(",")) for s in map(int, a.seqs.split(",")) for c in a.causal.split(",")]
    files = []
    for d, seq, bh, peaked in dict.fromkeys([(*PEAKED, True)] + [(d, s, bh, False) for d, s, bh, _, _ in configs]):
        path = os.path.join(a.input_dir, name_of(d, seq, bh, peaked))
        if not os.path.isfile(path) or os.path.getsize(path) != 3 * bh * seq * d + 12:
            raise SystemExit(f"{path}: missing or not {3 * bh * seq * d + 12} bytes (run e16_fp8_cu with E16_FP8_INPUT_DIR={a.input_dir} first)")
        files.append((path, file_sha256(path)))
        if native and not peaked:
            path = os.path.join(a.bf16_input_dir, f"e16_input_d{d}_s{seq}_bh{bh}.bin")
            if not os.path.isfile(path) or os.path.getsize(path) != 10 * bh * seq * d + 16 * bh * seq:
                raise SystemExit(f"{path}: missing or of another size")
            files.append((path, file_sha256(path)))
    from torch import _dynamo
    _dynamo.config.cache_size_limit = 256
    _dynamo.config.accumulated_cache_size_limit = 1024
    convert = torch.compile(lambda q_, k_, v_, sq, sk, sv: tuple((x.to(torch.float32) * s).to(torch.bfloat16) for x, s in ((q_, sq), (k_, sk), (v_, sv))), dynamic=False)

    with open(a.out, "w", newline="") as f:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,clocks.max.sm,power.limit", "--format=csv,noheader", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0")], capture_output=True, text=True).stdout
        versions = "; ".join(f"{p} {importlib.metadata.version(p)}" for p in (() if native else ("flash-attn",)) + ("flash-attn-4", "nvidia-cutlass-dsl", "nvidia-cudnn-frontend", "nvidia-cudnn-cu13", "triton"))
        for line in ["# experiment: E16 with FP8 inputs, Python baselines (cuDNN's FP8 attention, flash-attn 2 and flash-attention 4 after a conversion to bf16)",
                     f"# date: {datetime.datetime.now().isoformat(timespec='seconds')}", *os_kernel_lines(),
                     f"# gpu: {props.name}, cc {props.major}.{props.minor}, {props.multi_processor_count} SMs, {props.total_memory // 2**20} MiB", f"# driver, max sm clock, power limit: {smi.strip()}",
                     f"# python: {platform.python_version()}; torch {torch.__version__}, cuda {torch.version.cuda}, cudnn {torch.backends.cudnn.version()}; {versions}",
                     "# compute precision: the rows *_fp8* compute both matrix products in fp8 on the e4m3 inputs, the rows *_bf16* in bf16 on E16's bf16 inputs, each with its error against their fp32 attention"
                     if native else
                     "# compute precision: cudnn_fp8_python computes both matrix products in fp8; every other row CONVERTS Q, K and V from e4m3 to bf16 and computes both products in bf16",
                     "# rows, inputs, scales, reference and the check input: see the docstring of pytorch-attention/e16_fp8_baselines.py; timing as in e16_baselines.py (blocks of back-to-back calls between two CUDA "
                     "events, after a warm-up); compiled kernels are built before the timed calls",
                     "# ORDER: the groups {cudnn_fp8_python, cudnn_bf16_python}, {flashattn4_fp8, flashattn4_bf16} rotated by (configuration index + --rotate) mod 2, the members of a group reversed when that shift is odd"
                     if native else
                     "# ORDER: the groups {cudnn_fp8_python}, {flashattn_fp8in*}, {flashattn4_fp8in*} rotated by (configuration index + --rotate) mod 3, the members of a group reversed when that shift is odd",
                     *(f"# input file: {p} {os.path.getsize(p)} bytes sha256 {h}" for p, h in files)]:
            f.write(line + "\n")
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for index, (d, seq, bh, causal, peaked) in enumerate([(*PEAKED, False, True)] + configs):
            n = bh * seq * d
            raw = torch.from_file(os.path.join(a.input_dir, name_of(d, seq, bh, peaked)), shared=False, size=3 * n + 12, dtype=torch.uint8)
            q8, k8, v8 = (raw[t * n:(t + 1) * n].view(torch.float8_e4m3fn).reshape(1, bh, seq, d).to(dev) for t in range(3))
            scales = raw[3 * n:].view(torch.float32).to(dev)
            sq, sk, sv = scales[0], scales[1], scales[2]   # 0-dim fp32 tensors: for cuDNN and for the compiled conversion
            fq, fk, fv = scales.tolist()   # the same as Python numbers for the eager conversion: PyTorch would round a 0-dim fp32 tensor to bf16 before it multiplies a bf16 tensor
            del raw
            heads = [0, bh - 1]
            with sdpa_kernel(SDPBackend.MATH):
                ref = F.scaled_dot_product_attention(q8[:, heads].float() * sq, k8[:, heads].float() * sk, v8[:, heads].float() * sv, is_causal=causal)

            def emit(name, position=0, **values):
                row = {"gpu": gpu, "variant": name, "d": d, "seq": seq, "bh": bh, "causal": int(causal), "position": position, **values}
                w.writerow([row.get(c, "") for c in COLUMNS])
                f.flush()
                print(" ".join(str(row.get(c, "")) for c in COLUMNS[:19] + ["note"]), flush=True)

            def run(name, fn, position, schedule, ref=ref):
                try:
                    out = fn()
                    mx, mean = errors(out.reshape(1, bh, seq, d), ref, heads)
                    if peaked:
                        emit(name, position, blocks=0, max_abs_err=f"{mx:.6g}", mean_abs_err=f"{mean:.6g}", schedule=clean(schedule), note=clean(
                            f"check input (one key far above 4095 equal ones; not timed): every output element should be {PEAKED_OUTPUT:.6f}; got {out.float().min().item():.6g} to {out.float().max().item():.6g}"))
                        return
                    if a.profile:   # the call inside an NVTX range that names the row: PyTorch launches other kernels too (reference, conversions)
                        torch.cuda.synchronize()
                        with torch.cuda.nvtx.range(f"E16 {name} D={d} S={seq} causal={int(causal)}"):
                            fn()
                            torch.cuda.synchronize()
                        emit(name, position, blocks=0, max_abs_err=f"{mx:.6g}", mean_abs_err=f"{mean:.6g}", schedule=clean(schedule), note="profile run: one call in an NVTX range, not timed")
                        return
                    ms, lo, hi, single, reps, t0, t1 = measure(fn, a.warmup, a.iters, a.block_ms, a.warmup_ms)
                    nk, names = kernels_of(fn)
                    emit(name, position, blocks=a.iters, calls_per_block=reps, t_start_ms=t0, t_end_ms=t1, time_ms_median=f"{ms:.5f}", time_ms_min=f"{lo:.5f}", time_ms_max=f"{hi:.5f}", single_ms_median=f"{single:.5f}",
                         tflops_median=f"{flops(bh, seq, d, causal) / (ms * 1e-3) / 1e12:.3f}", max_abs_err=f"{mx:.6g}", mean_abs_err=f"{mean:.6g}", kernels=nk, kernel_facts=clean(names),
                         schedule=clean(schedule), prep_us_per_call="none")
                except Exception as e:  # noqa: BLE001
                    emit(name, position, blocks=0, note=clean(first_line(e)))
                    torch.cuda.empty_cache()

            q16 = k16 = v16 = ref16 = None
            if native and not peaked:
                raw = torch.from_file(os.path.join(a.bf16_input_dir, f"e16_input_d{d}_s{seq}_bh{bh}.bin"), shared=False, size=10 * n + 16 * bh * seq, dtype=torch.uint8)
                q16, k16, v16 = (raw[2 * t * n:2 * (t + 1) * n].view(torch.bfloat16).reshape(1, bh, seq, d).to(dev) for t in range(3))
                del raw
                with sdpa_kernel(SDPBackend.MATH):
                    ref16 = F.scaled_dot_product_attention(q16[:, heads].float(), k16[:, heads].float(), v16[:, heads].float(), is_causal=causal)

            # cuDNN's FP8 attention, its calls written out: Q, K, V of dimensions (BH, 1, S, D), contiguous, with one descale each -> bf16 O. The scales of the softmax output (descale_s, scale_s)
            # and of the output (scale_o) are 1: P is an internal tensor of the engine and the output is bf16
            dims, strides = [bh, 1, seq, d], [seq * d, seq * d, d, 1]
            graph = cudnn.pygraph(io_data_type=cudnn.data_type.FP8_E4M3, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
            qt = graph.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.FP8_E4M3, name="Q")
            kt = graph.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.FP8_E4M3, name="K")
            vt = graph.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.FP8_E4M3, name="V")
            dq, dk, dv, ds, ss, so = (graph.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT, name=x)
                                      for x in ("descale_q", "descale_k", "descale_v", "descale_s", "scale_s", "scale_o"))
            ot, _, _, _ = graph.sdpa_fp8(qt, kt, vt, dq, dk, dv, ds, ss, so, attn_scale=1.0 / math.sqrt(d), generate_stats=False, use_causal_mask=causal)
            ot.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_dim(dims).set_stride(strides)
            graph.validate()
            graph.build_operation_graph()
            graph.create_execution_plans([cudnn.heur_mode.A])
            graph.check_support()
            graph.build_plans()
            cudnn_text = (f"{FP8}; cuDNN {cudnn.backend_version()} frontend {cudnn.__version__} plan {graph.get_plan_name_at_index(0)}; engine id {graph.get_engine_and_knobs_at_index(0)[0]}; "
                          f"{'a Python engine' if graph.selected_engine is not None else 'an engine of the cuDNN library'}; first of {graph.get_execution_plan_count()} plans" + (
                              ": " + " | ".join(graph.get_plan_name_at_index(i) for i in range(graph.get_execution_plan_count())) if native else ""))
            one = torch.ones(1, device=dev)
            workspace = torch.empty(max(graph.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
            o_cudnn = torch.empty(dims, device=dev, dtype=torch.bfloat16)
            pack = {qt: q8.view(dims), kt: k8.view(dims), vt: v8.view(dims), dq: sq.view(1), dk: sk.view(1), dv: sv.view(1), ds: one, ss: one, so: one, ot: o_cudnn}

            def fn_cudnn_fp8():
                graph.execute(pack, workspace)
                return o_cudnn

            def fn_flashattn():
                q, k, v = torch.mul(q8.to(torch.bfloat16), fq), torch.mul(k8.to(torch.bfloat16), fk), torch.mul(v8.to(torch.bfloat16), fv)
                return flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal).transpose(1, 2)

            def fn_flashattn_compiled():
                q, k, v = convert(q8, k8, v8, sq, sk, sv)
                return flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal).transpose(1, 2)

            if native:   # cuDNN's bf16 attention and flash-attention 4 on their own inputs, the calls written out
                rows = [("cudnn_fp8_python", fn_cudnn_fp8, cudnn_text, ref)]
                per_head = [torch.full((1, bh), x, device=dev, dtype=torch.float32) for x in (fq, fk, fv)]
                own = [("flashattn4_fp8", lambda: flash_attn4_func(q8.transpose(1, 2), k8.transpose(1, 2), v8.transpose(1, 2), causal=causal,
                                                                    scales=flash_attn4_interface.TensorwiseScales(*per_head))[0].transpose(1, 2), f"{FP8}; flash-attention 4 with its own choice", ref)]
                if not peaked:
                    graph16 = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
                    qt16 = graph16.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.BFLOAT16, name="Q")
                    kt16 = graph16.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.BFLOAT16, name="K")
                    vt16 = graph16.tensor(dim=dims, stride=strides, data_type=cudnn.data_type.BFLOAT16, name="V")
                    ot16, _ = graph16.sdpa(qt16, kt16, vt16, attn_scale=1.0 / math.sqrt(d), generate_stats=False, use_causal_mask=causal)
                    ot16.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_dim(dims).set_stride(strides)
                    graph16.validate()
                    graph16.build_operation_graph()
                    graph16.create_execution_plans([cudnn.heur_mode.A])
                    graph16.check_support()
                    graph16.build_plans()
                    text16 = (f"both products in bf16; cuDNN {cudnn.backend_version()} frontend {cudnn.__version__} plan {graph16.get_plan_name_at_index(0)}; engine id "
                              f"{graph16.get_engine_and_knobs_at_index(0)[0]}; {'a Python engine' if graph16.selected_engine is not None else 'an engine of the cuDNN library'}; first of "
                              f"{graph16.get_execution_plan_count()} plans: " + " | ".join(graph16.get_plan_name_at_index(i) for i in range(graph16.get_execution_plan_count())))
                    workspace16 = torch.empty(max(graph16.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
                    pack16 = {qt16: q16.view(dims), kt16: k16.view(dims), vt16: v16.view(dims), ot16: o_cudnn}

                    def fn_cudnn_bf16():
                        graph16.execute(pack16, workspace16)
                        return o_cudnn

                    rows.append(("cudnn_bf16_python", fn_cudnn_bf16, text16, ref16))
                    own.append(("flashattn4_bf16", lambda: flash_attn4_func(q16.transpose(1, 2), k16.transpose(1, 2), v16.transpose(1, 2), causal=causal)[0].transpose(1, 2),
                                "both products in bf16; flash-attention 4 with its own choice", ref16))
                shift = 0 if peaked else (index - 1 + a.rotate) % 2
                position = 0
                for group in ([rows, own] if shift == 0 else [own, rows]):
                    for name, fn, schedule, against in reversed(group) if shift == 1 else group:
                        position += 1
                        if name.startswith("flashattn4"):   # what the package chooses for this call, for the column schedule; a call that it refuses leaves its message in the row
                            with flash_attn4_choices(flash_attn4_interface) as choices:
                                try:
                                    fn()
                                except Exception:  # noqa: BLE001
                                    pass
                            schedule += f": {choices[0]}" if choices else ""
                        run(name, fn, position, schedule, against)
                del q8, k8, v8, q16, k16, v16, ref, ref16, pack, o_cudnn
                torch.cuda.empty_cache()
                continue

            groups = [[("cudnn_fp8_python", fn_cudnn_fp8, cudnn_text)],
                      [("flashattn_fp8in", fn_flashattn, f"{CONVERTS}: eager; then flash-attn {flash_attn.__version__}"),
                       ("flashattn_fp8in_compiled", fn_flashattn_compiled, f"{CONVERTS}: torch.compile; then flash-attn {flash_attn.__version__}")], []]
            with flash_attn4_choices(flash_attn4_interface) as choices:   # what flash-attention 4 chooses for this call: for the column schedule and for the rows with 64 x 64 tiles
                x = torch.zeros(1, seq, bh, d, device=dev, dtype=torch.bfloat16)
                flash_attn4_func(x, x, x, causal=causal)
                del x
            for tiles, config in (("", None), ("_64x64", dataclasses.replace(choices[0], tile_m=64, tile_n=64))):
                if config == choices[0]:
                    continue

                def fn_flashattn4(config=config):
                    q, k, v = torch.mul(q8.to(torch.bfloat16), fq), torch.mul(k8.to(torch.bfloat16), fk), torch.mul(v8.to(torch.bfloat16), fv)
                    return flash_attn4_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal, config=config)[0].transpose(1, 2)

                def fn_flashattn4_compiled(config=config):
                    q, k, v = convert(q8, k8, v8, sq, sk, sv)
                    return flash_attn4_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal, config=config)[0].transpose(1, 2)

                text = f"flash-attention 4 with {'its own choice' if config is None else 'its own choice, but tile_m=64 and tile_n=64'}: {config or choices[0]}"
                groups[2] += [("flashattn4_fp8in" + tiles, fn_flashattn4, f"{CONVERTS}: eager; then {text}"), ("flashattn4_fp8in_compiled" + tiles, fn_flashattn4_compiled, f"{CONVERTS}: torch.compile; then {text}")]
            shift = 0 if peaked else (index - 1 + a.rotate) % 3
            position = 0
            for group in groups[shift:] + groups[:shift]:
                for name, fn, schedule in reversed(group) if shift % 2 == 1 else group:
                    position += 1
                    run(name, fn, position, schedule)
            del q8, k8, v8, ref, pack, o_cudnn
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
