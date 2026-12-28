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
"""E21 cross-library pre-processing: the Triton row (venv-torch: triton 3.8.0, torch 2.14.1+cu130, E16's venv). The sequence and the harness
are those of e21_cross_library.cu and e21_harness.py. The row (Oscar, 2026-12-06: "ask for the Triton comparison"):
  triton  ONE kernel written by hand in Triton's language, as Triton's tutorials teach it: a @triton.jit function and its launch,
          kernel[grid](...), on torch tensors. FKL's default ASYMMETRIC bilinear arithmetic written out as hand_cuda's preprocess has it (the
          source position = the pixel times the factor 1.25 in float; the four neighbours, the second ones not beyond the last pixel of the
          crop; the four products in FKL's order: pixel times weight, added left to right), then RGB to BGR and * 0.3, - sub, / div per
          output channel, written to the three planes of the crop's image in the tensor. Pair: fkl.
          Launch: grid = (cdiv(224 * 224, BLOCK_SIZE), N): program (i, n) computes BLOCK_SIZE = 1024 output pixels of crop n, all three
          channels (masked loads and stores, as the tutorials write them); num_warps = 4 and num_stages Triton's defaults (not given).
          Triton lowers the float '/' to div.full.f32 (an approximate division), where nvcc's '/' is IEEE division (div.rn): the row keeps
          '/' as a Triton user writes it.
          The call: the positions from the host integers to the GPU (torch.tensor(pos, dtype=torch.int32, device="cuda"), a pageable
          host-to-device copy, as torch_gather makes them), then the launch into the output allocated once; the timed call ends with
          torch.cuda.synchronize().
The frame is uploaded once (torch.from_numpy(frame).to("cuda"), the row's own copy); the output (N x 3 x 224 x 224 float32) is allocated once
per N. Compilation: Triton's JIT compiles the kernel at its first launch, the untimed P2 call of the first N; the number of compiled kernels
of the function (len(kernel.device_caches[device][0])) is written before and after every row's timing (e21_triton_timing.csv,
recompiled_during_timing). The intermediate memory: torch's allocator, peak during one untimed call minus the memory allocated before it
(the output is allocated before; the positions' tensor is the only allocation of the call).
Checks (e21_triton_checks.csv): against the ASYMMETRIC double reference (e21_harness.asymmetric_reference, fklb::resizeBilinear's
ASYMMETRIC: the reference of the C++ rows paired with fkl), flag above 1e-4 (a flag is not a verdict), and, informational, against the
half-pixel reference; the output is filled with NaN before every checked call. The pair comparison with fkl is e21_compare_outputs.py on
the check pass's outputs.
Every on-disk cache is a new empty folder given by the window: TRITON_CACHE_DIR, TRITON_HOME and TMPDIR (checked).
  E21_CROPS=10,150, E21_DUMP_DIR=<folder> (the check pass), E21_NO_TIMING=1. E21_TEST_CPU=1: a test of the program on the CPU (Triton's
  interpreter, TRITON_INTERPRET=1, on CPU tensors; CUDA_VISIBLE_DEVICES empty); its files say so and are no result.
  Writes e21_triton_checks.csv, e21_triton_compiles.csv, e21_triton_timing.csv, e21_triton_calls.csv, e21_triton_repetitions.csv (and e21_triton_dump.csv).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e21_harness as H  # noqa: E402

TEST_CPU = os.environ.get("E21_TEST_CPU") == "1"
if TEST_CPU:
    os.environ["TRITON_INTERPRET"] = "1"   # before triton is imported
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

BLOCK_SIZE = 1024


def check_caches():
    for v in ("TRITON_CACHE_DIR", "TRITON_HOME", "TMPDIR"):
        d = os.environ.get(v)
        if not d or not os.path.isdir(d) or d.startswith("/tmp"):
            raise SystemExit(f"{v} must name an existing folder outside /tmp (a new empty folder of the run), not {d!r}")
        if v != "TMPDIR" and os.listdir(d):
            raise SystemExit(f"{v} {d} is not empty: every cache starts empty")


# ---- The row: the kernel a Triton user writes
@triton.jit
def preprocess_kernel(frame_ptr, pos_ptr, out_ptr, frame_width, crop_size, out_size, BLOCK_SIZE: tl.constexpr):
    n = tl.program_id(1)                                            # the crop
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # output pixels of the crop's 224 x 224
    plane = out_size * out_size
    mask = offs < plane
    x = offs % out_size
    y = offs // out_size
    px = tl.load(pos_ptr + 2 * n)                                   # the crop's top-left corner in the frame
    py = tl.load(pos_ptr + 2 * n + 1)
    src_x = x.to(tl.float32) * 1.25                                 # FKL's ASYMMETRIC source position: the pixel times the factor
    src_y = y.to(tl.float32) * 1.25
    x1 = tl.floor(src_x).to(tl.int32)
    y1 = tl.floor(src_y).to(tl.int32)
    x2 = x1 + 1
    y2 = y1 + 1
    x2_read = tl.minimum(x2, crop_size - 1)
    y2_read = tl.minimum(y2, crop_size - 1)
    w00 = (x2.to(tl.float32) - src_x) * (y2.to(tl.float32) - src_y)
    w10 = (src_x - x1.to(tl.float32)) * (y2.to(tl.float32) - src_y)
    w01 = (x2.to(tl.float32) - src_x) * (src_y - y1.to(tl.float32))
    w11 = (src_x - x1.to(tl.float32)) * (src_y - y1.to(tl.float32))
    p00 = frame_ptr + ((py + y1) * frame_width + px + x1) * 3          # 3 bytes per pixel, RGB
    p10 = frame_ptr + ((py + y1) * frame_width + px + x2_read) * 3
    p01 = frame_ptr + ((py + y2_read) * frame_width + px + x1) * 3
    p11 = frame_ptr + ((py + y2_read) * frame_width + px + x2_read) * 3
    out = out_ptr + n * 3 * plane + offs
    # RGB to BGR: output plane 0 is source channel 2; then * 0.3, - sub, / div of the output channel
    b = (tl.load(p00 + 2, mask=mask).to(tl.float32) * w00 + tl.load(p10 + 2, mask=mask).to(tl.float32) * w10
         + tl.load(p01 + 2, mask=mask).to(tl.float32) * w01 + tl.load(p11 + 2, mask=mask).to(tl.float32) * w11)
    tl.store(out, (b * 0.3 - 1.0) / 3.2, mask=mask)
    g = (tl.load(p00 + 1, mask=mask).to(tl.float32) * w00 + tl.load(p10 + 1, mask=mask).to(tl.float32) * w10
         + tl.load(p01 + 1, mask=mask).to(tl.float32) * w01 + tl.load(p11 + 1, mask=mask).to(tl.float32) * w11)
    tl.store(out + plane, (g * 0.3 - 4.0) / 0.6, mask=mask)
    r = (tl.load(p00, mask=mask).to(tl.float32) * w00 + tl.load(p10, mask=mask).to(tl.float32) * w10
         + tl.load(p01, mask=mask).to(tl.float32) * w01 + tl.load(p11, mask=mask).to(tl.float32) * w11)
    tl.store(out + 2 * plane, (r * 0.3 - 3.2) / 11.8, mask=mask)


def compiled_kernels():
    """The number of kernels Triton's JIT compiled for preprocess_kernel (every device's cache); '-' under the interpreter."""
    caches = getattr(preprocess_kernel, "device_caches", None)
    return "-" if caches is None else sum(len(v[0]) for v in caches.values())


def main():
    H.validate_list("E21_ONLY", ("triton",))
    H.validate_list("E21_CROPS", H.CROP_COUNTS)
    check_caches()
    P0, P1, P2 = H.position_sets()
    frame_np, frame_sha = H.read_frame()
    dump_dir = os.environ.get("E21_DUMP_DIR")
    timing = dump_dir is None and os.environ.get("E21_NO_TIMING") != "1"
    nvtx = H.Nvtx()
    if TEST_CPU and torch.cuda.is_available():
        raise SystemExit("E21_TEST_CPU=1 needs CUDA_VISIBLE_DEVICES empty")
    dev = torch.device("cpu" if TEST_CPU else "cuda")
    sync = (lambda: None) if TEST_CPU else torch.cuda.synchronize

    # ---- The row's data, made once before the timing: its copy of the frame
    frame = torch.from_numpy(frame_np).to(dev)                      # 2160 x 3840 x 3 uint8, contiguous
    sync()

    versions = H.package_versions(["triton", "torch", "numpy"])
    versions["torch.version.cuda"] = torch.version.cuda
    versions["device"] = "CPU TEST (Triton's interpreter, no result)" if TEST_CPU else \
        f"{torch.cuda.get_device_name(0)}, cc {'.'.join(map(str, torch.cuda.get_device_capability(0)))}"
    versions["launch"] = f"grid (cdiv(224 * 224, {BLOCK_SIZE}), N), BLOCK_SIZE {BLOCK_SIZE}, num_warps and num_stages Triton's defaults"
    versions["caches"] = f"TRITON_CACHE_DIR {os.environ['TRITON_CACHE_DIR']}, TRITON_HOME {os.environ['TRITON_HOME']}, TMPDIR {os.environ['TMPDIR']}"
    notes = (f"E21 cross-library pre-processing, the Triton row (cross-library/e21_triton.py); frame {os.environ['E21_FRAME']} sha256 {frame_sha}; "
             f"P0 = E20's table, P1 = P0 + {H.SHIFT}, the first call at every N on P2 = P0 + {H.FIRST} (not checked, not timed); whole_call: "
             f"time.perf_counter_ns around one call (the positions uploaded, the kernel launched) plus torch.cuda.synchronize(), {H.TIMED_CALLS} "
             f"calls alternating P0 and P1 after at least {H.WARM_UP_S} s of untimed calls; NVTX range per timed call pushed before the clock and "
             f"popped after it; Triton's JIT at its defaults; the float '/' is Triton's div.full.f32"
             + ("" if timing else "; NOT TIMED (check pass or checks only)") + ("; CPU TEST: Triton's interpreter on CPU tensors, NOT A RESULT" if TEST_CPU else ""))
    hdr = H.header_lines("E21 cross-library pre-processing: Triton", notes, versions)
    checks = H.Csv("e21_triton_checks.csv", hdr, ["n", "positions", "row", "sampling", "max_abs_diff_asymmetric_reference", "flag_threshold", "flagged",
                                                  "max_abs_diff_half_pixel_reference"])
    compiles = H.Csv("e21_triton_compiles.csv", hdr, ["n", "positions", "row", "kernels_compiled_after_call", "registers", "spills", "num_warps",
                                                      "shared_bytes"])
    timing_csv = H.Csv("e21_triton_timing.csv", hdr, ["n", "row", "pair", "sampling", "timed_calls", "mean_us", "min_us", "max_us", "warmup_calls",
                                                      "warmup_ms", "kernels_compiled_before_timing", "kernels_compiled_after_timing",
                                                      "recompiled_during_timing", "intermediate_bytes", "intermediate_note"])
    calls_csv = H.Csv("e21_triton_calls.csv", hdr, ["n", "row", "call", "positions", "whole_call_us"])
    repetitions = H.Repetitions("e21_triton_repetitions.csv", hdr)
    dump_csv = H.Csv("e21_triton_dump.csv", hdr, ["n", "positions", "row", "sampling", "pair", "file", "bytes", "sha256"]) if dump_dir else None

    for n in H.CROP_COUNTS:
        if not H.listed("E21_CROPS", n) or not H.listed("E21_ONLY", "triton"):
            continue
        out = torch.empty((n, 3, H.OUT, H.OUT), dtype=torch.float32, device=dev)   # the row's output, allocated once per N
        grid = (triton.cdiv(H.OUT * H.OUT, BLOCK_SIZE), n)

        def call(p):   # the timed call: the positions from the host integers to the GPU, then the launch
            pos = torch.tensor(p, dtype=torch.int32, device=dev)   # N x 2 (x, y): the upload of the positions
            preprocess_kernel[grid](frame, pos, out, H.SRC_W, H.CROP, H.OUT, BLOCK_SIZE=BLOCK_SIZE)
            return out

        # ---- The first call at this N: P2, not checked and not timed (Triton's JIT compiles the kernel at its first launch)
        pos2 = torch.tensor(P2[:n], dtype=torch.int32, device=dev)
        compiled = preprocess_kernel[grid](frame, pos2, out, H.SRC_W, H.CROP, H.OUT, BLOCK_SIZE=BLOCK_SIZE)
        sync()
        del pos2
        if TEST_CPU:
            compiles.row(n, 2, "triton", "-", "-", "-", "-", "-")
        else:
            compiles.row(n, 2, "triton", compiled_kernels(), compiled.n_regs, compiled.n_spills, compiled.metadata.num_warps, compiled.metadata.shared)
        pos = (P0[:n], P1[:n])
        # ---- The checks, P0 then P1
        for s in (0, 1):
            ref = H.asymmetric_reference(frame_np, pos[s])
            ref_half = H.half_pixel_reference(frame_np, pos[s])
            out.fill_(float("nan"))
            sync()
            o = call(pos[s])
            sync()
            compiles.row(n, s, "triton", compiled_kernels(), "-", "-", "-", "-")
            host = o.cpu().numpy()
            if host.shape != (n, 3, H.OUT, H.OUT) or host.dtype != np.float32:
                raise SystemExit(f"triton: the output is {host.shape} {host.dtype}, not ({n}, 3, 224, 224) float32")
            d, d_half = H.max_abs_diff(host, ref), H.max_abs_diff(host, ref_half)
            checks.row(n, s, "triton", "ASYMMETRIC", d, H.FLAG, "yes" if not d <= H.FLAG else "no", d_half)
            print(f"N {n} P{s}  triton: max |output - ASYMMETRIC reference| {d}" + ("  FLAGGED" if not d <= H.FLAG else "")
                  + f", vs the half-pixel reference {d_half}", flush=True)
            if dump_dir:
                H.dump_output(dump_dir, "triton", n, s, "fkl", host, dump_csv, sampling="ASYMMETRIC")
        if not timing:
            continue
        # ---- The timing
        k0 = compiled_kernels()
        mean, mn, mx, warm, warm_ms = H.time_row("triton", n, call, lambda o: sync(), pos, nvtx, calls_csv, repetitions)
        k1 = compiled_kernels()
        # the intermediate memory: one extra untimed call
        if TEST_CPU:
            inter = "-"
        else:
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            call(pos[0])
            torch.cuda.synchronize()
            inter = torch.cuda.max_memory_allocated() - base
        timing_csv.row(n, "triton", "fkl", "ASYMMETRIC", H.TIMED_CALLS, mean, mn, mx, warm, warm_ms, k0, k1,
                       "-" if TEST_CPU else ("yes" if k1 != k0 else "no"), inter,
                       "peak allocated during one untimed call minus the memory allocated before it (the output is allocated before; "
                       "the call allocates the positions' tensor)")
        print(f"N {n}  triton: whole_call mean {mean:.2f} us (min {mn:.2f}, max {mx:.2f}), {warm} warm-up calls in {warm_ms:.0f} ms, "
              f"intermediate {inter} B, compiled kernels {k0} -> {k1}", flush=True)
        del out
    print("E21 Triton row: done" + (", timing done" if timing else ""), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        H.Csv.mark_incomplete()
        raise
