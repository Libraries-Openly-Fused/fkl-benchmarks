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
"""E21 cross-library pre-processing: the TVM row (venv-xlib-tvm: apache-tvm 0.27.0.post1, apache-tvm-ffi 0.1.16, the [cuda] extra). The
sequence and the harness are those of e21_cross_library.cu and e21_harness.py. The row, one Relax module as a TVM user writes it:
  tvm   a Relax function of the frame (1 x 2160 x 3840 x 3 uint8) and the boxes (N x 4 float32): BlockBuilder.emit_te of
        tvm.topi.image.crop_and_resize (TOPI's operation for crops at run-time boxes; TensorFlow's convention: normalised boxes
        [y1, x1, y2, x2], the source position y1 * (H - 1) + y * (y2 - y1) * (H - 1) / (224 - 1)), method "bilinear", layout "NHWC",
        extrapolation 0.0, out_dtype float32; then relax.op.flip of the channels (RGB -> BGR), multiply, subtract, divide and
        permute_dims to N x 3 x 224 x 224, all in the module. Built ONCE per N with relax.build for {"kind": "cuda", "arch": "sm_89"}
        inside `with target:` (outside it, TVM's NVRTC path asks the GPU for the arch): the default pipeline (DLight's default
        schedules), TVM's default compiler (NVRTC through cuda-bindings, which always adds --use_fast_math), no tuning.
        The boxes are made so that crop_and_resize samples the half-pixel positions of the other rows: for a crop at (X0, Y0),
        x1 = (X0 + 0.125) / (W - 1), x2 = x1 + 278.75 / (W - 1) (and y likewise with H - 1), in double, then float32. Then its source
        position X0 + 0.125 + 1.25 x is the half-pixel position X0 + (x + 0.5) * 1.25 - 0.5, up to the rounding of the float32 boxes.
        The call makes the boxes from the host integers and uploads them (tvm.runtime.tensor, a pageable host-to-device copy), calls the
        module, and is synchronised with the device's sync(). The box indices (all 0: one frame) are a constant of the module. Pair:
        fkl_half_pixel
The frame is uploaded once (tvm.runtime.tensor, the row's own copy). The module is compiled ahead of time: no recompilation can happen
during the timing. At every N the first call uses P2 (never checked or timed), as every row of E21 does. Intermediate memory: not measured (the Relax VM does not report it).
Checks: against the half-pixel double reference of the other Python rows, and against a double reference of crop_and_resize itself from
the SAME float32 boxes (TOPI's arithmetic in double, edges clamped to the frame as get_2d_pixel does): the first difference holds the
rounding of the boxes and everything else, the second only what the kernel adds (its float32 arithmetic of the source positions and of
the interpolation, and fast math on the GPU); the difference between the two references is the effect of the box rounding alone.
Every on-disk cache is a new empty folder given by the window: TMPDIR and CUDA_CACHE_PATH (checked). TVM needs libcudart.so.13 and the
toolkit's NVRTC and headers: LD_LIBRARY_PATH and CUDA_PATH name toolchains/cuda-13.4.3 (checked).
  E21_CROPS=10,150, E21_DUMP_DIR=<folder> (the check pass), E21_NO_TIMING=1. E21_TEST_CPU=1: a test of the program on the CPU (the module
  built for llvm and run on tvm.cpu(); CUDA_VISIBLE_DEVICES empty); its files say so and are no result.
  Writes e21_tvm_checks.csv, e21_tvm_timing.csv, e21_tvm_calls.csv, e21_tvm_repetitions.csv (and e21_tvm_dump.csv).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e21_harness as H  # noqa: E402

TOOLKIT = "/home/oscar/tfkl-bench/toolchains/cuda-13.4.3"


def check_environment():
    for v in ("TMPDIR", "CUDA_CACHE_PATH"):
        d = os.environ.get(v)
        if not d or not os.path.isdir(d) or d.startswith("/tmp"):
            raise SystemExit(f"{v} must name an existing folder outside /tmp (a new empty folder of the run), not {d!r}")
    if os.listdir(os.environ["CUDA_CACHE_PATH"]):
        raise SystemExit("CUDA_CACHE_PATH is not empty: every cache starts empty")
    if os.environ.get("LD_LIBRARY_PATH") != f"{TOOLKIT}/lib64" or os.environ.get("CUDA_PATH") != TOOLKIT:
        raise SystemExit(f"LD_LIBRARY_PATH must be {TOOLKIT}/lib64 and CUDA_PATH {TOOLKIT}")


def boxes_of(pos):
    """The N x 4 float32 boxes [y1, x1, y2, x2] whose TensorFlow-convention sample positions are the half-pixel positions of the crops."""
    w1, h1 = H.SRC_W - 1, H.SRC_H - 1
    span = (H.OUT - 0.5) * (H.CROP / H.OUT) - 0.5 - 0.125      # 278.75: from the first sample (0.125) to the last (278.875)
    return np.array([[(y + 0.125) / h1, (x + 0.125) / w1, (y + 0.125 + span) / h1, (x + 0.125 + span) / w1] for x, y in pos], dtype=np.float32)


def crop_and_resize_reference(frame, boxes):
    """TOPI's crop_and_resize (bilinear, NHWC, TensorFlow's convention) in double from the given float32 boxes, then the chain in double.
    Positions: in_y = y1 * (H - 1) + y * ((H - 1) * (y2 - y1) / (224 - 1)); the four neighbours clamped to the frame (get_2d_pixel); lerp in
    x, then in y. Returns N x 3 x 224 x 224 float64."""
    hh, ww = H.SRC_H, H.SRC_W
    alpha = float(np.float32(H.ALPHA))
    sub = np.array(H.SUBV, np.float32).astype(np.float64)
    div = np.array(H.DIVV, np.float32).astype(np.float64)
    j = np.arange(H.OUT, dtype=np.float64)
    f = frame.astype(np.float64)
    out = np.empty((len(boxes), 3, H.OUT, H.OUT))
    for n, (y1, x1, y2, x2) in enumerate(boxes.astype(np.float64)):
        in_y = y1 * (hh - 1) + j * ((hh - 1) * (y2 - y1) / (H.OUT - 1))
        in_x = x1 * (ww - 1) + j * ((ww - 1) * (x2 - x1) / (H.OUT - 1))
        if in_y.min() < 0 or in_y.max() > hh - 1 or in_x.min() < 0 or in_x.max() > ww - 1:
            raise SystemExit("a box samples outside the frame (extrapolation): the boxes are wrong")
        yi, xi = np.floor(in_y).astype(np.int64), np.floor(in_x).astype(np.int64)
        yl, xl = in_y - yi, in_x - xi
        y0c, y1c = np.clip(yi, 0, hh - 1), np.clip(yi + 1, 0, hh - 1)
        x0c, x1c = np.clip(xi, 0, ww - 1), np.clip(xi + 1, 0, ww - 1)
        top = f[y0c][:, x0c] * (1 - xl)[None, :, None] + f[y0c][:, x1c] * xl[None, :, None]
        bottom = f[y1c][:, x0c] * (1 - xl)[None, :, None] + f[y1c][:, x1c] * xl[None, :, None]
        r = top * (1 - yl)[:, None, None] + bottom * yl[:, None, None]             # 224 x 224 x 3, RGB
        out[n] = ((r[..., ::-1] * alpha - sub) / div).transpose(2, 0, 1)
    return out


def main():
    H.validate_list("E21_CROPS", H.CROP_COUNTS)
    test_cpu = os.environ.get("E21_TEST_CPU") == "1"
    check_environment()
    import tvm
    from tvm import relax, topi

    P0, P1, P2 = H.position_sets()
    frame_np, frame_sha = H.read_frame()
    dump_dir = os.environ.get("E21_DUMP_DIR")
    timing = dump_dir is None and os.environ.get("E21_NO_TIMING") != "1"
    nvtx = H.Nvtx()
    target = tvm.target.Target("llvm") if test_cpu else tvm.target.Target({"kind": "cuda", "arch": "sm_89"})
    dev = tvm.cpu(0) if test_cpu else tvm.cuda(0)
    if not test_cpu and not dev.exist:
        raise SystemExit("no CUDA device for TVM")

    # ---- The row's data, made once before the timing: its copy of the frame (1 x H x W x 3, NHWC)
    frame = tvm.runtime.tensor(frame_np[None], dev)
    dev.sync()

    # ---- The row: the module a TVM user writes, built once per N (ahead of time)
    def build(n):
        bb = relax.BlockBuilder()
        frame_v = relax.Var("frame", relax.TensorType((1, H.SRC_H, H.SRC_W, 3), "uint8"))
        boxes_v = relax.Var("boxes", relax.TensorType((n, 4), "float32"))
        with bb.function("main", [frame_v, boxes_v]):
            with bb.dataflow():
                resized = bb.emit_te(topi.image.crop_and_resize, frame_v, boxes_v, relax.const(np.zeros(n, np.int32)), (224, 224), "NHWC",
                                     "bilinear", 0.0, "float32")                  # N x 224 x 224 x 3 float32
                t = bb.emit(relax.op.flip(resized, axis=3))                         # RGB -> BGR
                t = bb.emit(relax.op.multiply(t, relax.const(np.float32(0.3))))
                t = bb.emit(relax.op.subtract(t, relax.const(np.array(H.SUBV, np.float32))))
                t = bb.emit(relax.op.divide(t, relax.const(np.array(H.DIVV, np.float32))))
                out = bb.emit_output(relax.op.permute_dims(t, [0, 3, 1, 2]))       # N x 3 x 224 x 224
            bb.emit_func_output(out)
        with target:
            ex = relax.build(bb.get(), target=target)
        return relax.VirtualMachine(ex, dev)

    versions = H.package_versions(["apache-tvm", "apache-tvm-ffi", "cuda-bindings", "cuda-pathfinder", "numpy"])
    versions["target"] = str(target)
    versions["device"] = "CPU TEST (no result)" if test_cpu else f"{dev.device_name}, compute version {dev.compute_version}"
    versions["environment"] = (f"LD_LIBRARY_PATH {os.environ.get('LD_LIBRARY_PATH')}, CUDA_PATH {os.environ.get('CUDA_PATH')}, "
                               f"TVM_CUDA_COMPILE_MODE {os.environ.get('TVM_CUDA_COMPILE_MODE', '(unset: nvrtc)')}, "
                               f"TVM_CUDA_NVRTC_EXTRA_OPTS {os.environ.get('TVM_CUDA_NVRTC_EXTRA_OPTS', '(unset)')}")
    versions["caches"] = f"TMPDIR {os.environ['TMPDIR']}, CUDA_CACHE_PATH {os.environ['CUDA_CACHE_PATH']}"
    notes = (f"E21 cross-library pre-processing, the TVM row (cross-library/e21_tvm.py); frame {os.environ['E21_FRAME']} sha256 {frame_sha}; "
             f"P0 = E20's table, P1 = P0 + {H.SHIFT}; whole_call: time.perf_counter_ns around one call (the boxes made and uploaded, the module "
             f"called) plus the device's sync(), {H.TIMED_CALLS} calls alternating P0 and P1 after at least {H.WARM_UP_S} s of untimed calls; NVTX "
             f"range per timed call pushed before the clock and popped after it; relax.build with the default pipeline, fast math at TVM's default "
             f"(on)" + ("" if timing else "; NOT TIMED (check pass or checks only)") + ("; CPU TEST: llvm target, NOT A RESULT" if test_cpu else ""))
    hdr_lines = None
    checks = timing_csv = calls_csv = repetitions = dump_csv = None

    for n in H.CROP_COUNTS:
        if not H.listed("E21_CROPS", n):
            continue
        vm = build(n)
        if hdr_lines is None:   # after the first build: the libraries TVM loaded are known
            maps = open("/proc/self/maps").read().split("\n")
            loaded = sorted({ln.split()[-1] for ln in maps if any(k in ln for k in ("libcudart", "libnvrtc", "libcuda.so"))})
            versions["loaded CUDA libraries"] = " ".join(loaded) or "(none)"
            hdr_lines = H.header_lines("E21 cross-library pre-processing: TVM", notes, versions)
            checks = H.Csv("e21_tvm_checks.csv", hdr_lines, ["n", "positions", "row", "sampling", "max_abs_diff_half_pixel_reference", "flag_threshold",
                                                             "flagged", "max_abs_diff_crop_and_resize_reference_same_boxes",
                                                             "max_abs_diff_between_the_two_references"])
            timing_csv = H.Csv("e21_tvm_timing.csv", hdr_lines, ["n", "row", "pair", "sampling", "timed_calls", "mean_us", "min_us", "max_us",
                                                                 "warmup_calls", "warmup_ms", "compiled", "recompiled_during_timing",
                                                                 "intermediate_bytes", "intermediate_note"])
            calls_csv = H.Csv("e21_tvm_calls.csv", hdr_lines, ["n", "row", "call", "positions", "whole_call_us"])
            repetitions = H.Repetitions("e21_tvm_repetitions.csv", hdr_lines)
            if dump_dir:
                dump_csv = H.Csv("e21_tvm_dump.csv", hdr_lines, ["n", "positions", "row", "sampling", "pair", "file", "bytes", "sha256"])

        def call(p, vm=vm):
            return vm["main"](frame, tvm.runtime.tensor(boxes_of(p), dev))

        def sync(out):
            dev.sync()

        pos = (P0[:n], P1[:n])
        sync(call(P2[:n]))                                                         # the first call at this N: P2, not checked, not timed
        for s in (0, 1):
            ref = H.half_pixel_reference(frame_np, pos[s])
            ref_boxes = crop_and_resize_reference(frame_np, boxes_of(pos[s]))
            out = call(pos[s])
            sync(out)
            host = out.numpy()
            if host.shape != (n, 3, H.OUT, H.OUT) or host.dtype != np.float32:
                raise SystemExit(f"tvm: the output is {host.shape} {host.dtype}, not ({n}, 3, 224, 224) float32")
            d, d_boxes, d_refs = H.max_abs_diff(host, ref), H.max_abs_diff(host, ref_boxes), float(np.abs(ref_boxes - ref).max())
            checks.row(n, s, "tvm", "HALF_PIXEL", d, H.FLAG, "yes" if not d <= H.FLAG else "no", d_boxes, d_refs)
            print(f"N {n} P{s}  tvm: max |output - half-pixel reference| {d}" + ("  FLAGGED" if not d <= H.FLAG else "")
                  + f"; vs crop_and_resize's own reference (same float32 boxes) {d_boxes}; between the references {d_refs}", flush=True)
            if dump_dir:
                H.dump_output(dump_dir, "tvm", n, s, "fkl_half_pixel", host, dump_csv)
            del out
        if not timing:
            continue
        mean, mn, mx, warm, warm_ms = H.time_row("tvm", n, call, sync, pos, nvtx, calls_csv, repetitions)
        timing_csv.row(n, "tvm", "fkl_half_pixel", "HALF_PIXEL", H.TIMED_CALLS, mean, mn, mx, warm, warm_ms, "ahead of time (relax.build)", "no",
                       "-", "not measured: the Relax VM does not report it")
        print(f"N {n}  tvm: whole_call mean {mean:.2f} us (min {mn:.2f}, max {mx:.2f}), {warm} warm-up calls in {warm_ms:.0f} ms", flush=True)
    print("E21 TVM row: done" + (", timing done" if timing else ""), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        H.Csv.mark_incomplete()
        raise
