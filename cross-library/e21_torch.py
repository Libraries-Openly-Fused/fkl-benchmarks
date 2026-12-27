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
"""E21 cross-library pre-processing: the PyTorch rows (venv-torch: torch 2.14.1+cu130, triton 3.8.0). The sequence and the harness are those
of e21_cross_library.cu and e21_harness.py. The rows, each one function as a PyTorch user writes it:
  torch_slices    Python-int slices of the frame (views), torch.stack, then float, F.interpolate(mode="bilinear", align_corners=False)
                  (half-pixel sampling, antialias False: the defaults of those two arguments), the swap (flip of the channels), the
                  normalisation and the NCHW tensor (contiguous). Pair: fkl_half_pixel
  torch_gather    the crops by tensor indexing (a gather): the call uploads the N positions (torch.tensor of the host integers, a pageable
                  host-to-device copy) and indexes the frame with them; the rest as torch_slices. Pair: fkl_half_pixel
  compile_slices  torch.compile(torch_slices) with the DEFAULT settings (default mode, default dynamic). Pair: fkl_half_pixel
  compile_gather  torch.compile(torch_gather), the same. Pair: fkl_half_pixel
The frame is uploaded once (the row's own copy, a CUDA tensor); the per-channel constants are made once (two 1 x 3 x 1 x 1 float32 CUDA
tensors), before the timing; only the positions are per call. Every row is synchronised with torch.cuda.synchronize().
Compilation happens before the timing: at every N each row is first called on P2 (never checked or timed), then with P0 and P1 in the
checks. So torch.compile's first graph is specialised on P2, the change to P0 recompiles it with dynamic positions (automatic dynamic
shapes), and every checked and timed call goes through that dynamic graph (the guards of the P2 graph fail for P0 and P1). The number of
graphs torch.compile compiled (torch._dynamo.utils.counters["stats"]["unique_graphs"]) and Dynamo's cache entries of the function
(torch._dynamo.eval_frame._debug_get_cache_entry_list) are recorded before the warm-up and after the timed calls of every compile_* row;
a change marks the row NOT COMPARABLE. Inductor's generated kernels: torch._inductor.metrics.generated_kernel_count after each compile.
Intermediate memory: one extra untimed call after the timed calls, torch.cuda.max_memory_allocated() during it minus the memory allocated
before it (the frame, the constants) minus the output.
Every on-disk cache is a new empty folder given by the window: TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR (and TMPDIR), checked here.
  E21_CROPS=10,150, E21_ONLY=a,b, E21_DUMP_DIR=<folder> (the check pass: the checks, the outputs, no timing), E21_NO_TIMING=1.
  E21_TEST_CPU=1: a test of the program on the CPU (CUDA_VISIBLE_DEVICES empty; the same functions on CPU tensors, inductor's CPU back-end;
  no memory measurement); its files say so and are no result.
  Writes e21_torch_checks.csv, e21_torch_timing.csv, e21_torch_calls.csv, e21_torch_repetitions.csv, e21_torch_compiles.csv (and e21_torch_dump.csv).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e21_harness as H  # noqa: E402

ROWS = ("torch_slices", "torch_gather", "compile_slices", "compile_gather")


def check_caches():
    for v in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TMPDIR"):
        d = os.environ.get(v)
        if not d or not os.path.isdir(d) or d.startswith("/tmp"):
            raise SystemExit(f"{v} must name an existing folder outside /tmp (a new empty folder of the run), not {d!r}")
        if v != "TMPDIR" and os.listdir(d):
            raise SystemExit(f"{v} {d} is not empty: every cache starts empty")


def main():
    H.validate_list("E21_ONLY", ROWS)
    H.validate_list("E21_CROPS", H.CROP_COUNTS)
    check_caches()
    import torch
    import torch.nn.functional as F
    import torch._dynamo
    import torch._inductor.metrics as inductor_metrics
    from torch._dynamo.utils import counters

    P0, P1, P2 = H.position_sets()
    frame_np, frame_sha = H.read_frame()
    dump_dir = os.environ.get("E21_DUMP_DIR")
    timing = dump_dir is None and os.environ.get("E21_NO_TIMING") != "1"
    nvtx = H.Nvtx()
    test_cpu = os.environ.get("E21_TEST_CPU") == "1"
    if test_cpu and torch.cuda.is_available():
        raise SystemExit("E21_TEST_CPU=1 needs CUDA_VISIBLE_DEVICES empty")
    dev = torch.device("cpu" if test_cpu else "cuda")
    sync = (lambda: None) if test_cpu else torch.cuda.synchronize

    # ---- The rows (each one the function a PyTorch user writes; the timed call is the function call)
    def torch_slices(frame, pos, sub, div):
        crops = torch.stack([frame[y:y + 280, x:x + 280] for x, y in pos])        # N x 280 x 280 x 3 uint8 (views, then one copy)
        t = crops.permute(0, 3, 1, 2).float()                                     # N x 3 x 280 x 280 float
        t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
        t = t.flip(1)                                                             # RGB -> BGR
        t = (t * 0.3 - sub) / div
        return t.contiguous()                                                     # N x 3 x 224 x 224, planar

    def torch_gather(frame, pos, sub, div):
        p = torch.tensor(pos, dtype=torch.int64, device=frame.device)            # N x 2 (x, y): the upload of the positions
        r = torch.arange(280, device=frame.device)
        ys = (p[:, 1, None] + r)[:, :, None]                                      # N x 280 x 1
        xs = (p[:, 0, None] + r)[:, None, :]                                      # N x 1 x 280
        crops = frame[ys, xs]                                                     # N x 280 x 280 x 3 uint8 (a gather)
        t = crops.permute(0, 3, 1, 2).float()
        t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
        t = t.flip(1)
        t = (t * 0.3 - sub) / div
        return t.contiguous()

    compile_slices = torch.compile(torch_slices)
    compile_gather = torch.compile(torch_gather)

    def entries(name):   # Dynamo's cache entries of the function a compile_* row compiles
        return len(torch._dynamo.eval_frame._debug_get_cache_entry_list({"compile_slices": torch_slices, "compile_gather": torch_gather}[name]))
    functions = {"torch_slices": torch_slices, "torch_gather": torch_gather, "compile_slices": compile_slices, "compile_gather": compile_gather}

    # ---- Each row's data, made once before the timing: its copy of the frame and the constants
    frame = torch.from_numpy(frame_np).to(dev)
    sub = torch.tensor(H.SUBV, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    div = torch.tensor(H.DIVV, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    sync()

    versions = H.package_versions(["torch", "triton", "numpy"])
    versions["torch.version.cuda"] = torch.version.cuda
    versions["torch.backends.cudnn"] = str(torch.backends.cudnn.version())
    versions["device"] = "CPU TEST (no result)" if test_cpu else f"{torch.cuda.get_device_name(0)}, cc {'.'.join(map(str, torch.cuda.get_device_capability(0)))}"
    versions["torch._dynamo.config"] = (f"recompile_limit {torch._dynamo.config.recompile_limit}, automatic_dynamic_shapes "
                                        f"{torch._dynamo.config.automatic_dynamic_shapes}, assume_static_by_default "
                                        f"{torch._dynamo.config.assume_static_by_default}, specialize_int {torch._dynamo.config.specialize_int}")
    versions["caches"] = f"TORCHINDUCTOR_CACHE_DIR {os.environ['TORCHINDUCTOR_CACHE_DIR']}, TRITON_CACHE_DIR {os.environ['TRITON_CACHE_DIR']}, TMPDIR {os.environ['TMPDIR']}"
    notes = (f"E21 cross-library pre-processing, the PyTorch rows (cross-library/e21_torch.py); frame {os.environ['E21_FRAME']} sha256 {frame_sha}; "
             f"P0 = E20's table, P1 = P0 + {H.SHIFT}; whole_call: time.perf_counter_ns around one call plus torch.cuda.synchronize(), "
             f"{H.TIMED_CALLS} calls alternating P0 and P1 after at least {H.WARM_UP_S} s of untimed calls; NVTX range per timed call pushed before "
             f"the clock and popped after it; torch.compile with default settings" + ("" if timing else "; NOT TIMED (check pass or checks only)")
             + ("; CPU TEST: CPU tensors, inductor's CPU back-end, NOT A RESULT" if test_cpu else ""))
    hdr = H.header_lines("E21 cross-library pre-processing: PyTorch eager and torch.compile", notes, versions)
    checks = H.Csv("e21_torch_checks.csv", hdr, ["n", "positions", "row", "sampling", "max_abs_diff_half_pixel_reference", "flag_threshold", "flagged"])
    compiles = H.Csv("e21_torch_compiles.csv", hdr, ["n", "positions", "row", "graphs_after_call", "inductor_kernels_generated_by_call",
                                                     "cache_entries_after_call"])
    timing_csv = H.Csv("e21_torch_timing.csv", hdr, ["n", "row", "pair", "sampling", "timed_calls", "mean_us", "min_us", "max_us", "warmup_calls",
                                                     "warmup_ms", "graphs_before_timing", "graphs_after_timing", "cache_entries_before_timing",
                                                     "cache_entries_after_timing", "recompiled_during_timing", "intermediate_bytes", "intermediate_note"])
    calls_csv = H.Csv("e21_torch_calls.csv", hdr, ["n", "row", "call", "positions", "whole_call_us"])
    repetitions = H.Repetitions("e21_torch_repetitions.csv", hdr)
    dump_csv = H.Csv("e21_torch_dump.csv", hdr, ["n", "positions", "row", "sampling", "pair", "file", "bytes", "sha256"]) if dump_dir else None

    for n in H.CROP_COUNTS:
        if not H.listed("E21_CROPS", n):
            continue
        pos = (P0[:n], P1[:n])
        # ---- The first call of every row at this N: P2, not checked and not timed (torch.compile's static graph is specialised on it)
        for name in ROWS:
            if not H.listed("E21_ONLY", name):
                continue
            k0 = inductor_metrics.generated_kernel_count
            out = functions[name](frame, P2[:n], sub, div)
            sync()
            if name.startswith("compile_"):
                compiles.row(n, 2, name, counters["stats"]["unique_graphs"], inductor_metrics.generated_kernel_count - k0, entries(name))
            del out
        # ---- The checks, P0 then P1: the recompilation on the change from P2 happens here
        for s in (0, 1):
            ref = H.half_pixel_reference(frame_np, pos[s])
            for name in ROWS:
                if not H.listed("E21_ONLY", name):
                    continue
                k0 = inductor_metrics.generated_kernel_count
                out = functions[name](frame, pos[s], sub, div)
                sync()
                if name.startswith("compile_"):
                    compiles.row(n, s, name, counters["stats"]["unique_graphs"], inductor_metrics.generated_kernel_count - k0, entries(name))
                host = out.cpu().numpy()
                if host.shape != (n, 3, H.OUT, H.OUT) or host.dtype != np.float32:
                    raise SystemExit(f"{name}: the output is {host.shape} {host.dtype}, not ({n}, 3, 224, 224) float32")
                d = H.max_abs_diff(host, ref)
                checks.row(n, s, name, "HALF_PIXEL", d, H.FLAG, "yes" if not d <= H.FLAG else "no")
                print(f"N {n} P{s}  {name}: max |output - half-pixel reference| {d}" + ("  FLAGGED" if not d <= H.FLAG else ""), flush=True)
                if dump_dir:
                    H.dump_output(dump_dir, name, n, s, "fkl_half_pixel", host, dump_csv)
                del out
        if not timing:
            continue
        # ---- The timing: every row in the order of ROWS
        for name in ROWS:
            if not H.listed("E21_ONLY", name):
                continue
            fn = functions[name]
            g0, e0 = counters["stats"]["unique_graphs"], entries(name) if name.startswith("compile_") else "-"

            mean, mn, mx, warm, warm_ms = H.time_row(name, n, lambda p, fn=fn: fn(frame, p, sub, div), lambda o: sync(), pos,
                                                     nvtx, calls_csv, repetitions)
            g1, e1 = counters["stats"]["unique_graphs"], entries(name) if name.startswith("compile_") else "-"
            compiled = name.startswith("compile_")
            # the intermediate memory: one extra untimed call
            if test_cpu:
                inter = "-"
            else:
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                out = fn(frame, pos[0], sub, div)
                torch.cuda.synchronize()
                inter = torch.cuda.max_memory_allocated() - base - out.numel() * out.element_size()
                del out
            timing_csv.row(n, name, "fkl_half_pixel", "HALF_PIXEL", H.TIMED_CALLS, mean, mn, mx, warm, warm_ms, g0 if compiled else "-",
                           g1 if compiled else "-", e0, e1, ("yes" if (g1 != g0 or e1 != e0) else "no") if compiled else "-", inter,
                           "peak allocated during one untimed call minus the memory allocated before it minus the output")
            print(f"N {n}  {name}: whole_call mean {mean:.2f} us (min {mn:.2f}, max {mx:.2f}), {warm} warm-up calls in {warm_ms:.0f} ms, "
                  f"intermediate {inter} B" + (f", graphs {g0} -> {g1}, cache entries {e0} -> {e1}" if compiled else ""), flush=True)
    print("E21 PyTorch rows: done" + (", timing done" if timing else ""), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        H.Csv.mark_incomplete()
        raise
