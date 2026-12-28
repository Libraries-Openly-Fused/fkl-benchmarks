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
"""E21 cross-library pre-processing: the JAX/XLA row (venv-xlib-jax: jax 0.12.1, jax[cuda13]). The sequence and the harness are those of
e21_cross_library.cu and e21_harness.py. The row, one jitted function as a JAX user writes it:
  jax   jax.jit of: jax.vmap(jax.lax.dynamic_slice) of the frame at the N positions (the crops, 280 x 280 x 3, uint8), conversion to float32,
        jax.image.resize(..., method="linear", antialias=False) to 224 x 224 (half-pixel centres; antialias=False because its default, True,
        widens the kernel when downsampling), the swap (the channels reversed), the normalisation and the transpose to N x 3 x 224 x 224.
        The call passes the positions as a numpy int32 array made from the host integers (the same dtype on every call; JAX copies it to
        the device), and is synchronised with block_until_ready() of the output. Pair: fkl_half_pixel
The frame is uploaded once (jax.device_put, the row's own copy); the constants are made once (two float32 arrays closed over by the
function). XLA_PYTHON_CLIENT_PREALLOCATE=false (checked): JAX does not take 75 % of the GPU's memory. Every other setting is the default.
Compilation happens before the timing: at every N the row is first called on P2 (never checked or timed; the jit compiles there),
then with P0 and P1 in the checks. The jit cache (jax_row._cache_size()) is
recorded before the warm-up and after the timed calls of every N; a change marks the row NOT COMPARABLE.
Intermediate memory: memory_analysis().temp_size_in_bytes of the compiled function (jax_row.lower(...).compile(), after the timed calls).
Every on-disk cache is a new empty folder given by the window: TMPDIR and CUDA_CACHE_PATH (checked); JAX's persistent compilation cache
is off (its default; checked).
  E21_CROPS=10,150, E21_DUMP_DIR=<folder> (the check pass), E21_NO_TIMING=1. E21_TEST_CPU=1: a test of the program on the CPU
  (JAX_PLATFORMS=cpu, CUDA_VISIBLE_DEVICES empty); its files say so and are no result.
  Writes e21_jax_checks.csv, e21_jax_timing.csv, e21_jax_calls.csv, e21_jax_repetitions.csv (and e21_jax_dump.csv).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e21_harness as H  # noqa: E402


def check_environment(test_cpu):
    for v in ("TMPDIR", "CUDA_CACHE_PATH"):
        d = os.environ.get(v)
        if not d or not os.path.isdir(d) or d.startswith("/tmp"):
            raise SystemExit(f"{v} must name an existing folder outside /tmp (a new empty folder of the run), not {d!r}")
    if os.listdir(os.environ["CUDA_CACHE_PATH"]):
        raise SystemExit("CUDA_CACHE_PATH is not empty: every cache starts empty")
    if os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") != "false":
        raise SystemExit("XLA_PYTHON_CLIENT_PREALLOCATE must be false")
    want = "cpu" if test_cpu else "cuda"
    if os.environ.get("JAX_PLATFORMS") != want:
        raise SystemExit(f"JAX_PLATFORMS must be {want}")


def main():
    H.validate_list("E21_CROPS", H.CROP_COUNTS)
    test_cpu = os.environ.get("E21_TEST_CPU") == "1"
    check_environment(test_cpu)
    import jax
    import jax.numpy as jnp

    if jax.config.jax_compilation_cache_dir:
        raise SystemExit(f"JAX's persistent compilation cache is set ({jax.config.jax_compilation_cache_dir}): it must be off")
    P0, P1, P2 = H.position_sets()
    frame_np, frame_sha = H.read_frame()
    dump_dir = os.environ.get("E21_DUMP_DIR")
    timing = dump_dir is None and os.environ.get("E21_NO_TIMING") != "1"
    nvtx = H.Nvtx()
    dev = jax.devices()[0]
    if dev.platform != ("cpu" if test_cpu else "gpu"):
        raise SystemExit(f"the device is {dev} ({dev.platform})")

    # ---- The row's data, made once before the timing: its copy of the frame and the constants
    frame = jax.device_put(frame_np, dev)
    frame.block_until_ready()
    sub = jnp.asarray(np.array(H.SUBV, np.float32))
    div = jnp.asarray(np.array(H.DIVV, np.float32))

    # ---- The row (the function a JAX user writes; the timed call is the call of the jitted function)
    @jax.jit
    def jax_row(frame, pos):                                                       # frame: 2160 x 3840 x 3 uint8; pos: N x 2 int32 (x, y)
        crops = jax.vmap(lambda p: jax.lax.dynamic_slice(frame, (p[1], p[0], 0), (280, 280, 3)))(pos)   # N x 280 x 280 x 3 uint8
        t = crops.astype(jnp.float32)
        t = jax.image.resize(t, (pos.shape[0], 224, 224, 3), method="linear", antialias=False)
        t = t[..., ::-1]                                                           # RGB -> BGR
        t = (t * 0.3 - sub) / div
        return jnp.transpose(t, (0, 3, 1, 2))                                      # N x 3 x 224 x 224

    def call(p):
        return jax_row(frame, np.asarray(p, dtype=np.int32))

    def sync(out):
        out.block_until_ready()

    versions = H.package_versions(["jax", "jaxlib", "jax-cuda13-plugin", "jax-cuda13-pjrt", "numpy", "nvidia-cuda-runtime", "nvidia-cuda-nvcc",
                                   "nvidia-nvjitlink", "nvidia-nvvm", "nvidia-cuda-nvrtc", "nvidia-cublas", "nvidia-cudnn-cu13", "nvidia-cufft"])
    versions["device"] = f"{dev.device_kind}, platform {dev.platform}, compute capability {getattr(dev, 'compute_capability', '-')}"
    versions["environment"] = (f"XLA_PYTHON_CLIENT_PREALLOCATE {os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE')}, XLA_FLAGS {os.environ.get('XLA_FLAGS', '(unset)')}, "
                               f"JAX_PLATFORMS {os.environ.get('JAX_PLATFORMS')}, jax_compilation_cache_dir {jax.config.jax_compilation_cache_dir}")
    versions["caches"] = f"TMPDIR {os.environ['TMPDIR']}, CUDA_CACHE_PATH {os.environ['CUDA_CACHE_PATH']}"
    notes = (f"E21 cross-library pre-processing, the JAX row (cross-library/e21_jax.py); frame {os.environ['E21_FRAME']} sha256 {frame_sha}; "
             f"P0 = E20's table, P1 = P0 + {H.SHIFT}; whole_call: time.perf_counter_ns around one call plus block_until_ready of the output, "
             f"{H.TIMED_CALLS} calls alternating P0 and P1 after at least {H.WARM_UP_S} s of untimed calls; NVTX range per timed call pushed before "
             f"the clock and popped after it" + ("" if timing else "; NOT TIMED (check pass or checks only)")
             + ("; CPU TEST: JAX's CPU back-end, NOT A RESULT" if test_cpu else ""))
    hdr = H.header_lines("E21 cross-library pre-processing: JAX/XLA", notes, versions)
    checks = H.Csv("e21_jax_checks.csv", hdr, ["n", "positions", "row", "sampling", "max_abs_diff_half_pixel_reference", "flag_threshold", "flagged",
                                               "jit_cache_entries_after_call"])
    timing_csv = H.Csv("e21_jax_timing.csv", hdr, ["n", "row", "pair", "sampling", "timed_calls", "mean_us", "min_us", "max_us", "warmup_calls",
                                                   "warmup_ms", "jit_cache_before_warmup", "jit_cache_after_timing", "recompiled_during_timing",
                                                   "intermediate_bytes", "intermediate_note"])
    calls_csv = H.Csv("e21_jax_calls.csv", hdr, ["n", "row", "call", "positions", "whole_call_us"])
    repetitions = H.Repetitions("e21_jax_repetitions.csv", hdr)
    dump_csv = H.Csv("e21_jax_dump.csv", hdr, ["n", "positions", "row", "sampling", "pair", "file", "bytes", "sha256"]) if dump_dir else None

    for n in H.CROP_COUNTS:
        if not H.listed("E21_CROPS", n):
            continue
        pos = (P0[:n], P1[:n])
        sync(call(P2[:n]))                                                         # the first call at this N: P2, not checked, not timed
        for s in (0, 1):                                                           # the checks
            ref = H.half_pixel_reference(frame_np, pos[s])
            out = call(pos[s])
            sync(out)
            host = np.asarray(out)
            if host.shape != (n, 3, H.OUT, H.OUT) or host.dtype != np.float32:
                raise SystemExit(f"jax: the output is {host.shape} {host.dtype}, not ({n}, 3, 224, 224) float32")
            d = H.max_abs_diff(host, ref)
            checks.row(n, s, "jax", "HALF_PIXEL", d, H.FLAG, "yes" if not d <= H.FLAG else "no", jax_row._cache_size())
            print(f"N {n} P{s}  jax: max |output - half-pixel reference| {d}" + ("  FLAGGED" if not d <= H.FLAG else "")
                  + f", jit cache entries {jax_row._cache_size()}", flush=True)
            if dump_dir:
                H.dump_output(dump_dir, "jax", n, s, "fkl_half_pixel", host, dump_csv)
            del out
        if not timing:
            continue
        c0 = jax_row._cache_size()
        mean, mn, mx, warm, warm_ms = H.time_row("jax", n, call, sync, pos, nvtx, calls_csv, repetitions)
        c1 = jax_row._cache_size()
        temp = jax_row.lower(frame, np.asarray(pos[0], dtype=np.int32)).compile().memory_analysis().temp_size_in_bytes
        timing_csv.row(n, "jax", "fkl_half_pixel", "HALF_PIXEL", H.TIMED_CALLS, mean, mn, mx, warm, warm_ms, c0, c1, "yes" if c1 != c0 else "no", temp,
                       "memory_analysis().temp_size_in_bytes of the compiled function (lowered and compiled again after the timed calls)")
        print(f"N {n}  jax: whole_call mean {mean:.2f} us (min {mn:.2f}, max {mx:.2f}), {warm} warm-up calls in {warm_ms:.0f} ms, temp {temp} B, "
              f"jit cache {c0} -> {c1}", flush=True)
    print("E21 JAX row: done" + (", timing done" if timing else ""), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        H.Csv.mark_incomplete()
        raise
