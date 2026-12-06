# E21 cross-library pre-processing on the RTX 4090: the Triton and Halide rows

**Status: the programs and scripts only. The window has not run yet.** This folder will become the record of the RTX 4090 window of E21's
two hand-written rows that Oscar ordered on 2026-12-06 ("ask for the Triton comparison and Halide if it can run on GPU"; then "Halide on
C++, not python"), task E21-TRITON-HALIDE. It runs from fkl-benchmarks main after this branch merges, only after the coordinator's GRANTED.
The E21 record is `../e21-cross-library/` (#94); its rows, sequence, harness and protocol are unchanged.

## The sequence (E21's)

One 3840 x 2160 uchar3 frame on the GPU (E4's seeded noise, sha256 ccfcf631...). N crops of 280 x 280 (N = 10 and 150) at run-time
positions from host integers in every call: P0 (E20's table), P1 = P0 + (-7, -5), alternating; the first call of every row at every N on
P2 = P0 + (-3, -2), never checked or timed. Each crop: bilinear resize to 224 x 224, RGB to BGR, float, * 0.3, - {1, 4, 3.2},
/ {3.2, 0.6, 11.8}. The output is N x 3 x 224 x 224 float planes that stay on the GPU.

## The rows

Both rows are written by hand with FKL's default ASYMMETRIC bilinear arithmetic, as hand_cuda's `preprocess` has it (the source position =
the pixel times the factor 1.25 in float; the four neighbours, the second ones not beyond the last pixel of the crop; the four products in
FKL's order, pixel times weight, added left to right), and are paired with **fkl**. No FKL object. Each row owns its buffers: the frame is
uploaded once, outside the timed call; the output is allocated once per N. The positions are built inside the timed call from the host
integers, and their upload is inside the call (as thrust_batch_table and torch_gather). No helper function around a library call.

**triton** (`cross-library/e21_triton.py`, venv-torch: triton 3.8.0, torch 2.14.1+cu130, E16's venv)
- One kernel written by hand in Triton's language, as Triton's tutorials teach it: a `@triton.jit` function and its launch,
  `kernel[grid](...)`, on torch tensors.
- Launch: `grid = (cdiv(224 * 224, BLOCK_SIZE), N)`; program (i, n) computes `BLOCK_SIZE = 1024` output pixels of crop n, all three
  channels, with masked loads and stores. `num_warps` and `num_stages` are Triton's defaults (not given; num_warps 4).
- The call: `torch.tensor(pos, dtype=torch.int32, device="cuda")` (the positions' upload, a pageable host-to-device copy), then the launch
  into the output; the timed call ends with `torch.cuda.synchronize()`. In the development run d1 (nsys, every timed call), the call's host
  API calls are `cudaMemcpyAsync` and `cudaStreamSynchronize` (torch's copy of the positions' tensor, 80 B at N = 10, 1,200 B at N = 150),
  `cudaStreamIsCapturing`, `cuLaunchKernelEx` and `cudaDeviceSynchronize` (the row's synchronisation): **2 waits per call**, where fkl and
  halide have 1. The compiled kernel has **126 registers**, 0 spills, num_warps 4, no shared memory (`e21_triton_compiles.csv`).
- **Division:** Triton lowers the float `/` to `div.full.f32`, an approximate division; nvcc's `/` (fkl, hand_cuda) is IEEE division
  (`div.rn`). The row keeps `/`, as a Triton user writes it.
- Compilation: Triton's JIT compiles the kernel at its first launch, the untimed P2 call of the first N. The number of compiled kernels of the
  function (`len(kernel.device_caches[device][0])`) is written before and after every timing (`recompiled_during_timing`).
- Intermediate memory: torch's allocator, the peak during one untimed call minus the memory allocated before it (the call allocates the
  positions' tensor).

**halide** (`cross-library/e21_halide.cpp`, target `e21_halide_cpp`; Halide 22.1.0's C++ API, the halide wheel of venv-xlib-halide)
- The pipeline written by hand in Halide's C++ API with its CUDA back end, as Halide's GPU lesson (tutorial lesson 12) teaches it: the
  algorithm (Func definitions) and a GPU schedule, compiled by Halide's **JIT** at run time (`Func::compile_jit` with the target
  `host-cuda-cuda_capability_89`, before the first call) and called with `Func::realize` into the pre-allocated output buffer. Halide's
  compiler (LLVM and its NVPTX back end, inside libHalide.so) runs at run time, before the timing: about 750 ms per process in the
  development run (`compile_jit before the first call` in `e21_halide_compiles.csv`).
- Algorithm: the Func `resized(ic, x, y, n)` (the four products in FKL's order) and `out(x, y, c, n)`, with the per-channel constants
  through `mux`; the Funcs `in` and `resized` keep Halide's default schedule (inlined). **The frame's coordinates are clamped to the frame:** Halide's
  bounds inference needs finite bounds for a read at data-dependent coordinates. Every crop lies inside the frame, so the clamp changes no
  value; it is code that the Halide row has and the other rows do not.
- **Schedule:** the lesson's, `out.reorder(c, x, y, n).bound(c, 0, 3).unroll(c)` and `out.gpu_tile(x, y, xo, yo, xi, yi, 8, 8)`, plus
  `gpu_blocks(n)`: the crops are the third block dimension, so one call is one kernel, as hand_cuda's grid z and the Thrust batch rows.
  The alternative is the lesson's schedule unchanged: n then stays a loop on the host, one kernel launch per crop (N launches per call). It
  was not taken because the other batch rows launch once per call; it is not timed. No autoscheduler and no tuning.
- **Halide's float simplification:** Halide's float semantics are its defaults (no `strict_float`), and under them it rewrites
  `((v * 0.3) - sub) / div` into ONE fma with folded constants (`v * (0.3 / div) + (-sub / div)`): the PTX has no division instruction
  (`analysis/halide-cuda-ptx.txt` after the window). It is named here as TVM's fast-math default and Triton's `div.full.f32` are: the
  library's default arithmetic, kept as a user gets it.
- Buffers (`Halide::Buffer`, Halide's own device allocations through its CUDA runtime): the frame (c, x, y) uint8, interleaved, c innermost,
  `copy_to_device` once before the timing; the output (x, y, c, n) float, `device_malloc` once per N; the positions (2, N) int32, written on
  the host in every call, which Halide copies to the device inside `realize` (the buffer is host-dirty). The timed call ends with the
  output's `device_sync()`.
- Compilation evidence: `compile_jit` runs once before the first call (`e21_halide_compiles.csv`, its time); after every N's timing it is
  called once more with the same target and its time written (Halide reuses the compiled module). Inside the timed calls, the nsys runs count
  the CUDA module loads per call (`api_module_loads`): a new compilation loads a new module. (Halide 22 keeps `Func::pipeline()` and
  `Pipeline::get_compiled_jit_target()` private, so the program cannot read the compiled target itself.)
- Intermediate memory: the pipeline has no intermediate Func (the input Func is inlined); its lowered statement holds no allocation, so the
  column is 0 by construction (`analysis/halide-cuda.stmt`).

**The control:** fkl and fkl_half_pixel of `e21_cross_library_cu` (`E21_ONLY=fkl,fkl_half_pixel`), reported old (#94's record) / new.

## The synchronisation of every row (the end of the timed call)

- fkl and fkl_half_pixel: `cudaDeviceSynchronize()` (e21_cross_library.cu, unchanged).
- triton: `torch.cuda.synchronize()` (`cudaDeviceSynchronize`), after torch's own `cudaStreamSynchronize` of the positions' copy.
- halide: the output buffer's `device_sync()` (`cuStreamSynchronize` in the development run's trace).

## The build

`scripts-used/build.sh <main commit>`: `e21_cross_library_cu` and `e21_halide_cpp` from one clean checkout of main
(`worktrees/fkl-benchmarks-e21th-main`), the reference build's options plus `FKLB_HALIDE_DIR` (the wheel's prefix; CMake finds Halide's
package in its `lib64/cmake/Halide`). `e21_halide_cpp` is built only when `FKLB_HALIDE_DIR` is given (`cross-library/CMakeLists.txt`); it is
compiled by the host compiler (back end cpp: no nvcc) and links `Halide::Halide` and the toolkit's header-only `CUDA::nvtx3`. build.sh
configures a second time without `FKLB_HALIDE_DIR` and checks that every other target's `flags.make` and `link.txt` are the same
(`compile/flags-compare.txt`).

## The window (`window-script.sh`)

E21's window script (`../e21-cross-library/window-script.sh`), whose mechanics are unchanged, for three processes per run: cpp (the control),
triton and halide. The runs: check-pass, unused, quiet-run1..3, nsys-run1..3, N = 10 and 150. The same guards, monitor, fresh caches
(TMPDIR, CUDA_CACHE_PATH, XDG_CACHE_HOME, and for triton TRITON_CACHE_DIR and TRITON_HOME), sampler and stop rules.

## After the window (`scripts-used/after.sh`, CPU only)

The provenance; `pairs.csv` (`e21_compare_outputs.py --expect triton,halide`: each row against fkl's outputs of the check pass);
`nsys/` (`e21_nsys_calls.py`, with the module loads per call); `summary.csv` (`scripts-used/e21th_summary.py`: whole_call, kernel_only,
counts, pairs, compile counters, the clock, and old / new against #94 for fkl and fkl_half_pixel); `halide-cuda.stmt` and
`halide-cuda-ptx.txt` (the Halide row's CUDA lowering, by the window's binary).

## Changes to E21's shared files (back-compatible)

- `cross-library/e21_harness.py`: `asymmetric_reference` (fklb::resizeBilinear's ASYMMETRIC in double; it gives the C++ program's check
  values exactly on the E21 record's fkl outputs), and `dump_output(..., sampling=)` (default HALF_PIXEL, as before).
- `cross-library/e21_compare_outputs.py`: the pairs triton and halide with fkl, and `--expect` (default: the ten rows of the E21 record). On
  the E21 record's dumps it gives the record's pairs.csv (every data line identical).
- `cross-library/e21_nsys_calls.py`: the count `api_module_loads` (cuModuleLoad*, cuLibraryLoad*, cudaLibraryLoad*), as a last column. On
  the E21 record's nsys-run1 exports (cpp, torch) every other column is identical to the record's, and the new one is 0 in all 2,000 calls.
- `cross-library/CMakeLists.txt`: the gated target `e21_halide_cpp`.

## How the programs and scripts were tested (no GPU)

- **triton on the CPU** (E21_TEST_CPU=1: Triton's interpreter on CPU tensors, scratch/e21th/cputest/): max |output - ASYMMETRIC
  reference| 5.35e-6 at N = 10 and 150, P0 and P1 (the value of fkl's own check in the E21 record); against the half-pixel reference
  28.2 to 28.9 (the samplings are told apart). The interpreter's arithmetic is numpy's, not the GPU's `div.full.f32`.
- **triton compiled for sm_89 without a GPU** (`triton.compile` to a GPUTarget, a probe): the float `/` is `div.full.f32`.
- **halide on the CPU** (E21_TEST_CPU=1: the same algorithm with the host target and the schedule without its GPU part): max |output -
  ASYMMETRIC reference| 2.28e-6 at N = 10 and 150, P0 and P1; checks passed.
- **halide's CUDA pipeline lowered without a GPU** (E21_HALIDE_STMT): one kernel, `_kernel_out_s0_n_block_id_z__1`, 8 x 8 threads, the
  crops on block z; no allocation in the lowered statement; in the PTX no division instruction (29 fma.rn.f32, 17 mul.f32, 2 sub.f32).
- **the ASYMMETRIC reference**: on the E21 record's fkl outputs (N = 10 and 150, P0 and P1) it gives max |fkl - reference| = 5.35117e-6,
  the C++ program's own check values (`e21_cpp_checks.csv` of the record's check pass).
- **the other targets** (scratch/e21th/dev_build.sh, dev_rebuild.sh): with and without FKLB_HALIDE_DIR, 94 targets' flags.make and
  link.txt are identical (the build folder's path masked), at the base 30afa4b and again at 9ca4d50; only e21_halide_cpp is added.
- **the shared scripts on the E21 record:** `e21_compare_outputs.py` on the record's dumps gives its pairs.csv (every data line identical;
  the "# sources" line names the paths); `e21_nsys_calls.py` on its nsys-run1 exports of cpp and torch gives every column of the record's
  CSVs, plus api_module_loads, 0 in all 2,000 calls.
- **the window script, MOCK=t1** (scratch/e21th/mock-t1, 2026-12-06 19:23:05-19:32:57; no GPU: the stub C++ binary, triton in Triton's
  interpreter at N = 10, halide on the host target, the real nsys): check-pass, run1 and nsys-run1, 9 of 9 processes exit 0 with their
  final lines, checks ok, no nan, no INCOMPLETE, 0 monitor lines; the three nsys reports exported.
- **the development run d1 on the RTX 4090** (the coordinator's GRANTED, 2026-12-06 19:36:21-19:38:33; scratch/e21th/dev-d1, not a
  record; its times are development data and are not given here): 9 of 9 processes clean. Checks: triton 9.91e-6 and halide 2.28e-6 from
  the ASYMMETRIC reference (control fkl 5.35e-6); against fkl's outputs both 7.63e-6, no element above 1e-4. Per timed call (nsys):
  triton 1 kernel, 1 host-to-device copy (the positions), 2 waits; halide 1 kernel, 1 host-to-device copy (`cuMemcpyHtoD_v2`, the
  positions), 1 wait; fkl 1 kernel, no copy, 1 wait; 0 module loads in every timed call. Compiles: Triton's cache 1 kernel before and
  after every timing, at both N; Halide's `compile_jit` again after the timing returns in under 0.001 ms. Intermediate memory: triton 512 B
  (N = 10) and 1,536 B (N = 150), the positions' tensor in torch's allocator; halide 0.
- **the Func `resized`** (the coordinator's review of #103: the bilinear Expr was first built by a C++ lambda around calls of the Func `in`;
  it is now the Func `resized`, the same four products in FKL's order): the CUDA lowering of the new binary (E21_HALIDE_STMT, CPU only) is
  byte-identical to the development run's in its assembly (host code and PTX), and its lowered statement is identical apart from the
  numbering of Halide's temporaries (t1620 -> t1616 and the like; identical once they are renumbered in order of first use). The CPU test
  gives the same 2.28e-6 at N = 10 and 150. So the development run d1 holds for this code, and no new development run was made.
- **after.sh on the mock window**: provenance, pairs (triton 7.6e-6 and halide 4.8e-7 against the stub's fkl, which is the double
  reference in float32), the Halide lowering summary. As expected in a mock: the stub writes no notes and no NVTX, the CPU processes launch
  no kernel (nsys steps exit 1), triton has no N = 150 (pairs exit 1), so the summary has no nsys input.
