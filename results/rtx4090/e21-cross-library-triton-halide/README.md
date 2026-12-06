# E21 cross-library pre-processing on the RTX 4090: the Triton and Halide rows

**Status: the record.** The window of E21's two hand-written rows that Oscar ordered on 2026-12-06 ("ask for the Triton comparison and
Halide if it can run on GPU"; then "Halide on C++, not python"), task E21-TRITON-HALIDE, ran on 2026-12-06 from fkl-benchmarks main 7988975
(#103's merge) after the coordinator's GRANTED. The sections up to "How the programs and scripts were tested" are #103's, unchanged; the
results are at the end. The E21 record is `../e21-cross-library/` (#94); its rows, sequence, harness and protocol are unchanged.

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

## Results

Data only. **No cause is claimed for any difference in time.**

### Provenance and the window as it ran

- **The binaries:** built by `scripts-used/build.sh 798897546f457eec6dc0ee9b969a70bf5fc9fbd0` (record in `compile/`), from
  `worktrees/fkl-benchmarks-e21th-main` at main 7988975, clean, with its submodules at their gitlinks (FKL 94fd215, cvGS 6d26c65, FastNPP
  a1b5e24), `binaries.sha256`:
  - `e21_cross_library_cu` sha256 `142bd792872b2687553a2090da42c57bc30fafbba1743a3770c28bbffab7427a`;
  - `e21_halide_cpp` sha256 `27ee880f96ae8953db62f35d751e3e92e2edd3c22370671d3f374343c44e5322`, loading `libHalide.so` from the halide
    22.1.0 wheel of venv-xlib-halide.
  - Both carry main 7988975 and FKL 94fd215, with no -dirty commit. The FKLB_* options are the reference build's, plus
    FKLB_BUILD_CROSS_LIBRARY and FKLB_VFHF_POINTS (their defaults) and FKLB_HALIDE_DIR (given).
  - With and without FKLB_HALIDE_DIR, the 94 other targets' flags.make and link.txt are identical (`compile/flags-compare.txt`).
  - The device code of `e21_cross_library_cu` against the E21 record's binary (#94, 145e6f0 with FKL aa5a538, sha256 6d3172ac...): 13 of 13
    kernels identical in SASS, 6 of them paired by their masked names (scratch/e21th/sass-cpp-94-vs-main, out of the record).
- **Provenance** (`analysis/provenance.txt`): the 91 CSV files of the window all name repository commit 7988975, with no -dirty. The 58 CSV
  files of the C++ and Halide processes name FKL 94fd215. Every CSV's notes name the frame's sha256 `ccfcf631...`, and none is INCOMPLETE.
  The Halide CSVs' header line `# gpu: none (CPU back-end)` comes from fkl-benchmarks' build information of a cpp back-end target; the row's
  device is its Halide target, `x86-64-linux-...-cuda-cuda_capability_89-...`, in `e21_halide_compiles.csv`.
- **The versions** (CSV headers): triton 3.8.0 and torch 2.14.1+cu130 (torch.version.cuda 13.0); Halide 22.1.0; nvcc 13.4.92 for
  `e21_cross_library_cu`; the RTX 4090 (cc 8.9).
- **The window** (`window/window-console.txt`): started 20:04:34; GPU steps ended 20:12:56; nsys exports 20:12:56-20:13:01; exit 0.
  - The runs started at: check-pass 20:04:49, unused 20:05:29, quiet-run1 20:06:02, quiet-run2 20:06:44, quiet-run3 20:07:56, nsys-run1
    20:09:04, nsys-run2 20:10:40, nsys-run3 20:12:22 (wait_idle 15-71 s before each).
  - All 24 processes (8 runs x 3) exited 0, with their final line, complete CSV files, no nan, the C++ and Halide checks ok, and **0 monitor
    lines**. In every one, the root's process group and session are its PID (`session.txt`, 24 of 24).
  - triton's `stderr.txt` (the same 1,004 bytes in all 8 runs) holds only gcc's `_POSIX_C_SOURCE redefined` warning from compiling Triton's
    `backends/nvidia/driver.c`; the cpp and halide processes wrote nothing to stderr.
  - The nsys reports are kept outside the record, in `archive/e21-cross-library-triton-halide-window-nsys/` (16.6 to 16.7 MiB per run:
    cpp 10.2-10.3, halide 4.3-4.4, triton 2.1). The check pass's outputs, the caches and the SQLite exports are in `scratch/e21th/window/` (905 MiB).

### Checks and the pairs

- **The checks** (every run, N = 10 and 150, P0 and P1), largest |output - reference| over every run, against the ASYMMETRIC double reference:
  - triton **9.91e-6** (not flagged; the flag is above 1e-4);
  - halide **2.28e-6** (ok = yes, tolerance 1e-4);
  - the control rows fkl and fkl_half_pixel 5.35e-6 each, against the reference of their own sampling.
- **The pairs** (the check pass, `analysis/pairs.csv`; problems: none): triton and halide against fkl, **7.629e-6** at both N and both P, with
  0 elements above 1e-4; not bitwise.

### Timing, GPU work and counts

**N = 10** (whole_call: the median of the three quiet runs' means and their spread; kernel_only and span: the median of the three nsys runs; the counts per call, the same in every call of every nsys run; "vs pair": the row's median over fkl's)

| row | pair | whole_call (us) | spread | kernel_only (us) | span (us) | kernels | memcpy | API launches (kernel + graph) | API memcpy | API waits | module loads | whole_call vs pair | kernel_only vs pair | max abs diff vs pair |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fkl | - | 8.35 | 0.20 % | 4.26 | 4.26 | 1 | 0 | 1 + 0 | 0 | 1 | 0 | - | - | - |
| fkl_half_pixel | - | 8.39 | 1.82 % | 4.28 | 4.28 | 1 | 0 | 1 + 0 | 0 | 1 | 0 | - | - | - |
| triton | fkl | 45.38 | 7.18 % | 5.14 | 32.25 | 1 | 1 | 1 + 0 | 1 | 2 | 0 | 5.4381 | 1.2053 | 7.629e-06 |
| halide | fkl | 11.30 | 3.70 % | 5.56 | 8.88 | 1 | 1 | 1 + 0 | 1 | 1 | 0 | 1.3541 | 1.3036 | 7.629e-06 |

**N = 150** (whole_call: the median of the three quiet runs' means and their spread; kernel_only and span: the median of the three nsys runs; the counts per call, the same in every call of every nsys run; "vs pair": the row's median over fkl's)

| row | pair | whole_call (us) | spread | kernel_only (us) | span (us) | kernels | memcpy | API launches (kernel + graph) | API memcpy | API waits | module loads | whole_call vs pair | kernel_only vs pair | max abs diff vs pair |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fkl | - | 130.88 | 0.50 % | 124.20 | 124.20 | 1 | 0 | 1 + 0 | 0 | 1 | 0 | - | - | - |
| fkl_half_pixel | - | 130.51 | 0.56 % | 124.24 | 124.24 | 1 | 0 | 1 + 0 | 0 | 1 | 0 | - | - | - |
| triton | fkl | 175.97 | 0.40 % | 122.62 | 150.14 | 1 | 1 | 1 + 0 | 1 | 2 | 0 | 1.3446 | 0.9873 | 7.629e-06 |
| halide | fkl | 126.16 | 0.37 % | 119.61 | 122.48 | 1 | 1 | 1 + 0 | 1 | 1 | 0 | 0.9639 | 0.9631 | 7.629e-06 |

- **triton's whole_call spread at N = 10** is 7.18 %: its three quiet runs' means are 45.379, 45.359 and 48.617 us, and its largest single
  call was 97.96 us (data; no cause is claimed).
- **Compilation:**
  - triton: Triton's cache holds 1 compiled kernel before and after every timing (14 of 14: 7 timed runs x 2 N; `recompiled_during_timing`
    no). The kernel, compiled at the first launch of the first N: 126 registers, 0 spills, num_warps 4, 0 shared bytes
    (`e21_triton_compiles.csv`).
  - halide: `compile_jit` before the first call took 743.7 to 758.0 ms (8 processes); `compile_jit` again after every timing took 0.00037 to
    0.00088 ms (14 of 14) (`e21_halide_compiles.csv`).
  - Every row: 0 module loads in every timed call (nsys, `api_module_loads`).
- **The waits per call:** fkl and fkl_half_pixel 1 (`cudaDeviceSynchronize`); halide 1 (`cuStreamSynchronize`, the output's `device_sync`);
  triton 2 (torch's `cudaStreamSynchronize` after the positions' copy, and `torch.cuda.synchronize`).
- **The copies per call:** triton and halide 1 host-to-device copy each, the positions (80 B at N = 10, 1,200 B at N = 150); fkl none.
- **Intermediate memory per call** (quiet-run1): triton 512 B (N = 10) and 1,536 B (N = 150), the positions' tensor in torch's allocator;
  halide 0 (its lowered statement has no allocation); fkl 0.
- **Halide's CUDA lowering** (`analysis/halide-cuda.stmt` and `halide-cuda-ptx.txt`, by the window's binary): one kernel,
  `_kernel_out_s0_n_block_id_z__1`, `.maxntid 8, 8, 1`; 0 allocations; in the PTX 29 fma.rn.f32, 17 mul.f32, 2 sub.f32 and no division.

**The control against the E21 record (#94)**, the medians and spreads of #94's `analysis/summary.csv` against this window's (no flag; only
fkl_half_pixel's N = 10 kernel_only, +0.38 %, exceeds the larger of the two spreads, 0.23 %):

| N | row | whole_call: #94 (spread) | new (spread) | new vs #94 | kernel_only: #94 (spread) | new (spread) | new vs #94 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10 | fkl | 8.329 (0.80 %) | 8.345 (0.20 %) | +0.19 % | 4.254 (0.24 %) | 4.262 (0.16 %) | +0.19 % |
| 10 | fkl_half_pixel | 8.337 (0.38 %) | 8.394 (1.82 %) | +0.68 % | 4.261 (0.12 %) | 4.277 (0.23 %) | +0.38 % |
| 150 | fkl | 130.942 (0.37 %) | 130.878 (0.50 %) | -0.05 % | 123.788 (0.45 %) | 124.202 (0.21 %) | +0.33 % |
| 150 | fkl_half_pixel | 130.846 (0.29 %) | 130.508 (0.56 %) | -0.26 % | 124.367 (0.11 %) | 124.240 (0.09 %) | -0.10 % |


- **The clock** (`analysis/summary.txt`, the readings of gpu_clocks.csv inside every process, which include its compile phases):
  - In the quiet runs the median SM clock was 2,685 MHz in every process but quiet-run1's triton (2,550 MHz); the share of readings at
    2,685 MHz was 55.0-67.5 % (cpp), 45.0-57.5 % (triton) and 90.0-100 % (halide).
  - In the check pass and the nsys runs the median was 2,550 MHz in every process.
  - The window's highest reading was 2,685 MHz. The clock is not fixed in this window, as in the E19, E20 and E21 records.

No cause is claimed for any difference in time.
