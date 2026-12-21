# Part E: the kernels of the paper's FKL rows, their resources and occupancy, and the code counts (RTX 4090)

Part E (Oscar's GO, relayed by the coordinator, 2026-12-21) records, for the kernels of the FKL rows the paper prints (E16 attention, E19
batched box, E20 reductions) and for the library kernels of E16-COMPOSE (#121):

1. the compile time and peak memory of one-kernel translation units (`fkl-self/kernel-tus/`, #123): **PENDING**, see below;
2. every kernel's `cuobjdump -res-usage` and SASS size (`resources/`, no GPU);
3. Nsight Compute launch and occupancy values (`ncu/`, one profiling slot, no timing);
4. the code counts of the E16 and E19 rows, plus E20's once its operations move into FKL (`code-counts/`, no GPU).

**Still to come in this record before it is final** (the PR stays a draft until then):

- the E20 rows of the code counts: they wait for FKL #449, which moves E20's two operations `e20::IsNonZero` and `e20::Square` into the
  library (Oscar's order of 2026-12-21: an operation written for an experiment goes into FKL, so it does not count as user-written GPU
  code), and for the fkl-benchmarks pin move that removes them from `e20_reductions.cu` and the two E20 TUs;
- item 1, the TU compile times: all 12 TUs are re-timed in one short window from main after that pin move. The window of 2026-12-21
  20:01-20:03 at 803d42cc is **superseded** by it (the E20 TUs change with the move and FKL's pin changes for all) and is not part of this
  record; its files stay in `scratch/part-e/compile/window/`;
- the "own compiler" cell of the three cuDNN rows: **pending Oscar's answer** (see Code counts).

## The programs

| | fkl-benchmarks | FKL | where |
|---|---|---|---|
| E16 FKL, E19, E20 (items 2 and 3) | main `803d42ccef70d081dbe82ec5eec9cafc97ffc5f1` (#123's merge) | `ad1dbbb481e5964d91ae60105d815eaeec0a3db3` | `programs-803d42c/` |
| the same, the SASS gate build | main `f0551c4d6450cd0e2ef72edb304cb85955a94bbe` (sources equal to b29361cb's) | `ad1dbbb` | `sass-gate/` |
| E16 cuDNN and CUTLASS (item 3) | #119's merge `d4e5f624edbf3a1caa9ffd3a59002dbe54d67e16`, #121's official build | `ad1dbbb` | `results/rtx4090/e16-compose/` |

**The SASS gate** (`sass-gate/`, before any Part E number): the three FKL programs built at f0551c4d are SASS-identical, kernel for kernel, to the
builds whose numbers the paper prints, and their res-usage is equal after masking:

| program | printed build (sha256) | printed record | kernels identical |
|---|---|---|---|
| e16_attention_cu | 089338f3… (attn-official build-B) | e16-retime-ad1dbbb (FKL ad1dbbb) | 43 / 43 |
| e19_crop_sweep_cu | 0eb99858… | e19-crop-sweep-retime-94fd215 (FKL 94fd215) | 18 / 18 |
| e20_reductions_cu | 3c5e0878… | e20-reductions (FKL 9139ee0) | 40 / 40 |

`programs-803d42c/`: the three programs built fresh at 803d42cc (`prepare.sh`) are SASS-identical to the gate build (43/43, 18/18,
40/40; res-usage 0 lines differ after masking). These binaries are the ones profiled in item 3.

## Item 2: resources (`resources/`)

`kernel_resources.py` reads the gate build's three binaries (sm_89) with `cuobjdump -res-usage` (REG, STACK, SHARED, LOCAL, CONSTANT) and
`cuobjdump -elf` (the size of `.text.<kernel>`, the kernel's SASS, and of `.nv.shared.<kernel>`, `.nv.constant0.<kernel>`). Nothing runs.
`kernels.csv`: every kernel of the three programs (101; 83 FKL). `the12.csv`: the 12 kernels of the TUs. E16's SHARED is 0: its kernels use
dynamic shared memory only (item 3 gives the dynamic size of each launch).

## Item 3: Nsight Compute (`ncu/`)

One slot on the RTX 4090, 2026-12-21 20:50:09-20:51:56 (`console/run_all.console.txt`), on the coordinator's GO: 13 runs, 13/13 ok, 76
kernels. **Profiling only: no time is taken and ncu's durations are not used.**

**Options: E21-NCU's exactly** (`scripts-used/ncu_one.sh`): `--target-processes all --graph-profiling node --section LaunchStats
--section Occupancy --metrics <E21-NCU's 11 metrics> --export`, the selection below and `--launch-count K+1`, so a kernel too many is seen
rather than cut off. No `--clock-control` and no `--cache-control` are passed, so the defaults of ncu 2026.3.1.0 apply, as `ncu --help`
prints them: **`--clock-control boost`** (the clocks are locked to the boost clock during replay) and **`--cache-control all`** (the caches
are flushed before each replay pass). E21-NCU's record passed the same, so it ran with the same defaults. Each run is one process under
`env -i` with fresh caches, on cores 0-3,16-19, with a 900 s timeout.

| run | program | selection | kernels |
|---|---|---|---|
| e16_mma_raw, e16_mma_epilogue_fused, e16_mma_fp8kv_fused | e16_attention_cu (803d42cc), `E16_PROFILE=1`, `E16_VARIANTS=<variant>` | `regex:FlashAttentionMmaDPP` | 8 each |
| e19_fkl_batch_10, e19_fkl_batch_150 | e19_crop_sweep_cu, `E19_PROFILE=1 E19_ONLY=fkl_batch E19_CROPS=N E19_PROFILE_CALLS=1` | NVTX `[fkl_batch/fkl_batch:call]` (the call after the warm-up) | 1 each |
| e20_fkl_10, e20_fkl_150 | e20_reductions_cu, `E20_PROFILE=1 E20_ONLY=fkl E20_CROPS=N E20_PROFILE_CALLS=1` | NVTX `[fkl:N/fkl:call]` | 1 each |
| cudnn_sdpa | e16_cudnn_cu (d4e5f624) | `regex:cudnn_generated_fort_native_sdpa` | 8 |
| cudnn_fp8dequant | e16_cudnn_cu | `regex:cudnn_generated_pointwise` (one kernel dequantises K and V) | 8 |
| cudnn_epilogue | e16_cudnn_cu | `regex:^graph_` (cuDNN's TensorIR affine kernel) | 8 |
| cutlass_fmha | e16_cutlass_cu (d4e5f624) | `regex:attention_kernel_batched_impl` | 8 |
| cutlass_epilogue | e16_cutlass_cu | `regex:affineBf16x8` | 8 |
| cutlass_fp8dequant | e16_cutlass_cu | `regex:dequantKVe4m3x16` | 8 |

Every E16 run makes one call at each of the 8 configurations `E16_DIMS=64,128 E16_SEQS=512,8192 E16_CAUSAL=0,1` (BH = 512 at S = 512, 32 at
S = 8,192; `E16_ROTATE=0`, the inputs of window D). **cudnn_epilogue is profiled again here** although #121 profiled it: #121's values were
taken at the base clock (`--clock-control base`), and this record takes every kernel with E21-NCU's options; #121's values stay in #121.
**E20:** the E20 kernel profiled here is the one at 803d42cc, with E20's own `IsNonZero` and `Square`. It stands for the program after the
operation move only if the post-merge SASS check shows the kernel identical apart from the operations' names (the pre-merge check against
#449's head showed exactly that: 40/40 kernels identical, the 32 FKL kernels by the rename rule).

Checks of every run (`run_all.sh` stops at the first failure; none did):
- exit 0; no `==ERROR==` and no "No kernels were profiled";
- the program's own end of run: the E16 CSV has 8 rows, none timed, none with `nan`; E19 and E20 print their profile-mode last line;
- the report is the one named in the run folder;
- the raw page has exactly K kernels with the selected name;
- for E19 and E20, each of the two NVTX ranges appears once per kernel in the details.
Before and after every run, the slot checks that no build, compile or measurement job runs and that no other program is on the GPU. After
the last run, the E16 inputs and the manifest `window-files.sha256` (the five binaries and `ncu_one.sh`) were checked again, unchanged. The
slot's mock (`mock/`, stubs only) passed 10/10 before the slot.

**The mapping** (`scripts-used/part_e_ncu_summary.py` → `part-e-ncu.csv`, `summary.txt`; 0 problems):
- The i-th kernel of an E16 run is the i-th row of the program's own CSV in the run folder; the script stops unless those rows are the 8
  configurations in the loop order (D, then S, then causal).
- For FKL's E16 kernels, the tile (blockQ, blockKV, warps) is read from the kernel name. The grid must equal (S / blockQ) x BH, which it
  does for all 24.
- The registers and the static shared memory of all 12 TUs' kernels equal item 2's cuobjdump values.

| E16 variant | (D, S, causal) | TU |
|---|---|---|
| mma_raw, mma_epilogue_fused | D64: S512 c0, S8192 c0, S8192 c1 | `<variant>_d64_q128_kv64_w4` |
| mma_raw, mma_epilogue_fused | D64: S512 c1 | `<variant>_d64_q64_kv64_w4` |
| mma_raw, mma_epilogue_fused | D128: all four | `<variant>_d128_q64_kv64_w4` |
| mma_fp8kv_fused | D64: all four | `mma_fp8kv_fused_d64_q128_kv32_w4` |
| mma_fp8kv_fused | D128: all four | `mma_fp8kv_fused_d128_q64_kv32_w4` |

E19 N = 10 / 150 → `e19_fkl_batch_n10` / `_n150`; E20 N = 10 / 150 → `e20_fkl_n10` / `_n150`.

**The values.** The columns are:
- registers per thread;
- shared memory static/dynamic (bytes);
- theoretical occupancy (`sm__maximum_warps_per_active_cycle_pct`);
- achieved occupancy (`sm__warps_active.avg.pct_of_peak_sustained_active`);
- the limiter: the smallest `launch__occupancy_limit_*`, ties joined by +, with blocks per SM in brackets.

Where a row's configurations share a kernel and its resources, the achieved occupancy is given as a range over them; `part-e-ncu.csv` has
every kernel.

| kernel | grid x block | reg | smem static/dynamic | theoretical % | achieved % | limiter |
|---|---|--:|---|--:|---|---|
| mma_raw / mma_epilogue_fused d64_q128_kv64_w4 (3 points each) | 2,048 x 128 | 255 | 0 / 24,576 | 16.7 | 16.3-16.6 | registers+shared_mem (2) |
| mma_raw / mma_epilogue_fused d64_q64_kv64_w4 | 4,096 x 128 | 139 | 0 / 24,576 | 25.0 | 24.1 | registers (3; smem 4) |
| mma_raw / mma_epilogue_fused d128_q64_kv64_w4 | 4,096 x 128 | 253 | 0 / 49,152 | 16.7 | 16.3-16.5 | registers+shared_mem (2) |
| mma_fp8kv_fused d64_q128_kv32_w4 | 2,048 x 128 | 195 | 0 / 24,576 | 16.7 | 16.2-16.7 | registers+shared_mem (2) |
| mma_fp8kv_fused d128_q64_kv32_w4 | 4,096 x 128 | 168 | 0 / 49,152 | 16.7 | 16.4-16.7 | shared_mem (2; reg 3) |
| E19 fkl_batch N10 | 5,120 x 128 | 40 | 1,232 / 0 | 100.0 | 79.8 | registers+warps (12) |
| E19 fkl_batch N150 | 76,800 x 128 | 40 | 1,232 / 0 | 100.0 | 89.5 | registers+warps (12) |
| E20 fkl N10 | 520 x 128 | 64 | 64 / 12,288 | 58.3 | 30.8 | shared_mem (7; reg 8) |
| E20 fkl N150 | 1,950 x 128 | 64 | 64 / 12,288 | 58.3 | 51.0 | shared_mem (7; reg 8) |
| cudnn_sdpa D64 | 1,024 x 256 | 229 (c0) / 240 (c1) | 0 / 73,728 | 16.7 | 16.6-16.7 | registers+shared_mem (1) |
| cudnn_sdpa D128 | 2,048 x 256 | 209 (c0) / 197 (c1) | 0 / 67,584 | 16.7 | 16.6-16.7 | registers+shared_mem (1) |
| cudnn_fp8dequant D64 | 8,192 x 64 | 36 | 0 / 0 | 100.0 | 78.9-80.5 | registers+warps+blocks (24) |
| cudnn_fp8dequant D128 | 8,192 x 128 | 56 | 0 / 0 | 75.0 | 67.1-67.4 | registers (9) |
| cudnn_epilogue (`graph_*`) | 8,192 / 16,384 x 128 | 24 | 0 / 0 | 100.0 | 86.5-88.3 | warps (12) |
| cutlass_fmha D64 | 4,096 x 128 | 125 | 0 / 18,944 | 33.3 | 31.6-32.1 | registers (4; smem 5) |
| cutlass_fmha D128 | 8,192 x 128 | 124 | 0 / 42,496 | 16.7 | 16.4-16.6 | shared_mem (2; reg 4) |
| cutlass_epilogue (affineBf16x8) | 8,192 / 16,384 x 256 | 16 | 0 / 0 | 100.0 | 83.3-84.5 | warps (6) |
| cutlass_fp8dequant (dequantKVe4m3x16) | 8,192 / 16,384 x 256 | 40 | 0 / 0 | 100.0 | 74.1-76.8 | registers+warps (6) |

nvidia-smi before the slot: P8, 210 MHz, 41 °C; after it: P0, 2,550 MHz, 48 °C (`console/gpu-*.csv`, recorded, not used). Driver 610.43.02.

## Code counts (`code-counts/`)

The statements a user writes for each row, counted with **E21-RPP's copy of E21's `count_statements.py`**
(`results/rx9060/e21-cross-library-rpp/code-count/`: it reads a file given with its directory from the repository root, and also counts
`.h`). Run at main 803d42cc: `output-803d42c.txt` exits 0 ("every count and check equals counts.csv and alternatives.csv").
`regions-803d42c.txt` lists the source lines of every region.

**The rule and the principle are E21's** (`results/rtx4090/e21-cross-library-code-counts/README.md`). Counted:
- the call;
- the algorithm definitions the user writes outside it (as Halide's pipeline in E21): cuDNN's graphs, OpenCV's box-filter object;
- a library handle (as RPP's in E21-RPP).

Not counted: buffer allocations, uploads, constants, error checks, lambda headers. A doubtful line is left out of a baseline's count and
counted against FKL; each such choice is an alternative in `alternatives.csv`, counted by the script too.

**One marked change to the script** (`count_statements-change.diff`, as E21-RPP marked its `.h` change). `constexpr` is added to KEYWORDS.
Without it, the script takes `if constexpr (...) {` (e16_attention.cu's tile switch, two per FKL E16 row: lines 632 and 678, 999 and
1045, 1246 and 1292) for a function definition named `constexpr`, and adds 1 for each.

The proof that the change touches nothing else (`regression/`): on E21's three record sets the outputs of the script with and without the
change are byte-identical and exit 0:
- E21 at 4e04658;
- E21-RPP at a1a8174;
- E21-OCV-NPP at cd26c2b.

**Without the change the three FKL E16 rows count 86, 87 and 86** (`output-803d42c-without-the-fix.txt`).

| row | file | statements | physical lines | GPU code | own compiler |
|---|---|--:|--:|---|---|
| e19_fkl_batch | opencv-cuda/stencil/e19_crop_sweep.cu | 9 | 14 | no | no |
| e19_opencv_cuda | same | 7 | 9 | no | no |
| e19_npp | same | 5 | 9 | no | no |
| e16_mma_raw | fkl-self/attention/e16_attention.cu | 84 | 119 | no | no |
| e16_mma_epilogue_fused | same | 85 | 121 | no | no |
| e16_mma_fp8kv_fused | same | 84 | 119 | no | no |
| cudnn_sdpa | attention-libraries/e16_cudnn.cu | 20 | 21 | no | **pending** (placeholder no) |
| cudnn_epilogue | same | 32 | 37 | no | **pending** (placeholder no) |
| cudnn_fp8dequant | same | 36 | 40 | no | **pending** (placeholder no) |
| cutlass_fmha | attention-libraries/e16_cutlass.cu | 32 | 31 | no | no |
| cutlass_epilogue | same | 43 | 42 | yes (`:77 __global__ affineBf16x8`) | no |
| cutlass_fp8dequant | same | 52 | 54 | yes (`:53 __global__ dequantKVe4m3x16`) | no |
| e20_fkl, e20_opencv, e20_npp | opencv-cuda/reductions/e20_reductions.cu | **after the pin move** | | | |

What each row counts:
- **e19_fkl_batch:** the call (789-800). Also FKL's two type aliases written outside it (`FklGrey` 755, `FklBatchDetails` 785), counted
  against FKL.
- **e19_opencv_cuda:** the call (653-659) and the box-filter object (649-650).
- **e19_npp:** the call (714-722).
- **The FKL E16 rows:**
  - the logit scale and its base-2 product (588-589);
  - the operations (the `prepare` lambda);
  - the call (the `launch` lambda): the structured binding, the type aliases, the staging;
  - **the whole tile switch**: `fk::flashAttentionMmaTiles` and every branch, the coordinator's decision ("doubtful lines go against
    FKL"). FKL #435 (merge `304492af4d777165bd556fdd6113439635724d02`) moved the tile choice from the library to the caller.
  - In mma_fp8kv_fused, whose staging is COPY_THEN_STAGE, only the last branch is ever reached; the others are counted all the same.
- **The cuDNN rows:**
  - the handle (`cudnnCreate`, `cudnnSetStream`; its `if` not counted: label `!noif`);
  - every graph the row runs: the tensors, the operations and the five build steps validate, build_operation_graph,
    create_execution_plans, check_support, build_plans;
  - the variant packs and the execute calls.
- **The CUTLASS rows:**
  - the kernel type, its shared-memory size and the attribute above 48 KiB;
  - the `Params` filled as example 41 fills them;
  - the launches;
  - for cutlass_epilogue and cutlass_fp8dequant, the hand kernel the row adds (`affineBf16x8`; `dequantKVe4m3x16` without its
    `static_assert`).

  Example 41's `AttentionKernel` headers are library code: they come from CUTLASS's `examples/41_fused_multi_head_attention/`, not from
  its `include/`.

**Alternatives** (`alternatives.csv`):

| choice | row | change | count |
|---|---|---|---|
| (a) | e16_mma_raw / _epilogue_fused / _fp8kv_fused | one tile branch instead of the whole switch | 22 / 23 / 22 |
| (q) | the three FKL E16 rows | the scale lines not counted | 82 / 83 / 82 |
| (p) | e19_fkl_batch | the two aliases not counted | 7 |
| (p) | e19_opencv_cuda | + the cv::cuda::Stream wrapper | 8 |
| (p) | e19_opencv_cuda | the box-filter object not counted | 6 |
| (p) | e19_npp | + the NppStreamContext | 15 |
| (p) | e19_npp | + the NppiSize and tensor-step lines | 7 |
| (r) | cudnn_sdpa | + the dims and strides vectors | 22 |
| (r) | cudnn_sdpa | + `(void)stats` | 21 |
| (r) | cudnn_sdpa / _epilogue / _fp8dequant | + the workspaces | 25 / 40 / 44 |
| (r) | cudnn_sdpa | the handle not counted | 17 |
| (s) | cutlass_fmha | + check_supported | 33 |
| (s) | cutlass_fmha | the shared-memory attribute not counted | 29 |
| (s) | cutlass_fp8dequant | + the kernel's static_assert | 53 |

**Own compiler, cuDNN: pending Oscar's answer.** cuDNN 9.29 compiles its run-time kernels in `build_plans` (`e16_cudnn.cu` 163, 180,
199) with the NVRTC built into libcudnn_graph.so.9 (the program's header, lines 19-21, from E16-COMPOSE's probe). Its kernels are
`cudnn_generated_*` and `graph_*`.
- E21's practice gives "yes": every row that generates and compiles GPU code at run time is yes (torch.compile, @jax.jit, @triton.jit,
  Halide's compile_jit). The coordinator recommends yes, with own_compiler_at `e16_cudnn.cu:163 build_plans` (+180, 199).
- The header's wording ("no compiler beyond the vendor's C++ toolchain") gives "no", since NVRTC is NVIDIA's.

`counts.csv` keeps "no" until Oscar answers.

## What is left out of this record (kept outside)

- **The ncu reports** (`.ncu-repz`, 4.3 MiB) are in `/home/oscar/tfkl-bench/archive/part-e-kernels-ncu-reports/`, with their sha256 in
  `ncu/reports-archive.sha256`. `raw.csv`, `raw-mangled.csv` and `details.txt` of each profile are complete exports of them.
- The SASS dumps of the gate and fresh-build checks (32 MiB per check folder) and the processes' caches of the ncu runs.
- The superseded TU compile window of 20:01 (see the top).
- Everything stays in `/home/oscar/tfkl-bench/scratch/part-e/`.

## Files

- `sass-gate/`: `build_gate.sh`, its console, configure arguments, build time, `binaries.sha256`, the CMake-cache comparisons with the
  printed builds, `check/<program>/` (SASS and res-usage comparisons)
- `programs-803d42c/`: `prepare.sh`, its console, configure arguments, build time, `binaries.sha256`, `check/<program>/`
- `resources/`: `kernel_resources.py`, `kernels.csv`, `the12.csv`
- `ncu/`:
  - `part-e-ncu.csv`, `summary.txt`, `window-files.sha256`, `reports-archive.sha256`, `ncu-version.txt`
  - `console/`, `scripts-used/` (`ncu_one.sh`, `run_all.sh`, `part_e_ncu_summary.py`), `mock/`
  - `profiles/<run>/`: `command.txt`, `stdout.txt`, `stderr.txt`, `exit_code.txt`, `raw.csv`, `raw-mangled.csv`, `details.txt`, and the
    program's CSV for E16
- `code-counts/`:
  - `count_statements.py`, `count_statements-change.diff`, `counts.csv`, `alternatives.csv`
  - `output-803d42c.txt`, `output-803d42c-without-the-fix.txt`, `regions-803d42c.txt`
  - `regression/`
- `manifest.sha256`: every file of this folder
