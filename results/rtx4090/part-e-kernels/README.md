# Part E: the kernels of the paper's FKL rows, their resources and occupancy, and the code counts (RTX 4090)

Part E (Oscar's GO, relayed by the coordinator, 2026-12-21) records, for the kernels of the FKL rows the paper prints (E16 attention, E19
batched box, E20 reductions) and for the library kernels of E16-COMPOSE (#121):

1. the compile time and peak memory of the ten compile units of `fkl-self/kernel-tus/` (`compile/`, no GPU);
2. every kernel's `cuobjdump -res-usage` and SASS size (`resources/`, no GPU);
3. Nsight Compute launch and occupancy values (`ncu/`, one profiling slot, no timing);
4. the code counts of the E16, E19 and E20 rows (`code-counts/`, no GPU).

**Two states of the code.** Between items 2-3 and items 1 and 4, FKL #449 was merged and fkl-benchmarks moved to it (#125):

| | fkl-benchmarks | FKL | items |
|---|---|---|---|
| before | main `803d42cc` | `ad1dbbb` | 2 (resources), 3 (ncu) |
| after | main `ac2849d9` (#125's merge) | `37a47fd4` (#449's merge) | 1 (compile times), 4 (code counts) |

- #449 took E20's two operations into the library (`fk::IsNonZero`, `fk::Square`) and added a short `FlashAttentionMmaDPP` type that chooses
  its tiles at run time. #125 uses both, in the programs and in the compile units.
- **The values of items 2 and 3 stand for the code after the move**, because the kernels at ac2849d9 are identical to the ones measured:
  E16, E19 and E20, E20's apart from the names of the two operations ("The pin move" below).

## The programs

| | fkl-benchmarks | FKL | where |
|---|---|---|---|
| E16 FKL, E19, E20 (items 2 and 3) | main `803d42ccef70d081dbe82ec5eec9cafc97ffc5f1` (#123's merge) | `ad1dbbb481e5964d91ae60105d815eaeec0a3db3` | `programs-803d42c/` |
| E16 FKL, E19, E20 (items 1 and 4) | main `ac2849d943e5b8011fac3aa1de3e715a2d642bab` (#125's merge) | `37a47fd4a22beef3ef4fff6b51a71ede05655c0e` | `programs-ac2849d/`, `compile/` |
| the first row's programs, the SASS gate build | main `f0551c4d6450cd0e2ef72edb304cb85955a94bbe` (sources equal to b29361cb's) | `ad1dbbb` | `sass-gate/` |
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

`programs-ac2849d/`: the three programs built fresh at ac2849d9 (`prepare.sh`), SASS-identical to #125's checked build (25/25, 18/18, 40/40;
res-usage 0 lines differ after masking). They are the reference of item 1's check of the timed objects.

## The pin move (`pin-move/`): the kernels at the new pin are the printed ones

Checked for #125 at its head 4968617e, whose tree is the one of ac2849d9 (`pin_move.sh`, `console.txt`). The sm_89 SASS is compared kernel by
kernel (normalised: no addresses or encodings, registers not renamed; module ids masked). Registers, stack, shared, local, constant bank 0,
instruction count and LDL/STL counts are equal in every pair.

| program | printed build | kernels printed / new | identical |
|---|---|---|---|
| E16 `e16_attention_cu` | 089338f3 (`e16-retime-ad1dbbb`) | 43 / 25 | 25 of 25 |
| E16 `e16_attention_cu` | 5ef8a962 (`e16-compose`, #121) | 43 / 25 | 25 of 25 |
| E19 `e19_crop_sweep_cu` | 0eb99858 | 18 / 18 | 18 of 18 |
| E20 `e20_reductions_cu` | 3c5e0878 | 40 / 40 | 40 of 40, apart from the names of `IsNonZero` and `Square` |
| E21 `e21_cross_library_cu` | 6d3172ac | 13 / 13 | 13 of 13 |

- E16's 18 missing kernels are 14 split-KV producers and 4 split combines, which the short type does not have. No printed row launched them:
  `split_kv` is false in all 1,824 rows of `e16-retime-ad1dbbb`.
- The 6 new attention units hold 12 kernels, all identical to 089338f3's; the kernel of each of #123's 12 units is in one of the ten.
- **The programs run** (`gpu-check/`, one slot on the RTX 4090, 2026-12-22 10:26:32-10:26:50): all 152 rows of E16 equal the record in the
  kernel count, the tile, `split_kv`, the schedule and both errors, digit for digit; E20's fkl row passes its checks at N = 10 and 150.
  **Nothing was timed:** the time columns of `gpu-check/e16/e16_attention.csv` come from single calls without warm-up and mean nothing.

**The printed attention times come from the earlier host code, where the caller chose the tiles; the kernels at the new pin were checked
identical to the printed builds.** On that condition, E16 and E16-COMPOSE are not timed again (Oscar's decision, 2026-12-22, relayed by the
coordinator).

## The compile units, and the names in items 2 and 3

#123 had 12 units with one kernel each, the attention ones with explicit tiles. Main has ten since #125: an attention unit makes the short
call, so it compiles the kernels of **all** the tiles that the choice can return for its head size.

**`resources/the12.csv` (column key) and `ncu/part-e-ncu.csv` (column tu) keep the names of #123's units. Main no longer has those files: the
names now mean kernels (variant, D, tile), and this is where each one is compiled now:**

| name in items 2 and 3 (without `e16_` in the ncu CSV) | the kernel's tile | unit now |
|---|---|---|
| `e16_mma_raw_d64_q128_kv64_w4`, `e16_mma_raw_d64_q64_kv64_w4` | 128x64, 64x64 | `e16_mma_raw_d64` |
| `e16_mma_raw_d128_q64_kv64_w4` | 64x64 | `e16_mma_raw_d128` |
| `e16_mma_epilogue_fused_d64_q128_kv64_w4`, `e16_mma_epilogue_fused_d64_q64_kv64_w4` | 128x64, 64x64 | `e16_mma_epilogue_fused_d64` |
| `e16_mma_epilogue_fused_d128_q64_kv64_w4` | 64x64 | `e16_mma_epilogue_fused_d128` |
| `e16_mma_fp8kv_fused_d64_q128_kv32_w4` | 128x32 | `e16_mma_fp8kv_fused_d64` |
| `e16_mma_fp8kv_fused_d128_q64_kv32_w4` | 64x32 | `e16_mma_fp8kv_fused_d128` |
| `e19_fkl_batch_n10`, `e19_fkl_batch_n150`, `e20_fkl_n10`, `e20_fkl_n150` | | the same names |

## Item 1: the compile times (`compile/`)

One quiet window on 2026-12-22, 10:35:54-10:38:16 (`window-console.txt`), on the coordinator's GO, from a fresh worktree of main ac2849d9. 30 of
30 compiles ok; the watcher saw no other job.

- **The command is E3's** (`e3-compile/repeat-nolineinfo-ad1dbbb`), plus `-c` because a unit has no main: `nvcc -std=c++17 -O3 -DNDEBUG
  --generate-code=arch=compute_89,code=[compute_89,sm_89] --threads 1 -ftemplate-depth=1000 --resource-usage --time ... -c`, without
  `-lineinfo`; nvcc 13.4.92, g++ 15.2.0.
- **The rules:** one compile at a time, pinned to core 8, nice 0; 3 compiles per unit, every unit once per round, round 2 in the reverse order; a
  warm-up compile of one unit per program first (own CSV, not used). Wall time by `time.perf_counter`, memory by GNU `time -v`, phases by
  `nvcc --time`.
- **The guards** refuse another build, compile, profile or benchmark job, a TeX program, or a program on the RTX 4090, at launch and during the
  window. The mock suite passed 11 of 11 before it (`mock/`).
- **The timed objects** (`timed-check/`): in all 33 (warm-ups included), every kernel is identical to the program's, resources included.

| unit | kernels | tiles (BQ x BKV, 4 warps) | registers | median s | spread % | user / sys s | peak MiB | cudafe / cicc / ptxas / gcc s |
|---|--:|---|---|--:|--:|---|---|---|
| `e19_fkl_batch_n10` | 1 |  | 40 | **3.174** | 1.10 | 2.70 / 0.46 | 333.8-334.1 | 1.002 / 0.889 / 0.028 / 1.242 |
| `e19_fkl_batch_n150` | 1 |  | 40 | **3.177** | 0.16 | 2.71 / 0.46 | 334.0-334.1 | 1.003 / 0.888 / 0.028 / 1.243 |
| `e20_fkl_n10` | 1 |  | 64 | **3.379** | 0.09 | 2.92 / 0.44 | 326.2-326.7 | 0.935 / 0.909 / 0.039 / 1.480 |
| `e20_fkl_n150` | 1 |  | 64 | **3.489** | 0.43 | 3.02 / 0.45 | 326.2-326.5 | 0.934 / 0.911 / 0.039 / 1.586 |
| `e16_mma_raw_d64` | 3 | 128x64, 64x128, 64x64 | 255 / 246 / 139 | **4.354** | 0.25 | 3.82 / 0.52 | 351.0-351.6 | 1.096 / 1.542 / 0.398 / 1.293 |
| `e16_mma_raw_d128` | 2 | 128x128 (8 warps) *not launched*, 64x64 | 255 / 253 | **4.175** | 0.46 | 3.63 / 0.52 | 347.2-347.6 | 1.099 / 1.404 / 0.391 / 1.259 |
| `e16_mma_epilogue_fused_d64` | 3 | 128x64, 64x128, 64x64 | 255 / 246 / 139 | **4.476** | 0.60 | 3.90 / 0.55 | 359.4-360.0 | 1.126 / 1.599 / 0.407 / 1.320 |
| `e16_mma_epilogue_fused_d128` | 2 | 128x128 (8 warps) *not launched*, 64x64 | 255 / 253 | **4.293** | 0.44 | 3.73 / 0.55 | 355.7-356.2 | 1.131 / 1.454 / 0.395 / 1.286 |
| `e16_mma_fp8kv_fused_d64` | 1 | 128x32 | 195 | **3.616** | 0.28 | 3.06 / 0.54 | 346.1-346.6 | 1.102 / 1.148 / 0.133 / 1.217 |
| `e16_mma_fp8kv_fused_d128` | 1 | 64x32 | 168 | **3.624** | 0.52 | 3.11 / 0.51 | 346.4-346.6 | 1.102 / 1.152 / 0.131 / 1.226 |

Spread = (max - min) / median of the 3 compiles. The other columns are medians, except the peak memory (smallest-largest).

**These are the compile times of one FKL call, not of one kernel. The mma_raw and mma_epilogue_fused times cover 3 kernels at D = 64 and 2 at
D = 128;** the other units compile one kernel. "Launched" means by a printed row of E16: at D = 64 its rows launch the three tiles of mma_raw and
mma_epilogue_fused; at D = 128 they launch 64x64 only, and the 128x128 kernel (the choice from S = 16,384 on) is compiled and not launched.

## Item 2: resources (`resources/`)

`kernel_resources.py` reads the gate build's three binaries (sm_89) with `cuobjdump -res-usage` (REG, STACK, SHARED, LOCAL, CONSTANT) and
`cuobjdump -elf` (the size of `.text.<kernel>`, the kernel's SASS, and of `.nv.shared.<kernel>`, `.nv.constant0.<kernel>`). Nothing runs.
`kernels.csv`: every kernel of the three programs (101; 83 FKL). `the12.csv`: the 12 kernels of the TUs. E16's SHARED is 0: its kernels use
dynamic shared memory only (item 3 gives the dynamic size of each launch). The 12 are named after #123's units ("The compile units" above). The
gate build's kernels are identical to 803d42cc's (`programs-803d42c/`) and to ac2849d9's (`pin-move/`), so the values stand for both.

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
**After the pin move:** the FKL kernels profiled here are those of 803d42cc (FKL ad1dbbb), E20's with its own `IsNonZero` and `Square`. The values
stand for main ac2849d9, because its kernels are identical ("The pin move" above): E16's and E19's in every respect, E20's apart from the names
of the two operations.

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

| E16 variant | (D, S, causal) | kernel (#123's unit name) |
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
`.h`). **The counts to print are these, at main ac2849d9:** `output-ac2849d.txt` exits 0 ("every count and check equals counts.csv and
alternatives.csv"). `regions-ac2849d.txt` lists the source lines of every region.

**The rule and the principle are E21's** (`results/rtx4090/e21-cross-library-code-counts/README.md`). Counted:
- the call;
- the algorithm definitions the user writes outside it (as Halide's pipeline in E21): cuDNN's graphs, OpenCV's box-filter object, FKL's
  reductions of E20;
- a library handle (as RPP's in E21-RPP).

Not counted: buffer allocations, uploads, constants, error checks, lambda headers. A doubtful line is left out of a baseline's count and
counted against FKL; each such choice is an alternative in `alternatives.csv`, counted by the script too.

| row | file | statements | physical lines | GPU code | own compiler |
|---|---|--:|--:|---|---|
| e19_fkl_batch | opencv-cuda/stencil/e19_crop_sweep.cu | 9 | 14 | no | no |
| e19_opencv_cuda | same | 7 | 9 | no | no |
| e19_npp | same | 5 | 9 | no | no |
| **e20_fkl** | opencv-cuda/reductions/e20_reductions.cu | 14 | 18 | no | no |
| **e20_opencv_cuda** | same | 12 | 14 | no | no |
| **e20_npp** | same | 12 | 15 | no | no |
| **e16_mma_raw** | fkl-self/attention/e16_attention.cu | 5 | 15 | no | no |
| **e16_mma_epilogue_fused** | same | 5 | 15 | no | no |
| **e16_mma_fp8kv_fused** | same | 5 | 15 | no | no |
| cudnn_sdpa | attention-libraries/e16_cudnn.cu | 20 | 21 | no | no |
| cudnn_epilogue | same | 32 | 37 | no | no |
| cudnn_fp8dequant | same | 36 | 40 | no | no |
| cutlass_fmha | attention-libraries/e16_cutlass.cu | 32 | 31 | no | no |
| cutlass_epilogue | same | 43 | 42 | yes (`:77 __global__ affineBf16x8`) | no |
| cutlass_fp8dequant | same | 52 | 54 | yes (`:53 __global__ dequantKVe4m3x16`) | no |

The six rows in bold are counted at ac2849d9 for the first time. The files of the other nine did not change since 803d42cc, where they were first
counted, and neither did their counts.

What each row counts:
- **e19_fkl_batch:** the call (789-800). Also FKL's two type aliases written outside it (`FklGrey` 755, `FklBatchDetails` 785), counted
  against FKL.
- **e19_opencv_cuda:** the call (653-659) and the box-filter object (649-650).
- **e19_npp:** the call (714-722).
- **e20_fkl:** the call (664-668: the N crop views, the read with its resize, the write, `executeOperations`). Also, counted against FKL: the five
  reductions, the function `fklReductions` (249-260, 7 statements), and the type alias `FklResize` (660). `IsNonZero` and `Square` are FKL's.
  `fkl_half_pixel` is the same code with another template argument.
- **e20_opencv_cuda:** the call (856-869).
- **e20_npp:** the call for a batch (955-959, 965, 967-975). Its branch for N = 1 (960-964) is an alternative: E21's NPP row has none.
- **The FKL E16 rows:**
  - the logit scale and its base-2 product (590-591);
  - the operations (the `prepare` lambda, 1 statement);
  - the call (the `launch` lambda): the structured binding and `executeOperations` of the short `FlashAttentionMmaDPP`.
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
| (q) | the three FKL E16 rows | the scale lines not counted | 3 / 3 / 3 |
| (p) | e19_fkl_batch | the two aliases not counted | 7 |
| (p) | e19_opencv_cuda | + the cv::cuda::Stream wrapper | 8 |
| (p) | e19_opencv_cuda | the box-filter object not counted | 6 |
| (p) | e19_npp | + the NppStreamContext | 15 |
| (p) | e19_npp | + the NppiSize and tensor-step lines | 7 |
| (t) | e20_fkl | the alias not counted | 13 |
| (t) | e20_fkl | + the workspace: its size query, allocation and zero fill | 21 |
| (t) | e20_opencv_cuda | + the cv::cuda::Stream wrapper | 13 |
| (t) | e20_npp | + the branch for N = 1 | 14 |
| (t) | e20_npp | + the sizes, rectangles and steps | 16 |
| (t) | e20_npp | + the NppStreamContext | 26 |
| (t) | e20_npp | + the batched resize's descriptors | 26 |
| (t) | e20_npp | + the context and the descriptors | 40 |
| (r) | cudnn_sdpa | + the dims and strides vectors | 22 |
| (r) | cudnn_sdpa | + `(void)stats` | 21 |
| (r) | cudnn_sdpa / _epilogue / _fp8dequant | + the workspaces | 25 / 40 / 44 |
| (r) | cudnn_sdpa | the handle not counted | 17 |
| (s) | cutlass_fmha | + check_supported | 33 |
| (s) | cutlass_fmha | the shared-memory attribute not counted | 29 |
| (s) | cutlass_fp8dequant | + the kernel's static_assert | 53 |

**The earlier attention counts (`earlier-caller-803d42c/`): 84, 85 and 84 statements. NOT the counts to print.** They count the code at 803d42cc,
where the caller chose the tiles (FKL #435, merge `304492af4d777165bd556fdd6113439635724d02`, had moved the choice there): the choice, a switch
over every tile and the split-KV branch, all counted against FKL. That code produced the printed attention times; its kernels are the ones of the
short call. The folder has its 12 rows, alternatives, outputs and regions.

**One marked change to the script** (`count_statements-change.diff`, as E21-RPP marked its `.h` change). `constexpr` is added to KEYWORDS.
Without it, the script takes `if constexpr (...) {` for a function definition named `constexpr`, and adds 1 for each. Only the earlier attention
rows have it (two per row, in the tile switch): without the change they count 86, 87 and 86 (`output-803d42c-without-the-fix.txt`). At ac2849d9
the outputs with and without the change are byte-identical, and both exit 0. So they are on E21's three record sets (`regression/`): E21 at
4e04658, E21-RPP at a1a8174, E21-OCV-NPP at cd26c2b.

**Own compiler: "no" for the three cuDNN rows**, Oscar's decision (2026-12-22, relayed by the coordinator): "Ok, nvrtc is not a domain
specific compiler, so, say no".

The criterion, as he set it:
- "Own compiler" means a domain-specific compiler. Halide, Triton, TVM, TorchInductor and XLA are such compilers, and their rows stay "yes".
  TVM stays "yes" although it also calls NVRTC, because TVM itself is the domain-specific compiler.
- cuDNN's run-time compilation uses NVRTC, NVIDIA's general CUDA C++ compiler, which is not domain-specific. So the cuDNN rows are "no".

What was observed: E16-COMPOSE's probe (`results/rtx4090/e16-compose/probe/`) recorded NVRTC compiling cuDNN's attention kernel only. For
the affine kernel (`graph_*`, TensorIR) and the dequantisation kernel (`cudnn_generated_pointwise`), the compilation was not recorded.

## What is left out of this record (kept outside)

- **The ncu reports** (`.ncu-repz`, 4.3 MiB) are in `/home/oscar/tfkl-bench/archive/part-e-kernels-ncu-reports/`, with their sha256 in
  `ncu/reports-archive.sha256`. `raw.csv`, `raw-mangled.csv` and `details.txt` of each profile are complete exports of them.
- The SASS dumps of the gate and fresh-build checks (32 MiB per check folder) and the processes' caches of the ncu runs.
- **The compile window of 2026-12-21, 20:01-20:03**, at 803d42cc with #123's 12 units: superseded by item 1's window. Its files stay in
  `scratch/part-e/compile/window/`.
- The SASS dumps, `-res-usage` files and binaries of the pin-move check (104 MiB); its first run, before E20's comments were corrected (same
  results, never pushed).
- Everything stays in `/home/oscar/tfkl-bench/scratch/part-e/`.

## Files

- `sass-gate/`: `build_gate.sh`, its console, configure arguments, build time, `binaries.sha256`, the CMake-cache comparisons with the
  printed builds, `check/<program>/` (SASS and res-usage comparisons)
- `programs-803d42c/`: `prepare.sh`, its console, configure arguments, build time, `binaries.sha256`, `check/<program>/`
- `programs-ac2849d/`: the same for ac2849d9
- `pin-move/`: `console.txt`, `binaries.sha256`, `build-time.txt`, `check/<comparison>/` (`sass.txt`, `sass.csv`; `e16-kernels.txt` for E16),
  `gpu-check/`, `scripts-used/` (`pin_move.sh`, the patches it applied, the comparison scripts, `gpu_check.sh`)
- `compile/`:
  - `part_e_compile.csv` (every compile), `summary.csv` (the table), `part_e_compile_warmup.csv`, `window-console.txt`, `window-script.sh`,
    `environment-*.txt`, `load.log`, `machine-state.log`, `objects-sha256.txt`
  - `compiles/`: nvcc's stderr, its `--time` file and GNU time's output per compile
  - `timed-check/`, `mock/`, `scripts-used/`
- `resources/`: `kernel_resources.py`, `kernels.csv`, `the12.csv`
- `ncu/`:
  - `part-e-ncu.csv`, `summary.txt`, `window-files.sha256`, `reports-archive.sha256`, `ncu-version.txt`
  - `console/`, `scripts-used/` (`ncu_one.sh`, `run_all.sh`, `part_e_ncu_summary.py`), `mock/`
  - `profiles/<run>/`: `command.txt`, `stdout.txt`, `stderr.txt`, `exit_code.txt`, `raw.csv`, `raw-mangled.csv`, `details.txt`, and the
    program's CSV for E16
- `code-counts/`:
  - `count_statements.py`, `count_statements-change.diff`, `counts.csv`, `alternatives.csv`, `output-ac2849d.txt`, `regions-ac2849d.txt`
  - `earlier-caller-803d42c/`: the 12 rows at 803d42cc
  - `regression/`
- `manifest.sha256`: every file of this folder

**Known defect (note of 2026-12-25).** In 14 of the files `pin-move/check/<comparison>/sass.csv`, every row of a kernel that exists in one build only (292 rows, all "only in A") has 24 fields where the header has 23, because `pr435_sass_identity.py` writes the missing side as ten empty fields instead of nine. The extra field is an empty one at the end of the row: every value is in its own column, and no conclusion changes.
