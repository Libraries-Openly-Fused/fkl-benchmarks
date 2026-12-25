# E21 cross-library pre-processing (RX 9060): FKL and RPP

**Status:** this is the record of the official RX 9060 E21-RPP window.
- **When:** 2026-12-21, 18:27:30-18:35:13 +01:00.
- **Where from:** fkl-benchmarks main `a1a81744a18e5c549429ab4be74916bed1783aaf`, the merge of #116, which added the program and its scripts. The FKL submodule is `ad1dbbb481e5964d91ae60105d815eaeec0a3db3`.
- **Authorisation:** it ran on the coordinator's GO.
- **Baseline:** these are the first E21 numbers on the RX 9060, so there is no old/new comparison.

Decisions:
- **E21-RPP:** Oscar's order of 2026-12-21, through the coordinator. RPP and FKL go through E21's pre-processing on the RX 9060 (LTS-C++17, gfx1200), with register and occupancy profiling.
- **Profiling and code count from the PR head:** Oscar's exception, 2026-12-21, relayed by the coordinator: "Well, let's make an exception, and use pre-merged results". The profiling (Part 2) and the rpp code count were taken from the program PR's head `cee624921bec0a962ebd8b1e0002990407ec0906`. The timings come only from the official window at the merge commit.
- **Achieved occupancy (E21-OCC):** Oscar asked for it; the task came through the coordinator, 2026-12-22. Oscar set the performance level for it on 2026-12-25.
- **Flagged clocks:** the coordinator's decision (a), 2026-12-21. The flagged N = 10 FKL rows are kept and printed as they are, with their clock stated. There was no re-run (see "The clocks" below).

## The commit behind every number

| numbers | commit | where |
|---|---|---|
| whole_call, kernel_only, span, counts, checks, pairs, clocks | main `a1a8174` (the merge of #116) | `window/`, `analysis/` |
| profiling (Part 2) | PR head `cee6249` (#116's head) | `profiling/profiling.csv` (first line and `commit` column) |
| achieved occupancy | main `a1a8174` (the window's binary), 2026-12-25 | `profiling/achieved-occupancy/` |
| code count | PR head `cee6249`; the same counts at `a1a8174` | `code-count/output-cee6249.txt`, `output-a1a8174.txt` |

**The program files are byte-identical at the two commits.**
- `git diff --stat cee6249 a1a8174 -- rpp/e21_rpp.h rpp/CMakeLists.txt cross-library/` prints nothing.
- `a1a8174`'s parents are `10cecf5` (main) and `cee6249`. The merge changed no program file.
- The binaries differ: cee6249 is `94611c25…`, a1a8174 is `89e4ac63…`. The program embeds its source commit, which differs between the two.

## The sequence

The sequence is E21's (`results/rtx4090/e21-cross-library/README.md`):
- **Frame:** E4's seeded-noise 3840 x 2160 8UC3 frame, sha256 `ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82`. The window writes it once; every process checks its sha256, and the program also checks it byte for byte.
- **Crops and calls:**
  - N = 10 and 150 crops of 280 x 280, at run-time positions P0 (E20's table) and P1 (P0 + (-7, -5)).
  - The first call is on P2 (P0 + (-3, -2)) and is neither checked nor timed.
- **Each crop:**
  - bilinear resize to 224 x 224;
  - RGB to BGR;
  - float;
  - x 0.3, - {1, 4, 3.2}, / {3.2, 0.6, 11.8};
  - into one N x 3 x 224 x 224 float tensor.

## The rows (`rpp/e21_rpp.h`, target `e21_rpp_hip`, `FKLB_BUILD_RPP`)

| row | library | the call | sampling | pair |
|---|---|---|---|---|
| fkl | FKL ad1dbbb | E21's fkl row for GPU_AMD. The call builds the N `crop2D` views, then one `fk::executeOperations<TransformDPP<GPU_AMD, TF::DISABLED>>`: `PerThreadRead.then(Resize<INTER_LINEAR>)`, `VectorReorder<2,1,0>`, `Mul`, `Sub`, `Div`, `TensorSplit`. One kernel | ASYMMETRIC | - |
| fkl_half_pixel | FKL | the same with `ResizeSampling::HALF_PIXEL` | HALF_PIXEL | - |
| rpp | RPP 3.2.0 | E4's `rpp_crop_batch_unsplit` at E21's sizes. The call makes N `hipMemcpy2DAsync` device-to-device copies of the crops into a dense U8 NHWC batch (RPP's own copy of the frame, on RPP's own stream), writes the N ROIs {0, 0, 280, 280}, then `rppt_resize_mirror_normalize` (BILINEAR, to F32 NCHW, mean and stdDev folded from E4's constants) and `rppt_channel_permute` (2, 1, 0) | HALF_PIXEL_RPP_EDGE | fkl_half_pixel |

Rules (Oscar's order):
- RPP owns its buffers and crops its own way.
- RPP uses no FKL objects, no FastRPP, and no helper around a library call.
- FKL and RPP each have their own stream.

What RPP's sampling is (RPP 3.2.0 source, `resize_mirror_normalize.cpp:74-101`, `rpp_hip_interpolation.hpp:32-36, 233-266, 426-453`):
- It is half-pixel.
- The weights come from the unclamped position.
- Both neighbours are clamped to the crop's ROI, columns 0..278 (`roi.z - 1`). So the last source column and row (279) are never read.
- The program's reference for it, HALF_PIXEL_RPP_EDGE, does the same in double.

## Timing

- **whole_call:**
  - It is measured with the host steady clock around one call plus `hipDeviceSynchronize`.
  - Each row makes 100 calls, alternating P0 and P1, after at least 500 ms of the row's own untimed calls.
  - A ROCTx range covers every timed call; the range is pushed before the clock starts and popped after it stops.
  - The window runs a check pass, an unused run, 3 quiet runs and 3 rocprofv3 runs. Each is a fresh process (`env -i`), and each waits for an idle GPU (no kfd process, no `Runner.Worker`, load < 0.5).
  - The printed value is the median of the 3 quiet runs' means; the spread is (max - min) / median.
- **kernel_only:** per call, the sum of the durations of the call's GPU operations: kernels, ROCclr blit kernels of the copies and the fill. It comes from `rocprofv3 --kernel-trace --memory-copy-trace --memory-allocation-trace --hip-runtime-trace --marker-trace`. A GPU operation belongs to a call through the correlation id of a HIP API call that starts inside the call's range. The printed value is the median of the 3 rocprof runs' means.
- **span:** from the start of the call's first GPU operation to the end of its last.

## Results

| N | row | whole_call us (spread) | kernel_only us (spread) | span us | kernels / copies / sets / waits per call | whole_call / pair | kernel_only / pair |
|--:|---|--:|--:|--:|---|--:|--:|
| 10 | fkl | **45.897** (0.67 %) | 19.487 (1.97 %) | 19.487 | 1 / 0 / 0 / 1 | - | - |
| 10 | fkl_half_pixel | **46.632** (0.37 %) | 20.019 (0.99 %) | 20.019 | 1 / 0 / 0 / 1 | - | - |
| 10 | rpp | **177.159** (0.68 %) | 105.301 (0.53 %) | 183.446 | 3 / 10 / 1 / 2 | 3.7991 | 5.2601 |
| 150 | fkl | **469.235** (0.31 %) | 430.993 (0.08 %) | 430.993 | 1 / 0 / 0 / 1 | - | - |
| 150 | fkl_half_pixel | **469.462** (0.02 %) | 431.016 (0.10 %) | 431.016 | 1 / 0 / 0 / 1 | - | - |
| 150 | rpp | **2776.724** (0.18 %) | 2491.823 (0.29 %) | 3186.836 | 3 / 150 / 1 / 2 | 5.9147 | 5.7813 |

Notes on the table:
- The quiet runs' means are in `analysis/summary.csv`.
- rpp's call has 3 kernels: the ROI conversion, `resize_mirror_normalize` and `channel_permute`.
- rpp also has:
  - N copies (ROCclr blit kernels `__amd_rocclr_copyBufferRectAligned`);
  - 1 memset, the output memset that `rppt_resize_mirror_normalize` makes in every call (`resize_mirror_normalize.cpp:373-377`, a blit kernel `__amd_rocclr_fillBufferUnAligned`);
  - 2 waits: that function's stream sync, plus the timing's `hipDeviceSynchronize`.
- rpp's intermediate device buffers (the U8 batch and the F32 NCHW buffer between its two calls) take 8,373,120 bytes at N = 10 and 125,596,800 bytes at N = 150. RPP's handle scratch is not included.

## Checks

The check pass and every run check each row at P0 and P1, at N = 10 and 150. The tolerance is 1e-4 against the reference of the row's own sampling. All rows pass, 16 of 16 per row over the window:

| row | max abs diff against its own reference |
|---|--:|
| fkl | 5.351e-06 |
| fkl_half_pixel | 5.351e-06 |
| rpp | 2.278e-06 |

## rpp against fkl_half_pixel (`analysis/pairs-split.csv`)

The pair difference is split as in E4, from the check pass's outputs (`analysis/e21_rpp_pairs_split.py`; dump sha256 in `analysis/check-pass-dumps.sha256`). "Interior" means every output plane without its last column and last row.

| N | P | interior: max (elements > 1e-4) | last column: max (elements > 1e-4 of all) | last row: max (elements > 1e-4 of all) | whole tensor max |
|--:|--:|--:|--:|--:|--:|
| 10 | 0 | 7.63e-06 (0 of 1,491,870) | 99.26 (6,716 of 6,720) | 104.40 (6,718 of 6,720) | 104.40 |
| 10 | 1 | 7.63e-06 (0) | 97.62 (6,720 of 6,720) | 101.45 (6,718 of 6,720) | 101.45 |
| 150 | 0 | 7.63e-06 (0 of 22,378,050) | 108.55 (100,761 of 100,800) | 105.27 (100,768 of 100,800) | 108.55 |
| 150 | 1 | 7.63e-06 (0) | 106.59 (100,756 of 100,800) | 107.41 (100,765 of 100,800) | 107.41 |

- The two libraries agree to 7.63e-6 everywhere except the last output column and row.
- In those, RPP's clamp to `roi.z - 1` reads source column and row 278 where FKL's half-pixel sampling reads 279 (above).
- Every element above 1e-4 lies in the last column or row. The program's own pair report (`window/runs/*/e21_rpp_pairs.csv`) gives the same whole-tensor and interior maxima.

## The clocks (`analysis/clocks.csv`, `analysis/e21_rpp_clocks.py`)

The low-clock rule (the coordinator, the same for both GPUs, 2026-12-21): a (run, N, row) is flagged when its sclk at the start of its timed calls, or its minimum over the timed span, is more than 5 % below the median of all the window's timed-span readings.

What the readings are:
- The program reads sclk right before the first timed call and right after the last. The window's 100 ms hwmon sampler (`window/gpu_clocks.csv`) cannot resolve a row's timed span: 4.6 ms for the N = 10 FKL rows, at most 278 ms for rpp at N = 150.
- So each row has these two readings, and its min, median and max are over them.
- Window median of the 84 readings (6 timed runs x 6 rows x 2): **3084.0 MHz**. Flag line: **2929.8 MHz**.

Start / after per run, MHz (flagged rows marked \*):

| N | row | unused | quiet-run1 | quiet-run2 | quiet-run3 | rocprof-run1 | rocprof-run2 | rocprof-run3 |
|--:|---|---|---|---|---|---|---|---|
| 10 | fkl | 2952 / 2986 | 2888 / 2935 \* | 2885 / 2929 \* | 2911 / 2906 \* | 2894 / 2995 \* | 2891 / 2970 \* | 2904 / 2975 \* |
| 10 | fkl_half_pixel | 2929 / 2929 \* | 2895 / 2906 \* | 2900 / 2956 \* | 2902 / 2961 \* | 2932 / 2941 | 2924 / 2987 \* | 2930 / 2942 |
| 10 | rpp | 3126 / 3135 | 3123 / 3129 | 3125 / 3126 | 3116 / 3127 | 3133 / 3138 | 3142 / 3143 | 3142 / 3146 |
| 150 | fkl | 3065 / 3066 | 3062 / 3063 | 3059 / 3061 | 3053 / 3061 | 3053 / 3064 | 3059 / 3065 | 3055 / 3065 |
| 150 | fkl_half_pixel | 3107 / 3110 | 3103 / 3108 | 3102 / 3106 | 3108 / 3108 | 3103 / 3110 | 3107 / 3112 | 3110 / 3116 |
| 150 | rpp | 3212 / 3237 | 3214 / 3240 | 3213 / 3240 | 3210 / 3227 | 3213 / 3244 | 3217 / 3247 | 3217 / 3248 |

**The flagged rows:** every quiet-run row of fkl and fkl_half_pixel at N = 10, and five more of them in the unused and rocprof runs. They are kept as they are (the coordinator's decision (a)), for these reasons:
- **Not an unramped clock.** These rows are not a low-clock interval of the kind the rule guards against, which is an unramped clock after idle or host checks.
  - After the 500 ms warm-up, both readings are 2885-2961 MHz, with no rise across the timed span.
  - Before the warm-up, the N = 10 fkl row starts from idle: 31-1935 MHz.
- **The same everywhere.** The values repeat in all 3 quiet runs, in the rocprof runs, and in the development window at cee6249.
- **The GPU's steady clock for a light load.** The FKL kernel is busy 19.5 us of a 45.9 us call at N = 10. The heavier rows sit higher: rpp N = 10 at 3116-3146 MHz, every N = 150 row at 3053-3248 MHz. A re-run under the same protocol would give the same.
- **It does not favour FKL.** The flagged rows are FKL's. If the lower clock costs anything, it makes FKL slower and its ratio to RPP smaller.
- **Same decision as the RTX 4090 part,** where fkl started at 2,550 MHz and was accepted.

`analysis/summary.*` also has a `low_clock` column from the window's own summary script. Its rule is below 0.9 x the median of the quiet runs' start readings, and it flags nothing. The rule above supersedes it for this record.

## Part 2: profiling (`profiling/`, from PR head cee6249)

What was profiled:
- One call at P0 per row, at N = 10 and 150: the first `call:<row>:<N>:P0` range of a rocprofv3 run of the cee6249 binary, with counters, after the window ended (`profiling/commands.txt`).
- Grid (in work-items) and workgroup come from the kernel trace.
- Registers, LDS, scratch and spills come from the code objects (`llvm-readelf --notes`):
  - e21_rpp_hip at cee6249;
  - librpp.so.3.2.0's gfx1200 bundles.
- ROCclr's blit kernels have no shipped code object (they are built at run time), so their values are the kernel trace's allocation granules.
- No kernel spills (`.vgpr_spill_count` and `.sgpr_spill_count` are 0).
- gfx1200 has no accumulation VGPRs (AGPRs exist on gfx90a/gfx94x only): the code objects have no `.agpr_count`, and the trace reports 0.

| N | row | kernel | per call | grid | workgroup | waves | VGPR (arch / accum) | SGPR | LDS B/wg | scratch B/work-item | theoretical waves/SIMD | grid limit |
|--:|---|---|--:|---|---|--:|---|--:|--:|--:|--:|--:|
| 10 | fkl | `fk::launchDPP_Kernel<TransformDPP<…>>` | 1 | 224x224x10 | 32x8x1 | 15,680 | 21 / 0 | 22 | 0 | 0 | 16 (100 %) | 16 |
| 10 | fkl_half_pixel | `fk::launchDPP_Kernel<TransformDPP<…>>` | 1 | 224x224x10 | 32x8x1 | 15,680 | 21 / 0 | 22 | 0 | 0 | 16 (100 %) | 16 |
| 10 | rpp | `__amd_rocclr_copyBufferRectAligned` (trace) | 10 | 224x288x1 | 16x16x1 | 2,016 | 16 (alloc.) / 0 | - | 0 | 0 | 16 (100 %) | 16 |
| 10 | rpp | `roi_conversion_xywh_to_ltrb` | 1 | 256x1x1 | 256x1x1 | 8 | 6 / 0 | 5 | 0 | 0 | 16 (100 %) | 1 |
| 10 | rpp | `__amd_rocclr_fillBufferUnAligned` (trace) | 1 | 3584x1x1 | 256x1x1 | 112 | 8 (alloc.) / 0 | - | 0 | 0 | 16 (100 %) | 2 |
| 10 | rpp | `resize_mirror_normalize_bilinear_pkd3_pln3_hip_tensor<uchar, float>` | 1 | 32x224x10 | 16x16x1 | 2,240 | 88 / 0 | 15 | 0 | 0 | 16 (100 %) | 16 |
| 10 | rpp | `channel_permute_pln_hip_tensor<float>` | 1 | 32x224x10 | 16x16x1 | 2,240 | 39 / 0 | 14 | 0 | 208 | 16 (100 %) | 16 |
| 150 | fkl, fkl_half_pixel | the same kernel | 1 | 224x224x150 | 32x8x1 | 235,200 | 21 / 0 | 22 | 0 | 0 | 16 (100 %) | 16 |
| 150 | rpp | the same five kernels | 150 copies, 1 each other | copies 224x288x1; RMN and permute 32x224x150; ROI and fill as at N = 10 | as at N = 10 | 2,016 per copy; 33,600 RMN and permute | as at N = 10 | | | | 16 (100 %) | 16, except ROI 1 and fill 2 |

How to read the profiling table:
- **RPP's grids:** each thread of RPP's two kernels handles 8 pixels of a row. 224 / 8 = 28 threads, rounded up to the 16-wide workgroup: 32.
- **SQ_WAVES** equals the waves of the grid for every dispatch (`sq_waves_equals_grid`).
- **Trace VGPR and SGPR columns:** the kernel trace reports VGPRs in allocation granules of 8 (24 for FKL's 21, 40 for 39) and SGPR 128 for every kernel. Both values are in `profiling.csv`.
- **The compiler agrees:** its own report for the FKL kernels (`-Rpass-analysis=kernel-resource-usage`, `code-objects/e21_rpp_hip-cee6249-resource-usage-remarks.txt`) gives 21 VGPRs, 22 SGPRs, 0 scratch, 0 LDS and 16 waves/SIMD for all four.

**Theoretical occupancy.** For gfx1200, wave32: 28 CUs, 56 SIMDs, 16 waves per SIMD, 64 KiB LDS, 32 scratch slots per CU (`profiling/agent_info.csv`). The limits:
- **VGPRs:** min(16, floor(1536 / roundup(VGPR, 24))). This is the compiler's own model. `occupancy-model/remarks.txt` gives the compiler's waves per SIMD for 8..256 VGPRs, and the script checks the formula against it. Up to 96 VGPRs, 16 waves fit, so every kernel here fits 16: the largest, RPP's resize at 88, is 8 below the step to 12.
- **LDS:** none here (0 B everywhere).
- **SGPRs:** no limit on gfx10 and later.
- **Scratch:** channel_permute's 208 B per work-item needs a scratch slot per wave. 32 slots per CU allow 16 waves per SIMD.
- **Workgroups:** of 256 work-items, 8 waves each; 4 fit a CU.

So every kernel's theoretical occupancy is 16 waves per SIMD (100 %). The grid limit, ceil(waves / 56), shows that only the ROI conversion (8 waves) and the fill (112 waves) cannot fill the GPU.

**Achieved occupancy: measured on 2026-12-25 at the performance level STABLE_STD** (`profiling/achieved-occupancy/`, which has the calibrations, the raw counters and the limits). Median of three processes, % of 16 waves per SIMD, one P0 call of the window's a1a8174 binary:

| kernel | N = 10 | N = 150 |
|---|--:|--:|
| fkl | 65.98 | 90.60 |
| fkl_half_pixel | 66.14 | 90.41 |
| rpp: copies (10 / 150) | 22.58 | 24.84 |
| rpp: ROI conversion (grid limit 0.89) | 0.170 | 0.169 |
| rpp: fill (grid limit 12.5) | 6.96 | 11.27 |
| rpp: resize_mirror_normalize | 54.69 | 69.31 |
| rpp: channel_permute | 77.74 | 82.49 (5.6 points between processes, cause unknown) |

- achieved % = 100 x sum(SQ_WAVE_CYCLES) / sum(GRBM_GUI_ACTIVE) / 896. A calibration with known wave counts fixed the factor at 1. The formula stated here before, waves per SIMD = 4 x sum(SQ_WAVE_CYCLES) / max(GRBM_GUI_ACTIVE) / 56, was wrong by that factor 4; `e21_rpp_profile.py` still has it.
- The denominator is the GPU-active time, launch overhead included. It is not Nsight Compute's definition, so the values are not directly comparable with the RTX 4090's.
- The core ran at about 1,495 MHz, against 2,930.5-3,227 MHz (row medians) in the printed runs. The printed times are unchanged.

**Why the first profiling (2026-12-21) read 0.** It ran at the level `auto`, where SQ_WAVE_CYCLES reads 0 on gfx1200; at STABLE_STD it counts.
- At `auto` the other per-wave SQ counters tried on the FKL kernel at N = 150 also read 0: SQ_INSTS_VALU, SQ_INSTS_SALU, SQ_INST_LEVEL_LDS, SQ_ACCUM_PREV, SQ_WAIT_ANY, SQ_INST_CYCLES_VALU, and the derived OccupancyPercent (`profiling/counter-probes/`). They were not tried again at STABLE_STD.
- SQ_WAVES, SQ_BUSY_CYCLES and GRBM_GUI_ACTIVE counted at `auto` too.
- `profiling.csv` keeps that run's counters as read: the 0 in its `achieved_waves_per_simd` column is not a measurement.

## Code count of the rpp row (`code-count/`)

The count follows the rules of `results/rtx4090/e21-cross-library-code-counts/`:
- **Unit:** statements. Counted are every `;` at parenthesis depth 0, every `for` and `if`, and every function definition.
- **Not counted:** buffer allocations, the frame's upload, constants, error checks, lambda headers.
- **Doubtful lines:** left out of the baseline's count.

`count_statements.py` is that folder's script with two changes, marked `E21-RPP` in the code:
- a file name with a directory is read from the repository root (`rpp/e21_rpp.h`);
- `.h` files are C++.

| row | statements | physical lines | GPU code | own compiler | regions (`rpp/e21_rpp.h`) |
|---|--:|--:|---|---|---|
| fkl (this program, a check) | 4 | 7 | no | no | the call 340-346 |
| fkl_half_pixel | 4 | 8 | no | no | the call 350-357 |
| **rpp** | **18** | 25 | no | no | the handle 367-368 (2); the two `RpptDesc` 371-372 (2); the parameter arrays filled 400-411 (8: output sizes, mirror, mean and stdDev folded from E4's constants, the channel order); the call 436-447 (6: the copy loop and its `hipMemcpy2DAsync`, the ROI loop and its assignment, the two RPP calls) |

fkl gives 4 statements here as in the CUDA program (`e21_cross_library.cu` 412-418).

Not counted for rpp:
- its device and pinned buffer allocations and frees;
- the frame's copy and upload;
- the FKLB error-check wrappers (their calls are counted);
- the lambda header and closing line (435, 448);
- `checkRppArrays` (412-432), the benchmark's check that RPP leaves its pinned arrays alone.

The alternatives (`alternatives.csv`, each counted by the script):

| change | statements |
|---|--:|
| (e) line 373 counted (`cropBytes`, the crop size that sizes the batch and the copy offsets) | 19 |
| (e) lines 393 and 395 counted (the ROI array's padding against RPP 3.2.0's unchecked ROI conversion: its size and zero fill) | 20 |
| (e) line 565 counted (`rppDestroy`) | 19 |
| (e) lines 602-603 counted (RPP's own stream; FKL's stream, 601, is not counted either) | 20 |
| (f) the parameter arrays' declarations and pinned allocations (383-389, 394, 396-399) | 30 |
| (e) and (f) together | 36 |

`python3 code-count/count_statements.py cee624921bec0a962ebd8b1e0002990407ec0906` and the same at `a1a81744a18e5c549429ab4be74916bed1783aaf` both exit 0. Their outputs (`output-*.txt`) match apart from the commit in their first line.

Mutation tests (copies of `counts.csv`), each exiting 1 with the difference named:
- rpp 19 in place of 18;
- rpp's physical lines 26 in place of 25;
- rpp's call region 436-446 in place of 436-447.

## Files

- **`window/`:** everything the window wrote except the rocprofv3 traces (342 MB) and the check pass's output dumps (578 MB). Both stay in the scratch folder `tmp/windows/e21rpp-a1a8174`; their sha256 are in `traces.sha256` there and in `analysis/check-pass-dumps.sha256` here.
  - `runs/<run>/`: the program's CSVs, the stdout and stderr, and for the rocprof runs `e21_rpp_rocprof_calls.csv` and `e21_rpp_rocprof_rows.csv`.
  - `window-console.txt`, `gpu_clocks.csv`, `environment-*.txt`, `binaries.sha256`, `frame.txt`.
- **`build/`:** the build of a1a8174 by `cross-library/e21_rpp_build.sh`. It holds the source state, options, configure and build logs, compile commands, link rule, and the code object and its notes.
- **`analysis/`:**
  - `summary.csv` and `summary.txt` and `provenance.txt` (`cross-library/e21_rpp_summary.py`; provenance problems: none; 33 CSVs name a1a8174 and FKL ad1dbbb);
  - `clocks.csv` (`e21_rpp_clocks.py`);
  - `pairs-split.csv` (`e21_rpp_pairs_split.py`);
  - `check-pass-dumps.sha256`.
- **`profiling/`:**
  - `profiling.csv`, `kernel-trace-profiled-calls.csv` and `counters-profiled-calls.csv` (`e21_rpp_profile.py`);
  - `commands.txt`, `agent_info.csv`, `pmc-trace.sha256`;
  - `code-objects/`, `counter-probes/`, `occupancy-model/`;
  - `achieved-occupancy/`: the achieved occupancy at STABLE_STD, with its own README.
- **`code-count/`:** `count_statements.py`, `counts.csv`, `alternatives.csv`, `output-cee6249.txt`, `output-a1a8174.txt`.
