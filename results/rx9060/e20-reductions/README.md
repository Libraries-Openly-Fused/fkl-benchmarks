# E20 reductions on the RX 9060: the official window (main 61f8978, FKL 9139ee0)

The program is `rpp/e20_reductions.h` (`e20_reductions_hip`). It crops N crops from one frame, resizes each to 224 x 224, and computes five
statistics of every crop (sum, minimum, maximum, mean and standard deviation per channel, with non_zero, sum_of_squares and variance). It
does this for the 16 N of the crop sweep, N = 1, 10, 20, ..., 150. There are two rows:
- `fkl`: FKL's ReduceDPP for GPU_AMD, one library call;
- `rpp`: RPP 3.2.0's public calls.

The program's header has the full description.

## Decisions

- Oscar's "Yes both" of 2026-11-27, in the coordinator session (fkl-bench-coordinator): the HIP ReduceDPP and the RPP row (task E20-RPP).
- Oscar's words of 2026-11-28, relayed by the coordinator session: "now, I want to include the ReduceDPP experiment and results", and
  "ok, those branches should be merged to fkl-benchmark before running the benchmarks". So the window builds from main.
- Oscar's "Yes" of 2026-11-29, in the coordinator session: the untimed warm-up runs after the checks of every N, right before that N's first
  timed interval.
- The coordinator session's decision of 2026-11-29: the warm-up is a 500 ms spin, the CUDA program's length (`E20_CLOCK_WARMUP_MS`, default
  500).
- The coordinator session's GRANTED of 2026-11-29 for this window. The window ran E20, the E19 re-time
  (`../e19-crop-sweep-retime-9139ee0/`) and the E19 dump check, back to back, from one package.

## The build (`compile/`, compile only)

- The source: a clean checkout of fkl-benchmarks main `61f8978` (the merge of #82). `external/fkl` is at FKL `9139ee0`, and
  `git status --porcelain` showed 0 lines (`compile/source-state.txt`).
- The build: the scratch script `tmp/windows/prepare.sh`, which is not in this repository.
  - The options are in `compile/build-options.txt`: Ninja, Release, amdclang++ (AMD clang 24.0.0git, ROCm 10.1), gfx1200, HIP and RPP on,
    CUDA off.
  - The build had 0 warnings (`compile/build.log`).
- Both binaries carry `61f8978` and `9139ee0` in their build line, with no `-dirty`. Their sha256 are in `compile/package.txt` and
  `compile/manifest.sha256`. `e20_reductions_hip` is `6e7e9c9e...`.
- The device code is identical to the build of #82's earlier head cd813df (19 of 19 functions). That build was itself identical to the
  build checked against the FKL test merge, whose tree is 9139ee0's.
- The guards of all three steps passed in GUARD_ONLY mode before the window (`compile/guard-only.txt`).
- `compile/launch.sh` is the window's one call, and `compile/launch-console.txt` is its output.

## The window (`window/`, from `window.sh`)

- It ran on 2026-11-29, from 10:16:36 to 10:22:20 (+01:00). The runs: unused, quiet-run1 to quiet-run3, and rocprofv3.
- Every run exited 0 with "checks passed", with no `# INCOMPLETE` and no `-nan`.
- The 100 ms sampler (`window/gpu_clocks.csv`) saw no Runner.Worker and no other GPU process during any run (`window/window-console.txt`).
- Each quiet run took 37 s; the rocprofv3 run took 43 s.
- `window/gpu_clocks.csv` during the quiet runs: sclk median 3447–3454 MHz; power median 51–52 W, max 105–106 W; junction max 60–66 °C.
- The times below are from quiet-run1 to quiet-run3. The rocprofv3 run's times are not used.

## The checks (`analysis/e20-report.txt`, section 3)

1536 of 1536 check lines are ok in the three quiet runs. The criteria, per row:
- `fkl`: maximum, minimum, non_zero, sum and sum_of_squares equal; mean, std_dev and variance within a relative difference of 1e-9.
- `rpp`: maximum, minimum and non_zero equal; mean, sum and sum_of_squares within 1e-6; std_dev and variance within 5e-5.

The GPU operations of one call, the same in every run:
- `fkl`: 1 library call and 1 kernel at every N.
- `rpp`: 9 + N library calls; N copies, 6 memsets and N + 12 kernels.

## Results (`analysis/e20-report.txt`, section 5)

The tables give the median of the three quiet runs' means in µs, with [min, max] and the spread, (max − min) / median.
- whole_call: HIP events around one call, 100 calls after one warm-up call.
- kernel_only: each call is enqueued behind a 5 ms spin.
- rpp / fkl is the ratio of the medians, with [min, max] of the three per-run ratios.

### whole_call

| N | fkl | rpp | rpp / fkl |
|--:|--:|--:|--:|
| 1 | 18.5 [18.5, 18.6] 0.8 % | 238.3 [237.0, 238.7] 0.7 % | 12.85 [12.81, 12.87] |
| 10 | 57.0 [56.6, 57.2] 1.1 % | 424.5 [424.2, 424.8] 0.1 % | 7.45 [7.42, 7.51] |
| 20 | 94.8 [92.8, 97.1] 4.5 % | 703.4 [701.9, 707.7] 0.8 % | 7.42 [7.29, 7.56] |
| 30 | 133.5 [131.2, 133.7] 1.9 % | 1000.3 [999.3, 1001.2] 0.2 % | 7.49 [7.48, 7.62] |
| 40 | 171.5 [171.0, 173.8] 1.6 % | 1337.0 [1335.8, 1337.6] 0.1 % | 7.80 [7.70, 7.82] |
| 50 | 211.4 [210.4, 214.0] 1.7 % | 1846.3 [1840.6, 1846.8] 0.3 % | 8.73 [8.60, 8.78] |
| 60 | 248.1 [246.8, 249.7] 1.2 % | 2493.0 [2492.9, 2493.0] 0.0 % | 10.05 [9.98, 10.10] |
| 70 | 287.5 [284.9, 289.1] 1.5 % | 2906.9 [2905.7, 2907.1] 0.0 % | 10.11 [10.06, 10.20] |
| 80 | 326.1 [325.1, 330.4] 1.6 % | 3282.5 [3281.8, 3283.5] 0.1 % | 10.07 [9.93, 10.10] |
| 90 | 363.5 [362.9, 364.3] 0.4 % | 3657.7 [3657.3, 3657.9] 0.0 % | 10.06 [10.04, 10.08] |
| 100 | 398.3 [398.3, 400.0] 0.4 % | 4037.1 [4035.3, 4037.1] 0.0 % | 10.13 [10.09, 10.13] |
| 110 | 436.6 [436.3, 437.8] 0.3 % | 4418.7 [4414.6, 4420.1] 0.1 % | 10.12 [10.08, 10.13] |
| 120 | 475.5 [473.3, 478.0] 1.0 % | 4794.4 [4794.2, 4797.9] 0.1 % | 10.08 [10.03, 10.14] |
| 130 | 511.0 [508.7, 513.5] 0.9 % | 5171.6 [5170.4, 5177.7] 0.1 % | 10.12 [10.07, 10.18] |
| 140 | 545.1 [543.8, 547.5] 0.7 % | 5547.2 [5545.8, 5549.3] 0.1 % | 10.18 [10.14, 10.20] |
| 150 | 581.9 [581.7, 583.7] 0.4 % | 5926.7 [5926.6, 5931.9] 0.1 % | 10.19 [10.15, 10.19] |

### kernel_only

| N | fkl | rpp | rpp / fkl, per run |
|--:|--:|--:|--:|
| 1 | 20.5 [20.5, 20.6] 0.4 % | 263.5 [261.7, 264.2] 0.9 % | [12.73, 12.89] |
| 10 | 58.9 [58.8, 58.9] 0.1 % | 417.8 [417.0, 419.7] 0.6 % | [7.09, 7.12] |
| 20 | 93.5 [92.8, 93.5] 0.7 % | 696.0 [694.1, 700.5] 0.9 % | [7.43, 7.55] |
| 30 | 128.7 [128.3, 128.9] 0.4 % | 998.8 [997.6, 1000.5] 0.3 % | [7.75, 7.78] |
| 40 | 165.9 [165.3, 166.0] 0.4 % | 1342.0 [1340.7, 1342.2] 0.1 % | [8.08, 8.12] |
| 50 | 203.3 [203.1, 203.6] 0.2 % | 1861.9 [1856.1, 1862.7] 0.4 % | [9.12, 9.17] |
| 60 | 240.1 [239.9, 240.3] 0.1 % | 2521.4 [2520.6, 2522.5] 0.1 % | [10.49, 10.51] |
| 70 | 276.1 [276.1, 276.6] 0.2 % | 2911.0 [2900.7, 2911.4] 0.4 % | [10.51, 10.55] |
| 80 | 311.7 [311.5, 311.9] 0.2 % | 3324.7 [3324.6, 3325.3] 0.0 % | [10.66, 10.67] |
| 90 | 347.4 [347.3, 348.1] 0.2 % | 3708.9 [3708.8, 3709.8] 0.0 % | [10.66, 10.68] |
| 100 | 383.0 [382.9, 383.2] 0.1 % | 4089.4 [4088.7, 4091.4] 0.1 % | [10.68, 10.68] |
| 110 | 418.8 [418.4, 419.6] 0.3 % | 4469.0 [4463.5, 4469.1] 0.1 % | [10.65, 10.68] |
| 120 | 454.7 [454.1, 455.9] 0.4 % | 4844.5 [4842.3, 4847.1] 0.1 % | [10.63, 10.66] |
| 130 | 489.7 [488.9, 490.9] 0.4 % | 5218.8 [5217.4, 5220.5] 0.1 % | [10.63, 10.68] |
| 140 | 525.3 [525.0, 525.6] 0.1 % | 5591.4 [5590.2, 5593.9] 0.1 % | [10.64, 10.65] |
| 150 | 561.1 [560.8, 561.6] 0.1 % | 5971.9 [5971.0, 5972.2] 0.0 % | [10.63, 10.65] |

### sclk (the timing CSVs' sclk_before_mhz and sclk_after_mhz)

- Before fkl's whole_call, quiet-run1/2/3: N = 1: 3368/3374/3364 MHz. N = 10 to 150: 3441–3457 MHz.
- Before rpp's whole_call: N = 1: 3404–3425 MHz. N ≥ 10: 3458–3483 MHz.
- The lowest reading around any interval is 3177 MHz, after fkl's whole_call at N = 50 in quiet-run1.

### rocprofv3 (section 7; informative, the tracer adds work)

- Traced against the quiet medians, the median over the 16 N:
  - fkl: ×1.025 kernel_only, ×1.023 whole_call;
  - rpp: ×1.166 kernel_only, ×1.135 whole_call.
- The spin coverage of the kernel_only ranges (the E18 record's `rocprof_calls.py --spin`):
  - fkl: the spin covers 100 of 100 iterations at all 16 N.
  - rpp: it covers 0 of 100 at all 16 N. The program's header documents this: rpp's first RPP call synchronises its stream, so the host
    waits for the spin inside the call and enqueues the rest of the call after it. rpp's kernel_only interval therefore holds that host work.
- The kernels of every call are the same in every call of a range.

## The warm-up and what it leaves on rpp (development runs, not results; `dev-warmup/`)

These are development runs of 2026-11-29, made under the coordinator's standing development grant. Every variant ran interleaved with P.
- P: the provisional build of 2026-11-27 (fkl-benchmarks 6316ad8 with a dirty tree, FKL cbcdb89). It warms up once per process. Its rpp
  code is the same as this window's.
  - P1–P9 ran interleaved with V500 and Z, with a 50 ms sysfs sampler.
  - PW1–PW3 ran interleaved with W, without the sampler.
- V500 (V1–V3): 8823280's build with `E20_CLOCK_WARMUP_MS=500`, with the sampler. Its device code is identical to the window's build.
- Z (Z1–Z3): the same build with `E20_CLOCK_WARMUP_MS=0`, with the sampler.
- W (W-R1 to W-R3, W-N4, W-N5): the 2000 ms runs (5b03d33's build, the same files as 8823280), without the sampler.

`dev-warmup/tables.txt` has per N: the medians, the spreads (max/min − 1) and the changes.

- With the warm-up once per process (P), fkl's first interval at every N ≥ 10 started at sclk 1.4–2.4 GHz. rpp's started at about 3.45 GHz.
- With 2000 ms at every N (W), fkl's sclk was about 3.45 GHz. rpp was slower than in PW at N ≥ 10: whole_call +1.3 to +5.5 %, kernel_only
  +0.3 to +6.1 %.
- With 500 ms (V500, the default of this window) against P:
  - rpp whole_call is within the run-to-run spread at N = 10–100, and +0.20 to +0.55 % at N ≥ 110;
  - rpp kernel_only is +0.24 to +1.97 %;
  - fkl's sclk before whole_call is at least 3440 MHz at N ≥ 10.
- Z against P: rpp is within ±0.26 % at every N ≥ 10. So the builds are equivalent for rpp, and the difference comes from the warm-up
  itself. A local, uncommitted build with a 500 ms memory-streaming warm-up gave the same rpp difference.
- The difference that remains with 500 ms is in FKL's favour: rpp is slower, so rpp / fkl is higher. Its cause is not determined.
  rocprofv3 dev runs put most of the extra time between rpp's GPU operations and in its short operations. sclk, the sampled memory clock and
  the host CPU's frequency do not explain it.
- This window against V500's medians:
  - rpp whole_call: −0.49 to +0.38 % at N ≥ 10 (median +0.01 %); rpp kernel_only: −1.10 to +1.16 % (median +0.02 %).
  - fkl kernel_only: −0.27 to +0.09 %. fkl whole_call: −4.58 to +0.60 % (median −0.52 %).
- At N = 1 the dev runs with the sampler gave rpp 259 µs in P, against 244 µs without it, so N = 1 was not used in the warm-up decision.

## Files

- `window.sh`: the window script. `analysis/e20_report.py`: the report.
- `window/`: the window as it ran, without three large files. Their sha256 are in `window/not-committed.sha256`; the files stay in the
  package `tmp/windows/61f8978/e20/window-run/` on the RX 9060 machine:
  - `rocprofv3/trace/e20_kernel_trace.csv`, 145 MB;
  - `rocprofv3/trace/e20_hip_api_trace.csv`, 63 MB;
  - `rocprof-calls.txt`, 23 MB.
- `analysis/e20-report.txt`: the report, made with this command:

  ```
  e20_report.py <package>/e20/window-run --rocprof-calls results/rx9060/e18-box-phase1/rocprofv3/rocprof_calls.py --out e20-report.txt
  ```

  Section 7 lists the kernel sequence of every range, and 64 of those lines are cut at 1000 characters. The full report (23 MB) has the
  sha256 in `analysis/e20-report-full.sha256`.
- `compile/`: the build and the package.
- `dev-warmup/`: the timing CSVs of the development runs above, and their tables.
