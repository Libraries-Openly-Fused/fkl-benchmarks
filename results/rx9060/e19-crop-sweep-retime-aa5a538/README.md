# E19 crop sweep re-time on the RX 9060 at FKL aa5a538: the window (main 481a133)

This is the re-time of the E19 crop sweep after the pin move to FKL aa5a538 (#88).
- aa5a538 is LTS-C++17 with FKL #445 merged, which adds `fk::RoundCast`.
- In the fkl rows, the read chain is now: the grey, then `RoundCast<float, uchar>`, then `Cast<uchar, float>`.
  - `RoundCast<float, uchar>` rounds to nearest, ties to even, and adds no clamping of its own.
  - At 9139ee0 the chain used `SaturateCast<float, uchar>` in its place.

The new times are compared with three earlier timings of the same sweep:
- the 9139ee0 re-time (`../e19-crop-sweep-retime-9139ee0/`);
- the 304492a re-time's B (`../e19-crop-sweep-retime-304492a/`);
- the record (`../e19-crop-sweep/`, "old").

## Decisions

- Oscar's decision of 2026-12-01, in the coordinator session (fkl-bench-coordinator): "Ok, do not use saturatecast, use something that
  only rounds and casts, like the cuda intrinsics. If the operation does not exist in FKL, add it." This became FKL #445 and fkl-benchmarks #88.
- Oscar's rule of 2026-11-28, relayed by the coordinator session: "those branches should be merged to fkl-benchmark before running the
  benchmarks".
  - So the binary is built from fkl-benchmarks main, from a clean checkout.
  - Its build line carries the main commit and aa5a538, with no -dirty.
- The coordinator's brief E19-RETIME-AA5A538 of 2026-12-02:
  - the same protocol and program as the 9139ee0 re-time, so the four states compare;
  - a flag above 3 % where the row is GPU-bound and above 5 % where it is host-bound (the standing rule);
  - a dump check;
  - the summary as data, with no cause stated unless one is shown.
- The coordinator's GRANTED of 2026-12-02 for this window: the re-time, then the dump check, from one package.

## The scripts

- `window.sh` and `window-dumps.sh` are `../e19-crop-sweep-retime-9139ee0/`'s with only their comments changed.
  - `window.sh`: the sweeps are warmup, quiet-run1 to quiet-run3, then rocprofv3. Each sweep is 16 runs, N = 1, 10, ..., 150, ascending.
  - It has the same guards: the manifest; the binary's sha256; the FKL and main commit strings; no -dirty; a new output folder.
  - It stops if the machine is not idle before a run. It also stops if, during a run, the 100 ms sampler sees a CI job or another GPU process.
  - `window-dumps.sh`: the checks step with `E19_DUMP`, 16 runs. It writes the five tensors of every N outside the repository.
- `analysis/post_window.sh` is `../e19-crop-sweep-retime-9139ee0/analysis/post_window.sh` with two additions:
  - the 9139ee0 re-time as a fourth state;
  - the dumps and the differences file compared with the 9139ee0 and 304492a re-times' as well.
  It runs after the window, without the GPU:
  - the record's report and kernel scripts;
  - `analysis/retime_vs_records.py`, which compares the new times with:
    - the 9139ee0 re-time;
    - the 304492a re-time's B;
    - the record.

    For each it gives the change, whether it exceeds the larger of the two spreads, whether the two ranges of the three means overlap, and the flag (3 % GPU-bound, 5 % host-bound). It also gives rpp / fkl_batch for all four states.
  - the dumps against the record's (phase 1), the 9139ee0 re-time's and the 304492a re-time's B; `paper-data/e19_crop_sweep_differences.csv` against the two re-times'.

### Checked before the window (no GPU, #89)

- **Analysis self-test.** The analysis ran on the 9139ee0 re-time's own window, as if it were the new window:
  - every change against 9139ee0 was +0.00 %, and every field shared with the 9139ee0 record's `retime.csv` was equal (896 of 896);
  - its paper-data and `checks-identity.txt` were byte-identical to the 9139ee0 record's;
  - the dumps matched 80 of 80 files against phase 1, 9139ee0 and 304492a's B, and the differences file matched both re-times'.
- **Mock.** `window.sh` and `window-dumps.sh` ran against a stand-in binary, with rocminfo and rocprofv3 stubs:
  - window.sh: the 80 runs in order, with only `E19_CROPS` set, and only the last sweep under the profiler;
  - window-dumps.sh: the 16 dump runs, 80 tensors;
  - a failed run, and a dump run with four tensors, each stop their window there;
  - the guards refuse an existing output folder, a wrong sha256, a binary without the FKL string, a -dirty binary and an existing dump folder, and create nothing;
  - a listed GPU process blocks the first run.

## The build (`compile/`, compile only)

- **The source.** A clean checkout of main `481a133` (the merge of #89), with `external/fkl` at `aa5a538` and `external/FastRPP` at `efbf009`. `git status --porcelain` showed 0 lines (`compile/source-state.txt`).
  - Main moved after the build: to `f0a50dc` (#90), then `822e0d7` (#91).
  - `481a133..822e0d7` touches only `results/rtx4090/e19-crop-sweep-retime-aa5a538/`, 70 files of NVIDIA's E19 record.
  - `481a133` is on main's first-parent history, and `external/fkl` is still `aa5a538`. Everything the program uses is the same, so `481a133` remains the right checkout.
- **The binary.** Only `e19_crop_sweep_hip` and `e20_reductions_hip` were built, with 0 warnings and the same CMake options as the 9139ee0 windows' build (the diff in `compile/build-options.txt` is empty).
  - Both binaries carry `481a133` and `aa5a538`, with no `-dirty`.
  - The window's binary is `e19_crop_sweep_hip` (sha256 `5a3be9ca...`, `compile/package.txt`). `e20_reductions_hip` was built for the code checks only and was not timed.
- **Code checks** (`compile/code-checks/`):
  - The device code of both programs is identical to the #88 build (fkl-benchmarks 5af4228, the same FKL): E19 20 of 20 functions, E20 19 of 19.
  - E20 against the 2026-11-29 window binary (`../e20-reductions/`): device code 19 of 19 functions identical; host code (x86-64) 242 of 242 identical. **E20 is unchanged at this pin.**
  - E19 against the 2026-11-29 window binary: 3 functions are identical. The other 17 are the window's 17 with `SaturateCast<float, uchar>` renamed `RoundCast<float, uchar>` in their template arguments: the 16 fkl_batch kernels and fkl_loop's.
- **Before the window:** the guards passed (`GUARD_ONLY=1`, `compile/guard-only.txt`). A mock of the package's own `launch.sh`, with a stand-in binary:
  - ran the 80 timing runs, then the 16 dump runs;
  - and a failing timing run stopped it before the dump check.

## The window (`window/` and `dump-check/window/`)

- It ran on 2026-12-02 (+01:00), as one detached call of `compile/launch.sh`:
  - warmup 13:26:57–13:31:01;
  - quiet-run1 to 13:37:20;
  - quiet-run2 to 13:41:54;
  - quiet-run3 to 13:46:29;
  - rocprofv3 to 13:53:00.
- 80 of 80 runs exited 0 with "E19 checks passed", with no INCOMPLETE and no -nan.
- The 100 ms sampler (`window/gpu_clocks.csv`, 10,427 samples) saw no Runner.Worker and no other GPU process during any run.
- Before 37 of the 80 runs the machine waited for the load average to fall below 0.8: 15 to 105 s each (16 waited 15 s, 11 waited 30 s, 5 waited 45 s, 4 waited 60 s, 1 waited 105 s).
  Before the dump check's runs, 2 of 16 waited (15 and 60 s).
- The dump check ran from 13:53:00 to 13:54:30: 16 of 16 runs, 5 tensors each.

## Identity (`summary/checks-identity.txt`, `dump-check/`)

- The checks CSV of every run is identical to the record's quiet-run1 checks CSV at the same N: 80 of 80, and the dump check's 16 of 16.
- The dumps (`dump-check/dump-sha256.txt`, `dump-check/dump-identity.txt`) are equal line for line (sha256 and size), 80 of 80 files, to:
  - the record's (phase 1);
  - the 9139ee0 re-time's;
  - the 304492a re-time's B.
- The five files of every N are the first N planes of N = 150's: 16 of 16 (`dump-check/dump-prefix.txt`). `dump-check/between.csv` is equal to phase 1's.
- `paper-data/e19_crop_sweep_differences.csv` is byte-identical to the 9139ee0 re-time's and to the 304492a re-time's B.
- At N = 150 the five files are also byte-identical to those of two development runs (`dump-check/dev-dumps.txt`):
  - the RoundCast development run (E19-ROUNDCAST);
  - the E19-FIX-DIAG window (N and N′).

## Kernels and spin (`summary/kernels-retime.txt`, `summary/kernels-and-spin.tsv`)

- The expected kernels in 32 of 32 (N, row).
- The spin covers 100 of 100 iterations in 32 of 32.
- The kernels and the coverage are the same as in the 9139ee0 re-time, the 304492a re-time and the record, in 32 of 32.
- The smallest margin is 2598.2 µs (rpp, N = 110).

## The times (`summary/retime-report.md`, `summary/retime.csv`)

The tables give, in ms, the median of the three quiet runs' means, with its spread.
- The change columns are new vs 9139ee0, new vs 304492a and new vs old.
- **x**: the change is larger than the larger of the two spreads.
- **ov**: the two ranges of the three means (min to max) overlap.
- **FLAG**: the change is above 3 % where new is GPU-bound, or above 5 % where it is host-bound.
- **bound**: kernel_only within 3 % of whole_call is GPU-bound (the record's criterion).

### fkl_batch whole_call

| N | old | 304492a | 9139ee0 | new | new vs 9139ee0 | new vs 304492a | new vs old | bound |
|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 1 | 0.0137 (0.69 %) | 0.0138 (0.75 %) | 0.0140 (3.98 %) | 0.0137 (0.99 %) | -2.51 % | -0.77 % | +0.04 % ov | host |
| 10 | 0.0521 (3.47 %) | 0.0526 (11.27 %) | 0.0527 (16.64 %) | 0.0524 (5.17 %) | -0.48 % ov | -0.28 % ov | +0.52 % ov | GPU |
| 20 | 0.0808 (2.16 %) | 0.0786 (4.11 %) | 0.0888 (3.78 %) | 0.0806 (2.89 %) | -9.17 % x FLAG | +2.58 % ov | -0.24 % ov | host |
| 30 | 0.1116 (1.68 %) | 0.1095 (2.72 %) | 0.1235 (0.51 %) | 0.1107 (2.19 %) | -10.41 % x FLAG | +1.05 % ov | -0.81 % ov | host |
| 40 | 0.1448 (2.77 %) | 0.1439 (2.01 %) | 0.1603 (3.39 %) | 0.1435 (2.07 %) | -10.48 % x FLAG | -0.24 % ov | -0.88 % ov | host |
| 50 | 0.1786 (0.35 %) | 0.1785 (0.65 %) | 0.1956 (0.55 %) | 0.1761 (4.98 %) | -9.96 % x FLAG | -1.31 % ov | -1.40 % ov | host |
| 60 | 0.2123 (1.51 %) | 0.2118 (1.73 %) | 0.2341 (0.60 %) | 0.2132 (0.69 %) | -8.92 % x FLAG | +0.68 % ov | +0.44 % ov | host |
| 70 | 0.2541 (0.79 %) | 0.2535 (0.98 %) | 0.2763 (2.02 %) | 0.2523 (0.55 %) | -8.68 % x FLAG | -0.45 % ov | -0.69 % ov | host |
| 80 | 0.2924 (0.69 %) | 0.2906 (1.60 %) | 0.3211 (1.20 %) | 0.2916 (0.68 %) | -9.17 % x FLAG | +0.35 % ov | -0.25 % ov | host |
| 90 | 0.3256 (0.59 %) | 0.3233 (0.90 %) | 0.3607 (0.81 %) | 0.3249 (2.16 %) | -9.95 % x FLAG | +0.48 % ov | -0.22 % ov | host |
| 100 | 0.3615 (0.61 %) | 0.3595 (0.23 %) | 0.3940 (0.71 %) | 0.3592 (0.38 %) | -8.83 % x FLAG | -0.09 % ov | -0.64 % x ov | host |
| 110 | 0.3916 (0.65 %) | 0.3932 (1.17 %) | 0.4298 (0.84 %) | 0.3904 (0.70 %) | -9.17 % x FLAG | -0.72 % ov | -0.31 % ov | host |
| 120 | 0.4288 (0.36 %) | 0.4277 (0.78 %) | 0.4692 (0.99 %) | 0.4269 (0.52 %) | -9.02 % x FLAG | -0.19 % ov | -0.45 % | host |
| 130 | 0.4597 (0.44 %) | 0.4606 (0.36 %) | 0.5054 (0.86 %) | 0.4631 (0.98 %) | -8.37 % x FLAG | +0.53 % ov | +0.73 % | host |
| 140 | 0.4909 (0.89 %) | 0.4903 (1.86 %) | 0.5378 (0.74 %) | 0.4879 (0.11 %) | -9.29 % x FLAG | -0.50 % ov | -0.61 % | host |
| 150 | 0.5211 (0.62 %) | 0.5241 (0.69 %) | 0.5749 (0.69 %) | 0.5216 (0.93 %) | -9.28 % x FLAG | -0.48 % ov | +0.08 % ov | host |

### fkl_batch kernel_only

| N | old | 304492a | 9139ee0 | new | new vs 9139ee0 | new vs 304492a | new vs old | bound |
|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 1 | 0.0163 (0.49 %) | 0.0163 (0.51 %) | 0.0167 (0.27 %) | 0.0163 (0.23 %) | -2.49 % x | +0.04 % ov | +0.28 % ov | host |
| 10 | 0.0533 (4.43 %) | 0.0521 (8.66 %) | 0.0552 (24.01 %) | 0.0524 (9.08 %) | -5.00 % ov FLAG | +0.53 % ov | -1.71 % ov | GPU |
| 20 | 0.0715 (0.11 %) | 0.0715 (1.04 %) | 0.0783 (0.52 %) | 0.0715 (0.30 %) | -8.69 % x FLAG | -0.01 % ov | -0.08 % ov | host |
| 30 | 0.1018 (0.17 %) | 0.1019 (0.52 %) | 0.1124 (0.13 %) | 0.1007 (0.88 %) | -10.34 % x FLAG | -1.18 % x | -1.07 % x | host |
| 40 | 0.1314 (0.79 %) | 0.1317 (0.12 %) | 0.1456 (0.06 %) | 0.1314 (0.03 %) | -9.75 % x FLAG | -0.24 % x | +0.00 % ov | host |
| 50 | 0.1615 (0.15 %) | 0.1615 (0.68 %) | 0.1788 (0.03 %) | 0.1612 (0.07 %) | -9.85 % x FLAG | -0.19 % ov | -0.21 % x | host |
| 60 | 0.1952 (0.22 %) | 0.1937 (0.23 %) | 0.2155 (0.38 %) | 0.1949 (1.06 %) | -9.60 % x FLAG | +0.58 % ov | -0.20 % ov | host |
| 70 | 0.2330 (0.43 %) | 0.2333 (0.76 %) | 0.2564 (2.52 %) | 0.2330 (2.86 %) | -9.14 % x FLAG | -0.13 % ov | -0.00 % ov | host |
| 80 | 0.2697 (0.68 %) | 0.2699 (0.97 %) | 0.2951 (0.30 %) | 0.2698 (0.07 %) | -8.60 % x FLAG | -0.04 % ov | +0.00 % ov | host |
| 90 | 0.3019 (0.30 %) | 0.3015 (0.38 %) | 0.3296 (0.58 %) | 0.3015 (0.31 %) | -8.55 % x FLAG | -0.01 % ov | -0.15 % ov | host |
| 100 | 0.3319 (0.57 %) | 0.3322 (0.28 %) | 0.3637 (0.06 %) | 0.3308 (0.22 %) | -9.04 % x FLAG | -0.41 % x | -0.32 % ov | host |
| 110 | 0.3628 (0.09 %) | 0.3626 (0.21 %) | 0.3966 (0.06 %) | 0.3616 (0.24 %) | -8.83 % x FLAG | -0.28 % x ov | -0.34 % x | host |
| 120 | 0.3936 (0.13 %) | 0.3936 (0.14 %) | 0.4315 (0.23 %) | 0.3927 (0.11 %) | -9.00 % x FLAG | -0.24 % x | -0.25 % x | host |
| 130 | 0.4221 (0.23 %) | 0.4222 (0.15 %) | 0.4633 (0.10 %) | 0.4205 (0.56 %) | -9.23 % x FLAG | -0.39 % | -0.39 % | host |
| 140 | 0.4506 (0.09 %) | 0.4501 (1.31 %) | 0.4954 (0.31 %) | 0.4494 (0.48 %) | -9.29 % x FLAG | -0.17 % ov | -0.27 % ov | host |
| 150 | 0.4798 (0.29 %) | 0.4810 (3.07 %) | 0.5284 (0.57 %) | 0.4799 (0.17 %) | -9.18 % x FLAG | -0.23 % ov | +0.03 % ov | host |

### rpp

- Against 9139ee0: whole_call −2.89 to +2.32 % and kernel_only −2.59 to +2.48 %, with no flag.
- Against 304492a: −3.54 to +3.76 %. One flag: N = 30 whole_call, −3.54 % x, GPU-bound. At that N:
  - the same row is −2.89 % against 9139ee0 and −2.80 % against old;
  - kernel_only is −2.54 % against 304492a.
- Against old: −2.80 to +12.34 %. One flag: N = 1 whole_call, +12.34 %, host-bound. The ranges overlap there, and old's spread is 23.52 %.
- The other changes that exceed their spreads are small:
  - N = 40: −1.58 to −1.68 % against both re-times;
  - N = 80: +0.55 to +0.77 %;
  - N = 10 whole_call: +2.32 % against 9139ee0.

### Summary of the flags

Of 64 (N, row, interval), there are:
- 29 flags against 9139ee0;
- 1 against 304492a;
- 1 against old.

The details:
- **Against 9139ee0:** 28 of the 29 are fkl_batch at N ≥ 20, in both intervals.
  - whole_call is −8.37 to −10.48 %, and kernel_only −8.55 to −10.34 %.
  - All 28 exceed the spreads, and in none do the ranges overlap.
  - The 29th is fkl_batch kernel_only at N = 10: −5.00 %, GPU-bound. Its ranges overlap, and 9139ee0's spread there is 24.01 %.
- **Against 304492a and against old:** fkl_batch has no flag.
  - At N ≥ 20 it is −1.31 to +2.58 % against 304492a and −1.40 to +0.73 % against old.
  - The two flags are rpp's, listed above.
- **How much of 9139ee0's change is undone:** (9139ee0 − new) / (9139ee0 − 304492a) at N ≥ 20 is 80 to 114 % for whole_call and 95 to 112 % for kernel_only. The median is 102 % for both.

Under the standing rule (3 % GPU-bound, 5 % host-bound), two of the 9139ee0 record's own flags (it flagged above 3 % everywhere) would not be flags. Both are host-bound:
- 9139ee0's N = 1 rpp whole_call, +4.42 % against 304492a;
- 9139ee0's N = 10 fkl_batch kernel_only, +3.47 % against old.

rpp / fkl_batch, the median of the per-run ratios (old / 304492a / 9139ee0 / new; `summary/ratios-retime.csv`):
- whole_call:
  - N = 20: 1.64 / 1.65 / 1.50 / 1.63;
  - N = 50: 2.00 / 2.00 / 1.83 / 2.02;
  - N = 100: 2.10 / 2.11 / 1.93 / 2.11;
  - N = 150: 2.22 / 2.21 / 2.01 / 2.22.
- kernel_only:
  - N = 50: 2.18 / 2.17 / 1.97 / 2.18;
  - N = 150: 2.40 / 2.36 / 2.18 / 2.40.

`summary/retime-report.md` has every N.

## The GPU clock (`summary/report/clock.csv`, `summary/sclk-four-states.txt`)

The used runs of each state:

| state | sclk min / median of medians / max (MHz) | samples below 3100 MHz | lowest sclk at an interval boundary | boundaries below 3100 MHz | junction max |
|---|---|---|---|---|---|
| new | 3001 / 3456 / 3482 | 9 of 596 | 2938 (fkl_batch, N = 70) | 26 of 64 | 65 °C |
| 9139ee0 | 2903 / 3446.5 / 3485 | 7 of 588 | 2966 | 24 of 64 | 63 °C |
| 304492a B | 2974 / 3454.5 / 3480 | 11 of 690 | 2874 | 26 of 64 | 65 °C |
| old | 2997 / 3452 / 3482 | 10 of 692 | 2863 | 26 of 64 | 64 °C |

In the new window, every boundary below 3100 MHz is fkl_batch's, at N = 30 to 150.

## The code of the fkl_batch kernel (`resources/`, compile products only)

- `resources/e19-fkl-batch-resources.csv` and `.md`: `launchDPP_Kernel<MorphologyDPP, BatchRead<N>>` at every N.
  - They come from `../e19-crop-sweep-retime-304492a/step0/e19_resources.py`.
  - The rows are B (from the 304492a record), the 9139ee0 window's binary (recomputed; equal to its record) and this window's binary.
- **This window's fkl_batch kernel has 308 instructions at every N, as B.** The 9139ee0 window's has 357.
- VGPRs (10, 16 allocated), SGPRs (38), LDS (1232 B), scratch (0), the spills (0) and the kernarg size are the same in all three.
- `resources/fkl-batch-vs-B.tsv` (from `resources/fkl_batch_vs_B.py`) compares each kernel's instructions with B's.
  - B here is a code object of the #81 base build (522c5d4 with FKL 304492a). Its fkl_batch listings equal the 304492a record's B at 16 of 16 N.
  - At every N, and in fkl_loop's kernel (271 instructions in both), the kernel differs from B in exactly two instructions:
    - B: `v_cvt_i32_f32` + `v_cvt_f32_i32` (its grey was rounded through an int);
    - this window: `v_cvt_u32_f32` + `v_cvt_f32_ubyte0`.

These are facts about the code. They show no cause of the timing.

## Files

- `window/`: the window as it ran. 48 files are not committed: `rocprofv3/nNNN/calls.txt` and the gzipped kernel and HIP API traces,
  `rocprofv3/nNNN/trace/*.csv.gz`.
  - Their sha256 are in `window/not-committed.sha256`.
  - The sha256 of the uncompressed trace CSVs are in each `rocprofv3/nNNN/trace-csv-sha256.txt`.
  - The files stay in the package `tmp/windows/481a133/e19/window-run/` on the RX 9060 machine.
- `dump-check/window/`: the dump check as it ran. The 1.1 GB of dumps are not committed; their sha256 are in `dump-check/dump-sha256.txt`.
- `summary/`: the output of `retime_vs_records.py`, and in `summary/report/`, that of the record's `e19_crop_sweep_report.py`.
- `paper-data/`: the times, kernels and differences for the paper.
- `resources/`: the code of the fkl_batch kernel.
- `compile/`: the build, the package, and the code checks (`compile/code-checks/`).

`analysis/post_window.sh <package> <checkout of 481a133>` writes these outputs into `<package>/e19/analysis/`. In this folder they are
spread out like this:
- `retime*`, `ratios-retime.csv`, `checks-identity.txt`, `kernels-*` → `summary/`;
- `summary/` → `summary/report/`;
- `between.csv` and `dump-*` → `dump-check/`;
- `paper-data/` → `paper-data/`.
