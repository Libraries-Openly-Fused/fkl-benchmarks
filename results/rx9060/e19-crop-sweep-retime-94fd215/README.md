# E19 crop sweep re-time on the RX 9060 at FKL 94fd215: the window (main 8baf54a)

This is the re-time of the E19 crop sweep after the pin move to FKL 94fd215 (#97).
- 94fd215 is LTS-C++17 with FKL #446 merged (`StencilDPP`, one window DPP whose operations are IOps, replacing `LinearFilterDPP` and
  `MorphologyDPP`). Its tree equals that of #446's head, e963d96.
- In the fkl rows the 3 x 3 box is now a `StencilDPP` (rpp/e19_crop_sweep.h):
  - fkl_batch: at aa5a538 a `MorphologyDPP` box blur (`fk::boxBlurReducers<float, 1>`); now a `StencilDPP` with `fk::boxBlurPasses<float, 1>`.
    This is the only code change of fkl_batch;
  - fkl_loop: at aa5a538 a `LinearFilterDPP`; now a `StencilDPP` with `StencilWeights::READ`.

  The rest of the chain (the crop, the grey, `RoundCast<float, uchar>`, the normalisation) is unchanged, and so is rpp.

The new times are compared with three earlier timings of the same sweep:
- the aa5a538 re-time (`../e19-crop-sweep-retime-aa5a538/`, #92);
- the 304492a re-time's B (`../e19-crop-sweep-retime-304492a/`);
- the record (`../e19-crop-sweep/`, "old").

## Decisions

- Oscar merged FKL #446 on 2026-12-06 (18:14:37Z, merge commit 94fd215); fkl-benchmarks #97 moved the pin to it (merge 9ca4d50).
- Oscar's rule of 2026-11-28, relayed by the coordinator session: "those branches should be merged to fkl-benchmark before running the
  benchmarks".
  - So the binary is built from fkl-benchmarks main, from a clean checkout.
  - Its build line carries the main commit and 94fd215, with no -dirty.
- The coordinator's brief of 2026-12-06 (PIN-446 + E19-RETIME-94FD215), in the coordinator session (fkl-bench-coordinator):
  - the official E19 re-time from main, exactly as the aa5a538 re-time (#89 scripts, its window, #92 record), at the new pin;
  - a flag above 3 % where the row is GPU-bound and above 5 % where it is host-bound (the standing rule);
  - a dump check;
  - the summary as data, with no cause stated.
- The coordinator's GRANTED of 2026-12-06 for this window: the re-time, then the dump check, from one package.

## The scripts

- `window.sh` and `window-dumps.sh` are `../e19-crop-sweep-retime-aa5a538/`'s with only their comments changed (the window name comes from
  the FKL commit).
  - `window.sh`: the sweeps are warmup, quiet-run1 to quiet-run3, then rocprofv3. Each sweep is 16 runs, N = 1, 10, ..., 150, ascending.
  - It has the same guards: the manifest; the binary's sha256; the FKL and main commit strings; no -dirty; a new output folder.
  - It stops if the machine is not idle before a run. It also stops if, during a run, the 100 ms sampler sees a CI job or another GPU process.
  - `window-dumps.sh`: the checks step with `E19_DUMP`, 16 runs. It writes the five tensors of every N outside the repository.
- `analysis/post_window.sh` and `analysis/retime_vs_records.py` are `../e19-crop-sweep-retime-aa5a538/analysis/`'s with the aa5a538
  re-time in place of the 9139ee0 re-time (only names changed). They run after the window, without the GPU:
  - the record's report and kernel scripts;
  - `analysis/retime_vs_records.py`, which compares the new times with:
    - the aa5a538 re-time (#92);
    - the 304492a re-time's B;
    - the record.

    For each it gives the change, whether it exceeds the larger of the two spreads, whether the two ranges of the three means overlap, and the flag (3 % GPU-bound, 5 % host-bound). It also gives rpp / fkl_batch for all four states.
  - the dumps against the record's (phase 1), the aa5a538 re-time's and the 304492a re-time's B; `paper-data/e19_crop_sweep_differences.csv` against the two re-times'.

### Checked before the window (no GPU, #99)

- **Analysis self-test.** The analysis ran on the aa5a538 re-time's own window, as if it were the new window:
  - every change against aa5a538 was +0.00 % (no flag), and every field shared with the aa5a538 record's `retime.csv` was equal (1216 of 1216);
  - its paper-data, `checks-identity.txt` and `kernels-and-spin.tsv` were byte-identical to the aa5a538 record's;
  - the dumps matched 80 of 80 files against phase 1, aa5a538 and 304492a's B, and the differences file matched both re-times'.
- **Mock.** `window.sh` and `window-dumps.sh` ran against a stand-in binary, with rocminfo and rocprofv3 stubs:
  - window.sh: the 80 runs in order, with only `E19_CROPS` set, and only the last sweep under the profiler;
  - window-dumps.sh: the 16 dump runs, 80 tensors;
  - a failed run, and a dump run with four tensors, each stop their window there;
  - the guards refuse an existing output folder, a wrong sha256, a binary without the FKL string, a -dirty binary and an existing dump folder, and create nothing;
  - a listed GPU process blocks the first run.


## The build (`compile/`, compile only)

- **The source.** A clean checkout of main `8baf54a` (the merge of #99), with `external/fkl` at `94fd215` and `external/FastRPP` at `efbf009`. `git status --porcelain` showed 0 lines (`compile/source-state.txt`).
  - Main moved after the build, to `1bda381` (#100). `8baf54a..1bda381` touches only `results/rtx4090/e19-crop-sweep-retime-94fd215/` (10 files of NVIDIA's E19 scripts), and `external/fkl` is still `94fd215`. Everything the program uses is the same, so `8baf54a` remains the right checkout.
- **The binary.** Only `e19_crop_sweep_hip` and `e20_reductions_hip` were built, with 0 warnings.
  - The CMake options are those of the aa5a538 window's build (#92) with one more cache line, `FKLB_BUILD_CROSS_LIBRARY:BOOL=ON` (`compile/build-options.txt`). That option was added to main after #92's build (a1a4d62, E21) and builds only CUDA targets.
  - Both binaries carry `8baf54a` and `94fd215`, with no `-dirty`.
  - The window's binary is `e19_crop_sweep_hip` (sha256 `3d88bd2e...`, `compile/package.txt`). `e20_reductions_hip` was built for the code checks only and was not timed.
- **Code checks** (`compile/code-checks/`):
  - E19 against the STENCIL-PRETIME window's B build (fkl-benchmarks #97 head 9c23d0d with FKL e963d96, the same FKL tree and the same sources): device code 20 of 20 functions identical (`devcode-pretimeB-table/`).
  - E20 against the 2026-11-29 window binary (`../e20-reductions/`): device code 19 of 19 functions identical (`devcode-window-table/`); host code (x86-64) 242 of 242 identical (`host-e20-vs-window-summary.txt`). **E20 is unchanged at this pin, so the E20 package stays valid at 94fd215.**
- **Before the window:** the guards passed (`GUARD_ONLY=1`, `compile/guard-only.txt`). A mock of the package's own `launch.sh`, with a stand-in binary:
  - ran the 80 timing runs, then the 16 dump runs;
  - and a failing timing run stopped it before the dump check.

## The window (`window/` and `dump-check/window/`)

- It ran on 2026-12-06 (+01:00), as one call of `compile/launch.sh`:
  - warmup 19:27:07–19:29:56;
  - quiet-run1 to 19:33:15;
  - quiet-run2 to 19:37:34;
  - quiet-run3 to 19:42:08;
  - rocprofv3 to 19:47:24.
- 80 of 80 runs exited 0 with "E19 checks passed", with no INCOMPLETE and no -nan.
- The 100 ms sampler (`window/gpu_clocks.csv`, 8,097 samples) saw no Runner.Worker and no other GPU process during any run.
- Before 33 of the 80 runs the machine waited for the load average to fall below 0.8: 15 to 60 s each (21 waited 15 s, 6 waited 30 s, 4 waited 45 s, 2 waited 60 s).
  Before the dump check's runs, 3 of 16 waited 15 s.
- The dump check ran from 19:47:24 to 19:48:25: 16 of 16 runs, 5 tensors each.

## Identity (`summary/checks-identity.txt`, `dump-check/`)

- The checks CSV of every run is identical to the record's quiet-run1 checks CSV at the same N: 80 of 80, and the dump check's 16 of 16.
- The dumps (`dump-check/dump-sha256.txt`, `dump-check/dump-identity.txt`) are equal line for line (sha256 and size), 80 of 80 files, to:
  - the record's (phase 1);
  - the aa5a538 re-time's;
  - the 304492a re-time's B.
- The five files of every N are the first N planes of N = 150's: 16 of 16 (`dump-check/dump-prefix.txt`). `dump-check/between.csv` is equal to phase 1's.
- `paper-data/e19_crop_sweep_differences.csv` is byte-identical to the aa5a538 re-time's and to the 304492a re-time's B.
- At every N the five files are also byte-identical to those of both builds of the STENCIL-PRETIME window (A: main 1b04233 with FKL aa5a538; B: #97 9c23d0d with FKL e963d96), 80 of 80 each (`dump-check/dev-dumps.txt`).

## Kernels and spin (`summary/kernels-retime.txt`, `summary/kernels-and-spin.tsv`)

- The expected kernels in 32 of 32 (N, row).
- The spin covers 100 of 100 iterations in 32 of 32.
- The kernels and the coverage are the same as in the aa5a538 re-time, the 304492a re-time and the record, in 32 of 32.
- The smallest margin is 2606.1 µs (rpp, N = 120).

## The times (`summary/retime-report.md`, `summary/retime.csv`)

The tables give, in ms, the median of the three quiet runs' means, with its spread.
- The change columns are new vs aa5a538, new vs 304492a and new vs old.
- **x**: the change is larger than the larger of the two spreads.
- **ov**: the two ranges of the three means (min to max) overlap.
- **FLAG**: the change is above 3 % where new is GPU-bound, or above 5 % where it is host-bound.
- **bound**: kernel_only within 3 % of whole_call is GPU-bound (the record's criterion).

In short, against aa5a538:
- fkl_batch whole_call: −2.61 to −6.06 % at every N. The change exceeds the spreads at 14 of 16 N (not at N = 10 and 50), and the ranges do not overlap at 15 of 16 N (they overlap at N = 10). Flags at N = 20 (−5.59 %) and N = 130 (−6.06 %), host-bound.
- fkl_batch kernel_only: −2.21 to −3.90 % at N ≥ 20, exceeding the spreads with no overlap at all 14; −0.10 % at N = 1 and +0.43 % at N = 10, with overlap. No flag (host-bound, 5 %).
- rpp, whose code is unchanged:
  - whole_call: −2.27 to +3.08 %, and −0.23 to +0.11 % at N ≥ 60. It exceeds the spreads at N = 30 and 40, and the ranges do not overlap at N = 30, 40, 80, 100, 110 and 130. One flag: N = 30, +3.08 %, GPU-bound.
  - kernel_only: −4.58 to +2.66 %, and −0.27 to +0.08 % at N ≥ 60. It exceeds the spreads at N = 40, and the ranges do not overlap at N = 1, 30, 40, 50 and 80. No flag.

### fkl_batch whole_call

| N | old | 304492a | aa5a538 | new | new vs aa5a538 | new vs 304492a | new vs old | bound |
|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 1 | 0.0137 (0.69 %) | 0.0138 (0.75 %) | 0.0137 (0.99 %) | 0.0133 (1.21 %) | -2.61 % x | -3.36 % x | -2.58 % x | host |
| 10 | 0.0521 (3.47 %) | 0.0526 (11.27 %) | 0.0524 (5.17 %) | 0.0503 (22.80 %) | -4.06 % ov | -4.33 % ov | -3.56 % ov | host |
| 20 | 0.0808 (2.16 %) | 0.0786 (4.11 %) | 0.0806 (2.89 %) | 0.0761 (2.67 %) | -5.59 % x FLAG | -3.15 % ov | -5.82 % x FLAG | host |
| 30 | 0.1116 (1.68 %) | 0.1095 (2.72 %) | 0.1107 (2.19 %) | 0.1075 (1.49 %) | -2.82 % x | -1.80 % | -3.61 % x | host |
| 40 | 0.1448 (2.77 %) | 0.1439 (2.01 %) | 0.1435 (2.07 %) | 0.1383 (1.14 %) | -3.61 % x | -3.84 % x | -4.46 % x | host |
| 50 | 0.1786 (0.35 %) | 0.1785 (0.65 %) | 0.1761 (4.98 %) | 0.1685 (1.35 %) | -4.36 % | -5.62 % x FLAG | -5.70 % x FLAG | host |
| 60 | 0.2123 (1.51 %) | 0.2118 (1.73 %) | 0.2132 (0.69 %) | 0.2043 (1.30 %) | -4.18 % x | -3.53 % x | -3.76 % x | host |
| 70 | 0.2541 (0.79 %) | 0.2535 (0.98 %) | 0.2523 (0.55 %) | 0.2413 (0.90 %) | -4.38 % x | -4.81 % x | -5.03 % x FLAG | host |
| 80 | 0.2924 (0.69 %) | 0.2906 (1.60 %) | 0.2916 (0.68 %) | 0.2811 (0.66 %) | -3.60 % x | -3.26 % x | -3.84 % x | host |
| 90 | 0.3256 (0.59 %) | 0.3233 (0.90 %) | 0.3249 (2.16 %) | 0.3137 (1.27 %) | -3.42 % x | -2.95 % x | -3.64 % x | host |
| 100 | 0.3615 (0.61 %) | 0.3595 (0.23 %) | 0.3592 (0.38 %) | 0.3456 (1.71 %) | -3.77 % x | -3.86 % x | -4.39 % x | host |
| 110 | 0.3916 (0.65 %) | 0.3932 (1.17 %) | 0.3904 (0.70 %) | 0.3760 (1.41 %) | -3.68 % x | -4.37 % x | -3.97 % x | host |
| 120 | 0.4288 (0.36 %) | 0.4277 (0.78 %) | 0.4269 (0.52 %) | 0.4072 (0.78 %) | -4.61 % x | -4.79 % x | -5.04 % x FLAG | host |
| 130 | 0.4597 (0.44 %) | 0.4606 (0.36 %) | 0.4631 (0.98 %) | 0.4350 (1.38 %) | -6.06 % x FLAG | -5.56 % x FLAG | -5.38 % x FLAG | host |
| 140 | 0.4909 (0.89 %) | 0.4903 (1.86 %) | 0.4879 (0.11 %) | 0.4701 (0.62 %) | -3.63 % x | -4.11 % x | -4.22 % x | host |
| 150 | 0.5211 (0.62 %) | 0.5241 (0.69 %) | 0.5216 (0.93 %) | 0.5007 (1.41 %) | -4.00 % x | -4.46 % x | -3.92 % x | host |

### fkl_batch kernel_only

| N | old | 304492a | aa5a538 | new | new vs aa5a538 | new vs 304492a | new vs old | bound |
|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 1 | 0.0163 (0.49 %) | 0.0163 (0.51 %) | 0.0163 (0.23 %) | 0.0163 (0.13 %) | -0.10 % ov | -0.06 % ov | +0.18 % ov | host |
| 10 | 0.0533 (4.43 %) | 0.0521 (8.66 %) | 0.0524 (9.08 %) | 0.0526 (30.75 %) | +0.43 % ov | +0.96 % ov | -1.28 % ov | host |
| 20 | 0.0715 (0.11 %) | 0.0715 (1.04 %) | 0.0715 (0.30 %) | 0.0687 (1.43 %) | -3.90 % x | -3.91 % x | -3.98 % x | host |
| 30 | 0.1018 (0.17 %) | 0.1019 (0.52 %) | 0.1007 (0.88 %) | 0.0985 (0.07 %) | -2.21 % x | -3.37 % x | -3.26 % x | host |
| 40 | 0.1314 (0.79 %) | 0.1317 (0.12 %) | 0.1314 (0.03 %) | 0.1268 (0.15 %) | -3.51 % x | -3.74 % x | -3.50 % x | host |
| 50 | 0.1615 (0.15 %) | 0.1615 (0.68 %) | 0.1612 (0.07 %) | 0.1553 (0.48 %) | -3.62 % x | -3.80 % x | -3.83 % x | host |
| 60 | 0.1952 (0.22 %) | 0.1937 (0.23 %) | 0.1949 (1.06 %) | 0.1894 (0.64 %) | -2.79 % x | -2.23 % x | -2.99 % x | host |
| 70 | 0.2330 (0.43 %) | 0.2333 (0.76 %) | 0.2330 (2.86 %) | 0.2248 (0.76 %) | -3.51 % x | -3.63 % x | -3.51 % x | host |
| 80 | 0.2697 (0.68 %) | 0.2699 (0.97 %) | 0.2698 (0.07 %) | 0.2617 (0.59 %) | -2.99 % x | -3.03 % x | -2.99 % x | host |
| 90 | 0.3019 (0.30 %) | 0.3015 (0.38 %) | 0.3015 (0.31 %) | 0.2923 (0.29 %) | -3.03 % x | -3.04 % x | -3.17 % x | host |
| 100 | 0.3319 (0.57 %) | 0.3322 (0.28 %) | 0.3308 (0.22 %) | 0.3216 (0.09 %) | -2.81 % x | -3.21 % x | -3.12 % x | host |
| 110 | 0.3628 (0.09 %) | 0.3626 (0.21 %) | 0.3616 (0.24 %) | 0.3506 (0.05 %) | -3.05 % x | -3.32 % x | -3.38 % x | host |
| 120 | 0.3936 (0.13 %) | 0.3936 (0.14 %) | 0.3927 (0.11 %) | 0.3803 (0.27 %) | -3.15 % x | -3.38 % x | -3.39 % x | host |
| 130 | 0.4221 (0.23 %) | 0.4222 (0.15 %) | 0.4205 (0.56 %) | 0.4074 (0.19 %) | -3.12 % x | -3.50 % x | -3.49 % x | host |
| 140 | 0.4506 (0.09 %) | 0.4501 (1.31 %) | 0.4494 (0.48 %) | 0.4342 (0.06 %) | -3.38 % x | -3.55 % x | -3.64 % x | host |
| 150 | 0.4798 (0.29 %) | 0.4810 (3.07 %) | 0.4799 (0.17 %) | 0.4633 (0.35 %) | -3.46 % x | -3.68 % x | -3.43 % x | host |

### rpp whole_call

| N | old | 304492a | aa5a538 | new | new vs aa5a538 | new vs 304492a | new vs old | bound |
|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 1 | 0.0231 (23.52 %) | 0.0251 (8.95 %) | 0.0260 (5.17 %) | 0.0265 (17.87 %) | +1.77 % ov | +5.60 % ov FLAG | +14.33 % ov FLAG | host |
| 10 | 0.0838 (4.91 %) | 0.0816 (4.74 %) | 0.0836 (2.14 %) | 0.0836 (14.79 %) | -0.10 % ov | +2.39 % ov | -0.30 % ov | host |
| 20 | 0.1323 (0.61 %) | 0.1324 (3.08 %) | 0.1322 (1.52 %) | 0.1292 (2.66 %) | -2.27 % ov | -2.44 % ov | -2.37 % ov | GPU |
| 30 | 0.1850 (2.73 %) | 0.1864 (2.71 %) | 0.1798 (3.05 %) | 0.1853 (0.29 %) | +3.08 % x FLAG | -0.57 % ov | +0.19 % | GPU |
| 40 | 0.2639 (2.33 %) | 0.2631 (0.44 %) | 0.2587 (0.17 %) | 0.2620 (0.38 %) | +1.31 % x | -0.39 % ov | -0.71 % ov | GPU |
| 50 | 0.3565 (0.74 %) | 0.3558 (2.96 %) | 0.3560 (0.89 %) | 0.3581 (0.48 %) | +0.60 % ov | +0.67 % ov | +0.44 % | GPU |
| 60 | 0.4264 (0.63 %) | 0.4269 (0.22 %) | 0.4263 (0.39 %) | 0.4267 (0.10 %) | +0.10 % ov | -0.06 % ov | +0.06 % ov | GPU |
| 70 | 0.4994 (0.46 %) | 0.4982 (0.48 %) | 0.4976 (1.20 %) | 0.4966 (0.32 %) | -0.21 % ov | -0.31 % ov | -0.55 % x ov | GPU |
| 80 | 0.5770 (1.86 %) | 0.5774 (0.14 %) | 0.5806 (0.20 %) | 0.5796 (0.09 %) | -0.17 % | +0.38 % x | +0.45 % | GPU |
| 90 | 0.6731 (0.16 %) | 0.6739 (0.35 %) | 0.6744 (0.32 %) | 0.6729 (0.47 %) | -0.23 % ov | -0.15 % ov | -0.04 % ov | GPU |
| 100 | 0.7587 (1.67 %) | 0.7596 (0.21 %) | 0.7575 (0.18 %) | 0.7581 (0.06 %) | +0.09 % | -0.19 % | -0.07 % ov | GPU |
| 110 | 0.8462 (0.06 %) | 0.8466 (0.22 %) | 0.8455 (0.11 %) | 0.8459 (0.11 %) | +0.06 % | -0.08 % ov | -0.04 % ov | GPU |
| 120 | 0.9357 (0.16 %) | 0.9359 (0.05 %) | 0.9345 (0.12 %) | 0.9348 (0.06 %) | +0.03 % ov | -0.13 % x | -0.09 % ov | GPU |
| 130 | 1.0123 (0.11 %) | 1.0119 (0.08 %) | 1.0102 (1.69 %) | 1.0106 (0.12 %) | +0.04 % | -0.13 % x ov | -0.17 % x ov | GPU |
| 140 | 1.0879 (0.14 %) | 1.0873 (0.78 %) | 1.0850 (1.89 %) | 1.0863 (0.21 %) | +0.11 % ov | -0.10 % ov | -0.15 % ov | GPU |
| 150 | 1.1583 (0.06 %) | 1.1593 (2.98 %) | 1.1576 (0.09 %) | 1.1582 (0.11 %) | +0.05 % ov | -0.10 % ov | -0.01 % ov | GPU |

### rpp kernel_only

| N | old | 304492a | aa5a538 | new | new vs aa5a538 | new vs 304492a | new vs old | bound |
|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 1 | 0.0278 (0.08 %) | 0.0279 (0.67 %) | 0.0278 (0.39 %) | 0.0279 (2.75 %) | +0.44 % | +0.09 % ov | +0.36 % | host |
| 10 | 0.0783 (8.57 %) | 0.0774 (4.70 %) | 0.0792 (7.05 %) | 0.0755 (9.75 %) | -4.58 % ov | -2.42 % ov | -3.56 % ov | host |
| 20 | 0.1351 (0.09 %) | 0.1349 (6.31 %) | 0.1349 (0.18 %) | 0.1308 (4.09 %) | -2.99 % ov | -2.97 % ov | -3.13 % ov FLAG | GPU |
| 30 | 0.1858 (2.87 %) | 0.1858 (5.37 %) | 0.1811 (2.86 %) | 0.1859 (0.27 %) | +2.66 % | +0.06 % ov | +0.10 % ov | GPU |
| 40 | 0.2580 (2.47 %) | 0.2577 (0.06 %) | 0.2536 (0.22 %) | 0.2576 (0.14 %) | +1.58 % x | -0.03 % ov | -0.14 % ov | GPU |
| 50 | 0.3531 (0.95 %) | 0.3502 (3.16 %) | 0.3510 (0.69 %) | 0.3533 (2.89 %) | +0.65 % | +0.89 % ov | +0.07 % | GPU |
| 60 | 0.4209 (0.03 %) | 0.4211 (0.10 %) | 0.4207 (0.34 %) | 0.4210 (0.07 %) | +0.07 % ov | -0.03 % ov | +0.02 % | GPU |
| 70 | 0.4952 (0.39 %) | 0.4946 (0.56 %) | 0.4941 (0.21 %) | 0.4938 (0.07 %) | -0.05 % ov | -0.16 % ov | -0.27 % | GPU |
| 80 | 0.5731 (0.91 %) | 0.5732 (0.09 %) | 0.5771 (0.18 %) | 0.5756 (0.48 %) | -0.27 % | +0.41 % ov | +0.43 % ov | GPU |
| 90 | 0.6674 (0.14 %) | 0.6672 (0.24 %) | 0.6679 (0.28 %) | 0.6667 (0.27 %) | -0.18 % ov | -0.08 % ov | -0.10 % ov | GPU |
| 100 | 0.7502 (0.60 %) | 0.7510 (0.10 %) | 0.7493 (0.14 %) | 0.7500 (0.04 %) | +0.08 % ov | -0.14 % x | -0.04 % ov | GPU |
| 110 | 0.8384 (0.15 %) | 0.8390 (0.11 %) | 0.8379 (0.14 %) | 0.8378 (0.09 %) | -0.01 % ov | -0.14 % x | -0.07 % | GPU |
| 120 | 0.9283 (0.01 %) | 0.9287 (0.12 %) | 0.9271 (0.20 %) | 0.9275 (0.09 %) | +0.04 % ov | -0.13 % x | -0.09 % | GPU |
| 130 | 1.0055 (0.04 %) | 1.0058 (0.04 %) | 1.0040 (0.45 %) | 1.0048 (0.12 %) | +0.08 % ov | -0.10 % | -0.08 % | GPU |
| 140 | 1.0816 (0.11 %) | 1.0812 (3.54 %) | 1.0800 (1.76 %) | 1.0807 (0.13 %) | +0.07 % ov | -0.04 % ov | -0.08 % ov | GPU |
| 150 | 1.1530 (0.06 %) | 1.1539 (2.58 %) | 1.1521 (0.05 %) | 1.1521 (1.54 %) | -0.00 % ov | -0.15 % ov | -0.07 % ov | GPU |

### Flags

Of 64 (N, row, interval): 3 against aa5a538, 3 against 304492a, 7 against old.

- **Against aa5a538:**
  - N = 20 fkl_batch whole_call (host-bound, threshold 5 %): 0.0806 (2.89 %) → 0.0761 (2.67 %), -5.59 %, exceeds the spreads: yes, ranges overlap: no
  - N = 30 rpp whole_call (GPU-bound, threshold 3 %): 0.1798 (3.05 %) → 0.1853 (0.29 %), +3.08 %, exceeds the spreads: yes, ranges overlap: no
  - N = 130 fkl_batch whole_call (host-bound, threshold 5 %): 0.4631 (0.98 %) → 0.4350 (1.38 %), -6.06 %, exceeds the spreads: yes, ranges overlap: no
- **Against 304492a:**
  - N = 1 rpp whole_call (host-bound, threshold 5 %): 0.0251 (8.95 %) → 0.0265 (17.87 %), +5.60 %, exceeds the spreads: no, ranges overlap: yes
  - N = 50 fkl_batch whole_call (host-bound, threshold 5 %): 0.1785 (0.65 %) → 0.1685 (1.35 %), -5.62 %, exceeds the spreads: yes, ranges overlap: no
  - N = 130 fkl_batch whole_call (host-bound, threshold 5 %): 0.4606 (0.36 %) → 0.4350 (1.38 %), -5.56 %, exceeds the spreads: yes, ranges overlap: no
- **Against old:**
  - N = 1 rpp whole_call (host-bound, threshold 5 %): 0.0231 (23.52 %) → 0.0265 (17.87 %), +14.33 %, exceeds the spreads: no, ranges overlap: yes
  - N = 20 fkl_batch whole_call (host-bound, threshold 5 %): 0.0808 (2.16 %) → 0.0761 (2.67 %), -5.82 %, exceeds the spreads: yes, ranges overlap: no
  - N = 20 rpp kernel_only (GPU-bound, threshold 3 %): 0.1351 (0.09 %) → 0.1308 (4.09 %), -3.13 %, exceeds the spreads: no, ranges overlap: yes
  - N = 50 fkl_batch whole_call (host-bound, threshold 5 %): 0.1786 (0.35 %) → 0.1685 (1.35 %), -5.70 %, exceeds the spreads: yes, ranges overlap: no
  - N = 70 fkl_batch whole_call (host-bound, threshold 5 %): 0.2541 (0.79 %) → 0.2413 (0.90 %), -5.03 %, exceeds the spreads: yes, ranges overlap: no
  - N = 120 fkl_batch whole_call (host-bound, threshold 5 %): 0.4288 (0.36 %) → 0.4072 (0.78 %), -5.04 %, exceeds the spreads: yes, ranges overlap: no
  - N = 130 fkl_batch whole_call (host-bound, threshold 5 %): 0.4597 (0.44 %) → 0.4350 (1.38 %), -5.38 %, exceeds the spreads: yes, ranges overlap: no

### rpp / fkl_batch

The median (min-max) of the three per-run ratios (`summary/ratios-retime.csv`).

whole_call:

| N | old | 304492a | aa5a538 | new |
|--:|--:|--:|--:|--:|
| 1 | 1.70 (1.68-2.09) | 1.81 (1.69-1.85) | 1.90 (1.83-1.95) | 1.97 (1.74-2.10) |
| 10 | 1.61 (1.50-1.64) | 1.55 (1.49-1.75) | 1.57 (1.53-1.60) | 1.66 (1.60-1.75) |
| 20 | 1.64 (1.64-1.66) | 1.65 (1.63-1.69) | 1.63 (1.62-1.69) | 1.70 (1.65-1.74) |
| 30 | 1.65 (1.63-1.66) | 1.70 (1.69-1.71) | 1.63 (1.62-1.65) | 1.72 (1.72-1.75) |
| 40 | 1.80 (1.78-1.85) | 1.83 (1.80-1.84) | 1.80 (1.77-1.81) | 1.89 (1.89-1.92) |
| 50 | 2.00 (1.99-2.01) | 2.00 (1.95-2.01) | 2.02 (1.97-2.06) | 2.13 (2.11-2.15) |
| 60 | 2.00 (1.99-2.01) | 2.02 (2.00-2.03) | 2.00 (2.00-2.01) | 2.09 (2.07-2.10) |
| 70 | 1.97 (1.96-1.98) | 1.96 (1.95-1.98) | 1.97 (1.96-2.00) | 2.06 (2.05-2.06) |
| 80 | 1.96 (1.94-1.98) | 1.99 (1.96-1.99) | 1.99 (1.98-1.99) | 2.06 (2.06-2.07) |
| 90 | 2.07 (2.06-2.07) | 2.08 (2.07-2.08) | 2.07 (2.04-2.09) | 2.14 (2.14-2.18) |
| 100 | 2.10 (2.08-2.10) | 2.11 (2.11-2.11) | 2.11 (2.10-2.11) | 2.19 (2.17-2.21) |
| 110 | 2.16 (2.15-2.17) | 2.15 (2.15-2.17) | 2.16 (2.15-2.17) | 2.25 (2.23-2.26) |
| 120 | 2.18 (2.18-2.19) | 2.19 (2.19-2.21) | 2.19 (2.19-2.20) | 2.30 (2.29-2.31) |
| 130 | 2.20 (2.20-2.21) | 2.20 (2.20-2.20) | 2.17 (2.16-2.18) | 2.33 (2.30-2.33) |
| 140 | 2.21 (2.21-2.23) | 2.22 (2.21-2.23) | 2.22 (2.19-2.23) | 2.31 (2.30-2.31) |
| 150 | 2.22 (2.21-2.22) | 2.21 (2.19-2.24) | 2.22 (2.21-2.23) | 2.31 (2.29-2.32) |

kernel_only:

| N | old | 304492a | aa5a538 | new |
|--:|--:|--:|--:|--:|
| 1 | 1.71 (1.71-1.72) | 1.71 (1.71-1.72) | 1.71 (1.70-1.71) | 1.71 (1.71-1.76) |
| 10 | 1.49 (1.43-1.58) | 1.52 (1.44-1.62) | 1.55 (1.44-1.66) | 1.44 (1.39-1.77) |
| 20 | 1.89 (1.89-1.89) | 1.89 (1.81-1.91) | 1.89 (1.88-1.89) | 1.91 (1.89-1.95) |
| 30 | 1.82 (1.78-1.83) | 1.82 (1.82-1.91) | 1.80 (1.79-1.82) | 1.89 (1.88-1.89) |
| 40 | 1.96 (1.93-1.96) | 1.96 (1.96-1.96) | 1.93 (1.93-1.93) | 2.03 (2.03-2.03) |
| 50 | 2.18 (2.17-2.19) | 2.17 (2.14-2.19) | 2.18 (2.17-2.19) | 2.28 (2.27-2.33) |
| 60 | 2.16 (2.15-2.16) | 2.17 (2.17-2.18) | 2.15 (2.15-2.17) | 2.22 (2.21-2.23) |
| 70 | 2.13 (2.12-2.13) | 2.12 (2.12-2.14) | 2.12 (2.07-2.13) | 2.20 (2.18-2.20) |
| 80 | 2.12 (2.12-2.13) | 2.12 (2.11-2.12) | 2.14 (2.14-2.14) | 2.20 (2.18-2.20) |
| 90 | 2.21 (2.21-2.22) | 2.21 (2.21-2.22) | 2.22 (2.22-2.22) | 2.28 (2.28-2.29) |
| 100 | 2.26 (2.26-2.26) | 2.26 (2.26-2.26) | 2.26 (2.26-2.27) | 2.33 (2.33-2.33) |
| 110 | 2.31 (2.31-2.32) | 2.31 (2.31-2.32) | 2.32 (2.31-2.32) | 2.39 (2.39-2.39) |
| 120 | 2.36 (2.36-2.36) | 2.36 (2.36-2.36) | 2.36 (2.36-2.36) | 2.44 (2.44-2.44) |
| 130 | 2.38 (2.38-2.38) | 2.38 (2.38-2.39) | 2.39 (2.38-2.39) | 2.47 (2.47-2.47) |
| 140 | 2.40 (2.40-2.40) | 2.40 (2.40-2.45) | 2.40 (2.37-2.40) | 2.49 (2.49-2.49) |
| 150 | 2.40 (2.40-2.41) | 2.36 (2.35-2.40) | 2.40 (2.40-2.40) | 2.48 (2.45-2.49) |

## The GPU clock (`summary/report/clock.csv`, `summary/sclk-four-states.txt`)

The used runs of each state:

| state | sclk min / median of medians / max (MHz) | samples below 3100 MHz | lowest sclk at an interval boundary | boundaries below 3100 MHz | junction max | power median |
|---|---|---|---|---|---|---|
| new | 3010 / 3460.5 / 3486 | 2 of 595 | 2908 (fkl_batch kernel_only, N = 70) | 24 of 64 | 65 °C | 55.5 W |
| aa5a538 | 3001 / 3456 / 3482 | 9 of 596 | 2938 (fkl_batch kernel_only, N = 70) | 26 of 64 | 65 °C | 55.5 W |
| 304492a B | 2974 / 3454.5 / 3480 | 11 of 690 | 2874 | 26 of 64 | 65 °C | 57.0 W |
| old | 2997 / 3452 / 3482 | 10 of 692 | 2863 | 26 of 64 | 64 °C | 55.0 W |

## Files

- `window/`: the window as it ran. 48 files are not committed: `rocprofv3/nNNN/calls.txt` and the gzipped kernel and HIP API traces,
  `rocprofv3/nNNN/trace/*.csv.gz`.
  - Their sha256 are in `window/not-committed.sha256`.
  - The sha256 of the uncompressed trace CSVs are in each `rocprofv3/nNNN/trace-csv-sha256.txt`.
  - The files stay in the package `tmp/windows/8baf54a/e19/window-run/` on the RX 9060 machine.
- `dump-check/window/`: the dump check as it ran. The 1.1 GB of dumps are not committed; their sha256 are in `dump-check/dump-sha256.txt`.
- `summary/`: the output of `retime_vs_records.py`, and in `summary/report/`, that of the record's `e19_crop_sweep_report.py`.
- `paper-data/`: the times, kernels and differences for the paper.
- `compile/`: the build, the package, and the code checks (`compile/code-checks/`).

`analysis/post_window.sh <package> <checkout of 8baf54a>` writes these outputs into `<package>/e19/analysis/`. In this folder they are
spread out like this:
- `retime*`, `ratios-retime.csv`, `checks-identity.txt`, `kernels-*` → `summary/`;
- `summary/` → `summary/report/`;
- `between.csv` and `dump-*` → `dump-check/`;
- `paper-data/` → `paper-data/`.
