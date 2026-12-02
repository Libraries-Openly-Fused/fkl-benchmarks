# The E19 crop sweep timed again at main with FKL aa5a538 (RTX 4090), against FKL 9139ee0, FKL 304492a and the original record

**Status: run on 2026-12-02 from main f0a50dc, 13:29:29 to 13:42:31. The window ended cleanly: 64 of 64 runs, with 0 monitor lines.**
Data only. fkl_batch is 13.67 % to 17.25 % faster than at FKL 9139ee0 at N >= 10 (9.19 % and 17.83 % at N = 1), with all 32 of its cells
flagged. Against FKL 304492a, no number is flagged. opencv_cuda and npp are within -0.32 % to +0.50 % of 9139ee0. No cause is shown for the
timing (see "Results").

Decision: Oscar replaced SaturateCast with RoundCast in E19 (E19-FIX-DIAG, 2026-12-01). He merged FKL #445 (aa5a538), and fkl-benchmarks
#88 moved the pin to it. The coordinator briefed this re-time from main (task E19-RETIME-AA5A538).

## What changed since the 9139ee0 re-time

- **FKL aa5a538** is the merge of FKL #445 into LTS-C++17: 9139ee0 with fk::RoundCast (cast.h), cxp::round_cast (constexpr_cmath.h) and
  utest_round_cast. Its tree is the tree of #445's last head, 3e3a71d.
- **fkl-benchmarks #88** (merged as 8e239f8): the fkl rows' grey is RGB2Gray, then RoundCast<float, uchar>, then Cast<uchar, float>. It
  was RGB2Gray, SaturateCast<float, uchar>, Cast<uchar, float>. Only the four E19 programs change. The pin moves from 9139ee0 to aa5a538.
- **E19-ROUNDCAST part 3** (2026-12-01, out of this record: scratch/roundcast/):
  - It compared draft #88's head 67521e7 (FKL c2e028e, #445's head then) with its base 13c7884 (FKL 9139ee0), compile only.
  - Only E19's kernels changed: fkl_batch's 16 kernels, 536 -> 552 instructions and 31 -> 40 registers; fkl_loop's, 688 -> 704
    instructions. The kernels and host code of opencv_cuda and npp were identical, and so was E20.
  - A diagnostic window then timed that build ("R"). Its fkl_batch was within -0.03 % to +0.94 % of the 304492a build in kernel_only
    (N = 10, 50, 150), and its N = 150 dump was byte-identical to the 9139ee0 build's.
  - FKL c2e028e -> 3e3a71d changes only a comment in cast.h and the test file. So the official build is expected to have R's SASS;
    build.sh checks this (below).

## The window (`window-script.sh`)

The 9139ee0 re-time's window script (`../e19-crop-sweep-retime-9139ee0/window-script.sh`). Only these change: its header, the FKL commit
(aa5a538), the folder and the window's name. **The protocol and the program are the same**, so the four states compare:
- **a sweep** is 16 processes, one per N (E19_CROPS = 1, 10, 20, ..., 150), in ascending order;
- **every process** is a complete run: the checks, then whole_call and kernel_only of fkl_loop, fkl_batch, opencv_cuda and npp (fkl_loop is
  timed first and is not in the comparison);
- **the sweeps:** `warmup` (not used), then `quiet-run1`, `quiet-run2` and `quiet-run3`, 64 runs in all;
- no nsys sweep, no ncu and no dump (as the 9139ee0 and 304492a re-times).

**The guards:** the same as the 9139ee0 window's.
- The lock `scratch/gpu-window.lock`; no blocked program.
- The manifest matches build.sh's record in `compile/`.
- The binary carries the checkout's HEAD and FKL aa5a538, with no -dirty commit, and loads the CUDA 13.4 libraries.
- HEAD is a commit of main's first-parent history, and external/fkl is aa5a538.
- The script is the one committed at HEAD.
- Around every run: wait_idle before it, a monitor by PID during it, still_quiet after it.
- The window stops at the first run that fails its checks, exits non-zero, or leaves an incomplete CSV or a nan.

**Expected length:** about 11 to 15 minutes, as the 9139ee0 window (12 min 52 s).

## The build (`scripts-used/build.sh`, compile only)

`scripts-used/build.sh <main commit> e19`. It is the E20 record's build.sh (`../e20-reductions/scripts-used/build.sh`, mode e19), used by the
9139ee0 re-time, with these changes:
- FKL aa5a538 and this folder;
- only mode e19 (the E20 record's mode "both" is not in this copy);
- the SASS of e19_crop_sweep_cu is compared with E19-ROUNDCAST part 3's build R instead of PIN-PRE-CUDA's build:
  - R is `worktrees/fkl-benchmarks-rc-head/build/local-rtx4090/bin/e19_crop_sweep_cu`, sha256 d45aa796... (out of the record);
  - the comparison is written to `compile/sass-e19-part3-R-vs-main.txt` and `.csv`, with this folder's `pr435_sass_identity.py` and
    `sass_identity_norename.py` (the same files as the 9139ee0 re-time's).

The checkout is `worktrees/fkl-benchmarks-win4090` at the main commit, with its submodules at their gitlinks; its build is
`build/local-rtx4090`. The configure is the reference build's, as before.

## After the window (`scripts-used/after.sh`, CPU only, nice 19)

`after.sh <this folder> [<part 3's window folder>]`. It analyses nothing unless the window ended cleanly ("ended (GPU steps)", no
"STOPPED", all 64 runs exited 0). Then:
1. **the provenance** of the 128 CSVs: one repository commit, and FKL aa5a538 (`analysis/provenance.txt`);
2. **`e19_retime_report.py`**, the 9139ee0 re-time's with a fourth side (`analysis/retime-report.txt`, `retime-summary.csv` and
   `retime-table.md`). It compares new (this window) with:
   - 9139ee0 (`../e19-crop-sweep-retime-9139ee0/window`);
   - 304492a (side B of `../e19-crop-sweep-retime-304492a/window`);
   - old (`../e19-crop-sweep`).
   For every N, row (fkl_batch, opencv_cuda, npp) and interval it gives:
   - the medians and spreads of the three quiet sweeps;
   - new vs 9139ee0, new vs 304492a and new vs old: the change in %, whether it exceeds the larger spread, whether the ranges overlap,
     the bound, and the flag (GPU-bound above 3 %, host-bound above 5 %);
   - 9139ee0 vs 304492a, as a reference;
   - the ratios opencv_cuda / fkl_batch and npp / fkl_batch for all four states;
3. **`rt1_differences.py`** (unchanged): per N, the largest difference of fkl_batch's tensor from each baseline, the same in every sweep
   (`differences/`). The file is then compared with the 9139ee0 re-time's (`differences/vs-9139ee0.txt`) and with side B's at 304492a
   (`differences/vs-304492a-B.txt`): identical, or the rows that differ;
4. **`e19_checks_compare.py`** (new): every run's checks CSV, line by line without the "#" lines.
   - Against the 9139ee0 window's four runs of the same N, at all 16 N (`analysis/checks-vs-9139ee0.txt`).
   - With the second argument, also against part 3's runs of R at N = 10, 50 and 150 (`analysis/checks-vs-part3-R.txt`).
   - This takes the place of a dump (the coordinator, 2026-12-02: no dump run; the SASS comparison with R in `compile/` and these CSVs are
     the output evidence);
5. **`e19_clock.py`** (unchanged): the SM clock inside the runs, per sweep (`analysis/clock-by-sweep.txt`).

## How the scripts were tested (no GPU)

- **The report, on the committed records:**
  - with the 9139ee0 window as "new", `e19_retime_report.py` reproduces the 9139ee0 re-time's `analysis/retime-summary.csv` in all
    3,072 compared values: 96 cells x 32 fields (the four sides' medians, minima, maxima and spreads; new vs 304492a, new vs old and
    9139ee0 vs 304492a with exceeds, overlap and flag; the bounds; the warm-up). Its new vs 9139ee0 is 0 in all 96 cells;
  - its 16 ratio lines equal the record's (old, B, new);
  - with side B of the 304492a re-time as "new", every new vs 304492a change is 0.
- **The checks CSVs:**
  - `e19_checks_compare.py` finds the 9139ee0 window's 64 runs identical to themselves;
  - its N = 10, 50 and 150 runs are identical to part 3's runs of N, R and B (12 of 12 each);
  - a changed line is reported (31 of 32 identical, with the line shown), and a missing file is refused (exit 1).
- **The mock suite** (`scratch/win4090/mock/run_mock_tests_aa5a538.sh`, 2026-12-02 13:22:45-13:23:36): **21 of 21 tests passed**.
  - It holds the 9139ee0 suite's e19 tests for this folder, with the stub binary `mock/bin/aa5a538/e19_crop_sweep_cu`. The stub copies
    side B's CSVs of the 304492a re-time and carries FKL aa5a538.
  - The window tests:
    - GUARD_ONLY;
    - a complete window of 64 stub runs;
    - a failed run in the middle of a sweep (it stops there);
    - a build record without the manifest's line (refused);
    - a binary that carries FKL 9139ee0 instead of aa5a538 (refused; new);
    - a GPU entry without a name, with the run's PID (passes) and with another PID (stops).
  - after.sh on the complete mock window:
    - the provenance (FKL aa5a538);
    - the differences file, identical to the 9139ee0 re-time's and to side B's;
    - the checks, 64 of 64 identical to the 9139ee0 window's and 12 of 12 to part 3's R;
    - the clock, with part 3's window and without it.
  - after.sh refused a stopped window, and a second argument that is not part 3's window.
  - It ran at nice 19 on build cores, with CUDA_VISIBLE_DEVICES empty.

## Provenance

- **Repository:** fkl-benchmarks main f0a50dcb0b1eb824a06fd2c791a42a4e52d6d0ef, the merge of #90 (this folder's scripts) after #87 and
  #89. All 128 CSVs name it in their "# repo:" lines, and FKL aa5a5384d86e78512ebfedec9a2e02ed0517cc68 in their "# fkl:" lines
  (`analysis/provenance.txt`). cvGPUSpeedup 6d26c65, FastNPP a1b5e24.
- **Build:** `scripts-used/build.sh f0a50dcb0b1eb824a06fd2c791a42a4e52d6d0ef e19`, 2026-12-02 13:26:59 to 13:27:27, compile only
  (`compile/`). The checkout was `worktrees/fkl-benchmarks-win4090` at f0a50dc, clean, with its submodules at their gitlinks.
  - e19_crop_sweep_cu has sha256 be797494be0ba3ed72802aacf66173258021b5eccea1eb681a7c375c995e2111 (`binaries.sha256`).
  - The FKLB_* options are the reference build's, plus FKLB_VFHF_POINTS (at its default), which only this build has.
- **The code against part 3's build R** (#88 67521e7 with FKL c2e028e; sha256 d45aa7967945bed1f3875dc62a319c1b0646d1f2205366cf4a132d4f35fdf887,
  out of the record):
  - **SASS** (`compile/sass-e19-part3-R-vs-main.txt` and `.csv`, by build.sh): 18 of 18 kernels identical:
    - fkl_batch's 16 (MorphologyDPP);
    - fkl_loop's 1 (LinearFilterDPP);
    - gpuSpin. gpuSpin pairs by its demangled name, because nvcc's hash in its anonymous-namespace name differs per compile
      (`_GLOBAL__N__cae5b146_...` in R, `_GLOBAL__N__0427252e_...` here).
  - **Host code** (`compile/host-e19-part3-R-vs-main.txt`, `.csv`, `-intervals.csv` and `-diffs.txt`): 699 of 699 functions identical.
    - The rows fkl_loop, fkl_batch, npp and opencv_cuda reach 0 functions that differ.
    - Every timed interval is identical, with identical callees: 16 clock and 17 event.
    - The command, after build.sh, on the copies build.sh made for the SASS comparison (`scratch/win4090/sass-e19-f0a50dc/{A,B}`; the
      scripts are in scratch/, out of the record):
      `host_compare435.py --tools scratch/pr435/analysis --sass-tools scripts --no-rename --intervals A/e19_crop_sweep_cu B/e19_crop_sweep_cu
      --row 'fkl_loop=fk::LinearFilterDPP<' --row 'fkl_batch=fk::MorphologyDPP<' --row 'npp=nppi' --row 'opencv_cuda=cv::cuda::'`
      (scratch/pin-435/host_compare435.py, nice 19, CUDA_VISIBLE_DEVICES empty).
  - opencv_cuda's and npp's kernels are in the OpenCV and NPP libraries, not in this binary; their host code is in it and is identical.
- **Toolchain and GPU:** nvcc 13.4.92 (sm_89); the RTX 4090 at nvidia-smi index 1; driver 610.43.02.

## The window as it ran (2026-12-02, main f0a50dc)

The coordinator's GRANTED came after fkl-reduce's QUIET. The times are from `window/window-console.txt`. The window started at 13:29:29 and logged
"ended (GPU steps)" at 13:42:31, 13 min 02 s.
- All 64 runs had:
  - exit 0, 3 CSVs, no INCOMPLETE, no nan, and "checks passed";
  - 0 monitor lines;
  - a `run-pids.txt` with 2 processes: the root and the binary.
- The sweeps:
  - warmup 13:29:59 to 13:33:17;
  - quiet-run1 13:33:32 to 13:36:24;
  - quiet-run2 13:36:24 to 13:39:36;
  - quiet-run3 13:39:41 to 13:42:28.
- The runs took 242 s in all, and the idle waits 533 s.
- `window/gpu_clocks.csv` ends at 13:42:28.914, about 2.6 s before the end line. The 9139ee0 window's ended 3.5 s before its end line.
  The cause is not known.

**after.sh** (`scripts-used/after.sh <this folder> scratch/roundcast/window`, 2026-12-02 13:43, exit 0) wrote every output file of
`analysis/` and `differences/`.
- Its last console print failed: `tail -2` over the two `analysis/checks-vs-*.txt` files ("tail: unexpected argument '-2'"; this
  machine's tail rejects that form with several files).
- Only the console lacks those two lines. The files themselves are complete; they were written before that print.
- after.sh is not changed. The mock suite had the same console error and did not catch it, because its test of after.sh looked only for
  the line "after.sh: done".

**No dump run.** The coordinator decided this on 2026-12-02. The window keeps exactly the 9139ee0 protocol, and a dump would add a step and
188 MiB for no new information. The output evidence is:
- the timed binary's SASS (18 of 18) and host code (699 of 699) are identical to part 3's build R;
- part 3 showed R's N = 150 dump byte-identical to the 9139ee0 build's (scratch/roundcast/, out of the record);
- the checks CSVs below.

## Results

All of these come from `analysis/` and `differences/`:
- **new** is this window (quiet-run1 to quiet-run3);
- **9139ee0** is `../e19-crop-sweep-retime-9139ee0/window`;
- **304492a** is side B of `../e19-crop-sweep-retime-304492a/window`;
- **old** is `../e19-crop-sweep`.
Data only. The coordinator recomputed these numbers from the raw CSVs (2026-12-02).

**Against 9139ee0:** 32 flags (GPU-bound above 3 %, host-bound above 5 %), all of them fkl_batch (16 N x 2 intervals).
- 43 of the 96 changes exceed the larger spread; 42 of them have ranges that do not overlap.
- fkl_batch whole_call: -13.67 % to -15.68 % at N >= 10, and -9.19 % at N = 1.
- fkl_batch kernel_only: -14.73 % to -17.25 % at N >= 10, and -17.83 % at N = 1.
- opencv_cuda: -0.11 % to +0.50 %, no flag. npp: -0.32 % to +0.11 %, no flag.

**Against 304492a:** 0 flags.
- 86 of the 96 changes exceed the larger spread, all 86 with ranges that do not overlap.
  - One line is borderline: N = 40 fkl_batch kernel_only, +0.0033 %, with spreads 0.0033 % (304492a) and 0.0045 % (new).
  - It does not exceed at full precision. With the spreads rounded to 2 decimals, it would.
- fkl_batch whole_call: +0.72 % to +2.68 % at N >= 10, and +1.71 % at N = 1.
- fkl_batch kernel_only: -0.21 % to +1.36 % at N >= 10, and -2.81 % at N = 1.
- opencv_cuda: -2.30 % to +0.13 %. npp: -1.26 % to +0.52 %.
- 9139ee0 against 304492a showed the same pattern for these two rows: opencv_cuda -2.29 % to -0.16 %, npp -1.17 % to +0.51 %.

**Against old:** 13 flags.
- fkl_batch at N = 1: whole_call -15.09 %, kernel_only -18.42 %.
- fkl_batch whole_call at N = 30 to 120 except N = 110: +3.05 % to +4.14 %. Also N = 30 kernel_only, +3.79 %.
- opencv_cuda N = 1 kernel_only: +5.34 % (host-bound; spreads 3.47 % and 1.43 %).

**fkl_batch**, us (spread); the other 64 rows are in `analysis/retime-table.md`, and every value is in `analysis/retime-summary.csv`:

| N | interval | old | 304492a | 9139ee0 | new aa5a538 | new vs 9139ee0 | new vs 304492a | bound (new) |
|---|---|---|---|---|---|---|---|---|
| 1 | whole_call | 4.71 (1.61 %) | 3.93 (0.67 %) | 4.41 (0.99 %) | 4.00 (2.77 %) | -9.19 % (exceeds, no overlap; flag) | +1.71 % (no overlap) | host-bound |
| 1 | kernel_only | 4.13 (0.94 %) | 3.46 (1.57 %) | 4.10 (0.00 %) | 3.37 (0.50 %) | -17.83 % (exceeds, no overlap; flag) | -2.81 % (exceeds, no overlap) | host-bound |
| 10 | whole_call | 9.59 (1.00 %) | 9.75 (0.50 %) | 11.38 (0.35 %) | 9.82 (0.36 %) | -13.67 % (exceeds, no overlap; flag) | +0.72 % (exceeds, no overlap) | host-bound |
| 10 | kernel_only | 9.22 (0.09 %) | 9.22 (0.09 %) | 11.14 (0.12 %) | 9.22 (0.06 %) | -17.25 % (exceeds, no overlap; flag) | -0.04 % | host-bound |
| 50 | whole_call | 34.33 (0.21 %) | 34.75 (0.17 %) | 41.75 (0.05 %) | 35.56 (0.28 %) | -14.84 % (exceeds, no overlap; flag) | +2.34 % (exceeds, no overlap) | GPU-bound |
| 50 | kernel_only | 34.22 (0.50 %) | 34.82 (0.00 %) | 41.14 (0.13 %) | 34.83 (0.05 %) | -15.35 % (exceeds, no overlap; flag) | +0.03 % (no overlap) | GPU-bound |
| 100 | whole_call | 65.35 (0.20 %) | 66.27 (0.06 %) | 79.56 (0.06 %) | 67.34 (0.20 %) | -15.36 % (exceeds, no overlap; flag) | +1.60 % (exceeds, no overlap) | GPU-bound |
| 100 | kernel_only | 64.98 (0.34 %) | 65.62 (0.03 %) | 78.82 (0.07 %) | 66.52 (0.06 %) | -15.61 % (exceeds, no overlap; flag) | +1.36 % (exceeds, no overlap) | GPU-bound |
| 150 | whole_call | 96.08 (0.54 %) | 97.34 (0.03 %) | 117.28 (0.04 %) | 98.91 (0.10 %) | -15.67 % (exceeds, no overlap; flag) | +1.61 % (exceeds, no overlap) | GPU-bound |
| 150 | kernel_only | 95.51 (0.22 %) | 96.81 (0.13 %) | 115.72 (0.05 %) | 97.43 (0.15 %) | -15.80 % (exceeds, no overlap; flag) | +0.64 % (exceeds, no overlap) | GPU-bound |

Every N from 1 to 150 is in `analysis/retime-table.md`.

**The ratios**, the median of the per-sweep ratios, whole_call (`analysis/retime-report.txt` has kernel_only and every N):

| N | opencv_cuda / fkl_batch: old, 304492a, 9139ee0, new | npp / fkl_batch: old, 304492a, 9139ee0, new |
|---|---|---|
| 1 | 2.060, 2.493, 2.227, 2.474 | 1.799, 2.141, 1.924, 2.133 |
| 10 | 8.422, 8.354, 7.111, 8.215 | 7.560, 7.481, 6.377, 7.382 |
| 50 | 11.550, 11.515, 9.485, 11.128 | 10.395, 10.340, 8.537, 10.021 |
| 100 | 12.306, 12.237, 10.086, 11.919 | 10.920, 10.853, 8.979, 10.631 |
| 150 | 13.059, 13.050, 10.688, 12.707 | 11.460, 11.433, 9.398, 11.152 |

**The checks** (`analysis/checks-vs-9139ee0.txt`, `checks-vs-part3-R.txt`):
- every run reports "checks passed", with every check line ok = yes;
- each run's checks CSV, without the "#" lines, is identical to the 9139ee0 window's runs of the same N: 64 of 64, at all 16 N. The 9139ee0
  window's 4 runs of each N are identical to each other;
- the runs at N = 10, 50 and 150 are identical to part 3's runs of R (12 of 12);
- these lines are also the same for the 304492a build. They show that the checks agree, not which build ran.

**The differences** (`differences/`):
- per N, fkl_batch's tensor against opencv_cuda and npp is the same in all 4 sweeps (`consistency.txt`);
- `e19_crop_sweep_differences.csv` is identical to the 9139ee0 re-time's (`vs-9139ee0.txt`) and to side B's at FKL 304492a
  (`vs-304492a-B.txt`);
- the largest difference is 1.0000159 to 1.11112232 grey levels against opencv_cuda, and 0.888892382 against npp.

**The SM clock** inside the runs (nvidia-smi every 100 ms; `analysis/clock-by-sweep.txt`). The shares here are at fixed clocks.
e19_clock.py's own "at the highest" share uses the highest clock it sees. In this window that is 2,700 MHz, which appears only in the warm-up
sweep. The file `window/gpu_clocks.csv` holds 120 readings at 2,700 MHz, all from 13:30:00.7 to 13:30:16.7, inside warmup/N001 to N030.
e19_clock.py counts 123 of them: it gives every run the readings from its start to 1 s after its end, so a reading between two runs can
count in both. So its "all: ... 4.1 % at 2700 MHz" line does not compare with the earlier windows' lines.

| | readings | at 2685 MHz | at 2670 to 2700 MHz |
|---|---|---|---|
| new: warmup | 767 | 49.3 % | 65.3 % (16.0 % at 2700) |
| new: quiet-run1 | 760 | 61.6 % | 61.6 % |
| new: quiet-run2 | 749 | 62.5 % | 65.2 % |
| new: quiet-run3 | 758 | 62.5 % | 62.5 % |
| new: quiet 1-3 | 2267 | 62.2 % | 63.1 % |
| 9139ee0: quiet 1-3 | 2224 | 64.3 % | 64.3 % |
| 304492a (B): quiet 1-3 | 2186 | 0 % (its highest is 2670) | 63.9 % |

- new, all readings (MHz: readings): {210: 615, 225: 12, 240: 12, 255: 23, 270: 5, 285: 7, 315: 2, 330: 2, 2550: 425, 2670: 20, 2685: 1788, 2700: 123}

**No cause is shown for the timing.**
