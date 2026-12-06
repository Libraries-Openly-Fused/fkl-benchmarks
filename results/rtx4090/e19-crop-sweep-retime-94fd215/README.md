# The E19 crop sweep timed again at main with FKL 94fd215 (RTX 4090), against FKL aa5a538, FKL 304492a and the original record

**Status: the record.** The official RTX 4090 E19 re-time at FKL 94fd215 ran on 2026-12-06 from fkl-benchmarks main 1bda381, after the
coordinator's GRANTED. The scripts below are those of #100, unchanged; the sections from "Provenance" on are the window's.

Decision: Oscar merged FKL #446 (StencilDPP) as 94fd215, and fkl-benchmarks #97 (merged as 9ca4d50) moved the pin to it. The coordinator
briefed this re-time from main (task E19-RETIME-94FD215), E19 only.

## What changed since the aa5a538 re-time

- **FKL 94fd215** is the merge of FKL #446 into LTS-C++17 (parents aa5a538 and e963d96). Its tree is the tree of #446's last head,
  e963d96. StencilDPP replaces LinearFilterDPP and MorphologyDPP.
- **fkl-benchmarks #97** (merged as 9ca4d50): the E19 programs launch FKL's StencilDPP where they launched LinearFilterDPP. The pin moves
  from aa5a538 to 94fd215.
- **STENCIL-CUDA and STENCIL-PRETIME** (2026-12-05 and 06, out of this record: scratch/stencil-cuda/, scratch/stencil-pretime/):
  - STENCIL-CUDA compared #97's build (55bbba3, FKL e963d96) with main 1b04233 (FKL aa5a538), compile only. In e19_crop_sweep_cu only the
    stencil kernels differ: fkl_batch's, 552 -> 568 instructions, and fkl_loop's, 704 -> 632; registers, shared and local memory are
    unchanged. E20 is identical. Its window found E19's outputs byte-identical (56 of 56 dumps).
  - STENCIL-PRETIME timed that build ("B") against main 1b04233 ("A") in one window, RT-1's protocol: fkl_batch B against A from -11.15 %
    to -17.04 % at N >= 10 (whole_call and kernel_only); opencv_cuda and npp from -0.62 % to +0.45 %.
  - FKL e963d96 and 94fd215 have the same tree, and 55bbba3 -> 9ca4d50 changes no E19 source. So the official build is expected to have
    B's SASS; build.sh checks this (below).

## The window (`window-script.sh`)

The aa5a538 re-time's window script (`../e19-crop-sweep-retime-aa5a538/window-script.sh`). Only these change: its header, the FKL commit
(94fd215), the folder and the window's name. **The protocol is the same** (the program is #97's), so the four states compare:
- **a sweep** is 16 processes, one per N (E19_CROPS = 1, 10, 20, ..., 150), in ascending order;
- **every process** is a complete run: the checks, then whole_call and kernel_only of fkl_loop, fkl_batch, opencv_cuda and npp (fkl_loop is
  timed first and is not in the comparison);
- **the sweeps:** `warmup` (not used), then `quiet-run1`, `quiet-run2` and `quiet-run3`, 64 runs in all;
- no nsys sweep, no ncu and no dump (as the aa5a538 and 304492a re-times).

**The guards:** the same as the aa5a538 window's.
- The lock `scratch/gpu-window.lock`; no blocked program.
- The manifest matches build.sh's record in `compile/`.
- The binary carries the checkout's HEAD and FKL 94fd215, with no -dirty commit, and loads the CUDA 13.4 libraries.
- HEAD is a commit of main's first-parent history, and external/fkl is 94fd215.
- The script is the one committed at HEAD.
- Around every run: wait_idle before it, a monitor by PID during it, still_quiet after it.
- The window stops at the first run that fails its checks, exits non-zero, or leaves an incomplete CSV or a nan.

**Expected length:** about 11 to 15 minutes, as the aa5a538 window (13 min 2 s, 13:29:29 to 13:42:31).

## The build (`scripts-used/build.sh`, compile only)

`scripts-used/build.sh <main commit> e19`. It is the E20 record's build.sh (`../e20-reductions/scripts-used/build.sh`, mode e19), used by the
aa5a538 re-time, with these changes:
- FKL 94fd215 and this folder;
- only mode e19 (the E20 record's mode "both" is not in this copy);
- the SASS of e19_crop_sweep_cu is compared with STENCIL-PRETIME's build B instead of E19-ROUNDCAST part 3's build R:
  - B is `worktrees/fkl-benchmarks-stencil-head/build/local-rtx4090/bin/e19_crop_sweep_cu`, sha256 9056471b... (out of the record);
  - the comparison is written to `compile/sass-e19-pretime-B-vs-main.txt` and `.csv`, with this folder's `pr435_sass_identity.py` and
    `sass_identity_norename.py` (the same files as the aa5a538 re-time's).

The checkout is `worktrees/fkl-benchmarks-win4090` at the main commit, with its submodules at their gitlinks; its build is
`build/local-rtx4090`. The configure is the reference build's, as before.

## After the window (`scripts-used/after.sh`, CPU only, nice 19)

`after.sh <this folder> [<part 3's window folder>]`. It analyses nothing unless the window ended cleanly ("ended (GPU steps)", no
"STOPPED", all 64 runs exited 0). Then:
1. **the provenance** of the 128 CSVs: one repository commit, and FKL 94fd215 (`analysis/provenance.txt`);
2. **`e19_retime_report.py`**, the aa5a538 re-time's with the aa5a538 re-time as its third side in place of the 9139ee0 re-time
   (`analysis/retime-report.txt`, `retime-summary.csv` and
   `retime-table.md`). It compares new (this window) with:
   - aa5a538 (`../e19-crop-sweep-retime-aa5a538/window`);
   - 304492a (side B of `../e19-crop-sweep-retime-304492a/window`);
   - old (`../e19-crop-sweep`).
   For every N, row (fkl_batch, opencv_cuda, npp) and interval it gives:
   - the medians and spreads of the three quiet sweeps;
   - new vs aa5a538, new vs 304492a and new vs old: the change in %, whether it exceeds the larger spread, whether the ranges overlap,
     the bound, and the flag (GPU-bound above 3 %, host-bound above 5 %);
   - aa5a538 vs 304492a, as a reference;
   - the ratios opencv_cuda / fkl_batch and npp / fkl_batch for all four states;
3. **`rt1_differences.py`** (unchanged): per N, the largest difference of fkl_batch's tensor from each baseline, the same in every sweep
   (`differences/`). The file is then compared with the aa5a538 re-time's (`differences/vs-aa5a538.txt`) and with side B's at 304492a
   (`differences/vs-304492a-B.txt`): identical, or the rows that differ;
4. **`e19_checks_compare.py`** (unchanged): every run's checks CSV, line by line without the "#" lines.
   - Against the aa5a538 window's four runs of the same N, at all 16 N (`analysis/checks-vs-aa5a538.txt`).
   - With the second argument, also against part 3's runs of R at N = 10, 50 and 150 (`analysis/checks-vs-part3-R.txt`).
   - This takes the place of a dump (the coordinator, 2026-12-02: no dump run; the SASS comparison in `compile/` and these CSVs are the
     output evidence);
5. **`e19_clock.py`** (unchanged): the SM clock inside the runs, per sweep (`analysis/clock-by-sweep.txt`).

## How the scripts were tested (no GPU)

- **The report, on the committed records** (scratch/retime-94fd215/selftest/):
  - with the aa5a538 window as both "aa5a538" and "new", `e19_retime_report.py` reproduces the aa5a538 re-time's
    `analysis/retime-summary.csv` in every field the two share: 2,496 values of 96 cells x 26 fields (old, 304492a and new: medians,
    minima, maxima, spreads; new vs 304492a and new vs old with exceeds, overlap and flag; the bounds; the warm-up), 0 different; its new
    vs aa5a538 is 0 in all 96 cells.
- **The checks CSVs:** `e19_checks_compare.py` finds the aa5a538 window's 64 runs identical to themselves (64 of 64).
- **The mock suite** (`scratch/win4090/mock/run_mock_tests_94fd215.sh`, 2026-12-06 19:33:09-19:34:05): **21 of 21 tests passed**.
  - It is the aa5a538 suite (`run_mock_tests_aa5a538.sh`) for this folder, with the stub binary `mock/bin/94fd215/e19_crop_sweep_cu`
    (the aa5a538 stub carrying FKL 94fd215; it copies side B's CSVs of the 304492a re-time).
  - The window tests:
    - GUARD_ONLY;
    - a complete window of 64 stub runs;
    - a failed run in the middle of a sweep (it stops there);
    - a build record without the manifest's line (refused);
    - a binary that carries FKL aa5a538 instead of 94fd215 (the aa5a538 stub; refused);
    - a GPU entry without a name, with the run's PID (passes) and with another PID (stops).
  - after.sh on the complete mock window:
    - the provenance (FKL 94fd215);
    - the differences file, identical to the aa5a538 re-time's and to side B's;
    - the checks, 64 of 64 identical to the aa5a538 window's and 12 of 12 to part 3's R;
    - the clock, with part 3's window and without it.
  - after.sh refused a stopped window, and a second argument that is not part 3's window.
  - It ran at nice 19 on build cores, with CUDA_VISIBLE_DEVICES empty.

## Provenance

- **Repository:** fkl-benchmarks main 1bda381475430e2615601a30b888e7eb4211c7d2, the merge of #100 (this folder's scripts) after #99
  (results/rx9060/ only) and #97 (9ca4d50, the pin move to FKL 94fd215). All 128 CSVs name it in their "# repo:" lines, with no -dirty,
  and FKL 94fd215ea83d1c598b0b0a05d1c68db3f27aa55a in their "# fkl:" lines (`analysis/provenance.txt`). cvGPUSpeedup 6d26c65, FastNPP
  a1b5e24.
- **Build:** `scripts-used/build.sh 1bda381475430e2615601a30b888e7eb4211c7d2 e19`, 2026-12-06 19:40:30 to 19:40:58, compile only
  (`compile/`). The checkout was `worktrees/fkl-benchmarks-win4090` at 1bda381, clean, with its submodules at their gitlinks; its
  previous build (#91's binary, be797494...) was moved to `build/local-rtx4090-f0a50dc` first, and its untracked copies of #91's outputs
  (611 files, each identical to main's) to scratch.
  - e19_crop_sweep_cu has sha256 0eb99858cafb401e35a24451feba253a3a4aa7777a48bde6ed219b1d96eabeff (`binaries.sha256`).
  - The FKLB_* options are the reference build's, plus FKLB_BUILD_CROSS_LIBRARY and FKLB_VFHF_POINTS (at their defaults), which only
    this tree has.
- **The code fact:** at aa5a538, fkl_batch's 16 kernels were FKL's MorphologyDPP and fkl_loop's kernel FKL's LinearFilterDPP (the aa5a538
  re-time's `compile/sass-e19-part3-R-vs-main.csv`); at 94fd215 all 17 are FKL's StencilDPP (`compile/sass-e19-pretime-B-vs-main.csv`).
  fkl_batch's box blur is now a StencilDPP.
- **The code against STENCIL-PRETIME's build B** (#97 at 55bbba3 with FKL e963d96, whose tree is 94fd215's; sha256
  9056471be5ac04c80846349dd5f513547e6e8fd034543c7408306b348115b57b, out of the record):
  - **SASS** (`compile/sass-e19-pretime-B-vs-main.txt` and `.csv`, by build.sh): 18 of 18 kernels identical: fkl_batch's 16 and fkl_loop's
    1 (StencilDPP), and gpuSpin, which pairs by its demangled name (nvcc's hash in its anonymous-namespace name differs per compile).
  - **Host code** (`compile/host-e19-pretime-B-vs-main.txt`, `.csv`, `-intervals.csv` and `-diffs.txt`): 700 of 700 functions pair; 687 are
    identical, and the other 13 differ only by the build path's length (immediates smaller by 5 here: `fkl-benchmarks-stencil-head`
    against `fkl-benchmarks-win4090`). Every timed interval is identical, with identical callees: 16 clock and 17 event.
    - The command, after build.sh, on the copies build.sh made for the SASS comparison (`scratch/win4090/sass-e19-1bda381/{A,B}`; the
      scripts are in scratch/, out of the record): `host_compare435.py --tools scratch/pr435/analysis --sass-tools scripts --no-rename
      --intervals --path-delta -5 A/e19_crop_sweep_cu B/e19_crop_sweep_cu` (scratch/pin-435/host_compare435.py, nice 19,
      CUDA_VISIBLE_DEVICES empty). A first run without `--path-delta` gave the same 13 functions, differing only in those immediates.
- **E20 at the new pin** (not in this record; scratch/retime-94fd215/e20/): e20_reductions_cu of main 1bda381 against the E20 window's
  binary (61f8978, sha256 3c5e0878...): SASS 40 of 40 kernels identical; host code 542 of 542 functions identical, timed intervals
  identical.
- **Toolchain and GPU:** nvcc 13.4.92 (sm_89); the RTX 4090 at nvidia-smi index 1.

## The window as it ran (2026-12-06, main 1bda381)

The coordinator's GRANTED came after fkl-reduce's QUIET (19:42:24). The times are from `window/window-console.txt`. The window started at
19:42:45 and logged "ended (GPU steps)" at 19:54:37, 11 min 52 s.
- All 64 runs had:
  - exit 0, 3 CSVs, no INCOMPLETE, no nan, and "checks passed";
  - 0 monitor lines;
  - a `run-pids.txt` with 2 processes: the root and the binary.
- The sweeps (from the first run's start to the "sweep ... done" line):
  - warmup 19:44:21 to 19:47:53 (the first idle wait, before warmup/N001, took 96 s);
  - quiet-run1 19:47:58 to 19:50:15;
  - quiet-run2 19:50:20 to 19:52:41;
  - quiet-run3 19:52:46 to 19:54:37.
- The runs took 233 s in all, and the idle waits 472 s.
- `window/gpu_clocks.csv` ends at 19:54:37.507, in the second of the end line.

**after.sh** (`scripts-used/after.sh <this folder>`, without part 3's window, 2026-12-06 after the window, exit 0) wrote every output file
of `analysis/` and `differences/`.

**No dump run**, as in the aa5a538 re-time. The output evidence is the timed binary's SASS (18 of 18) and host code against STENCIL-PRETIME's
build B, whose E19 dumps STENCIL-CUDA found byte-identical to main 1b04233's (FKL aa5a538; 56 of 56, scratch/stencil-cuda/, out of the
record), and the checks CSVs below.

## Results

All of these come from `analysis/` and `differences/`:
- **new** is this window (quiet-run1 to quiet-run3);
- **aa5a538** is `../e19-crop-sweep-retime-aa5a538/window`;
- **304492a** is side B of `../e19-crop-sweep-retime-304492a/window`;
- **old** is `../e19-crop-sweep`.
Data only. A flag is a GPU-bound change above 3 % or a host-bound change above 5 %. **No cause is shown for the timing.**

**Against aa5a538:** 32 flags, all of them fkl_batch (16 N x 2 intervals).
- 36 of the 96 changes exceed the larger spread; 35 of them have ranges that do not overlap.
- fkl_batch whole_call: -11.56 % to -16.32 % at N >= 10, and -6.05 % at N = 1.
- fkl_batch kernel_only: -11.13 % to -17.21 % at N >= 10, and -6.35 % at N = 1.
- opencv_cuda: -0.18 % to +0.70 %, no flag. npp: -0.23 % to +0.16 %, no flag. The four of them that exceed the larger spread: N = 20 npp
  whole_call -0.09 %, N = 70 opencv_cuda whole_call +0.25 %, N = 70 npp whole_call +0.16 %, N = 120 npp kernel_only +0.02 %.

**Against 304492a:** 31 flags, all of them fkl_batch.
- 90 of the 96 changes exceed the larger spread, all 90 with ranges that do not overlap.
- fkl_batch whole_call: -10.92 % to -14.95 % at N >= 10, and -4.44 % at N = 1 (host-bound, not flagged).
- fkl_batch kernel_only: -11.16 % to -16.29 % at N >= 10, and -8.98 % at N = 1.
- opencv_cuda: -2.19 % to +0.34 %. npp: -1.25 % to +0.29 %. No flag.

**Against old:** 33 flags.
- fkl_batch: all 32 numbers. whole_call -9.40 % to -13.81 % at N >= 10, -20.23 % at N = 1; kernel_only -11.14 % to -15.11 % at N >= 10,
  -23.60 % at N = 1.
- opencv_cuda N = 1 kernel_only: +6.07 % (host-bound).
- 61 of the 96 changes exceed the larger spread; 58 of them have ranges that do not overlap.

**fkl_batch**, us (spread); the other 64 rows are in `analysis/retime-table.md`, and every value is in `analysis/retime-summary.csv`:

| N | interval | old | 304492a | aa5a538 | new 94fd215 | new vs aa5a538 | new vs 304492a | bound (new) |
|---|---|---|---|---|---|---|---|---|
| 1 | whole_call | 4.71 (1.61 %) | 3.93 (0.67 %) | 4.00 (2.77 %) | 3.76 (1.61 %) | -6.05 % (exceeds, no overlap; flag) | -4.44 % (exceeds, no overlap) | host-bound |
| 1 | kernel_only | 4.13 (0.94 %) | 3.46 (1.57 %) | 3.37 (0.50 %) | 3.15 (5.41 %) | -6.35 % (exceeds, no overlap; flag) | -8.98 % (exceeds, no overlap; flag) | host-bound |
| 10 | whole_call | 9.59 (1.00 %) | 9.75 (0.50 %) | 9.82 (0.36 %) | 8.69 (0.49 %) | -11.56 % (exceeds, no overlap; flag) | -10.92 % (exceeds, no overlap; flag) | host-bound |
| 10 | kernel_only | 9.22 (0.09 %) | 9.22 (0.09 %) | 9.22 (0.06 %) | 8.19 (0.02 %) | -11.13 % (exceeds, no overlap; flag) | -11.16 % (exceeds, no overlap; flag) | host-bound |
| 50 | whole_call | 34.33 (0.21 %) | 34.75 (0.17 %) | 35.56 (0.28 %) | 30.15 (0.57 %) | -15.20 % (exceeds, no overlap; flag) | -13.22 % (exceeds, no overlap; flag) | GPU-bound |
| 50 | kernel_only | 34.22 (0.50 %) | 34.82 (0.00 %) | 34.83 (0.05 %) | 29.69 (0.24 %) | -14.77 % (exceeds, no overlap; flag) | -14.74 % (exceeds, no overlap; flag) | GPU-bound |
| 100 | whole_call | 65.35 (0.20 %) | 66.27 (0.06 %) | 67.34 (0.20 %) | 56.44 (0.10 %) | -16.19 % (exceeds, no overlap; flag) | -14.85 % (exceeds, no overlap; flag) | GPU-bound |
| 100 | kernel_only | 64.98 (0.34 %) | 65.62 (0.03 %) | 66.52 (0.06 %) | 55.30 (0.01 %) | -16.86 % (exceeds, no overlap; flag) | -15.73 % (exceeds, no overlap; flag) | GPU-bound |
| 150 | whole_call | 96.08 (0.54 %) | 97.34 (0.03 %) | 98.91 (0.10 %) | 82.93 (0.22 %) | -16.16 % (exceeds, no overlap; flag) | -14.81 % (exceeds, no overlap; flag) | GPU-bound |
| 150 | kernel_only | 95.51 (0.22 %) | 96.81 (0.13 %) | 97.43 (0.15 %) | 81.08 (0.14 %) | -16.78 % (exceeds, no overlap; flag) | -16.25 % (exceeds, no overlap; flag) | GPU-bound |

Every N from 1 to 150 is in `analysis/retime-table.md`. The bound (new): host-bound at N = 1 to 30, GPU-bound at N = 40 to 150 (whole_call
over kernel_only within 3 % of 1).

**The ratios**, the median of the per-sweep ratios, whole_call (`analysis/retime-report.txt` has kernel_only and every N):

| N | opencv_cuda / fkl_batch: old, 304492a, aa5a538, new | npp / fkl_batch: old, 304492a, aa5a538, new |
|---|---|---|
| 1 | 2.060, 2.493, 2.474, 2.621 | 1.799, 2.141, 2.133, 2.249 |
| 10 | 8.422, 8.354, 8.215, 9.297 | 7.560, 7.481, 7.382, 8.350 |
| 50 | 11.550, 11.515, 11.128, 13.161 | 10.395, 10.340, 10.021, 11.833 |
| 100 | 12.306, 12.237, 11.919, 14.190 | 10.920, 10.853, 10.631, 12.672 |
| 150 | 13.059, 13.050, 12.707, 15.146 | 11.460, 11.433, 11.152, 13.301 |

**The checks** (`analysis/checks-vs-aa5a538.txt`):
- every run reports "checks passed", with every check line ok = yes;
- each run's checks CSV, without the "#" lines, is identical to the aa5a538 window's runs of the same N: 64 of 64, at all 16 N. The
  aa5a538 window's 4 runs of each N are identical to each other;
- these lines are also the same for the aa5a538 build. They show that the checks agree, not which build ran.

**The differences** (`differences/`):
- per N, fkl_batch's tensor against opencv_cuda and npp is the same in all 4 sweeps (`consistency.txt`);
- `e19_crop_sweep_differences.csv` is identical to the aa5a538 re-time's (`vs-aa5a538.txt`) and to side B's at FKL 304492a
  (`vs-304492a-B.txt`);
- the largest difference is 1.0000159 to 1.11112232 grey levels against opencv_cuda, and 0.888892382 against npp.

**The SM clock** inside the runs (nvidia-smi every 100 ms; `analysis/clock-by-sweep.txt`). The shares here are at fixed clocks. In this
window 2,700 MHz appears only in the warm-up sweep: `window/gpu_clocks.csv` holds 333 readings at 2,700 MHz, all from 19:44:22.8 to
19:46:29.6; e19_clock.py counts 275 of them inside runs (it gives every run the readings from its start to 1 s after its end, so a reading
between two runs can count in both).

| | readings | at 2685 MHz | at 2670 to 2700 MHz |
|---|---|---|---|
| new: warmup | 738 | 24.8 % | 62.1 % (37.3 % at 2700) |
| new: quiet-run1 | 748 | 65.9 % | 65.9 % |
| new: quiet-run2 | 709 | 62.6 % | 62.6 % |
| new: quiet-run3 | 745 | 66.2 % | 66.2 % |
| new: quiet 1-3 | 2202 | 64.9 % | 64.9 % |
| aa5a538: quiet 1-3 | 2267 | 62.2 % | 63.1 % |

- new, all readings inside runs (MHz: readings): {210: 580, 225: 17, 240: 19, 255: 5, 270: 8, 300: 5, 330: 3, 2550: 415, 2685: 1613, 2700: 275}
