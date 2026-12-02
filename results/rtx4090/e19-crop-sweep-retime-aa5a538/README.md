# The E19 crop sweep timed again at main with FKL aa5a538 (RTX 4090), against FKL 9139ee0, FKL 304492a and the original record

**Status: the scripts only. The window has not run yet.** This folder will become the record of the official RTX 4090 E19 re-time at
FKL aa5a538. It runs from fkl-benchmarks main after this folder's scripts merge, only after the coordinator's GRANTED.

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

(To be filled in after the build and the window.)
