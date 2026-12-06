# The E19 crop sweep timed again at main with FKL 94fd215 (RTX 4090), against FKL aa5a538, FKL 304492a and the original record

**Status: the scripts only. The window has not run yet.** This folder will become the record of the official RTX 4090 E19 re-time at
FKL 94fd215. It runs from fkl-benchmarks main after this folder's scripts merge, only after the coordinator's GRANTED.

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

(To be filled in after the build and the window.)
