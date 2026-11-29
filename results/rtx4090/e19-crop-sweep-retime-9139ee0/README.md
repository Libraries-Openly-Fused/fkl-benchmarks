# The E19 crop sweep timed again at main with FKL 9139ee0 (RTX 4090), against FKL 304492a and the original record

**Status: prepared, not run.** This folder holds the window script and the analysis scripts. The window runs only after the E20 pull
request has merged into main, from the same clean checkout of that main commit as `../e20-reductions/`, and only on the coordinator's
GRANTED. The sections "Provenance" and "Results" are written after the window.

Decision: Oscar, 2026-11-28 (the coordinator's Q30): E19 stays in the paper beside E20; after #81 and the E20 pull request merge, the E19
re-time on the RTX 4090 runs from main. Task WIN-4090.

## What changed since the 304492a re-time

- **FKL 9139ee0** is 304492a with #439 (RGB2Gray always gives the luminance as a float) and #437 (ReduceDPP) merged.
- **fkl-benchmarks #81** ported the E19 programs: the fkl rows' grey is RGB2Gray, then SaturateCast<float, uchar>, then Cast<uchar, float>.
  So the grey is the same 8-bit value as before, held in a float.
- **PIN-PRE-CUDA** (2026-11-28) compared the code, compile only:
  - opencv_cuda and npp: the kernels and the host code of these rows are identical;
  - fkl_batch, 16 kernels: 544 → 536 instructions and 40 → 31 registers at every N, and its call lambda differs at every N;
  - fkl_loop, 1 kernel: 704 → 688 instructions; its lambda differs at N = 20, 40 and 50 (fkl_loop is not in the paper).

## The window (`window-script.sh`)

ONE binary: `e19_crop_sweep_cu`, built by `../e20-reductions/scripts-used/build.sh <main commit> e19` (compile only), whose record is
`compile/` of this folder. It carries the main commit and FKL 9139ee0.

The protocol is the record's, as RT-1 (`../e19-crop-sweep-retime-304492a/window-script.sh`) ran it:
- **a sweep** is 16 processes, one per N (E19_CROPS = 1, 10, 20, ..., 150), in ascending order;
- **every process** is a complete run: the checks, then whole_call and kernel_only of fkl_loop, fkl_batch, opencv_cuda and npp;
- **the sweeps:** `warmup` (not used), then `quiet-run1`, `quiet-run2` and `quiet-run3`, 64 runs in all. No nsys sweep (as RT-1).

**The guards** are RT-1's, with the differences of `../e20-reductions/README.md`:
- the binary's commits are checked against the checkout's HEAD, a commit of main's first-parent history;
- the manifest must match build.sh's record, in place of a committed manifest;
- the lock `scratch/gpu-window.lock`, and the CUDA 13.4 libraries.

What the window does around every run:
- wait_idle before every run, a monitor during it (every 2 s), and still_quiet after it;
- every E19_* variable unset (no dump, no profile, the default 5 ms spin);
- the window stops at the first run that fails its checks (also any check line not ok = yes), exits non-zero or leaves an incomplete CSV
  or a nan.

**No nsys sweep**, as RT-1 (the coordinator, 2026-11-28: RT-1's protocol exactly, so that old, B and new are measured the same way; the paper
uses the whole-call numbers). The original record had one.

**One grant with the E20 window:** this window runs right after it, in the same command (`../e20-reductions/README.md`).

**Expected length:** about 11 to 15 minutes. RT-1's 128 runs took 22 min 18 s (465 s of runs, 860 s of idle waits); half of that is 64 runs.

## After the window (`scripts-used/after.sh`, CPU only, nice 19)

It analyses nothing unless the window ended cleanly ("ended (GPU steps)", no "STOPPED", all 64 runs exited 0). Then:
- **the provenance** of the 128 CSVs: one repository commit, and FKL 9139ee0 (`analysis/provenance.txt`);
- **`e19_retime_report.py`** compares new (this window) with B (side B of `../e19-crop-sweep-retime-304492a/window`, FKL 304492a) and with
  old (`../e19-crop-sweep`), for every N, row (fkl_batch, opencv_cuda, npp) and interval:
  - the medians and spreads of the three quiet sweeps;
  - new vs B and new vs old: the change in %, whether it exceeds the larger spread, whether the ranges overlap, the bound, and the flag
    (GPU-bound above 3 %, host-bound above 5 %);
  - the ratios opencv_cuda / fkl_batch and npp / fkl_batch;
  - outputs: `analysis/retime-report.txt`, `retime-summary.csv` and `retime-table.md`;
- **`rt1_differences.py`** (RT-1's, unchanged): per N, the largest difference of fkl_batch's tensor from each baseline, the same in every
  sweep (`differences/`). The file is then compared with side B's (`differences/vs-304492a-B.txt`: identical, or the rows that differ).

## How the scripts were tested (no GPU)

- **The mock suite** (`scratch/win4090/mock/run_mock_tests.sh`, 2026-11-29 09:31:56-09:33:19): **19 of 19 tests passed**, three of them
  for this window. They were GUARD_ONLY, a complete window of 64 stub runs, and a failed run in the middle of a sweep (it stops there). It
  ran at nice 19 on build cores, with CUDA_VISIBLE_DEVICES empty, using stubs of the binary (the 304492a record's side B files) and of
  nvidia-smi. after.sh ran on the complete mock window and found its differences file identical to side B's; it refused the stopped one.
- **The self-test on the 304492a re-time's own record:**
  - with its side A as "new", `e19_retime_report.py` reproduces RT-1's `analysis/retime-summary.csv` in all 1,152 values (96 cells x 12
    fields: medians, spreads, A vs old, exceeds, overlap, flag, bound, warm-up);
  - with its side B as "new", every new vs B change is 0;
  - `rt1_differences.py` on its side B gives `differences-B/e19_crop_sweep_differences.csv` byte for byte.

## Provenance (after the window)

## Results (after the window)
