# The E19 crop sweep timed again at main with FKL 9139ee0 (RTX 4090), against FKL 304492a and the original record

**Status: run on 2026-11-29 from main 697e578, 11:07:39 to 11:20:31. The window ended cleanly: 64 of 64 runs, with 0 monitor lines.**
Data only. fkl_batch is 12 % to 21 % slower than side B (FKL 304492a) at every N, with every one of its 32 cells flagged; opencv_cuda
and npp are within -2.29 % to +0.51 % of B. No cause is shown for the timing (see "Results").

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

- **The mock suite with the scripts that ran (main 697e578, after #84 and #85): 32 of 32 tests passed** (2026-11-29 11:00:27-11:03:07).
  This includes the tests of the guard by PID (a GPU entry without a name, with the run's PID and with another PID) and of this window's own
  build record (a record without the manifest's line is refused). The earlier run, before those changes:
- **The mock suite** (`scratch/win4090/mock/run_mock_tests.sh`, 2026-11-29 09:31:56-09:33:19): **19 of 19 tests passed**, three of them
  for this window. They were GUARD_ONLY, a complete window of 64 stub runs, and a failed run in the middle of a sweep (it stops there). It
  ran at nice 19 on build cores, with CUDA_VISIBLE_DEVICES empty, using stubs of the binary (the 304492a record's side B files) and of
  nvidia-smi. after.sh ran on the complete mock window and found its differences file identical to side B's; it refused the stopped one.
- **The self-test on the 304492a re-time's own record:**
  - with its side A as "new", `e19_retime_report.py` reproduces RT-1's `analysis/retime-summary.csv` in all 1,152 values (96 cells x 12
    fields: medians, spreads, A vs old, exceeds, overlap, flag, bound, warm-up);
  - with its side B as "new", every new vs B change is 0;
  - `rt1_differences.py` on its side B gives `differences-B/e19_crop_sweep_differences.csv` byte for byte.

## Provenance

- **Repository:** fkl-benchmarks main 697e578e31640ec2098d620e8765816861067403, the merge of #85 (after #84). All 128 CSVs name it in
  their "# repo:" lines, and FKL 9139ee0cab55e67fd80c8eff8f50507f1fd5a0a3 in their "# fkl:" lines (`analysis/provenance.txt`).
  cvGPUSpeedup 6d26c65, FastNPP a1b5e24.
- **Build:** `../e20-reductions/scripts-used/build.sh 697e578e31640ec2098d620e8765816861067403 e19`, 2026-11-29 11:05:11 to 11:05:39,
  compile only (`compile/`).
  - e19_crop_sweep_cu has sha256 896b5650ea35c2ae1179d0a567180304ec6e33da3fa9d21fe6ad835ef1e53703 (`binaries.sha256`).
  - The FKLB_* options are the reference build's, plus FKLB_VFHF_POINTS (at its default), which only this build has.
  - Its sm_89 SASS is identical to PIN-PRE-CUDA's build (#81's sources with FKL 9139ee0): 18 of 18 kernels
    (`compile/sass-e19-pin-pre-vs-main.txt`).
- **Against the 61f8978 build of the same sources** (e19_crop_sweep_cu sha256 595270b2eac13a9a4a4386747a5c0694539bd97aa6d792c2d813d47fdf6e8fea,
  kept out of the record on this machine): both are 2,303,352 bytes, and 62 bytes differ, all in three fields:
  - the main commit string (40 bytes in .rodata);
  - the GNU build ID (20 bytes of .note.gnu.build-id);
  - 8 hex digits in the name of nvcc's temporary file in .strtab (`tmpxft_002a3650_...` against `tmpxft_002b6b3e_...`).
  With those three masked, the files are identical: sha256 9e20dd85384e15dda99491ecaf8ffe8aa06721095f8cbc93a3d37126b607507f for both
  (`compile/binary-vs-61f8978-three-fields-masked.txt`, `scripts-used/e19_binary_compare.py`). Masking the commit string alone does not
  make them identical (`compile/binary-vs-61f8978-commit-masked.txt`).
- **Toolchain and GPU:** nvcc 13.4.92 (sm_89); the RTX 4090 at nvidia-smi index 1; driver 610.43.02.
- **An earlier attempt:** from main 61f8978, 2026-11-29 10:31:02 to 10:33:13. It stopped after warmup/N120 (13 warm-up runs, not used),
  because its monitor counted a GPU entry without a name ("2774762, [No data]", 10:33:09) as another job. Its folder is out of the record
  (`scratch/win4090/e19-window-stopped-61f8978/`). #84 then made the guard exact by PID, and #85 gave this window its own build record.

## The window as it ran (2026-11-29, main 697e578)

The times are from `window/window-console.txt`. The window started at 11:07:39 and logged "ended (GPU steps)" at 11:20:31, 12 min 52 s.
- All 64 runs: exit 0, 3 CSVs, no INCOMPLETE, no nan, "checks passed", and 0 monitor lines.
- Each run's `run-pids.txt` holds 2 processes: the root and one descendant, the binary.
- The sweeps:
  - warmup 11:07:39 to 11:10:20;
  - quiet-run1 11:10:36 to 11:13:48;
  - quiet-run2 11:13:53 to 11:16:50;
  - quiet-run3 11:17:15 to 11:20:27.
- The runs took 2 to 5 s each, 233 s in all, and the idle waits 530 s in all.
- `window/gpu_clocks.csv` ends at 11:20:27.535, about 3.5 s before the end line (11:20:31). The cause is not known.

## Results

All of these come from `analysis/` and `differences/`. new is this window (quiet-run1 to quiet-run3). B is side B of
`../e19-crop-sweep-retime-304492a/window` (FKL 304492a). old is `../e19-crop-sweep`. Data only.

**Flags against B** (GPU-bound above 3 %, host-bound above 5 %): 32, all of them fkl_batch (16 N x 2 intervals).
- 93 of the 96 changes exceed the larger spread, and all 93 have ranges that do not overlap.
- fkl_batch whole_call: +16.66 % to +20.92 % at N >= 10, and +12.00 % at N = 1.
- fkl_batch kernel_only: +17.90 % to +20.80 % at N >= 10, and +18.28 % at N = 1.
- opencv_cuda and npp: within -2.29 % to +0.51 % of B, with no flag.

**Flags against old:** 31, all fkl_batch.
- fkl_batch whole_call: -6.50 % at N = 1, and +18.66 % to +23.06 % at N >= 10.
- fkl_batch kernel_only: -0.72 % to +21.72 %.
- opencv_cuda: -0.18 % to +0.73 % (kernel_only up to +4.82 %, at N = 1).
- npp: -0.86 % to +0.22 %.

**fkl_batch**, us (spread); the other 64 rows are in `analysis/retime-table.md`, and every value is in `analysis/retime-summary.csv`:

| N | row, interval | old, us (spread) | B 304492a, us (spread) | new 9139ee0, us (spread) | new vs B | exceeds? | new vs old | exceeds? | bound (new) | flag |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | fkl_batch whole_call | 4.71 (1.61 %) | 3.93 (0.67 %) | 4.41 (0.99 %) | +12.00 % | yes (no overlap) | -6.50 % | yes (no overlap) | host-bound | new vs B, new vs old |
| 1 | fkl_batch kernel_only | 4.13 (0.94 %) | 3.46 (1.57 %) | 4.10 (0.00 %) | +18.28 % | yes (no overlap) | -0.72 % | no (no overlap) | host-bound | new vs B |
| 10 | fkl_batch whole_call | 9.59 (1.00 %) | 9.75 (0.50 %) | 11.38 (0.35 %) | +16.66 % | yes (no overlap) | +18.66 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 10 | fkl_batch kernel_only | 9.22 (0.09 %) | 9.22 (0.09 %) | 11.14 (0.12 %) | +20.80 % | yes (no overlap) | +20.83 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 20 | fkl_batch whole_call | 15.81 (0.68 %) | 16.07 (0.23 %) | 19.22 (0.55 %) | +19.61 % | yes (no overlap) | +21.58 % | yes (no overlap) | host-bound | new vs B, new vs old |
| 20 | fkl_batch kernel_only | 15.38 (0.15 %) | 15.56 (0.38 %) | 18.44 (0.04 %) | +18.57 % | yes (no overlap) | +19.92 % | yes (no overlap) | host-bound | new vs B, new vs old |
| 30 | fkl_batch whole_call | 22.04 (0.55 %) | 22.33 (0.45 %) | 26.80 (0.72 %) | +20.03 % | yes (no overlap) | +21.59 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 30 | fkl_batch kernel_only | 21.70 (0.13 %) | 22.28 (0.32 %) | 26.42 (0.12 %) | +18.57 % | yes (no overlap) | +21.72 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 40 | fkl_batch whole_call | 28.22 (0.99 %) | 28.66 (0.19 %) | 34.27 (0.08 %) | +19.58 % | yes (no overlap) | +21.47 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 40 | fkl_batch kernel_only | 28.01 (0.26 %) | 28.67 (0.00 %) | 33.80 (0.02 %) | +17.90 % | yes (no overlap) | +20.69 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 50 | fkl_batch whole_call | 34.33 (0.21 %) | 34.75 (0.17 %) | 41.75 (0.05 %) | +20.16 % | yes (no overlap) | +21.61 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 50 | fkl_batch kernel_only | 34.22 (0.50 %) | 34.82 (0.00 %) | 41.14 (0.13 %) | +18.17 % | yes (no overlap) | +20.24 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 60 | fkl_batch whole_call | 40.61 (0.15 %) | 41.04 (0.19 %) | 49.62 (1.29 %) | +20.92 % | yes (no overlap) | +22.20 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 60 | fkl_batch kernel_only | 40.46 (0.27 %) | 40.96 (0.02 %) | 49.12 (0.06 %) | +19.91 % | yes (no overlap) | +21.40 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 70 | fkl_batch whole_call | 46.77 (0.17 %) | 47.28 (0.03 %) | 57.16 (0.17 %) | +20.89 % | yes (no overlap) | +22.21 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 70 | fkl_batch kernel_only | 46.79 (0.28 %) | 47.11 (0.01 %) | 56.32 (0.01 %) | +19.55 % | yes (no overlap) | +20.38 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 80 | fkl_batch whole_call | 52.58 (0.26 %) | 53.65 (1.12 %) | 64.71 (0.15 %) | +20.61 % | yes (no overlap) | +23.06 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 80 | fkl_batch kernel_only | 52.71 (0.28 %) | 53.26 (0.01 %) | 63.56 (0.05 %) | +19.34 % | yes (no overlap) | +20.59 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 90 | fkl_batch whole_call | 59.02 (0.68 %) | 60.22 (0.09 %) | 72.32 (0.18 %) | +20.09 % | yes (no overlap) | +22.52 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 90 | fkl_batch kernel_only | 58.75 (0.06 %) | 59.43 (0.03 %) | 71.16 (0.36 %) | +19.74 % | yes (no overlap) | +21.12 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 100 | fkl_batch whole_call | 65.35 (0.20 %) | 66.27 (0.06 %) | 79.56 (0.06 %) | +20.05 % | yes (no overlap) | +21.75 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 100 | fkl_batch kernel_only | 64.98 (0.34 %) | 65.62 (0.03 %) | 78.82 (0.07 %) | +20.11 % | yes (no overlap) | +21.29 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 110 | fkl_batch whole_call | 71.52 (0.20 %) | 72.47 (0.04 %) | 87.16 (0.05 %) | +20.27 % | yes (no overlap) | +21.87 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 110 | fkl_batch kernel_only | 71.00 (0.10 %) | 71.80 (0.12 %) | 86.03 (0.02 %) | +19.81 % | yes (no overlap) | +21.16 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 120 | fkl_batch whole_call | 77.67 (0.05 %) | 78.67 (0.09 %) | 94.78 (0.17 %) | +20.49 % | yes (no overlap) | +22.03 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 120 | fkl_batch kernel_only | 77.06 (0.14 %) | 77.95 (0.07 %) | 93.23 (0.04 %) | +19.61 % | yes (no overlap) | +20.98 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 130 | fkl_batch whole_call | 83.84 (0.08 %) | 85.04 (0.18 %) | 102.30 (0.12 %) | +20.30 % | yes (no overlap) | +22.02 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 130 | fkl_batch kernel_only | 83.27 (0.20 %) | 84.14 (0.01 %) | 100.73 (0.15 %) | +19.71 % | yes (no overlap) | +20.96 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 140 | fkl_batch whole_call | 89.92 (0.13 %) | 91.16 (0.03 %) | 109.85 (0.13 %) | +20.50 % | yes (no overlap) | +22.15 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 140 | fkl_batch kernel_only | 89.33 (0.20 %) | 90.43 (0.14 %) | 108.43 (0.14 %) | +19.91 % | yes (no overlap) | +21.39 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 150 | fkl_batch whole_call | 96.08 (0.54 %) | 97.34 (0.03 %) | 117.28 (0.04 %) | +20.49 % | yes (no overlap) | +22.07 % | yes (no overlap) | GPU-bound | new vs B, new vs old |
| 150 | fkl_batch kernel_only | 95.51 (0.22 %) | 96.81 (0.13 %) | 115.72 (0.05 %) | +19.53 % | yes (no overlap) | +21.15 % | yes (no overlap) | GPU-bound | new vs B, new vs old |

**The ratios**, the median of the per-sweep ratios, whole_call (`analysis/retime-report.txt` has kernel_only and every N):

| N | opencv_cuda / fkl_batch: old, B, new | npp / fkl_batch: old, B, new |
|---|---|---|
| 1 | 2.060, 2.493, 2.227 | 1.799, 2.141, 1.924 |
| 10 | 8.422, 8.354, 7.111 | 7.560, 7.481, 6.377 |
| 50 | 11.550, 11.515, 9.485 | 10.395, 10.340, 8.537 |
| 100 | 12.306, 12.237, 10.086 | 10.920, 10.853, 8.979 |
| 150 | 13.059, 13.050, 10.688 | 11.460, 11.433, 9.398 |

**The differences** (`differences/`):
- per N, fkl_batch's tensor against opencv_cuda and npp is the same in all 4 sweeps (`consistency.txt`);
- `e19_crop_sweep_differences.csv` is identical to side B's at FKL 304492a (`vs-304492a-B.txt`);
- the largest difference is 1.0000159 to 1.11112232 grey levels against opencv_cuda, and 0.888892382 against npp.

**The SM clock** inside the runs (nvidia-smi every 100 ms; `scripts-used/e19_clock.py`, `analysis/clock-by-sweep.txt` and
`clock-by-sweep-304492a-B.txt`):

| new (697e578) | readings | at the highest |
|---|---|---|
| warmup | 717 | 64.7 % at 2685 MHz |
| quiet-run1 | 728 | 64.6 % at 2685 MHz |
| quiet-run2 | 730 | 65.8 % at 2685 MHz |
| quiet-run3 | 766 | 62.5 % at 2685 MHz |
| all | 2941 | 64.4 % at 2685 MHz |

| B (304492a) | readings | at the highest |
|---|---|---|
| warmup-B | 709 | 63.5 % at 2670 MHz |
| quiet-run1-B | 738 | 66.1 % at 2670 MHz |
| quiet-run2-B | 729 | 62.4 % at 2670 MHz |
| quiet-run3-B | 719 | 63.0 % at 2670 MHz |
| all | 2895 | 63.8 % at 2670 MHz |

- new, all readings (MHz: readings): {210: 552, 225: 7, 240: 7, 255: 18, 270: 12, 300: 5, 330: 1, 405: 1, 2550: 445, 2685: 1893}
- B, all readings: {210: 556, 225: 20, 240: 17, 255: 1, 270: 6, 285: 10, 300: 5, 2550: 429, 2580: 5, 2670: 1846}

**The code, from compile products** (no GPU run):
- **PIN-PRE-CUDA** (2026-11-28, compile only):
  - fkl_batch's 16 kernels changed between 304492a and 9139ee0: 544 -> 536 instructions and 40 -> 31 registers at every N, with
    shared 1,232 B and cbank0 unchanged;
  - its call lambda differs at all 16 N, for example 257 -> 305 instructions at N = 1 and 1,692 -> 1,898 at N = 150;
  - opencv_cuda's and npp's kernels and host code are identical.
- **The two binaries that were timed** (`compile/sass-e19-304492a-B-vs-697e578.txt` and `.csv`; `scripts-used/sass_identity_newops.py`
  with PIN-PRE's name rule for #81): side B's (sha256 acf58fc77f51d7551847041a63b59584dc8e28fd0dc156e63b737b13b51f62bc, out of the
  record) against this window's.
  - Of the 18 kernels, 1 is identical.
  - 16 are fkl_batch's (MorphologyDPP), each 544 -> 536 instructions and 40 -> 31 registers, with no stack, LDL or STL on either side.
    Every one of them has the same change in opcode counts (this window minus B): FSETP +21, IADD3 -16, IMAD -15, BRA +11, FADD +9,
    I2FP -8, ISETP -7, SEL -7, BSSY +6, BSYNC +6, LDG -6, F2I +4, FFMA -4, IMNMX -4, LOP3 +4, FSEL +3, I2F +3, IABS -3, FMUL -2, PRMT +2,
    STS -2, NOP -1, UIMAD -1, ULDC -1.
  - 1 is fkl_loop's (LinearFilterDPP; not compared in this record), 704 -> 688 instructions.
- **Side B's binary has the same SASS as PIN-PRE's 304492a build** (18 of 18 identical; `compile/sass-e19-304492a-B-vs-pinpre-base-522c5d4.txt`),
  so PIN-PRE's numbers are those of the binary that was timed in side B.

**No cause is shown for the timing.**
