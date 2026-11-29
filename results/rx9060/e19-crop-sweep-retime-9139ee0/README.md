# E19 crop sweep re-time on the RX 9060 at FKL 9139ee0: the window (main 61f8978)

This is the re-time of the E19 crop sweep after the pin move to FKL 9139ee0 (#81). 9139ee0 is LTS-C++17 with FKL #439 (RGB2Gray gives
a float) and #437 (ReduceDPP) merged. In the fkl rows the read chain is now the grey, then `SaturateCast<float, uchar>`, then
`Cast<uchar, float>`; this is the 8-bit grey patch of #81.

The new times are compared with two earlier timings of the same sweep:
- the 304492a re-time's B (`../e19-crop-sweep-retime-304492a/`);
- the record (`../e19-crop-sweep/`, "old").

## Decisions

- Oscar keeps E19 beside E20 in the paper. The coordinator session (fkl-bench-coordinator) relayed this on 2026-11-28.
- Oscar's rule of 2026-11-28, relayed by the coordinator session: "those branches should be merged to fkl-benchmark before running the
  benchmarks". So the binary is built from fkl-benchmarks main, from a clean checkout. Its build line carries the main commit and 9139ee0,
  with no -dirty.
- The coordinator's brief, the same day: the E19 sweep's own window protocol, compared with the 304492a record, and a dump check against
  the record's dumps.
- The coordinator session's GRANTED of 2026-11-29. The window ran E20 (`../e20-reductions/`), this re-time and the dump check, back to
  back, from one package.
- The coordinator session, 2026-11-29: this record states the flags as data.

## The scripts

- `window.sh`: the record's protocol (`../e19-crop-sweep/window.sh`) for one binary.
  - The sweeps: warmup, quiet-run1 to quiet-run3, then rocprofv3. Each sweep is 16 runs, N = 1, 10, ..., 150, in ascending order.
  - It has the guards of `../e19-crop-sweep-retime-304492a/window.sh`. It also stops if, during a run, the 100 ms sampler sees a CI job or
    another GPU process, as the E20 window does.
- `window-dumps.sh`: the checks step with `E19_DUMP`, 16 runs. It writes the five tensors of every N outside the repository.
- `analysis/post_window.sh`, run after the window, without the GPU:
  - the record's report and kernel scripts;
  - `analysis/retime_vs_records.py`, which compares the new times with the 304492a re-time's B and with the record (spread, exceeds, the
    3 % flag);
  - the dumps against the record's (`../e19-crop-sweep-phase1/analysis/dump-sha256.txt`).

  It was self-tested before the window on the 304492a re-time's own B window. Every change was +0.00 %, its paper-data was byte-identical,
  and the dumps matched, 80 of 80 files.

## The build (`compile/`, compile only)

The package is the same one as E20's (`../e20-reductions/compile/`, the same files).
- The source: a clean checkout of main `61f8978` (the merge of #82), with `external/fkl` at `9139ee0`. `git status --porcelain` showed
  0 lines.
- The build had 0 warnings. `e19_crop_sweep_hip` carries `61f8978` and `9139ee0`, with no `-dirty`. Its sha256 is `2605c833...`
  (`compile/package.txt`).
- Its device code is identical to the build of #82's earlier head cd813df (20 of 20 functions). That build was itself identical to the
  build checked against the FKL test merge, whose tree is 9139ee0's.

## The window (`window/` and `dump-check/window/`)

- It ran on 2026-11-29 (+01:00):
  - warmup 10:22:21–10:28:40;
  - quiet-run1 to 10:34:30;
  - quiet-run2 to 10:39:49;
  - quiet-run3 to 10:44:08;
  - rocprofv3 to 10:49:55.
- 80 of 80 runs exited 0. The 100 ms sampler (`window/gpu_clocks.csv`) saw no Runner.Worker and no other GPU process during any run.
- The dump check ran from 10:49:55 to 10:52:11: 16 of 16 runs.

## Identity (`summary/checks-identity.txt`, `dump-check/`)

- The checks CSV of every run is identical to the record's quiet-run1 checks CSV at the same N: 80 of 80.
- The dumps are equal to the record's (phase 1) line for line: 80 of 80 files (`dump-check/dump-sha256.txt`, `dump-check/dump-identity.txt`).
- The five files of every N are the first N planes of N = 150's: 16 of 16 (`dump-check/dump-prefix.txt`).
- `dump-check/between.csv` is equal to phase 1's.
- The dump-check runs' checks CSVs equal the record's quiet-run1: 16 of 16.
- `paper-data/e19_crop_sweep_differences.csv` is byte-identical to the 304492a re-time's (`paper-data/A/` and `paper-data/B/` there). It
  matches the dumps.

## Kernels and spin (`summary/kernels-retime.txt`, `summary/kernels-and-spin.tsv`)

- The expected kernels in 32 of 32 (N, row).
- The spin covers 100 of 100 iterations in 32 of 32.
- The kernels and the coverage are the same as in the 304492a re-time and in the record, in 32 of 32.
- The smallest margin is 2280 µs (rpp, N = 130).

## The times (`summary/retime-report.md`, `summary/retime.csv`)

The tables give, in ms, the median of the three quiet runs' means, with its spread.
- The two change columns are new vs 304492a and new vs old.
- **x**: the change is larger than the larger of the two spreads.
- **FLAG**: the change is above 3 %.

### fkl_batch whole_call

| N | old | 304492a | new | new vs 304492a | new vs old |
|--:|--:|--:|--:|--:|--:|
| 1 | 0.0137 (0.69 %) | 0.0138 (0.75 %) | 0.0140 (3.98 %) | +1.79 % | +2.61 % |
| 10 | 0.0521 (3.47 %) | 0.0526 (11.27 %) | 0.0527 (16.64 %) | +0.21 % | +1.01 % |
| 20 | 0.0808 (2.16 %) | 0.0786 (4.11 %) | 0.0888 (3.78 %) | +12.94 % x FLAG | +9.84 % x FLAG |
| 30 | 0.1116 (1.68 %) | 0.1095 (2.72 %) | 0.1235 (0.51 %) | +12.80 % x FLAG | +10.71 % x FLAG |
| 40 | 0.1448 (2.77 %) | 0.1439 (2.01 %) | 0.1603 (3.39 %) | +11.44 % x FLAG | +10.73 % x FLAG |
| 50 | 0.1786 (0.35 %) | 0.1785 (0.65 %) | 0.1956 (0.55 %) | +9.60 % x FLAG | +9.50 % x FLAG |
| 60 | 0.2123 (1.51 %) | 0.2118 (1.73 %) | 0.2341 (0.60 %) | +10.54 % x FLAG | +10.27 % x FLAG |
| 70 | 0.2541 (0.79 %) | 0.2535 (0.98 %) | 0.2763 (2.02 %) | +9.01 % x FLAG | +8.75 % x FLAG |
| 80 | 0.2924 (0.69 %) | 0.2906 (1.60 %) | 0.3211 (1.20 %) | +10.48 % x FLAG | +9.82 % x FLAG |
| 90 | 0.3256 (0.59 %) | 0.3233 (0.90 %) | 0.3607 (0.81 %) | +11.59 % x FLAG | +10.80 % x FLAG |
| 100 | 0.3615 (0.61 %) | 0.3595 (0.23 %) | 0.3940 (0.71 %) | +9.58 % x FLAG | +8.98 % x FLAG |
| 110 | 0.3916 (0.65 %) | 0.3932 (1.17 %) | 0.4298 (0.84 %) | +9.31 % x FLAG | +9.76 % x FLAG |
| 120 | 0.4288 (0.36 %) | 0.4277 (0.78 %) | 0.4692 (0.99 %) | +9.70 % x FLAG | +9.42 % x FLAG |
| 130 | 0.4597 (0.44 %) | 0.4606 (0.36 %) | 0.5054 (0.86 %) | +9.72 % x FLAG | +9.93 % x FLAG |
| 140 | 0.4909 (0.89 %) | 0.4903 (1.86 %) | 0.5378 (0.74 %) | +9.69 % x FLAG | +9.56 % x FLAG |
| 150 | 0.5211 (0.62 %) | 0.5241 (0.69 %) | 0.5749 (0.69 %) | +9.70 % x FLAG | +10.31 % x FLAG |

### fkl_batch kernel_only

| N | old | 304492a | new | new vs 304492a | new vs old |
|--:|--:|--:|--:|--:|--:|
| 1 | 0.0163 (0.49 %) | 0.0163 (0.51 %) | 0.0167 (0.27 %) | +2.60 % x | +2.85 % x |
| 10 | 0.0533 (4.43 %) | 0.0521 (8.66 %) | 0.0552 (24.01 %) | +5.82 % FLAG | +3.47 % FLAG |
| 20 | 0.0715 (0.11 %) | 0.0715 (1.04 %) | 0.0783 (0.52 %) | +9.50 % x FLAG | +9.42 % x FLAG |
| 30 | 0.1018 (0.17 %) | 0.1019 (0.52 %) | 0.1124 (0.13 %) | +10.22 % x FLAG | +10.34 % x FLAG |
| 40 | 0.1314 (0.79 %) | 0.1317 (0.12 %) | 0.1456 (0.06 %) | +10.54 % x FLAG | +10.81 % x FLAG |
| 50 | 0.1615 (0.15 %) | 0.1615 (0.68 %) | 0.1788 (0.03 %) | +10.72 % x FLAG | +10.69 % x FLAG |
| 60 | 0.1952 (0.22 %) | 0.1937 (0.23 %) | 0.2155 (0.38 %) | +11.26 % x FLAG | +10.40 % x FLAG |
| 70 | 0.2330 (0.43 %) | 0.2333 (0.76 %) | 0.2564 (2.52 %) | +9.92 % x FLAG | +10.06 % x FLAG |
| 80 | 0.2697 (0.68 %) | 0.2699 (0.97 %) | 0.2951 (0.30 %) | +9.36 % x FLAG | +9.41 % x FLAG |
| 90 | 0.3019 (0.30 %) | 0.3015 (0.38 %) | 0.3296 (0.58 %) | +9.33 % x FLAG | +9.19 % x FLAG |
| 100 | 0.3319 (0.57 %) | 0.3322 (0.28 %) | 0.3637 (0.06 %) | +9.48 % x FLAG | +9.59 % x FLAG |
| 110 | 0.3628 (0.09 %) | 0.3626 (0.21 %) | 0.3966 (0.06 %) | +9.38 % x FLAG | +9.31 % x FLAG |
| 120 | 0.3936 (0.13 %) | 0.3936 (0.14 %) | 0.4315 (0.23 %) | +9.63 % x FLAG | +9.61 % x FLAG |
| 130 | 0.4221 (0.23 %) | 0.4222 (0.15 %) | 0.4633 (0.10 %) | +9.73 % x FLAG | +9.74 % x FLAG |
| 140 | 0.4506 (0.09 %) | 0.4501 (1.31 %) | 0.4954 (0.31 %) | +10.05 % x FLAG | +9.95 % x FLAG |
| 150 | 0.4798 (0.29 %) | 0.4810 (3.07 %) | 0.5284 (0.57 %) | +9.85 % x FLAG | +10.14 % x FLAG |

### rpp

- whole_call:
  - N = 1: +4.42 % against 304492a and +13.05 % against old, FLAG. Both are within the spreads (8.95–23.52 %).
  - N = 10 to 150: −0.67 to +0.68 % against 304492a and −2.46 to +0.46 % against old, with no flag.
- kernel_only: −0.21 to +0.84 % against 304492a and −1.37 to +0.25 % against old at every N, with no flag.

### Summary of the flags

There are 30 flags against 304492a and 30 against old, of 64 (N, row, interval).
- 28 of each are fkl_batch at N ≥ 20:
  - whole_call +9.01 to +12.94 % against 304492a (+8.75 to +10.80 % against old);
  - kernel_only +9.33 to +11.26 % (+9.19 to +10.81 %).
  They all exceed the spreads.
- The other 2 are within their spreads: rpp whole_call at N = 1, and fkl_batch kernel_only at N = 10.
- rpp is unchanged at every N ≥ 10.

rpp / fkl_batch, the median of the per-run ratios (old / 304492a / new):
- whole_call: N = 20: 1.64 / 1.65 / 1.50; N = 50: 2.00 / 2.00 / 1.83; N = 150: 2.22 / 2.21 / 2.01.
- kernel_only: N = 150: 2.40 / 2.36 / 2.18.

`summary/retime-report.md` has every N.

**No cause is shown for the timing.**

## The code of the fkl_batch kernel (`resources/`, compile products only)

The script is `../e19-crop-sweep-retime-304492a/step0/e19_resources.py`, the 304492a record's own. It read the gfx1200 code objects of
three binaries:
- base81: the #81 base build (522c5d4 with FKL 304492a);
- head81: the #81 head build (95501bd with the FKL test merge, whose tree is 9139ee0's);
- window: this window's binary.

The results:
- `launchDPP_Kernel<MorphologyDPP, BatchRead<N>>`, the fkl_batch kernel, has **357 instructions in the window build** at every N. The
  304492a re-time's B build has **308** (from that record's `resources/e19-fkl-batch-resources.csv`).
- The #81 base build is listing-identical to B at all 16 N, and the #81 head build is identical to the window's at all 16 N.
- VGPRs (10, 16 allocated), SGPRs (38), LDS (1232 B), scratch (0), the spills (0) and the kernarg size are unchanged.
- So the kernel's code changed with #81, that is FKL 9139ee0 and the 8-bit grey patch: +49 instructions, or +16 %.
- #81's device-code check had already listed these 16 kernels (with the fkl_loop kernel, 17 of the 20 functions of `e19_crop_sweep_hip`)
  as new names with new code. It gave no instruction counts for them.
- The table is `resources/e19-fkl-batch-resources.md`, and the CSV is `resources/e19-fkl-batch-resources.csv`.

This is a fact about the code. No cause of the timing change is shown.

## Files

- `window/`: the window as it ran. 48 files are not committed: `rocprofv3/nNNN/calls.txt` and the gzipped kernel and HIP API traces,
  `rocprofv3/nNNN/trace/*.csv.gz`.
  - Their sha256 are in `window/not-committed.sha256`.
  - The sha256 of the uncompressed trace CSVs are in each `rocprofv3/nNNN/trace-csv-sha256.txt`.
  - The files stay in the package `tmp/windows/61f8978/e19/window-run/` on the RX 9060 machine.
- `dump-check/window/`: the dump check as it ran. The 1.1 GB of dumps are not committed; their sha256 are in `dump-check/dump-sha256.txt`.
- `summary/`: the output of `retime_vs_records.py`, and in `summary/report/`, that of the record's `e19_crop_sweep_report.py`.
- `paper-data/`: the times, kernels and differences for the paper.
- `resources/`: the code of the fkl_batch kernel.
- `compile/`: the build and the package (a copy of `../e20-reductions/compile/`).

`analysis/post_window.sh <package> <checkout of 61f8978>` writes these outputs into `<package>/e19/analysis/`. In this folder they are
spread out like this:
- `retime*`, `ratios-retime.csv`, `checks-identity.txt`, `kernels-*` → `summary/`;
- `summary/` → `summary/report/`;
- `between.csv` and `dump-*` → `dump-check/`;
- `paper-data/` → `paper-data/`.
