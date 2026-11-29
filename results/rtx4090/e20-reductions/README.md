# E20 reductions on the RTX 4090: the official runs (crop, resize and reduce of N crops, fkl / fkl_half_pixel / opencv_cuda / npp / thrust)

**Status: run on 2026-11-29 from main 61f8978. The window STOPPED after its last step (the nsys run), and the coordinator kept it**
(see "The window as it ran"). Its analysis was run by hand with after.sh's steps ("The analysis, by hand"). The times are those of
the three quiet runs, which passed every guard.

Decision: Oscar, 2026-11-28, in the coordinator session: E20 enters the paper beside E19 (one VI-M paragraph, a two-panel figure), and
"those branches should be merged to fkl-benchmark before running the benchmarks". Task WIN-4090 of the coordinator.

## The program

`opencv-cuda/reductions/e20_reductions.cu` (fkl-reduce's program; its header holds the benchmark, the rows, the checks and the timing). In
short:
- every one of N crops (280 x 280) of one 3840 x 2160 8UC3 frame is resized to 224 x 224 (bilinear, as floats), and per channel its minimum,
  maximum, sum, count of non-zero pixels and sum of squares are left in device memory (the thrust row: in host memory);
- N = 1, 10, 20, ..., 150, the values of the E19 crop sweep;
- the rows: `fkl` (one `fk::executeOperations<fk::ReduceDPP<>>`, one kernel for the N crops, ASYMMETRIC sampling), `fkl_half_pixel` (the
  same with HALF_PIXEL, NPP's sampling), `opencv_cuda` (11 calls per crop), `npp` (5 N + 1 calls), `thrust` (one transform_reduce per crop,
  which returns its result to the host);
- the compared pairs: `opencv_cuda / fkl`, `thrust / fkl` (the same sampling) and `npp / fkl_half_pixel` (the same sampling);
- the checks, before the timing, on a probe and on the frame that is timed: every statistic of every row against the host's reference of its
  own sampling, equal (the sums are exact) or within 1e-9 (mean, variance, standard deviation);
- the timing: whole_call (events around one call, 100 calls after one warm-up) and kernel_only (the call behind a 5 ms GPU spin);
- the warm-up after each N's checks: right before the N's first timed interval, one untimed gpuSpin of 500 ms on the program's stream.

## The build (`scripts-used/build.sh`, compile only)

One clean checkout of main after the merge, `worktrees/fkl-benchmarks-win4090`, detached at the main commit, with its submodules at their
gitlinks (external/fkl at 9139ee0). `build.sh <main commit>` checks the checkout, configures `build/local-rtx4090` with the FKLB_* options,
OpenCV and nvcc of the reference build (as `scripts/check_fkl_tree.sh` does; every option of the reference must have its value in the build,
and an option added to the CMake files after the reference build, such as FKLB_VFHF_POINTS of fkl-self/vfhf, keeps its default and is
listed in the record), and builds `e20_reductions_cu` and `e19_crop_sweep_cu` (nice
19, 8 jobs). Both binaries must carry the main commit and FKL 9139ee0, and no -dirty commit. It writes the manifests `binaries.sha256` of
this record and of `../e19-crop-sweep-retime-9139ee0/`, and the build record `compile/`. It also compares the sm_89 SASS of the new
`e19_crop_sweep_cu` with the binary that PIN-PRE-CUDA checked (#81's sources with FKL 9139ee0). This record's build used that form;
after it, build.sh got a second one, `build.sh <main commit> e19`, which builds `e19_crop_sweep_cu` only, with its record in
`../e19-crop-sweep-retime-9139ee0/compile/` (`compile/console.txt` here gives the sha256 of the build.sh that made this record).

## The window (`window-script.sh`)

A run is one complete process of the program, with no E20_* variable set. The runs, each in its own folder of `window/`:
1. `unused`: one complete run, not used (as the warm-up sweeps of the E19 windows and AMD's unused run);
2. `quiet-run1`, `quiet-run2`, `quiet-run3`: the times used;
3. `nsys`: one complete run under nsys (CUDA API and NVTX trace, the options of the E19 crop sweep record). Its times are not used: it gives
   the GPU operations of every call and whether the 5 ms spin covers the host's enqueue of every kernel_only call. That coverage is the
   traced run's, which tracing slows: a call covered there is covered in the quiet runs too, but not always the other way round. The report
   (over 1 MiB) is written to `archive/e20-reductions-window-nsys/` on this machine, out of the record.

**One grant for both windows** (the coordinator, 2026-11-28): E20, then the E19 re-time, as one command from the checkout:
`bash results/rtx4090/e20-reductions/window-script.sh && bash results/rtx4090/e19-crop-sweep-retime-9139ee0/window-script.sh`. Each stops at its
first failure, and the E19 window does not start after a failed E20 window. The mock test of this sequence passed: the E19 window started in
the second the E20 window ended, with the lock free.
On 2026-11-29 the E20 window stopped after its nsys step (below), so the E19 window did not start in that command. It ran
later under its own grant (`../e19-crop-sweep-retime-9139ee0/`).

**The warm-up after each N's checks** (fkl-reduce's commit 6d95f23; Oscar's "Yes", relayed 2026-11-29): after the checks of each N and right
before its first timed interval, the program runs one gpuSpin of 500 ms on its stream, untimed, between two synchronizations. It is outside
every NVTX range, so the trace analysis does not count it. The rows keep their order (fkl first). The analysis marks the first interval of
every run, fkl's whole_call at N = 1, as that only, and `clock-by-run.txt` gives the SM clock during every run.

**The guards** are those of the RT-1 window, with these differences:
- the binary's commits are checked against the checkout's HEAD, which must be a commit of main's first-parent history (not a fixed commit);
- the manifest cannot be committed before the window (it names a binary built from the merged main), so it must match build.sh's record
  (`compile/binaries-sha256.txt`, a console that ends with "build ended" and has no "STOP:");
- a lock (`scratch/gpu-window.lock`) keeps the two windows and the mock tests apart;
- the binary must load cudart and NPP of `toolchains/cuda-13.4.3`, and it must have the row `fkl_half_pixel`.

What the window does around every run:
- **before the window:** no blocked program, no build, compile job or other GPU program, and the output folders are new;
- **before every run:** wait_idle (load below 0.5, nothing else running, up to 300 s);
- **during every run:** a monitor (every 2 s, nice 19) records any build, compile job or other GPU program that is not the run's own;
- **after every run:** still_quiet (the monitor saw nothing, and nothing runs now); otherwise the window stops and the run is the affected one;
- **every run must** exit 0, print "E20 reductions checks passed", and write complete CSVs with no nan and every check line ok = yes. The
  window stops at the first failed run;
- **throughout:** nvidia-smi samples the RTX 4090 every 100 ms (`gpu_clocks.csv`). An interrupt or a dead sampler stops the window.

**Expected length: about 11 to 17 minutes of GPU steps, then the SQLite export of the trace (CPU only, a few minutes).**
- A complete run took 76-77 s on this RTX 4090 in fkl-reduce's development check of the warm-up commit (68-69 s in its runs without the
  warm-up). 66.4 s of that is timed intervals (101 calls of each row and N, and the 100 spins of 5 ms of each kernel_only), and 8 s is the
  16 warm-ups.
- The nsys run takes longer, 2 to 5 minutes. Its ranges hold about 4.1 million library calls (library_calls x 101 of each row, N and
  interval), against about 2.0 million kernels in the whole E19 nsys sweep.
- The idle wait before each run: in the E16 re-time window, after runs of 2 to 3.5 minutes, it was 0-81 s, with a median of 46 s.
- So: 4 x 77 s + 2-5 min + 5 x about 45 s (up to 80 s).

## After the window (`scripts-used/after.sh`, CPU only, nice 19)

It analyses nothing unless the window ended cleanly ("ended (GPU steps)", no "STOPPED", every run exited 0). Then:
- `e20_trace.py` on the export of the nsys report:
  - per row and N, the kernels, memory copies and memory sets of one call, and the allocations, frees and stream waits of one timed call;
  - the kernel_only calls the spin covers, with the margins;
  - it fails when a count is not a whole number per call, when a range does not hold 100 timed calls, or when the export reports dropped
    records;
  - outputs: `analysis/e20-trace.csv` and `e20-trace.txt`.
- `e20_summary.py`:
  - the provenance lines, which must be the same in every run;
  - the checks of every run, exactly 1,280 lines (16 N x 2 frames x 5 rows x 8 statistics), every one ok;
  - per N, row and interval, the median of the three quiet runs with its min, max and spread;
  - the bound: host-bound beyond 3 % of whole_call / kernel_only; within it, GPU-bound only if the traced run's spin covered every call, and
    otherwise "not determined" (kernel_only then holds host work, as in the thrust row, whose call waits for its results);
  - the compared pairs per run and their median (min - max);
  - the mark on the first interval;
  - outputs: `analysis/e20-summary.csv`, `e20-ratios.csv`, `e20-report.txt` and `e20-tables.md`.
- `e20_clock.py`: the SM clock during every run (`analysis/clock-by-run.txt` and `.csv`).
- The nsys report's size and sha256: `analysis/nsys-report.txt`.

## How the scripts were tested (no GPU)

- **The mock suite** (`scratch/win4090/mock/run_mock_tests.sh`, 2026-11-29 09:31:56-09:33:19, after the warm-up commit): **19 of 19 tests
  passed**, as on 2026-11-28 before it. It ran the
  window script with stubs of the binary, nvidia-smi and nsys, at nice 19 on build cores, with CUDA_VISIBLE_DEVICES empty:
  - GUARD_ONLY, and a complete window with its export;
  - a run that fails, a failed check line, a nan, and a foreign GPU program, at the start and appearing during a run;
  - a manifest the binary does not match, a manifest that build.sh's record does not hold, an output folder that exists, the lock held by
    another window, and a mock definition outside the mock folder;
  - after.sh on the complete window, with a synthetic trace that has the tables, columns and NVTX names of a real export, and on a stopped
    window, which it refuses. The synthetic trace holds the warm-up of every N outside the NVTX ranges, as the program does since 6d95f23;
    e20_trace.py's output is the same as on the trace of the 2026-11-28 run, which had no warm-up.
  - The two runs before it found three defects, all fixed: the helpers held the lock for a moment after a window ended; a mock definition in
    a subfolder was accepted; and the mock trace had no event records.
- **e20_trace.py on real traces.** I ran it on the E19 crop sweep record's own nsys exports (N = 1, 30, 150, with its `--crops` option). It
  gives the record's `analysis/spin-coverage.txt` in all 24 ranges: the kernels per call, the covered calls, the margins and the gaps.
- **e20_summary.py on real E20 output:** fkl-reduce's three RTX 4090 runs of 2026-11-28 (program 7f7ddc8, FKL cbcdb89). These are test input
  only, not results.
- **A read-only review** of the scripts by three reviewers (guards, protocol, analysis). Its findings are applied above.

## The window as it ran (2026-11-29, main 61f8978)

The times are from `window/window-console.txt`. The window started at 10:18:16, and at 10:28:59 it logged "STOPPED after nsys (another job
appeared during it; nsys is affected)". The idle waits before the five runs were 10, 36, 36, 46 and 35 s.

| run | start | end | length | exit | checks | monitor lines |
|---|---|---|---|---|---|---|
| unused | 10:18:27 | 10:19:43 | 76 s | 0 | passed; 1,280 lines, all ok | 0 |
| quiet-run1 | 10:20:19 | 10:21:35 | 76 s | 0 | passed; 1,280 lines, all ok | 0 |
| quiet-run2 | 10:22:11 | 10:23:27 | 76 s | 0 | passed; 1,280 lines, all ok | 0 |
| quiet-run3 | 10:24:13 | 10:25:29 | 76 s | 0 | passed; 1,280 lines, all ok | 0 |
| nsys | 10:26:04 | 10:28:55 | 171 s | 0 | passed; 1,280 lines, all ok | 82 |

**Why it stopped.** After the nsys run, still_quiet found 82 lines in `window/nsys/monitor.txt`, one every 2 s from 10:26:07 to
10:28:53. Every line names the same process (the monitor cuts the ps line at 200 characters):

```
2770553 2548 nsys /home/oscar/tfkl-bench/toolchains/cuda-13.4.3/nsight-systems-2026.3.2/target-linux-x64/nsys --start-agent --session-name profile-2770526 --shm-name NSys-create-agent-6a9bbb93-fbf4-4d
```

- PID 2770553 has PPID 2548, which is `/usr/lib/systemd/systemd --user`.
- The GPU column of every line is empty, and at still_quiet (10:28:55) nothing ran ("now: nothing").
- In `window/load.log` during the run, the cores outside the run's were 0-1 % busy.
- The process is nsys's agent: the toolchain's nsys binary with --start-agent, present only during the nsys step. The PID of the profile
  process was not recorded, so "profile-2770526" is not matched to it here.
- The window's monitor left out only the processes whose command line names the binary or the trace's archive folder, and the agent's names
  neither. A later pull request makes the monitor exact by PID: it changes `window-script.sh` after this window (branch
  win4090-fix-guard), so the script as this window ran it is `window/window-script.sh`.

**The coordinator's decision (2026-11-29): this window is kept.** The four timed runs passed every guard with 0 monitor lines. The nsys
run's only flag is nsys's own agent, and the trace pass has no timing role.

`window/gpu_clocks.csv` ends at 10:28:55.729, about 3 s before the STOPPED line (10:28:59). The cause is not known.

## The analysis, by hand (2026-11-29 10:35:50 to 10:39:09, CPU only)

after.sh refuses a window that did not end cleanly, and the window script runs its SQLite export only after a clean end, so neither ran.
Their steps were run by hand instead, by `scratch/win4090/e20-analysis-by-hand/run.sh` on this machine:
- CPU only, at nice 19, on cores 8-15,24-31;
- the window script's export command and after.sh's steps 1 to 4, with after.sh's arguments; only after.sh's clean-end check (step 0) was
  left out;
- the files of `window/` were the same before and after (the sha256 of every file).

The commands, in this order:

```
/home/oscar/tfkl-bench/toolchains/cuda-13.4.3/bin/nsys export --type sqlite --output /home/oscar/tfkl-bench/scratch/win4090/nsys-export-e20/e20-reductions.sqlite /home/oscar/tfkl-bench/archive/e20-reductions-window-nsys/e20-reductions.nsys-rep
python3 -I -B /home/oscar/tfkl-bench/worktrees/fkl-benchmarks-win4090/results/rtx4090/e20-reductions/scripts-used/e20_trace.py /home/oscar/tfkl-bench/scratch/win4090/nsys-export-e20/e20-reductions.sqlite --timing /home/oscar/tfkl-bench/worktrees/fkl-benchmarks-win4090/results/rtx4090/e20-reductions/window/nsys/e20_reductions.csv --csv /home/oscar/tfkl-bench/worktrees/fkl-benchmarks-win4090/results/rtx4090/e20-reductions/analysis/e20-trace.csv --out /home/oscar/tfkl-bench/worktrees/fkl-benchmarks-win4090/results/rtx4090/e20-reductions/analysis/e20-trace.txt
python3 -I -B /home/oscar/tfkl-bench/worktrees/fkl-benchmarks-win4090/results/rtx4090/e20-reductions/scripts-used/e20_summary.py /home/oscar/tfkl-bench/worktrees/fkl-benchmarks-win4090/results/rtx4090/e20-reductions/window --trace /home/oscar/tfkl-bench/worktrees/fkl-benchmarks-win4090/results/rtx4090/e20-reductions/analysis/e20-trace.csv --out-dir /home/oscar/tfkl-bench/worktrees/fkl-benchmarks-win4090/results/rtx4090/e20-reductions/analysis
python3 -I -B /home/oscar/tfkl-bench/worktrees/fkl-benchmarks-win4090/results/rtx4090/e20-reductions/scripts-used/e20_clock.py /home/oscar/tfkl-bench/worktrees/fkl-benchmarks-win4090/results/rtx4090/e20-reductions/window --out /home/oscar/tfkl-bench/worktrees/fkl-benchmarks-win4090/results/rtx4090/e20-reductions/analysis/clock-by-run.txt --csv /home/oscar/tfkl-bench/worktrees/fkl-benchmarks-win4090/results/rtx4090/e20-reductions/analysis/clock-by-run.csv
```

- after.sh runs each Python step with `nice -n 19`; here the whole script ran at nice 19.
- `analysis/e20-trace-console.txt` and `e20-summary-console.txt` each begin with one line more than after.sh's would: the command
  (`# <time> run: <command>`).
- The SQLite export (1,562,349,568 bytes, 1.46 GiB) is in `scratch/win4090/nsys-export-e20/` on this machine, out of the record (over
  1 MiB).
- The nsys report is out of the record too: `archive/e20-reductions-window-nsys/e20-reductions.nsys-rep`, 531,015,087 bytes (506.4 MiB),
  sha256 5c21c3613a1e18f3012e41edd875de54e152b512b47ad9f1f25fd878bfc2c54f (`analysis/nsys-report.txt`).

## Provenance

- **Repository:** fkl-benchmarks main 61f89782034fb7ebaca5ebca5dbdd8d19ad76b70, the merge of #82. external/fkl 9139ee0, cvGPUSpeedup
  6d26c65, FastNPP a1b5e24. The CSV headers of all five runs say the same.
- **Build:** build.sh 61f8978, 2026-11-29 10:16:11 to 10:17:02 (`compile/`). e20_reductions_cu has sha256
  3c5e08782f2d01d720696b1eb62682fb02886f0effd8fc802d9e23173b9aad0c (`binaries.sha256`).
  - The FKLB_* options are the reference build's, plus one option only in this build: FKLB_VFHF_POINTS, at its default.
  - The E19 binary of the same build: sm_89 SASS identical to PIN-PRE-CUDA's build, 18 of 18 kernels.
- **Toolchain and GPU:** nvcc 13.4.92 (sm_89, -fmad on, -lineinfo on). RTX 4090: nvidia-smi index 1, PCI 0000:09:00.0, 128 SMs,
  24106 MiB. Driver 610.43.02, CUDA driver API 13.3, runtime 13.4.
- **Dates:** the window ran on 2026-11-29 from 10:18:16 to 10:28:59 (`window/window-console.txt`), and the analysis from 10:35:50 to
  10:39:09.

## Results

All of these come from `analysis/`. They are the medians of quiet-run1, quiet-run2 and quiet-run3 (unused and nsys are not used). Data only.

- **Checks:** every run has 1,280 check lines (2 frames x 16 N x 5 rows x 8 statistics), 0 of them not ok. In 1,120 of them, the program's
  column differing_from_the_other_sampling is not 0.
- **Times:** all 160 cells are there (16 N x 5 rows x 2 intervals). The largest spread is 3.64 %, at N 1, thrust, kernel_only; it is the
  only one above 3 %.
- **The marked cell:** N 1, fkl, whole_call is the first interval of every run.
- **Spin coverage in the traced run** (`e20-trace.txt`):
  - in all, 4,700 of 8,000 kernel_only calls are covered;
  - fkl and fkl_half_pixel: 1600 of 1600 each;
  - npp: 1000 of 1600, with calls not covered at N >= 100;
  - opencv_cuda: 500 of 1600, with calls not covered at N >= 50;
  - thrust: 0 of 1600.
- **The SM clock during every run** (`clock-by-run.csv`; nvidia-smi every 100 ms):

| run | readings | SM clock, MHz: readings | highest | first at it after the start | readings at it |
|---|---|---|---|---|---|
| unused | 759 | 210:14, 2550:5, 2685:740 | 2685 MHz | 1.9 s | 97.5 % |
| quiet-run1 | 759 | 210:14, 2550:5, 2685:740 | 2685 MHz | 1.9 s | 97.5 % |
| quiet-run2 | 759 | 210:9, 2550:5, 2685:745 | 2685 MHz | 1.5 s | 98.2 % |
| quiet-run3 | 760 | 210:10, 2550:10, 2685:740 | 2685 MHz | 2.0 s | 97.4 % |
| nsys | 1707 | 210:839, 240:5, 375:5, 570:10, 2550:24, 2685:824 | 2685 MHz | 5.9 s | 48.3 % |

### whole_call: median us (spread %)

| N | fkl | fkl_half_pixel | opencv_cuda | npp | thrust |
|---|---|---|---|---|---|
| 1 | 7.59 (0.4 %) | 7.66 (1.1 %) | 56.40 (0.6 %) | 32.71 (0.3 %) | 22.88 (1.7 %) |
| 10 | 17.24 (0.6 %) | 17.20 (0.2 %) | 544.93 (0.0 %) | 304.66 (0.0 %) | 213.28 (0.7 %) |
| 20 | 27.02 (0.1 %) | 27.04 (0.4 %) | 1085.15 (0.1 %) | 605.85 (0.1 %) | 423.22 (0.7 %) |
| 30 | 36.22 (0.3 %) | 36.23 (0.4 %) | 1630.17 (0.1 %) | 904.21 (0.0 %) | 635.73 (0.7 %) |
| 40 | 47.17 (0.1 %) | 47.23 (0.3 %) | 2174.28 (0.0 %) | 1208.16 (0.1 %) | 847.63 (0.8 %) |
| 50 | 55.11 (0.3 %) | 55.18 (0.2 %) | 2711.76 (0.0 %) | 1529.87 (0.1 %) | 1055.81 (0.5 %) |
| 60 | 63.40 (0.2 %) | 63.49 (0.4 %) | 3256.01 (0.1 %) | 1865.47 (0.0 %) | 1296.85 (0.1 %) |
| 70 | 71.77 (0.2 %) | 71.76 (0.4 %) | 3795.62 (0.0 %) | 2210.67 (0.1 %) | 1486.42 (0.6 %) |
| 80 | 80.20 (0.2 %) | 80.28 (0.2 %) | 4343.74 (0.1 %) | 2526.97 (0.0 %) | 1726.35 (0.1 %) |
| 90 | 87.85 (0.2 %) | 87.73 (0.3 %) | 4889.59 (0.0 %) | 2862.09 (0.0 %) | 1906.47 (0.7 %) |
| 100 | 96.29 (0.6 %) | 96.15 (0.2 %) | 5426.36 (0.0 %) | 3183.93 (0.1 %) | 2153.57 (0.5 %) |
| 110 | 104.31 (0.3 %) | 104.24 (0.3 %) | 5972.14 (0.1 %) | 3486.65 (0.0 %) | 2336.72 (0.7 %) |
| 120 | 112.33 (0.2 %) | 112.42 (0.2 %) | 6512.59 (0.0 %) | 3811.34 (0.0 %) | 2530.45 (0.9 %) |
| 130 | 120.32 (0.5 %) | 120.29 (0.2 %) | 7068.32 (0.0 %) | 4127.82 (0.0 %) | 2751.13 (0.6 %) |
| 140 | 128.42 (0.2 %) | 128.43 (0.3 %) | 7588.58 (0.0 %) | 4450.26 (0.1 %) | 2958.91 (0.6 %) |
| 150 | 136.53 (0.3 %) | 136.57 (0.3 %) | 8151.02 (0.0 %) | 4772.75 (0.0 %) | 3169.65 (0.7 %) |

### whole_call: the pairs, median (min - max) of the three runs

| N | opencv_cuda / fkl | thrust / fkl | npp / fkl_half_pixel | fkl_half_pixel / fkl |
|---|---|---|---|---|
| 1 | 7.44 (7.42 - 7.44) | 3.02 (3.00 - 3.05) | 4.27 (4.25 - 4.30) | 1.01 (1.00 - 1.01) |
| 10 | 31.60 (31.53 - 31.71) | 12.38 (12.33 - 12.41) | 17.71 (17.69 - 17.71) | 1.00 (1.00 - 1.00) |
| 20 | 40.15 (40.15 - 40.21) | 15.66 (15.62 - 15.73) | 22.41 (22.31 - 22.41) | 1.00 (1.00 - 1.00) |
| 30 | 44.97 (44.96 - 45.12) | 17.59 (17.55 - 17.65) | 24.96 (24.89 - 24.99) | 1.00 (1.00 - 1.00) |
| 40 | 46.10 (46.08 - 46.11) | 17.97 (17.90 - 18.04) | 25.59 (25.55 - 25.61) | 1.00 (1.00 - 1.00) |
| 50 | 49.22 (49.15 - 49.27) | 19.19 (19.12 - 19.24) | 27.72 (27.68 - 27.74) | 1.00 (1.00 - 1.00) |
| 60 | 51.36 (51.29 - 51.43) | 20.44 (20.43 - 20.48) | 29.38 (29.32 - 29.45) | 1.00 (1.00 - 1.00) |
| 70 | 52.89 (52.81 - 52.94) | 20.71 (20.58 - 20.75) | 30.81 (30.71 - 30.85) | 1.00 (1.00 - 1.00) |
| 80 | 54.16 (54.14 - 54.17) | 21.54 (21.50 - 21.55) | 31.48 (31.46 - 31.52) | 1.00 (1.00 - 1.00) |
| 90 | 55.65 (55.62 - 55.73) | 21.73 (21.66 - 21.80) | 32.62 (32.61 - 32.71) | 1.00 (1.00 - 1.00) |
| 100 | 56.36 (56.19 - 56.53) | 22.39 (22.37 - 22.43) | 33.11 (33.10 - 33.14) | 1.00 (1.00 - 1.00) |
| 110 | 57.25 (57.14 - 57.26) | 22.40 (22.25 - 22.46) | 33.45 (33.35 - 33.46) | 1.00 (1.00 - 1.00) |
| 120 | 57.98 (57.94 - 58.04) | 22.53 (22.44 - 22.61) | 33.91 (33.90 - 33.96) | 1.00 (1.00 - 1.00) |
| 130 | 58.75 (58.49 - 58.80) | 22.87 (22.85 - 22.89) | 34.32 (34.28 - 34.36) | 1.00 (1.00 - 1.00) |
| 140 | 59.09 (58.99 - 59.13) | 23.04 (22.89 - 23.08) | 34.65 (34.57 - 34.69) | 1.00 (1.00 - 1.00) |
| 150 | 59.70 (59.61 - 59.77) | 23.25 (23.17 - 23.37) | 34.95 (34.86 - 34.96) | 1.00 (1.00 - 1.00) |

### kernel_only: the pairs, median (min - max) of the three runs

| N | opencv_cuda / fkl | thrust / fkl | npp / fkl_half_pixel | fkl_half_pixel / fkl |
|---|---|---|---|---|
| 1 | 7.67 (7.66 - 7.67) | 2.88 (2.86 - 2.96) | 4.52 (4.52 - 4.53) | 1.00 (1.00 - 1.00) |
| 10 | 33.13 (33.10 - 33.14) | 12.95 (12.86 - 12.96) | 18.62 (18.60 - 18.62) | 1.00 (1.00 - 1.00) |
| 20 | 41.89 (41.84 - 41.92) | 16.27 (16.22 - 16.32) | 23.24 (23.18 - 23.25) | 1.00 (1.00 - 1.00) |
| 30 | 46.75 (46.69 - 46.76) | 18.25 (18.19 - 18.28) | 26.06 (26.05 - 26.07) | 1.00 (1.00 - 1.00) |
| 40 | 48.11 (48.09 - 48.11) | 18.76 (18.69 - 18.87) | 26.50 (26.44 - 26.50) | 1.00 (1.00 - 1.00) |
| 50 | 51.22 (51.20 - 51.27) | 19.94 (19.84 - 19.98) | 28.95 (28.92 - 28.96) | 1.00 (1.00 - 1.00) |
| 60 | 53.42 (53.41 - 53.44) | 21.22 (21.21 - 21.34) | 30.34 (30.33 - 30.37) | 1.00 (1.00 - 1.00) |
| 70 | 55.13 (55.12 - 55.15) | 21.45 (21.43 - 21.46) | 32.16 (32.15 - 32.18) | 1.00 (1.00 - 1.00) |
| 80 | 56.44 (56.37 - 56.46) | 22.39 (22.38 - 22.42) | 32.55 (32.54 - 32.55) | 1.00 (1.00 - 1.00) |
| 90 | 58.10 (58.09 - 58.13) | 22.64 (22.53 - 22.69) | 34.14 (34.14 - 34.15) | 1.00 (1.00 - 1.00) |
| 100 | 58.79 (58.79 - 58.80) | 23.33 (23.28 - 23.37) | 34.27 (34.23 - 34.35) | 1.00 (1.00 - 1.00) |
| 110 | 59.52 (59.52 - 59.54) | 23.13 (23.12 - 23.15) | 34.95 (34.95 - 34.97) | 1.00 (1.00 - 1.00) |
| 120 | 60.40 (60.37 - 60.44) | 23.48 (23.46 - 23.52) | 35.23 (35.22 - 35.23) | 1.00 (1.00 - 1.00) |
| 130 | 61.28 (61.23 - 61.28) | 23.86 (23.75 - 23.86) | 36.00 (35.99 - 36.00) | 1.00 (1.00 - 1.00) |
| 140 | 61.67 (61.64 - 61.68) | 23.97 (23.95 - 24.01) | 35.95 (35.92 - 35.96) | 1.00 (1.00 - 1.00) |
| 150 | 62.10 (62.10 - 62.11) | 24.21 (24.11 - 24.26) | 36.41 (36.38 - 36.42) | 1.00 (1.00 - 1.00) |

### The bound per N and row

Each cell gives the label, then whole_call / kernel_only, then the spin coverage in the traced run (covered of 100). The labels are
e20_summary.py's rule:
- H: host-bound, whole_call / kernel_only beyond 3 %;
- G: GPU-bound, within 3 % and every traced kernel_only call covered;
- ND: not determined, within 3 % but not every call covered.

| N | fkl | fkl_half_pixel | opencv_cuda | npp | thrust |
|---|---|---|---|---|---|
| 1 | H 1.056 (100) | H 1.067 (100) | G 1.024 (100) | G 1.008 (100) | H 1.107 (0) |
| 10 | H 1.050 (100) | H 1.048 (100) | G 1.002 (100) | G 0.997 (100) | ND 1.003 (0) |
| 20 | H 1.044 (100) | H 1.041 (100) | G 1.001 (100) | G 1.003 (100) | ND 1.005 (0) |
| 30 | H 1.039 (100) | H 1.038 (100) | G 1.000 (100) | G 0.994 (100) | ND 0.999 (0) |
| 40 | H 1.045 (100) | H 1.044 (100) | G 1.001 (100) | G 1.008 (100) | ND 1.001 (0) |
| 50 | H 1.042 (100) | H 1.040 (100) | ND 1.000 (0) | G 0.996 (100) | ND 1.000 (0) |
| 60 | H 1.041 (100) | H 1.038 (100) | ND 1.000 (0) | G 1.005 (100) | ND 1.003 (0) |
| 70 | H 1.043 (100) | H 1.042 (100) | ND 1.000 (0) | G 0.998 (100) | ND 1.007 (0) |
| 80 | H 1.043 (100) | H 1.042 (100) | ND 1.001 (0) | G 1.007 (100) | ND 1.003 (0) |
| 90 | H 1.045 (100) | H 1.043 (100) | ND 1.001 (0) | G 0.997 (100) | ND 1.001 (0) |
| 100 | H 1.044 (100) | H 1.041 (100) | ND 1.001 (0) | ND 1.007 (0) | ND 1.000 (0) |
| 110 | H 1.040 (100) | H 1.039 (100) | ND 1.000 (0) | ND 0.995 (0) | ND 1.007 (0) |
| 120 | H 1.042 (100) | H 1.043 (100) | ND 1.000 (0) | ND 1.004 (0) | ND 1.000 (0) |
| 130 | H 1.043 (100) | H 1.043 (100) | ND 1.000 (0) | ND 0.994 (0) | ND 1.000 (0) |
| 140 | H 1.042 (100) | H 1.042 (100) | ND 0.999 (0) | ND 1.004 (0) | ND 1.002 (0) |
| 150 | H 1.041 (100) | H 1.041 (100) | ND 1.001 (0) | ND 0.999 (0) | ND 0.998 (0) |

The kernel_only medians are in `analysis/e20-tables.md`. Every value at full precision, with each run's value, is in `analysis/e20-summary.csv`
(times) and `analysis/e20-ratios.csv` (pairs).
