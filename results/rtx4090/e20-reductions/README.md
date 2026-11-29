# E20 reductions on the RTX 4090: the official runs (crop, resize and reduce of N crops, fkl / fkl_half_pixel / opencv_cuda / npp / thrust)

**Status: prepared, not run.** This folder holds the window script and the analysis scripts. The window runs only after the E20 pull
request has merged into main, from one clean checkout of that main commit, and only on the coordinator's GRANTED (fkl-reduce's QUIET, its
WINDOW STARTS). The sections "Provenance" and "Results" are written after the window.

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
- the paper's pairs: `opencv_cuda / fkl`, `thrust / fkl` (the same sampling) and `npp / fkl_half_pixel` (the same sampling);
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
`e19_crop_sweep_cu` with the binary that PIN-PRE-CUDA checked (#81's sources with FKL 9139ee0).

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
  - the paper's pairs per run and their median (min - max);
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

## Provenance (after the window)

(The main commit, the binary's sha256, the window's times from `window/window-console.txt`.)

## Results (after the window)
