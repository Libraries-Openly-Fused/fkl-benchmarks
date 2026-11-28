# E19 crop sweep re-time on the RX 9060 at FKL 9139ee0 (scripts; the window has not run yet)

The re-time of the E19 crop sweep after the pin move to FKL 9139ee0 (#81). 9139ee0 is LTS-C++17 with FKL #439 (RGB2Gray gives a float)
and #437 (ReduceDPP) merged. In the fkl rows, the read chain is now the grey, then `SaturateCast<float, uchar>`, then `Cast<uchar, float>`.

## Decisions

- Oscar keeps E19 beside E20 in the paper. The coordinator session (fkl-bench-coordinator) relayed this on 2026-11-28.
- Oscar's rule of 2026-11-28, relayed by the coordinator session: "those branches should be merged to fkl-benchmark before running the
  benchmarks". So the binary is built from fkl-benchmarks main after this folder's PR has merged, from a clean checkout. Its build line
  carries the main commit and 9139ee0, with no -dirty.
- The coordinator's brief, the same day: the E19 sweep's own window protocol, compared with the 304492a record, and a dump check against
  the record's dumps.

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
  It was self-tested on the 304492a re-time's own B window. Every change was +0.00 %, its paper-data was byte-identical, and the dumps
  matched, 80 of 80 files.

The window runs after E20's (`../e20-reductions/window.sh`), in the same granted window, from the same binary build. The results and the
summary will be added to this folder after the window.
