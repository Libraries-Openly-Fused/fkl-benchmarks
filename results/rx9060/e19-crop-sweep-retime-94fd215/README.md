# E19 crop sweep re-time on the RX 9060 at FKL 94fd215 (scripts; the window has not run yet)

The re-time of the E19 crop sweep after the pin move to FKL 94fd215 (#97).
- 94fd215 is LTS-C++17 with FKL #446 merged (`StencilDPP`, one window DPP whose operations are IOps, replacing `LinearFilterDPP` and
  `MorphologyDPP`). Its tree equals that of #446's head, e963d96.
- In the fkl rows the 3 x 3 box is now a `StencilDPP` (rpp/e19_crop_sweep.h):
  - fkl_batch: at aa5a538 a `MorphologyDPP` box blur (`fk::boxBlurReducers<float, 1>`); now a `StencilDPP` with `fk::boxBlurPasses<float, 1>`;
  - fkl_loop: at aa5a538 a `LinearFilterDPP`; now a `StencilDPP` with `StencilWeights::READ`.

  The rest of the chain (the crop, the grey, `RoundCast<float, uchar>`, the normalisation) is unchanged.

## Decisions

- Oscar merged FKL #446 on 2026-12-06 (18:14:37Z, merge commit 94fd215); fkl-benchmarks #97 moved the pin to it (merge 9ca4d50).
- Oscar's rule of 2026-11-28, relayed by the coordinator session: "those branches should be merged to fkl-benchmark before running the
  benchmarks".
  - So the binary is built from fkl-benchmarks main after this folder's PR has merged, from a clean checkout.
  - Its build line carries the main commit and 94fd215, with no -dirty.
- The coordinator's brief of 2026-12-06 (PIN-446 + E19-RETIME-94FD215), in the coordinator session (fkl-bench-coordinator):
  - the official E19 re-time from main, exactly as the aa5a538 re-time (#89 scripts, its window, #92 record), at the new pin;
  - a copy of the aa5a538 re-time's scripts with only the names, commits and window name changed;
  - a flag above 3 % where the row is GPU-bound and above 5 % where it is host-bound (as in the aa5a538 re-time);
  - a dump check.

## The scripts

- `window.sh` and `window-dumps.sh` are `../e19-crop-sweep-retime-aa5a538/`'s with only their comments changed (the window name comes from
  the FKL commit).
  - `window.sh`: the sweeps are warmup, quiet-run1 to quiet-run3, then rocprofv3. Each sweep is 16 runs, N = 1, 10, ..., 150, ascending.
  - It has the same guards: the manifest; the binary's sha256; the FKL and main commit strings; no -dirty; a new output folder.
  - It stops if the machine is not idle before a run. It also stops if, during a run, the 100 ms sampler sees a CI job or another GPU process.
  - `window-dumps.sh`: the checks step with `E19_DUMP`, 16 runs. It writes the five tensors of every N outside the repository.
- `analysis/post_window.sh` and `analysis/retime_vs_records.py` are `../e19-crop-sweep-retime-aa5a538/analysis/`'s with the aa5a538
  re-time in place of the 9139ee0 re-time (only names changed). They run after the window, without the GPU:
  - the record's report and kernel scripts;
  - `analysis/retime_vs_records.py`, which compares the new times with:
    - the aa5a538 re-time (#92);
    - the 304492a re-time's B;
    - the record.

    For each it gives the change, whether it exceeds the larger of the two spreads, whether the two ranges of the three means overlap, and the flag (3 % GPU-bound, 5 % host-bound). It also gives rpp / fkl_batch for all four states.
  - the dumps against the record's (phase 1), the aa5a538 re-time's and the 304492a re-time's B; `paper-data/e19_crop_sweep_differences.csv` against the two re-times'.

## Checked before the PR (no GPU)

- **Analysis self-test.** The analysis ran on the aa5a538 re-time's own window, as if it were the new window:
  - every change against aa5a538 was +0.00 % (no flag), and every field shared with the aa5a538 record's `retime.csv` was equal (1216 of 1216);
  - its paper-data, `checks-identity.txt` and `kernels-and-spin.tsv` were byte-identical to the aa5a538 record's;
  - the dumps matched 80 of 80 files against phase 1, aa5a538 and 304492a's B, and the differences file matched both re-times'.
- **Mock.** `window.sh` and `window-dumps.sh` ran against a stand-in binary, with rocminfo and rocprofv3 stubs:
  - window.sh: the 80 runs in order, with only `E19_CROPS` set, and only the last sweep under the profiler;
  - window-dumps.sh: the 16 dump runs, 80 tensors;
  - a failed run, and a dump run with four tensors, each stop their window there;
  - the guards refuse an existing output folder, a wrong sha256, a binary without the FKL string, a -dirty binary and an existing dump folder, and create nothing;
  - a listed GPU process blocks the first run.

The results and the summary will be added to this folder after the window.
