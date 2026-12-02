# E19 crop sweep re-time on the RX 9060 at FKL aa5a538 (scripts; the window has not run yet)

The re-time of the E19 crop sweep after the pin move to FKL aa5a538 (#88).
- aa5a538 is LTS-C++17 with FKL #445 merged, which adds `fk::RoundCast`.
- In the fkl rows the read chain is now: the grey, then `RoundCast<float, uchar>` (round to nearest, ties to even, with no clamping of its own), then `Cast<uchar, float>`.
- At 9139ee0 the chain used `SaturateCast<float, uchar>` in place of `RoundCast`.

## Decisions

- Oscar's decision of 2026-12-01, in the coordinator session (fkl-bench-coordinator): "Ok, do not use saturatecast, use something that
  only rounds and casts, like the cuda intrinsics. If the operation does not exist in FKL, add it." This became FKL #445 and fkl-benchmarks #88.
- Oscar's rule of 2026-11-28, relayed by the coordinator session: "those branches should be merged to fkl-benchmark before running the
  benchmarks".
  - So the binary is built from fkl-benchmarks main after this folder's PR has merged, from a clean checkout.
  - Its build line carries the main commit and aa5a538, with no -dirty.
- The coordinator's brief of 2026-12-02 (E19-RETIME-AA5A538):
  - the same protocol and program as the 9139ee0 re-time, so the four states compare: the record, 304492a, 9139ee0 and aa5a538;
  - a flag above 3 % where the row is GPU-bound and above 5 % where it is host-bound;
  - a dump check.

## The scripts

- `window.sh` and `window-dumps.sh` are `../e19-crop-sweep-retime-9139ee0/`'s with only their comments changed.
  - `window.sh`: the sweeps are warmup, quiet-run1 to quiet-run3, then rocprofv3. Each sweep is 16 runs, N = 1, 10, ..., 150, ascending.
  - It has the same guards: the manifest; the binary's sha256; the FKL and main commit strings; no -dirty; a new output folder.
  - It stops if the machine is not idle before a run. It also stops if, during a run, the 100 ms sampler sees a CI job or another GPU process.
  - `window-dumps.sh`: the checks step with `E19_DUMP`, 16 runs. It writes the five tensors of every N outside the repository.
- `analysis/post_window.sh` is `../e19-crop-sweep-retime-9139ee0/analysis/post_window.sh` with two additions:
  - the 9139ee0 re-time as a fourth state;
  - the dumps and the differences file compared with the 9139ee0 and 304492a re-times' as well.
  It runs after the window, without the GPU:
  - the record's report and kernel scripts;
  - `analysis/retime_vs_records.py`, which compares the new times with:
    - the 9139ee0 re-time;
    - the 304492a re-time's B;
    - the record.

    For each it gives the change, whether it exceeds the larger of the two spreads, whether the two ranges of the three means overlap, and the flag (3 % GPU-bound, 5 % host-bound). It also gives rpp / fkl_batch for all four states.
  - the dumps against the record's (phase 1), the 9139ee0 re-time's and the 304492a re-time's B; `paper-data/e19_crop_sweep_differences.csv` against the two re-times'.

## Checked before the PR (no GPU)

- **Analysis self-test.** The analysis ran on the 9139ee0 re-time's own window, as if it were the new window:
  - every change against 9139ee0 was +0.00 %, and every field shared with the 9139ee0 record's `retime.csv` was equal (896 of 896);
  - its paper-data and `checks-identity.txt` were byte-identical to the 9139ee0 record's;
  - the dumps matched 80 of 80 files against phase 1, 9139ee0 and 304492a's B, and the differences file matched both re-times'.

  The 9139ee0 record flagged above 3 % everywhere, so two of its flags drop under the new 5 % host-bound threshold:
  - N = 1, rpp, whole_call: +4.42 % against 304492a;
  - N = 10, fkl_batch, kernel_only: +3.47 % against the record.
- **Mock.** `window.sh` and `window-dumps.sh` ran against a stand-in binary, with rocminfo and rocprofv3 stubs:
  - window.sh: the 80 runs in order, with only `E19_CROPS` set, and only the last sweep under the profiler;
  - window-dumps.sh: the 16 dump runs, 80 tensors;
  - a failed run, and a dump run with four tensors, each stop their window there;
  - the guards refuse an existing output folder, a wrong sha256, a binary without the FKL string, a -dirty binary and an existing dump folder, and create nothing;
  - a listed GPU process blocks the first run.

The results and the summary will be added to this folder after the window.
