# RTX 5050: FP8 attention as the mean of 100 repetitions (2026-12-27)

The four programs of the rows with FP8 inputs, five starts each with 20 repetitions. The rules, the scripts and their tests are in `../../rtx4090/repetitions-100`.

| | |
|---|---|
| window | 2026-12-27, 22:35:52 to 23:03:07, 20 official runs and one heat-up run, all exit 0 and complete, no other job seen by the monitor |
| values | 20 files, 240 series of exactly 5 x 20, 24,000 values |
| code | fkl-benchmarks c1c90b9e56a0cd3d9724e46111a80782e3db0e6a, FKL 413df91ae3d67e7adf07848c7888f46b28bacb28, nvcc 13.4.92, driver 610.43.02 |
| script | `window/window-script.sh`, sha256 82ec7e732d899608fcbf23acd9d77a53c10e181f97ebb0d057311c742d59d112 |
| plans | cuDNN's plan choices of the record `../e16-fp8-libraries` (`plan-choices-fp8.tsv`), no new check |

## The tables

From the root of the repository; the script reads only `window/timed` and must not be given the heat-up:

```
python3 -I scripts/repetitions_tables.py --out <new folder> --records results results/rtx5050/repetitions-100/window/timed
```

`analysis/tables/` is its output. It ends with "NOT COMPLETE: 71 of 74 lines": those lines are of the other two cards. `analysis/checks.txt` is the output of
`../../rtx4090/repetitions-100/analysis/checks.py` for this window.

| time over the time of FKL (`fkl_fp8`) | printed before | mean of 100 |
|---|---|---|
| cuDNN's FP8 engine, `cudnn_fp8_python` (non-causal) | 0.995 to 1.171 | 0.994 to 1.173 |
| cuDNN's FP8 engine, `cudnn_fp8_python_alt` (causal) | 1.008 to 1.252 | 1.006 to 1.252 |
| FlashInfer's FP8 attention | 0.948 to 1.300 | 0.946 to 1.299 |
| the fastest of them at each point | 0.948 to 1.252 | 0.946 to 1.252 |

FKL is the fastest at 14 of the 20 points, the same 14 as before and the same 14 in every one of the five starts.

## What to know about the values

**The kernels.** All 23 kernels of the two CUDA programs are the ones of `../e16-fp8-libraries`: machine code, registers and memory (`../../rtx4090/repetitions-100/analysis/window-builds.txt`).

**Between the starts.** Largest over smallest of the five means of a series, minus 1: median 0.05 %, largest 1.19 %. No value is above 1.25 times the median of its series.

**The heat-up.** `window/heat-up/` is one run of `e16_flashinfer_prims.py` before start 1. **Its values are not used.** The reason is the rehearsal, one start on a cold card
(not printed): there FKL's program ran first, at 51 C, and was faster than in the record `../e16-fp8-libraries`. Times against that record in %, median of the 20 points (smallest to largest):

| | `fkl_fp8` | `fkl_bf16` | `fkl_fp16` | C at its first row | core clock, MHz |
|---|---|---|---|---|---|
| rehearsal | -1.65 (-3.06 to -0.48) | -0.52 (-2.91 to -0.45) | -0.51 (-2.80 to -0.46) | 51 | 2,887 |
| start 1 | -0.03 (-0.63 to +0.17) | -0.02 (-0.72 to +0.06) | -0.02 (-0.50 to +0.01) | 69 | 2,865 |
| start 2 | +0.17 (-0.03 to +0.49) | +0.01 (-0.03 to +0.46) | +0.00 (-0.23 to +0.45) | 73 | 2,865 |
| start 3 | +0.35 (-0.02 to +0.57) | +0.00 (-0.16 to +0.46) | +0.00 (-0.05 to +0.60) | 74 | 2,865 |
| start 4 | +0.23 (-0.25 to +0.55) | -0.01 (-0.47 to +0.46) | -0.00 (-0.08 to +0.45) | 71 | 2,865 |
| start 5 | +0.45 (+0.01 to +0.76) | +0.01 (-0.02 to +0.47) | +0.02 (-0.04 to +0.65) | 74 | 2,865 |

- With the warm card the times are those of the record again. That fits the temperature as the cause; it is not a separate test of it.
- The other three programs had the times of the record in the rehearsal too.
- Start 1 of `fkl_fp8` is still 0.40 % faster than the mean of starts 2 to 5 (median of the points). That moves the mean of 100 by 0.08 %.
- `analysis/fkl-rows.txt` has every point with its temperature and clock; `analysis/fkl_rows.py` made it. The rehearsal's own files are not in this record (`left-out.txt`).

**The compile cache.** All starts of `e16_fp8_baselines.py` share one TMPDIR, and all 141 files of PyTorch's compile cache there were written in start 1. So the rows
`flashattn4_fp8in_compiled*` were compiled and autotuned once, not five times. The paper does not print them.

**By hand.** The rehearsal had left such a cache in the shared TMPDIR. It was moved to another folder before this window, because the script starts only if that folder is empty.

## Files

`window/` is the window as it ran (`timed/<program>/run1` to `run5`, `heat-up/`, console, script, clock samples), without the lists of running processes and the caches
(`left-out.txt`). `inputs-*.txt` and `flashinfer-modules.sha256` are the checksums that were checked before the first run.
