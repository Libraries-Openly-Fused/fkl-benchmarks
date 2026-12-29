# RTX 4090: the GPU time of the attention rows, mean of 100 repetitions (2026-12-29)

The attention programs of `../repetitions-100` again, with the same rows, inputs, starts and repetitions, but with the GPU time instead of the whole call.
**The whole calls are in `../repetitions-100` and are still the times that the paper prints.** The RTX 5050 is in `../../rtx5050/repetitions-100-gpu-time`.

**GPU time** of a call: the time in which at least one of its GPU operations (kernels, copies, sets) runs, from the activity records of CUPTI. What the processor does before
the first kernel is not in it, and neither is a pause between two kernels. `common/gpu_time.h` describes it.

| | |
|---|---|
| window | 2026-12-29, 20:30:30 to 21:32:51, 30 runs (6 programs, five starts), all exit 0 and complete, no other job seen by the monitor |
| values | 540 series of exactly 5 x 20, 54,000 values |
| code | fkl-benchmarks 00aba4da02095d04511f21c309c3d525445744b9, FKL 413df91ae3d67e7adf07848c7888f46b28bacb28, nvcc 13.4.92, CUPTI 130401, driver 610.43.02 |
| script | `window/window-script.sh`, sha256 58e2ea0b7790293164c9d4d55ced7adf191a72e46a14ce401cf45a1fe833586e |
| rows measured again | none: every row had the records of all its kernels at the first attempt |

## The tables

```
python3 results/rtx4090/repetitions-100-gpu-time/scripts-used/gpu_table.py . rtx4090 results/rtx4090/repetitions-100/window/timed results/rtx4090/repetitions-100-gpu-time/window/timed <new folder>
python3 -I results/rtx4090/repetitions-100-gpu-time/analysis/checks.py results/rtx4090/repetitions-100/window results/rtx4090/repetitions-100-gpu-time/window
```

- `analysis/gpu-times.csv`: 540 rows and points, whole call and GPU time side by side, with the GPU operations per call and the spread of the starts.
- `analysis/gpu-speedups.csv`: the 183 comparisons of the paper's attention lines, once with the GPU times and once with the whole calls.
- `analysis/checks.txt`: the output of the second command, the facts below from the raw files.

## What to know about the values

**Do not divide a GPU time by a whole call.** The two records are of different starts on different days. The column `gpu_over_whole` is a remark and not a result.
A ratio of two rows takes both times from the same record.

**At these sizes the two times are nearly the same.** GPU time over whole call: 0.996 to 1.013, median 1.0004 (262,144 tokens, calls of 0.1 to 10 ms). The 183 comparisons
with GPU times differ from those with whole calls by -0.51 to +0.87 %. Three of them change the side of 1, all three between 0.996 and 1.002.

**Rows with a GPU time longer than the whole call.** One GPU cannot work longer than the call lasts, but these are different starts, and 327 of the 540 rows are longer, nearly all by a few
tenths of a percent. Only one row is longer by more than 1 %: `mma_epilogue_separate`, at three points (up to 1.34 %, 5.3 us). This row was named before the window: where its whole call is shorter,
the whole call counts as its GPU time (`named_before_the_window` in the table). The table always keeps the measured number, and none of the named rows is in the 183 comparisons. The reason given
before the window, a cost of CUPTI in each of the many small blocks of its second kernel, was not confirmed by a test on the RTX 5050 (README of that card). The cause is not known.

**Same results, same kernels.** The errors against the reference are those of `../repetitions-100` in all 2,705 rows. All 55 kernels of the four CUDA programs have the machine code of the programs
of that record (compared before the window).

**The commit in the files.** The files of the CUDA programs name the commit in their first lines. Those of the Python programs (`e16-baselines`, `e16-flashinfer`; on the RTX 5050 `e16-flashinfer-prims`,
`e16-fp8-baselines`) do not. They ran from the same commit: `window/window-files.sha256` has the checksums of their sources, checked before the first run.

**Between the starts.** Largest over smallest of the five means of a series, minus 1: median 0.56 %, largest 3.60 % (whole calls: 0.57 and 3.63).

**Start 1.** The card was at 60 C at the first timed row (56 C in the older window). Start 1 against the mean of starts 2 to 5, median of the points: FKL's rows of
`e16_attention_cu` +0.32 to +0.41 %, CUTLASS -0.21 to -0.25, all others within 0.15.

**Temperature.** The six programs follow each other without the other programs of the older window between them. During the timed rows the card had 60 to 77 C (older window: 53 to 77 C), and the median
core clock of a program differs by at most 15 MHz between the two windows (`analysis/checks.txt`).

## Files

`window/` is the window as it ran, without the lists of running processes and the caches (`left-out.txt`). `scripts-used/` has the scripts of both cards: `derive.py` made `window.in.sh` and
`make_window.py` from those of `../repetitions-100/scripts-used`, `mock-tests-*.txt` are the tests without a GPU before the window. `inputs-*.txt` and `flashinfer-modules.sha256` are the
checksums that were checked before the first run.
