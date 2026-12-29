# RTX 5050: the GPU time of the FP8 attention rows, mean of 100 repetitions (2026-12-29)

The four programs of `../repetitions-100` again, with the GPU time instead of the whole call. **The whole calls are in `../repetitions-100` and are still the times that the paper prints.**
What a GPU time is, the rules and the scripts are in `../../rtx4090/repetitions-100-gpu-time`.

| | |
|---|---|
| window | 2026-12-29, 21:32:53 to 21:59:18, 20 official runs and one heat-up run, all exit 0 and complete, no other job seen by the monitor |
| values | 240 series of exactly 5 x 20, 24,000 values |
| code | fkl-benchmarks 00aba4da02095d04511f21c309c3d525445744b9, FKL 413df91ae3d67e7adf07848c7888f46b28bacb28, nvcc 13.4.92, CUPTI 130401, driver 610.43.02 |
| script | `window/window-script.sh`, sha256 591c5574015be1c43fbb4f28184d3853ef1f3c2f930c89ae8c1d192f2416be2e |
| rows measured again | none: every row had the records of all its kernels at the first attempt |

## The tables

```
python3 results/rtx4090/repetitions-100-gpu-time/scripts-used/gpu_table.py . rtx5050 results/rtx5050/repetitions-100/window/timed results/rtx5050/repetitions-100-gpu-time/window/timed <new folder>
python3 -I results/rtx4090/repetitions-100-gpu-time/analysis/checks.py results/rtx5050/repetitions-100/window results/rtx5050/repetitions-100-gpu-time/window
```

`analysis/gpu-times.csv` (240 rows and points), `analysis/gpu-speedups.csv` (60 comparisons) and `analysis/checks.txt` are their output.

## What to know about the values

**Do not divide a GPU time by a whole call.** The two records are of different starts on different days. A ratio of two rows takes both times from the same record.

**The two times are nearly the same.** GPU time over whole call: 0.992 to 1.023, median 1.0006 (65,536 tokens, calls of 0.1 to 21 ms). The 60 comparisons with GPU times differ from those with whole
calls by -0.63 to +0.40 %, and none changes the side of 1.

**Kernels that overlap.** Only `flashinfer_prims_fp8`, at all 20 points: in 0.9 to 4.7 % of its GPU time two of its kernels run at once. It has one kernel per call; the end of one call overlaps with the
beginning of the next. The row calls FlashInfer's wrapper as a user does, and without another wish of the user the wrapper turns `enable_pdl` (programmatic dependent launch) on for every card from
compute capability 9.0 on. The rows `@q128kv64`, `@q64kv128` and `@q64kv64` call the function under the wrapper, where it is off by default. A moment with two kernels counts once.
The wrapper is called in the same way in both kinds of start, so the whole calls of `../repetitions-100` have the early start of the next kernel too, and both times treat this row alike.

**Rows with a GPU time longer than the whole call.** 155 of the 240 rows are longer, 13 of them by more than 1 %:
- 6 rows of `flashattn4_fp8in` and `flashattn4_fp8in_alt`, up to 1.39 % (17.5 us at most over all their points). The rows with PyTorch's eager conversion from FP8 before the attention were named before the
  window: where their whole call is shorter, it counts as their GPU time (`named_before_the_window` in the table).
- 7 other rows, marked with `look_for_the_reason`: `cudnn_fp8_python` (D 64, causal, S 512 and 1,024), `flashinfer_prims_fp8@q64kv128` and `@q64kv64` (D 64, S 512, both masks) and `fkl_fp8` (D 64, causal, S 512), by
  1.4 to 3.4 us. Their measured GPU time stays. The clock was the same in both windows, except for `fkl_fp8`, where it was about 0.4 % lower this time.

The table always keeps the measured number. No named row is in the 60 comparisons. Of the seven others, `fkl_fp8` is used in three of them, with its measured GPU time; these three differ from the whole
calls by -0.63, -0.63 and -0.32 %. `cudnn_fp8_python` is a candidate in four at S 512 and 1,024, but its `_alt` is faster there and is the one used.

**The cause is not known.** The reason given before the window for the named rows was a cost of CUPTI in each of their many small blocks. A short test on this card after the window, with whole calls and
GPU times in turn, did not confirm it (its files are not in this repository):
- It is not the other day. Six of the seven rows were in the test (not `cudnn_fp8_python` at S 1,024) and were longer again, by 1.4 to 3.2 us.
- Fewer blocks did not help. `affineBf16`, the second kernel of `mma_epilogue_separate`, with blocks of 1,024 threads instead of 256 has a quarter of the blocks; the row was then longer by 28.5 us instead of
  16.8 (D 128, S 512, causal).
- Rows with the same number of blocks differ: at D 64 and S 512 the GPU time was longer by 0.64 to 3.22 us with 512 blocks and by 0.35 to 3.00 us with 1,024.

**Same results, same kernels.** The errors against the reference are those of `../repetitions-100` in all 1,245 rows. All 23 kernels of the two CUDA programs have the machine code of the programs of that
record (compared before the window).

**Between the starts.** Largest over smallest of the five means of a series, minus 1: median 0.05 %, largest 1.36 % (whole calls: 0.05 and 1.19). Start 1 against the mean of starts 2 to 5, median of the
points: `fkl_fp8` -0.23 %, all others within 0.05.

**The heat-up.** As in the older window, one run of `e16_flashinfer_prims.py` before start 1 (`window/heat-up/`). **Its values are not used.** At its first timed row the first program was at 70 C (older window: 69 C).

## Files

`window/` is the window as it ran, without the lists of running processes and the caches (`left-out.txt`). `inputs-*.txt` and `flashinfer-modules.sha256` are the checksums that were checked before the
first run.
