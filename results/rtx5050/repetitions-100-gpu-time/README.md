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

**Rows with a GPU time longer than the whole call.** 155 of the 240 rows are longer. `gpu_time_longer` in the table marks a row that is longer by more than 1 % and by more than its starts differ. 13 rows have the mark:

| row | points | longer by |
|---|---|---|
| `flashattn4_fp8in` | D 64 S 512 (both masks) and causal S 1,024; D 128 causal S 512 and 1,024 | 6.8 to 16.4 us, 1.01 to 1.39 % |
| `flashattn4_fp8in_alt` | D 64 causal S 512 | 6.4 us, 1.32 % |
| `flashinfer_prims_fp8@q64kv128`, `@q64kv64` | D 64 S 512 (both masks) | 2.8 to 2.9 us, 1.05 to 1.53 % |
| `cudnn_fp8_python` | D 64 causal S 512 and 1,024 | 3.3 and 3.2 us, 2.25 and 1.39 % |
| `fkl_fp8` | D 64 causal S 512 | 1.4 us, 1.21 % |

**The kernels themselves take longer while CUPTI records them.** The reason is documented: with `CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL`, which these programs use, "CUPTI instruments the kernel code to collect the
timing information", and this "can add significant runtime overhead if used on kernels that execute a large number of blocks and that have short execution duration" (CUPTI documentation of CUDA 13.4, section
2.17.1.1, "Execution overhead").

**How much longer a given kernel takes cannot be calculated in advance.** A test after the window (`block-size-test/`) let the two kinds of start take turns within minutes:
- The same rows were longer by the same amount: at D 64, S 512, by 1.4 to 3.2 us or 1.1 to 2.2 % in the six points of the last three lines that were in it. Not only the sum of the kernels is longer than the
  whole call, but also the time from the first kernel to the last.
- The added time does not grow with the number of thread blocks alone: a simple kernel with the same work was longer by 6.4 to 7.1 us in 65,536 to 8,192 blocks, and by 18.2 us in 4,096 blocks. The number of
  threads was the same in all these cases, so a cost per thread or per warp is not excluded, but alone it would not explain the 18.2 us.

Every row keeps its measured GPU time, so a ratio of GPU times has on both sides what CUPTI adds. Of the 13 rows, only `fkl_fp8` is used in the 60 comparisons, in three of them; they differ from those with whole
calls by -0.63, -0.63 and -0.32 %. (`cudnn_fp8_python` is a candidate at these points, but its `_alt` is faster and is the one used.)

Before the window another rule was planned for rows with many small thread blocks: their whole call would have counted where it is shorter. It was dropped after this test, and no comparison depended on it.

**Same results, same kernels.** The errors against the reference are those of `../repetitions-100` in all 1,245 rows. All 23 kernels of the two CUDA programs have the machine code of the programs of that
record (compared before the window).

**Between the starts.** Largest over smallest of the five means of a series, minus 1: median 0.05 %, largest 1.36 % (whole calls: 0.05 and 1.19). Start 1 against the mean of starts 2 to 5, median of the
points: `fkl_fp8` -0.23 %, all others within 0.05.

**The heat-up.** As in the older window, one run of `e16_flashinfer_prims.py` before start 1 (`window/heat-up/`). **Its values are not used.** At its first timed row the first program was at 70 C (older window: 69 C).

## Files

`block-size-test/` is the test after the window, with its data. `window/` is the window as it ran, without the lists of running processes and the caches (`left-out.txt`). `inputs-*.txt` and `flashinfer-modules.sha256` are the checksums that were checked before the
first run.
