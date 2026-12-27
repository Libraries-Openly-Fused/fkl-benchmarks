# RTX 4090: every timed result as the mean of 100 repetitions (2026-12-27)

Five starts of every program with 20 repetitions each. Two rows of a ratio are timed strictly in turn: one call of A, one call of B. Before repetition 0 the
same calls run for at least 500 ms. Every single value is in `<program>_repetitions.csv` (`common/repetitions_csv.h`), and no value is left out of a mean.
The RTX 5050 is in `../../rtx5050/repetitions-100`; the scripts of both windows are here.

| | |
|---|---|
| window | 2026-12-27, 20:56:12 to 22:22:26, 85 runs (17 programs, five starts), all exit 0 and complete, no other job seen by the monitor |
| values | 160 files, 838 series of exactly 5 x 20, 83,800 values |
| code | fkl-benchmarks c1c90b9e56a0cd3d9724e46111a80782e3db0e6a, FKL 413df91ae3d67e7adf07848c7888f46b28bacb28, nvcc 13.4.92, driver 610.43.02 |
| script | `window/window-script.sh`, sha256 2cbf4bf3928dd8ad1492d6ec599578666f4db660bd219f5edfb8acb2faf92097 |

Not repeated, because they are not timings of this kind: compile times, registers, occupancy, kernels per call, lines of code, errors and bytes. The programs of the
2025 version were not run.

## The tables

From the root of the repository; the script reads only `window/timed`:

```
python3 -I scripts/repetitions_tables.py --out <new folder> --records results results/rtx4090/repetitions-100/window/timed
```

`analysis/tables/` is its output. It ends with "NOT COMPLETE: 11 of 74 lines": those lines are of the RX 9060 (8) and the RTX 5050 (3).
`analysis/checks.py` counts the facts below again from the single values; `analysis/checks.txt` is its output.

| what | printed before | mean of 100 |
|---|---|---|
| pipeline, OpenCV-CUDA / cvGS | 37.4 to 175.2 | 37.9 to 169.6 |
| pipeline, FKL / hand-written kernel (time) | 1.00 to 1.05 | 1.00 to 1.10 |
| pipeline, NPP / FastNPP, its CPU part once | 36.2 to 144.6 | 36.8 to 146.4 |
| pipeline, NPP / FastNPP, its CPU part in every call | 31.0 to 113.6 | 33.7 to 115.0 |
| stencil, OpenCV-CUDA / FKL | 2.62 to 15.15 | 2.61 to 13.53 |
| stencil, NPP / FKL | 2.25 to 13.30 | 2.31 to 12.09 |
| reduction, OpenCV-CUDA / FKL | 7.44 to 59.7 | 7.40 to 59.0 |
| reduction, NPP / FKL | 4.27 to 34.95 | 4.24 to 34.31 |
| kernel with every library / FKL only, us | 5.94 / 5.74 = 1.027 | 5.89 / 5.70 = 1.033 |
| attention, FlashInfer / FKL, affine output | 0.96 to 1.09 | 0.94 to 1.09 |
| attention, FlashInfer / FKL, FP8 cache | 0.88 to 1.26 | 0.89 to 1.25 |

The cross-library table and the other attention rows are in `old-and-new.csv`: times of the cross-library table -0.2 to +1.2 %, ratios of attention -2.6 to +2.3 %.

## What to know about the values

**The kernels are those of the printed registers.** The paper's times now come from this record, its registers, occupancy and kernels per call from others: `../part-e-kernels` for the
stencil and the reduction, `../e21-cross-library-ncu` for the cross-library table, `../e16-libraries` for attention. The timed kernels are the same: all 328 kernels of the ten CUDA programs
of this window have the machine code, registers and memory of the builds behind those records and, for the pipeline and the mixed kernel, behind the earlier times (`analysis/window-builds.txt`,
made by `analysis/kernels.py`). For the FP8 cache, `mma_fp8kv_fused` at D 64, S 512, no mask, this is the kernel of `../e16-libraries` with 168 registers and an achieved occupancy of 23.8 %, not
the older one of `../part-e-kernels` with 195 registers and 16.5 %. Kernels that the Python libraries, Triton and Halide compile at run time are not in this comparison.

**Between the starts.** Largest over smallest of the five means of a series, minus 1, median of the series: attention 0.57 %, stencil 0.47, reduction 0.75,
cross-library table 0.70, mixed kernel 0.65, FastNPP 2.50, pipeline 2.93. The largest is 12.9 % (FastNPP with its CPU part in every call, 10 crops).
55 of the 83,800 values are more than 1.25 times the median of their series; they are in the means.

**Start 1.** The card was at 38 C when the window started. Start 1 against the mean of starts 2 to 5, median of the 20 points: `mma_raw` -0.26 %, `mma_epilogue_fused` -0.23 %,
`mma_fp8kv_fused` -0.30 %, the printed rows of cuDNN and FlashInfer within 0.1 %. That moves a mean of 100 by about 0.05 %.

**In turn against alone.** The stencil's ratios are 2 to 11 % lower than before from 10 crops on. In the rehearsal every row of the pipeline, stencil and reduction programs
was also timed alone (100 calls): in turn, FKL's batched stencil is up to 16.4 % slower, OpenCV-CUDA and NPP up to 6.8 % (`analysis/in-turn-against-alone.md`; one start of the
rehearsal, not printed). Inferred, not tested: the calls of the other library push its tensor (37.5 MiB at 150 crops) out of the 72 MiB L2 cache.

**FKL against the hand-written kernel at 20 and 30 crops.** These are the two points above 1.05. FKL's time over the time of the hand-written kernel:

| crops | mean of the 100 ratios | standard error | means of the five starts | ratio of the two means |
|---|---|---|---|---|
| 20 | 1.100 | 0.017 | 1.03 to 1.17 | 1.089 |
| 30 | 1.093 | 0.016 | 1.02 to 1.13 | 1.083 |
| the other 13 | 1.003 to 1.048 | 0.005 to 0.020 | 0.96 to 1.10 | 0.983 to 1.047 |

- At 20 and 30 crops the mean of the ratios is about 1 % above the ratio of the means.
- The machine code is the one of November: all 182 kernels of the program are the same, instructions and registers, as in the build behind `../e4-build-once`.
- Both kernels take 3 to 11 us, and one interval holds one call.
- Observed: the times of single calls come in steps of 0.032 us, and 55 % of the values of this program under 12 us are exact multiples of 1.024 us.
- Documented, for `cudaEventElapsedTime`: "Computes the elapsed time between two events (in milliseconds with a resolution of around 0.5 microseconds)."
  ([CUDA Runtime API, Event Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html#group__cudart__event_1ga40159125411db92c835edb46a0989cd6), page of
  version 13.5, read on 2026-12-27; the same sentence is in `cuda_runtime_api.h` of the CUDA 13.4 toolkit used here.)

**By hand.** Before this window an empty folder that PyTorch had left in the shared TMPDIR during the rehearsal was removed, because the script starts only if that folder is empty.

## Files

| | |
|---|---|
| `window/` | the window as it ran: `timed/<program>/run1` to `run5`, console, script, clock samples. The lists of running processes are taken out, see `left-out.txt` |
| `analysis/` | the tables, the checks, the comparison of the kernels, the rehearsal's comparison in turn against alone |
| `left-out.txt` | what is not in this record and where it is kept |
| `inputs-*.txt`, `flashinfer-modules.sha256` | checksums of the inputs and of FlashInfer's compiled modules, checked before the first run |
| `scripts-used/window.in.sh` | the window script of both cards, with `@NAMES@` for what differs |
| `scripts-used/make_window.py` | writes the four scripts from it (official and rehearsal, RTX 4090 and RTX 5050) and the manifest of the files that they check |
| `scripts-used/functions.sh` | the guard functions of the official attention window of 2026-12-26, unchanged |
| `scripts-used/check_run.py` | is a run complete? The window stops at the first one that is not |
| `scripts-used/e19_sweep.sh` | the stencil's 16 processes, one per number of crops |
| `scripts-used/assemble.sh` | the clean checkout of main, the builds, the lists and the scripts |
| `scripts-used/after.py` | runs, exits and minutes of a window; the table in turn against alone |
| `scripts-used/mock_tests.sh`, `mockkit/` | the tests of the scripts with stubs, no GPU; `mock-tests-*.txt` are their results |

The heat-up of the RTX 5050 was added to `window.in.sh`, `make_window.py` and `mock_tests.sh` after the window of the RTX 4090. The changed generator writes the scripts of
the RTX 4090 and of the RTX 5050's rehearsal byte for byte as they ran.

Order: programs that belong together stay together (attention; the cross-library table; the others). The order of these groups and the order inside them change from start to
start. No nsys and no ncu.
