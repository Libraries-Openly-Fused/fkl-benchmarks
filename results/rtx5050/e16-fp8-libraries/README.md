# Attention with Q, K and V in FP8 on the RTX 5050: all libraries in one session

- **Work:** 20 configurations (D 64 and 128, no mask and causal, S 512 to 8,192) with 65,536 tokens (BH x S) each, one head per sequence. Oscar chose this number on 2026-12-25 for this card, so that a run is shorter. The times are NOT comparable with the records of 262,144 tokens on the RTX 4090. The sums of the input files are in `inputs-*-sha256.txt`.
- **Programs:** fkl-benchmarks main `d3eee6a920fcb640f2e147dc461cbb21cd103d7e`, FKL `413df91ae3d67e7adf07848c7888f46b28bacb28`, compiled for sm_120 (`manifest.sha256`). Every CSV of a C++ program names both commits. The CSV files of `e16_fp8_baselines.py` name no commit: its hash in `manifest.sha256` is that of the file at this commit. `e16_flashinfer_prims.csv` names the commit and the checksum of every kernel.
- **Window:** 2026-12-27, 00:10:37 to 00:34:07 (+01:00), 23 of 23 runs, no stop and no other job. Oscar gave the machine for the official attention runs of the evening of 2026-12-26 (relayed by the coordinator).
- **Libraries:** `window/environment-before.txt` has all versions; FlashInfer runs in an environment of its own (`flashinfer-packages.txt`).

## Summary: time of the other row / time of FKL (above 1: FKL is faster), RTX 5050

Whole call and kernels only; smallest / median / largest over the 20 configurations, and the number of configurations in which FKL is faster.

| case | row | whole call | FKL faster | kernels only | FKL faster |
|---|---|---|---|---|---|
| Q, K and V in FP8 | cuDNN's FP8 engine, own choice (`cudnn_fp8_python`) | 0.995 / 1.073 / 1.321 | 19 of 20 | 0.981 / 1.054 / 1.292 | 17 of 20 |
| Q, K and V in FP8 | cuDNN's FP8 engine, fastest plan (`cudnn_fp8_python+`) | 0.995 / 1.063 / 1.252 | 19 of 20 | 0.981 / 1.043 / 1.226 | 15 of 20 |
| Q, K and V in FP8 | FlashInfer's FP8 back-end, own tile (`flashinfer_prims_fp8`) | 0.948 / 1.026 / 1.300 | 14 of 20 | 0.965 / 1.048 / 1.331 | 15 of 20 |
| Q, K and V in FP8 | FlashInfer's FP8 back-end, fastest tile (`flashinfer_prims_fp8+`) | 0.948 / 1.026 / 1.300 | 14 of 20 | 0.965 / 1.028 / 1.331 | 15 of 20 |
| Q, K and V in FP8 | flash-attention 4 after a compiled conversion (`flashattn4_fp8in_compiled`) | 1.870 / 2.117 / 2.840 | 20 of 20 | 1.830 / 2.083 / 2.795 | 20 of 20 |
| Q, K and V in FP8 | the same, fastest tile (`flashattn4_fp8in_compiled+`) | 1.870 / 2.110 / 2.840 | 20 of 20 | 1.830 / 2.078 / 2.795 | 20 of 20 |
| Q, K and V in FP8 | CUTLASS after a conversion (`cutlass_fp8in`) | 3.761 / 4.222 / 5.124 | 20 of 20 | 3.694 / 4.171 / 5.046 | 20 of 20 |
| The formats of the products in FKL | FKL, fp16 (`fkl_fp16`) | 0.995 / 1.000 / 1.005 | 5 of 20 | 0.994 / 1.000 / 1.003 | 9 of 20 |
| The formats of the products in FKL | FKL, FP8 products (`fkl_fp8`) | 0.496 / 0.535 / 0.567 | 0 of 20 | 0.502 / 0.538 / 0.573 | 0 of 20 |

- **Q, K and V in FP8:** FKL is the fastest of all rows in 14 of 20 configurations; in the others the fastest one is FlashInfer's FP8 back-end (5), cuDNN's FP8 engine (1), and it takes at least 0.948 of FKL's time.

A name with `+` is not a row of the CSV files: it is the faster one, in each configuration, of the package's own choice and its other plan or tile (rows `*_alt`, `@q..kv..`).

## Per configuration

### Q, K and V in FP8

Whole call in microseconds: the median over the three rounds of each round's median, in brackets the spread over the rounds in % (largest / smallest - 1). In the second line of each configuration: kernels only, from the Nsight Systems run.

| D | mask | S | | FKL, FP8 products | cuDNN's FP8 engine, own choice | FlashInfer's FP8 back-end, own tile | flash-attention 4 after a compiled conversion | CUTLASS after a conversion |
|---|---|---|---|---|---|---|---|---|
| 64 | none | 512 | call | 177.2 (0.63 %) | 207.4 (0.05 %) | 197.4 (0.07 %) | 414.7 (0.11 %) | 763.2 (0.02 %) |
| | | | kernels | 179.3 | 206.9 | 204.1 | 413.3 | 761.8 |
| 64 | none | 1024 | call | 347.3 (0.20 %) | 391.9 (0.45 %) | 355.7 (0.01 %) | 727.0 (0.08 %) | 1399.3 (0.01 %) |
| | | | kernels | 353.3 | 391.1 | 368.4 | 724.9 | 1397.3 |
| 64 | none | 2048 | call | 692.0 (0.16 %) | 762.5 (0.44 %) | 677.1 (0.03 %) | 1352.0 (0.43 %) | 2673.9 (0.02 %) |
| | | | kernels | 702.8 | 761.5 | 701.4 | 1349.2 | 2673.2 |
| 64 | none | 4096 | call | 1377.7 (0.22 %) | 1499.3 (0.04 %) | 1318.2 (0.02 %) | 2605.1 (0.43 %) | 5220.5 (0.01 %) |
| | | | kernels | 1393.7 | 1497.4 | 1365.9 | 2607.6 | 5221.6 |
| 64 | none | 8192 | call | 2743.5 (0.16 %) | 2971.9 (0.01 %) | 2601.2 (0.01 %) | 5130.4 (0.05 %) | 10318.9 (0.01 %) |
| | | | kernels | 2793.1 | 2967.7 | 2695.3 | 5112.4 | 10318.3 |
| 64 | causal | 512 | call | 112.4 (0.46 %) | 148.5 (0.02 %) | 146.2 (0.07 %) | 312.2 (0.07 %) | 494.8 (0.06 %) |
| | | | kernels | 114.6 | 148.0 | 152.4 | 309.6 | 493.4 |
| 64 | causal | 1024 | call | 201.0 (0.34 %) | 233.5 (0.01 %) | 230.4 (0.43 %) | 471.9 (0.06 %) | 822.1 (0.08 %) |
| | | | kernels | 204.2 | 231.9 | 240.8 | 468.0 | 819.5 |
| 64 | causal | 2048 | call | 378.0 (0.13 %) | 402.0 (0.03 %) | 395.4 (0.03 %) | 796.4 (0.43 %) | 1479.8 (0.16 %) |
| | | | kernels | 383.6 | 401.1 | 405.6 | 793.4 | 1479.7 |
| 64 | causal | 4096 | call | 723.6 (0.07 %) | 738.0 (0.01 %) | 719.9 (0.03 %) | 1450.1 (0.07 %) | 2788.5 (0.16 %) |
| | | | kernels | 731.7 | 739.5 | 726.5 | 1444.1 | 2783.7 |
| 64 | causal | 8192 | call | 1383.5 (0.23 %) | 1408.8 (0.03 %) | 1377.9 (0.01 %) | 2731.7 (0.04 %) | 5388.7 (0.16 %) |
| | | | kernels | 1411.4 | 1418.2 | 1392.0 | 2725.6 | 5380.7 |
| 128 | none | 512 | call | 349.3 (0.19 %) | 381.1 (0.04 %) | 389.5 (0.04 %) | 865.5 (0.43 %) | 1669.5 (0.00 %) |
| | | | kernels | 355.0 | 380.6 | 402.4 | 861.2 | 1668.9 |
| 128 | none | 1024 | call | 672.6 (0.41 %) | 694.7 (0.05 %) | 703.6 (0.08 %) | 1494.5 (0.03 %) | 2906.5 (0.02 %) |
| | | | kernels | 682.2 | 693.7 | 728.4 | 1491.6 | 2906.4 |
| 128 | none | 2048 | call | 1295.7 (0.03 %) | 1320.9 (0.01 %) | 1331.4 (0.03 %) | 2755.2 (0.00 %) | 5583.3 (0.00 %) |
| | | | kernels | 1309.6 | 1319.6 | 1379.2 | 2747.2 | 5582.3 |
| 128 | none | 4096 | call | 2565.1 (0.01 %) | 2573.1 (0.02 %) | 2582.1 (0.00 %) | 5278.2 (0.01 %) | 10732.3 (0.01 %) |
| | | | kernels | 2592.6 | 2569.3 | 2676.4 | 5264.3 | 10730.6 |
| 128 | none | 8192 | call | 5104.1 (0.02 %) | 5076.9 (0.00 %) | 5078.1 (0.02 %) | 10323.1 (0.01 %) | 21170.7 (0.01 %) |
| | | | kernels | 5166.0 | 5069.6 | 5262.7 | 10296.9 | 21164.2 |
| 128 | causal | 512 | call | 213.3 (0.22 %) | 276.8 (0.04 %) | 268.9 (0.02 %) | 605.5 (0.28 %) | 1092.8 (0.01 %) |
| | | | kernels | 216.4 | 275.7 | 280.9 | 604.8 | 1091.8 |
| 128 | causal | 1024 | call | 377.0 (0.24 %) | 431.6 (0.03 %) | 424.9 (0.02 %) | 920.6 (0.34 %) | 1753.4 (0.03 %) |
| | | | kernels | 383.7 | 430.2 | 444.6 | 917.2 | 1753.1 |
| 128 | causal | 2048 | call | 702.5 (0.44 %) | 741.9 (0.02 %) | 737.1 (0.02 %) | 1560.3 (0.07 %) | 3072.2 (0.05 %) |
| | | | kernels | 712.7 | 740.3 | 755.5 | 1554.7 | 3070.9 |
| 128 | causal | 4096 | call | 1319.9 (0.03 %) | 1361.5 (0.02 %) | 1346.6 (0.02 %) | 2842.6 (0.08 %) | 5686.6 (0.02 %) |
| | | | kernels | 1338.3 | 1359.8 | 1359.7 | 2834.4 | 5685.8 |
| 128 | causal | 8192 | call | 2563.7 (0.03 %) | 2597.6 (0.01 %) | 2585.9 (0.02 %) | 5359.8 (0.06 %) | 10919.9 (0.04 %) |
| | | | kernels | 2596.9 | 2594.2 | 2607.0 | 5346.3 | 10916.4 |

### The formats of the products in FKL

Whole call in microseconds: the median over the three rounds of each round's median, in brackets the spread over the rounds in % (largest / smallest - 1). In the second line of each configuration: kernels only, from the Nsight Systems run.

| D | mask | S | | FKL, bf16 | FKL, fp16 | FKL, FP8 products |
|---|---|---|---|---|---|---|
| 64 | none | 512 | call | 328.8 (0.06 %) | 328.5 (0.07 %) | 177.2 (0.63 %) |
| | | | kernels | 329.0 | 328.2 | 179.3 |
| 64 | none | 1024 | call | 639.8 (0.04 %) | 639.6 (0.03 %) | 347.3 (0.20 %) |
| | | | kernels | 643.0 | 639.4 | 353.3 |
| 64 | none | 2048 | call | 1267.5 (0.44 %) | 1261.7 (0.47 %) | 692.0 (0.16 %) |
| | | | kernels | 1268.0 | 1267.5 | 702.8 |
| 64 | none | 4096 | call | 2505.4 (0.47 %) | 2505.8 (0.02 %) | 1377.7 (0.22 %) |
| | | | kernels | 2516.9 | 2516.8 | 1393.7 |
| 64 | none | 8192 | call | 4990.7 (0.46 %) | 5013.5 (0.44 %) | 2743.5 (0.16 %) |
| | | | kernels | 5012.9 | 5013.7 | 2793.1 |
| 64 | causal | 512 | call | 198.4 (0.72 %) | 198.2 (0.52 %) | 112.4 (0.46 %) |
| | | | kernels | 200.0 | 200.5 | 114.6 |
| 64 | causal | 1024 | call | 374.9 (0.04 %) | 374.5 (0.46 %) | 201.0 (0.34 %) |
| | | | kernels | 376.7 | 376.7 | 204.2 |
| 64 | causal | 2048 | call | 688.9 (0.03 %) | 688.9 (0.45 %) | 378.0 (0.13 %) |
| | | | kernels | 689.1 | 688.9 | 383.6 |
| 64 | causal | 4096 | call | 1295.8 (0.03 %) | 1295.7 (0.02 %) | 723.6 (0.07 %) |
| | | | kernels | 1295.4 | 1295.7 | 731.7 |
| 64 | causal | 8192 | call | 2534.5 (0.10 %) | 2531.1 (0.53 %) | 1383.5 (0.23 %) |
| | | | kernels | 2532.8 | 2534.2 | 1411.4 |
| 128 | none | 512 | call | 675.5 (0.02 %) | 675.3 (0.02 %) | 349.3 (0.19 %) |
| | | | kernels | 675.2 | 675.0 | 355.0 |
| 128 | none | 1024 | call | 1318.1 (0.03 %) | 1317.9 (0.01 %) | 672.6 (0.41 %) |
| | | | kernels | 1317.4 | 1317.7 | 682.2 |
| 128 | none | 2048 | call | 2602.2 (0.02 %) | 2601.8 (0.03 %) | 1295.7 (0.03 %) |
| | | | kernels | 2601.8 | 2602.1 | 1309.6 |
| 128 | none | 4096 | call | 5167.5 (0.03 %) | 5167.1 (0.03 %) | 2565.1 (0.01 %) |
| | | | kernels | 5167.7 | 5167.1 | 2592.6 |
| 128 | none | 8192 | call | 10294.1 (0.02 %) | 10294.0 (0.01 %) | 5104.1 (0.02 %) |
| | | | kernels | 10294.3 | 10294.6 | 5166.0 |
| 128 | causal | 512 | call | 399.6 (0.36 %) | 398.7 (0.36 %) | 213.3 (0.22 %) |
| | | | kernels | 405.2 | 403.6 | 216.4 |
| 128 | causal | 1024 | call | 720.7 (0.02 %) | 721.0 (0.03 %) | 377.0 (0.24 %) |
| | | | kernels | 720.5 | 720.5 | 383.7 |
| 128 | causal | 2048 | call | 1364.8 (0.04 %) | 1364.9 (0.02 %) | 702.5 (0.44 %) |
| | | | kernels | 1364.9 | 1364.4 | 712.7 |
| 128 | causal | 4096 | call | 2613.4 (0.05 %) | 2613.2 (0.02 %) | 1319.9 (0.03 %) |
| | | | kernels | 2612.4 | 2612.8 | 1338.3 |
| 128 | causal | 8192 | call | 5132.1 (0.01 %) | 5132.1 (0.01 %) | 2563.7 (0.03 %) |
| | | | kernels | 5131.2 | 5132.2 | 2596.9 |

### The other plans and tiles (`*_alt`)

Only in the configurations in which a check before the rounds found one that is faster than the package's own choice (`window/plan-choices*.tsv`).

| row | D | mask | S | own choice, us | `*_alt`, us | ratio |
|---|---|---|---|---|---|---|
| `flashattn4_fp8in_compiled_alt` | 64 | causal | 512 | 312.2 | 289.2 | 0.926 |
| `flashattn4_fp8in_alt` | 64 | causal | 512 | 504.0 | 480.2 | 0.953 |
| `cudnn_fp8_python_alt` | 64 | causal | 512 | 148.5 | 140.8 | 0.948 |
| `flashattn4_fp8in_compiled_alt` | 64 | causal | 1024 | 471.9 | 450.0 | 0.954 |
| `flashattn4_fp8in_alt` | 64 | causal | 1024 | 664.2 | 641.7 | 0.966 |
| `cudnn_fp8_python_alt` | 64 | causal | 1024 | 233.5 | 225.4 | 0.965 |
| `flashattn4_fp8in_compiled_alt` | 64 | causal | 2048 | 796.4 | 774.9 | 0.973 |
| `flashattn4_fp8in_alt` | 64 | causal | 2048 | 991.5 | 970.1 | 0.978 |
| `cudnn_fp8_python_alt` | 64 | causal | 2048 | 402.0 | 393.8 | 0.980 |
| `flashattn4_fp8in_compiled_alt` | 64 | causal | 4096 | 1450.1 | 1430.6 | 0.987 |
| `flashattn4_fp8in_alt` | 64 | causal | 4096 | 1642.5 | 1620.0 | 0.986 |
| `cudnn_fp8_python_alt` | 64 | causal | 4096 | 738.0 | 730.0 | 0.989 |
| `flashattn4_fp8in_compiled_alt` | 64 | causal | 8192 | 2731.7 | 2711.6 | 0.993 |
| `flashattn4_fp8in_alt` | 64 | causal | 8192 | 2921.3 | 2900.9 | 0.993 |
| `cudnn_fp8_python_alt` | 64 | causal | 8192 | 1408.8 | 1401.1 | 0.995 |
| `cudnn_fp8_python_alt` | 128 | causal | 512 | 276.8 | 265.7 | 0.960 |
| `cudnn_fp8_python_alt` | 128 | causal | 1024 | 431.6 | 422.8 | 0.980 |
| `cudnn_fp8_python_alt` | 128 | causal | 2048 | 741.9 | 731.6 | 0.986 |
| `cudnn_fp8_python_alt` | 128 | causal | 4096 | 1361.5 | 1345.8 | 0.988 |
| `cudnn_fp8_python_alt` | 128 | causal | 8192 | 2597.6 | 2583.6 | 0.995 |

## Registers, occupancy and precision (D 64, no mask, S 512)

Nsight Compute, one untimed call per row; for a call with several kernels, the attention kernel. Kernels per call from the timed runs.

| row | kernels per call | registers | achieved occupancy, % | products computed in |
|---|---|---|---|---|
| `fkl_fp8` | 1 | 167 | 24.2 | fp8 |
| `fkl_bf16` | 1 | 255 | 16.3 | bf16 |
| `fkl_fp16` | 1 | 255 | 16.3 | fp16 |
| `cutlass_fp8in` | 2 | 121 | 32.5 | bf16 |
| `cudnn_fp8_python` | 1 | 168 | 18.5 | fp8 |
| `flashattn4_fp8in` | 7 | 255 | 16.3 | bf16 |
| `flashattn4_fp8in_compiled` | 4 | 255 | 16.3 | bf16 |
| `flashinfer_prims_fp8` | 1 | 168 | 18.4 | fp8 |
| `flashinfer_prims_fp8@q128kv64` | 1 | 168 | 18.6 | fp8 |
| `flashinfer_prims_fp8@q64kv128` | 1 | 240 | 10.2 | fp8 |
| `flashinfer_prims_fp8@q64kv64` | 1 | 240 | 10.4 | fp8 |

## Spread, clocks, errors

- 240 rows, each timed in three rounds. Largest spread of the rounds 0.7 %; 0 rows above 3 %.
- SM clock, median of the rows 2865 MHz (lowest row 2572); highest temperature 78 C; 10 rows with a run more than 5 % below the window's median clock (`analysis/row-clock.csv`).
- Error of the output against an fp32 attention of the row's own inputs, first and last head: `max_abs_err` and `mean_abs_err` in `analysis/rows.csv`, equal in the three rounds.

## What to know

- **The checks before the rounds** (`window/check/`) time every other plan of cuDNN's Python engine and every other tile of flash-attention 4 that the package accepts, in three passes. `scripts/e16_plan_choices.py` writes the faster ones into `window/plan-choices*.tsv`; the rounds then have a row `*_alt` for them.
- **Why this session exists:** the first official run of this card (`../e16-libraries`, two hours earlier) had no FlashInfer row for FP8 inputs. This one measures all libraries again, so that every comparison is within one session. The rows that both have agree within 0.995 to 1.011.
- **Short tests do not replace it:** with few blocks per row `fkl_fp8` was up to 6 % faster than here, FlashInfer's rows at most 1 %. The median clock is the same (2,865 MHz); no reason is given for this.
- **FlashInfer's FP8 back-end** is `cute-dsl-prims`, for compute capability 12.0 only. A user has to name it: `auto` takes another one, which refuses these inputs. Its 16 kernels were compiled once, before the window, and a measured run cannot compile. `flashinfer_prims_fp8` is the library's wrapper with its only tile, 128 x 128; the rows `@q..kv..` call the function under it with the other tiles that it has.
- **Nsight Compute and FlashInfer:** the profiled call uses `--target-processes application-only`, as `pytorch-attention/e16_flashinfer.md` says.
- **Kernel-only times** come from one Nsight Systems run per program; registers, occupancy and opcodes from one Nsight Compute run at D 64, no mask, S 512.

## Files

| | |
|---|---|
| `window/` | the script, its console, and per run the CSV file, the output, the load and the processes; `gpu_clocks.csv` every 100 ms |
| `analysis/` | `rows.csv` (one line per row and configuration), `kernels.csv` (every profiled kernel), `row-clock.*`, `plans.csv` (cuDNN's plans), `notes.txt` |
| `scripts-used/` | the generator of the window script and the scripts of the analysis; they also use `e16_compose_clock.py` and `e16_compose_tables.py` of `results/rtx4090/e16-compose/scripts-used` |
| `mock/` | the tests of the window script with stubs, no GPU (61 passed, 0 failed) |
| `left-out.txt` | the files that are not here, with size, SHA-256 and the reason |
