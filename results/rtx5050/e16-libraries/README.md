# The attention section on the RTX 5050: FKL, cuDNN, CUTLASS, FlashInfer and flash-attention 4 in one session

- **Work:** 20 configurations (D 64 and 128, no mask and causal, S 512 to 8,192) with 65,536 tokens (BH x S) each, one head per sequence. Oscar chose this number on 2026-12-25 for this card, so that a run is shorter. The times are NOT comparable with the records of 262,144 tokens on the RTX 4090. The sums of the input files are in `inputs-*-sha256.txt`.
- **Programs:** fkl-benchmarks main `cd1780de4360459acd0ded354509f8f0dfeb6feb`, FKL `413df91ae3d67e7adf07848c7888f46b28bacb28`, compiled for sm_120 (`manifest.sha256`). Every CSV of a C++ program names both commits. The CSV files of the Python programs name no commit: the hashes of these programs in `manifest.sha256` are those of the files at this commit.
- **Window:** 2026-12-26, 22:13:32 to 23:10:56 (+01:00), 46 of 46 runs, no stop and no other job. Oscar gave the machine for the official attention runs of the evening of 2026-12-26 (relayed by the coordinator).
- **Libraries:** `window/environment-before.txt` has all versions; FlashInfer runs in an environment of its own (`flashinfer-packages.txt`).

**The rows with FP8 inputs** (`fkl_fp8`, `fkl_fp16`, `fkl_bf16`, `cutlass_fp8in`, `cudnn_fp8_python`, `flashattn4_fp8in*`) are in `window/` and `analysis/rows.csv`, but not in the tables here: a later session, `../e16-fp8-libraries`, measured them again together with FlashInfer's FP8 back-end. Do not mix times of the two sessions.

**From Python only `cudnn_python` and `flash_attn4`** run with bf16 inputs. The older rows (PyTorch's back-ends, flash-attn 2, Triton) are not measured again: in the record `../e16-attention` and in the rehearsals of this card none of them is the fastest with these two in; the closest, flash-attn 2, ties in one configuration (0.1 %).

## Summary: time of the other row / time of FKL (above 1: FKL is faster), RTX 5050

Whole call and kernels only; smallest / median / largest over the 20 configurations, and the number of configurations in which FKL is faster.

| case | row | whole call | FKL faster | kernels only | FKL faster |
|---|---|---|---|---|---|
| Attention alone (bf16) | cuDNN, own choice (`cudnn_sdpa`) | 0.993 / 1.060 / 1.452 | 15 of 20 | 0.993 / 1.060 / 1.429 | 16 of 20 |
| Attention alone (bf16) | cuDNN, autotune() (`cudnn_sdpa_autotune`) | 0.993 / 1.055 / 1.240 | 16 of 20 | 0.993 / 1.057 / 1.218 | 16 of 20 |
| Attention alone (bf16) | CUTLASS (`cutlass_fmha`) | 1.901 / 2.045 / 2.156 | 20 of 20 | 1.884 / 2.045 / 2.125 | 20 of 20 |
| Attention alone (bf16) | FlashInfer (`flashinfer`) | 0.990 / 1.054 / 1.145 | 19 of 20 | 0.982 / 1.051 / 1.126 | 19 of 20 |
| Attention alone (bf16) | cuDNN from Python, own choice (`cudnn_python`) | 0.949 / 1.005 / 1.262 | 11 of 20 | 0.949 / 1.005 / 1.240 | 11 of 20 |
| Attention alone (bf16) | cuDNN from Python, fastest plan (`cudnn_python+`) | 0.949 / 1.002 / 1.232 | 11 of 20 | 0.949 / 1.002 / 1.211 | 11 of 20 |
| Attention alone (bf16) | flash-attention 4, own choice (`flash_attn4`) | 0.948 / 0.987 / 1.081 | 8 of 20 | 0.940 / 0.983 / 1.066 | 6 of 20 |
| Attention alone (bf16) | flash-attention 4, fastest tile (`flash_attn4+`) | 0.948 / 0.981 / 1.035 | 5 of 20 | 0.940 / 0.977 / 1.030 | 4 of 20 |
| Attention, then o * a + b (affine step) | FKL, separate step (`mma_epilogue_separate`) | 1.009 / 1.060 / 1.328 | 20 of 20 | 1.009 / 1.059 / 1.303 | 20 of 20 |
| Attention, then o * a + b (affine step) | cuDNN, own choice (`cudnn_epilogue`) | 0.998 / 1.097 / 1.576 | 19 of 20 | 0.998 / 1.097 / 1.546 | 19 of 20 |
| Attention, then o * a + b (affine step) | cuDNN, autotune() (`cudnn_epilogue_autotune`) | 0.998 / 1.081 / 1.406 | 19 of 20 | 0.998 / 1.080 / 1.383 | 19 of 20 |
| Attention, then o * a + b (affine step) | CUTLASS (`cutlass_epilogue`) | 1.958 / 2.076 / 2.368 | 20 of 20 | 1.951 / 2.074 / 2.324 | 20 of 20 |
| Attention, then o * a + b (affine step) | FlashInfer (`flashinfer_epilogue_fused`) | 0.989 / 1.053 / 1.149 | 19 of 20 | 0.988 / 1.054 / 1.129 | 19 of 20 |
| K and V stored in FP8, converted to bf16 | FKL, separate step (`mma_fp8kv_separate`) | 0.865 / 0.994 / 1.158 | 7 of 20 | 0.865 / 0.994 / 1.153 | 7 of 20 |
| K and V stored in FP8, converted to bf16 | cuDNN, own choice (`cudnn_fp8dequant`) | 0.916 / 1.035 / 1.684 | 12 of 20 | 0.916 / 1.035 / 1.667 | 12 of 20 |
| K and V stored in FP8, converted to bf16 | cuDNN, autotune() (`cudnn_fp8dequant_autotune`) | 0.916 / 1.036 / 1.499 | 12 of 20 | 0.916 / 1.035 / 1.481 | 12 of 20 |
| K and V stored in FP8, converted to bf16 | CUTLASS (`cutlass_fp8dequant`) | 1.784 / 1.962 / 2.174 | 20 of 20 | 1.785 / 1.958 / 2.183 | 20 of 20 |
| K and V stored in FP8, converted to bf16 | FlashInfer (`flashinfer_fp8kv`) | 0.957 / 1.070 / 1.144 | 14 of 20 | 0.958 / 1.068 / 1.145 | 14 of 20 |

- **Attention alone (bf16):** FKL is the fastest of all rows in 1 of 20 configurations; in the others the fastest one is flash-attention 4 (11), cuDNN from Python (8), and it takes at least 0.948 of FKL's time.
- **Attention, then o * a + b (affine step):** FKL is the fastest of all rows in 18 of 20 configurations; in the others the fastest one is cuDNN (1), FlashInfer (1), and it takes at least 0.989 of FKL's time.
- **K and V stored in FP8, converted to bf16:** FKL is the fastest of all rows in 9 of 20 configurations; in the others the fastest one is cuDNN (7), FlashInfer (4), and it takes at least 0.916 of FKL's time.

A name with `+` is not a row of the CSV files: it is the faster one, in each configuration, of the package's own choice and its other plan or tile (rows `*_alt`).

## Per configuration

### Attention alone (bf16)

Whole call in microseconds: the median over the three rounds of each round's median, in brackets the spread over the rounds in % (largest / smallest - 1). In the second line of each configuration: kernels only, from the Nsight Systems run.

| D | mask | S | | FKL | cuDNN, own choice | cuDNN, autotune() | CUTLASS | FlashInfer | cuDNN from Python, own choice | flash-attention 4, own choice |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | none | 512 | call | 328.5 (0.11 %) | 358.1 (0.07 %) | 352.6 (0.06 %) | 652.8 (0.05 %) | 339.3 (0.05 %) | 356.1 (0.07 %) | 318.0 (0.11 %) |
| | | | kernels | 328.4 | 358.1 | 352.1 | 652.4 | 339.1 | 355.6 | 316.5 |
| 64 | none | 1024 | call | 642.6 (0.48 %) | 682.9 (0.03 %) | 661.8 (0.47 %) | 1288.6 (0.05 %) | 666.8 (0.02 %) | 659.1 (0.06 %) | 629.9 (0.08 %) |
| | | | kernels | 642.2 | 683.1 | 661.6 | 1288.4 | 666.1 | 658.4 | 627.1 |
| 64 | none | 2048 | call | 1267.7 (0.01 %) | 1278.6 (0.02 %) | 1278.6 (0.03 %) | 2563.9 (0.48 %) | 1321.8 (0.06 %) | 1269.3 (0.05 %) | 1255.9 (0.11 %) |
| | | | kernels | 1267.4 | 1278.2 | 1278.1 | 2563.3 | 1321.1 | 1268.2 | 1251.2 |
| 64 | none | 4096 | call | 2516.9 (0.01 %) | 2511.7 (0.22 %) | 2512.0 (0.03 %) | 5110.4 (0.51 %) | 2633.3 (0.43 %) | 2491.2 (0.00 %) | 2508.1 (0.02 %) |
| | | | kernels | 2516.9 | 2511.2 | 2511.1 | 5109.6 | 2631.3 | 2495.4 | 2499.1 |
| 64 | none | 8192 | call | 5013.5 (0.00 %) | 4977.5 (0.02 %) | 4978.4 (0.03 %) | 10259.4 (0.51 %) | 5277.3 (0.44 %) | 4954.4 (0.01 %) | 5034.2 (0.01 %) |
| | | | kernels | 5012.7 | 4977.6 | 4977.4 | 10259.8 | 5273.4 | 4950.5 | 5015.6 |
| 64 | causal | 512 | call | 198.7 (0.25 %) | 288.5 (0.06 %) | 246.4 (0.07 %) | 384.3 (0.44 %) | 227.4 (0.10 %) | 250.7 (0.04 %) | 214.7 (0.13 %) |
| | | | kernels | 201.8 | 288.4 | 245.9 | 384.1 | 227.3 | 250.2 | 215.1 |
| 64 | causal | 1024 | call | 374.7 (0.06 %) | 466.6 (0.04 %) | 409.2 (0.06 %) | 712.3 (0.53 %) | 396.8 (0.03 %) | 400.3 (0.05 %) | 376.8 (0.39 %) |
| | | | kernels | 377.4 | 468.4 | 410.6 | 711.0 | 396.4 | 399.7 | 376.2 |
| 64 | causal | 2048 | call | 688.9 (0.04 %) | 738.1 (0.49 %) | 738.0 (0.50 %) | 1371.1 (0.55 %) | 737.9 (0.15 %) | 699.3 (0.04 %) | 702.3 (0.10 %) |
| | | | kernels | 688.6 | 737.5 | 737.5 | 1367.2 | 737.2 | 698.8 | 699.2 |
| 64 | causal | 4096 | call | 1295.8 (0.01 %) | 1384.2 (0.02 %) | 1384.3 (0.03 %) | 2682.3 (0.53 %) | 1420.4 (0.35 %) | 1307.8 (0.48 %) | 1354.9 (0.09 %) |
| | | | kernels | 1295.6 | 1383.6 | 1383.5 | 2689.5 | 1418.3 | 1306.7 | 1349.6 |
| 64 | causal | 8192 | call | 2532.6 (0.14 %) | 2679.4 (0.04 %) | 2679.3 (0.04 %) | 5300.6 (0.11 %) | 2799.1 (0.69 %) | 2519.8 (0.01 %) | 2639.6 (0.01 %) |
| | | | kernels | 2533.2 | 2678.2 | 2678.3 | 5293.4 | 2785.2 | 2517.5 | 2629.8 |
| 128 | none | 512 | call | 675.0 (0.02 %) | 706.1 (0.49 %) | 685.9 (0.06 %) | 1436.3 (0.48 %) | 668.4 (0.46 %) | 694.7 (0.02 %) | 640.2 (0.00 %) |
| | | | kernels | 679.2 | 706.6 | 685.1 | 1442.7 | 667.3 | 694.0 | 638.1 |
| 128 | none | 1024 | call | 1317.8 (0.04 %) | 1351.2 (0.53 %) | 1320.6 (0.49 %) | 2686.4 (0.01 %) | 1319.5 (0.46 %) | 1299.5 (0.01 %) | 1272.3 (0.02 %) |
| | | | kernels | 1317.4 | 1351.0 | 1319.6 | 2686.2 | 1318.4 | 1298.4 | 1266.9 |
| 128 | none | 2048 | call | 2602.4 (0.01 %) | 2596.1 (0.52 %) | 2597.2 (0.48 %) | 5376.8 (0.03 %) | 2621.0 (0.02 %) | 2509.1 (0.02 %) | 2535.6 (0.02 %) |
| | | | kernels | 2601.8 | 2598.1 | 2597.4 | 5375.6 | 2619.0 | 2507.3 | 2525.6 |
| 128 | none | 4096 | call | 5167.6 (0.01 %) | 5153.0 (0.04 %) | 5154.4 (0.01 %) | 10551.2 (0.02 %) | 5226.8 (0.01 %) | 4928.6 (0.01 %) | 5061.8 (0.03 %) |
| | | | kernels | 5167.1 | 5151.7 | 5151.6 | 10548.9 | 5222.7 | 4925.3 | 5042.4 |
| 128 | none | 8192 | call | 10293.1 (0.01 %) | 10291.9 (0.51 %) | 10294.4 (0.47 %) | 21036.6 (0.02 %) | 10436.5 (0.01 %) | 9769.1 (0.01 %) | 10115.1 (0.02 %) |
| | | | kernels | 10291.5 | 10292.4 | 10295.6 | 21035.6 | 10427.6 | 9764.5 | 10078.6 |
| 128 | causal | 512 | call | 400.3 (0.64 %) | 477.1 (0.01 %) | 468.0 (0.04 %) | 863.0 (0.44 %) | 436.7 (0.56 %) | 488.6 (0.42 %) | 379.8 (0.05 %) |
| | | | kernels | 406.1 | 478.8 | 469.8 | 862.9 | 435.9 | 489.9 | 383.8 |
| 128 | causal | 1024 | call | 720.7 (0.02 %) | 812.8 (0.48 %) | 797.9 (0.50 %) | 1527.6 (0.51 %) | 770.7 (0.63 %) | 788.0 (0.05 %) | 698.0 (0.02 %) |
| | | | kernels | 724.6 | 816.0 | 801.1 | 1526.9 | 768.9 | 787.0 | 695.7 |
| 128 | causal | 2048 | call | 1364.3 (0.09 %) | 1465.4 (0.47 %) | 1465.1 (0.50 %) | 2854.3 (0.09 %) | 1440.2 (0.47 %) | 1379.4 (0.01 %) | 1338.3 (0.03 %) |
| | | | kernels | 1363.7 | 1464.5 | 1464.7 | 2853.7 | 1440.8 | 1378.2 | 1333.1 |
| 128 | causal | 4096 | call | 2613.4 (0.05 %) | 2787.3 (0.52 %) | 2775.8 (0.43 %) | 5483.1 (0.07 %) | 2790.2 (0.23 %) | 2568.2 (0.01 %) | 2621.3 (0.03 %) |
| | | | kernels | 2612.6 | 2785.6 | 2785.8 | 5480.9 | 2791.0 | 2566.7 | 2613.0 |
| 128 | causal | 8192 | call | 5132.7 (0.02 %) | 5425.6 (0.53 %) | 5399.1 (0.47 %) | 10741.6 (0.03 %) | 5469.5 (0.18 %) | 4956.7 (0.01 %) | 5145.8 (0.04 %) |
| | | | kernels | 5133.4 | 5421.1 | 5423.1 | 10738.8 | 5477.0 | 4952.1 | 5125.3 |

### Attention, then o * a + b (affine step)

Whole call in microseconds: the median over the three rounds of each round's median, in brackets the spread over the rounds in % (largest / smallest - 1). In the second line of each configuration: kernels only, from the Nsight Systems run.

| D | mask | S | | FKL | FKL, separate step | cuDNN, own choice | cuDNN, autotune() | CUTLASS | FlashInfer |
|---|---|---|---|---|---|---|---|---|---|
| 64 | none | 512 | call | 328.8 (0.08 %) | 374.0 (0.11 %) | 385.3 (0.24 %) | 376.5 (0.37 %) | 673.2 (0.07 %) | 340.6 (0.03 %) |
| | | | kernels | 328.5 | 373.4 | 382.5 | 375.5 | 672.3 | 340.2 |
| 64 | none | 1024 | call | 639.7 (0.48 %) | 685.3 (0.46 %) | 709.1 (0.03 %) | 683.6 (0.40 %) | 1309.1 (0.46 %) | 667.0 (0.01 %) |
| | | | kernels | 642.5 | 687.9 | 710.9 | 686.7 | 1308.4 | 666.4 |
| 64 | none | 2048 | call | 1267.9 (0.48 %) | 1314.0 (0.01 %) | 1302.4 (0.03 %) | 1301.5 (0.39 %) | 2584.6 (0.49 %) | 1320.8 (0.02 %) |
| | | | kernels | 1267.5 | 1313.3 | 1301.2 | 1301.3 | 2583.6 | 1319.7 |
| 64 | none | 4096 | call | 2516.9 (0.01 %) | 2563.3 (0.01 %) | 2535.9 (0.00 %) | 2535.6 (0.02 %) | 5131.9 (0.52 %) | 2628.3 (0.01 %) |
| | | | kernels | 2517.0 | 2562.9 | 2533.9 | 2535.4 | 5155.2 | 2627.2 |
| 64 | none | 8192 | call | 5013.7 (0.01 %) | 5060.6 (0.02 %) | 5003.0 (0.03 %) | 5003.0 (0.01 %) | 10281.4 (0.02 %) | 5243.1 (0.02 %) |
| | | | kernels | 5012.6 | 5059.2 | 5001.5 | 5002.0 | 10281.9 | 5263.0 |
| 64 | causal | 512 | call | 198.5 (0.34 %) | 241.6 (0.63 %) | 312.7 (0.07 %) | 270.4 (1.07 %) | 404.8 (0.49 %) | 228.0 (0.04 %) |
| | | | kernels | 201.6 | 243.1 | 311.7 | 269.2 | 404.0 | 227.5 |
| 64 | causal | 1024 | call | 374.2 (0.03 %) | 421.6 (0.47 %) | 490.5 (0.46 %) | 433.5 (0.35 %) | 732.8 (0.39 %) | 396.7 (0.03 %) |
| | | | kernels | 374.9 | 421.1 | 491.8 | 436.4 | 731.4 | 396.6 |
| 64 | causal | 2048 | call | 688.3 (0.01 %) | 735.6 (0.03 %) | 762.1 (0.49 %) | 762.1 (0.16 %) | 1391.2 (0.47 %) | 737.0 (0.09 %) |
| | | | kernels | 687.9 | 735.2 | 760.9 | 763.1 | 1389.4 | 737.3 |
| 64 | causal | 4096 | call | 1295.0 (0.01 %) | 1342.6 (0.03 %) | 1409.1 (0.48 %) | 1409.4 (0.14 %) | 2712.2 (0.61 %) | 1420.4 (0.22 %) |
| | | | kernels | 1295.3 | 1342.3 | 1407.4 | 1408.0 | 2708.2 | 1419.6 |
| 64 | causal | 8192 | call | 2535.6 (0.03 %) | 2580.9 (0.06 %) | 2704.5 (0.02 %) | 2704.7 (0.05 %) | 5322.2 (0.64 %) | 2781.1 (0.25 %) |
| | | | kernels | 2533.2 | 2580.8 | 2702.9 | 2702.6 | 5334.0 | 2777.3 |
| 128 | none | 512 | call | 674.0 (0.02 %) | 804.6 (0.02 %) | 800.3 (0.43 %) | 776.5 (0.41 %) | 1514.3 (0.01 %) | 666.8 (0.49 %) |
| | | | kernels | 674.4 | 805.3 | 798.7 | 776.0 | 1521.0 | 666.6 |
| 128 | none | 1024 | call | 1316.8 (0.01 %) | 1447.4 (0.01 %) | 1438.1 (0.43 %) | 1406.4 (0.49 %) | 2765.2 (0.02 %) | 1321.6 (0.45 %) |
| | | | kernels | 1316.5 | 1447.0 | 1442.8 | 1411.1 | 2764.7 | 1320.6 |
| 128 | none | 2048 | call | 2601.4 (0.01 %) | 2732.8 (0.02 %) | 2689.6 (0.36 %) | 2690.0 (0.39 %) | 5454.6 (0.02 %) | 2624.5 (0.01 %) |
| | | | kernels | 2600.9 | 2730.9 | 2689.8 | 2689.9 | 5455.0 | 2622.4 |
| 128 | none | 4096 | call | 5166.6 (0.02 %) | 5297.3 (0.01 %) | 5248.6 (0.55 %) | 5249.4 (0.03 %) | 10627.3 (0.26 %) | 5232.4 (0.02 %) |
| | | | kernels | 5165.8 | 5296.3 | 5246.5 | 5247.9 | 10626.5 | 5228.2 |
| 128 | none | 8192 | call | 10294.0 (0.01 %) | 10426.0 (0.01 %) | 10377.6 (0.02 %) | 10377.0 (0.45 %) | 21111.5 (0.01 %) | 10445.6 (0.00 %) |
| | | | kernels | 10293.4 | 10424.2 | 10384.9 | 10386.9 | 21108.3 | 10436.7 |
| 128 | causal | 512 | call | 397.6 (0.05 %) | 528.0 (0.01 %) | 567.8 (0.02 %) | 558.9 (0.04 %) | 941.4 (0.44 %) | 440.2 (0.47 %) |
| | | | kernels | 405.1 | 527.9 | 569.8 | 560.3 | 941.4 | 439.6 |
| 128 | causal | 1024 | call | 719.9 (0.00 %) | 850.2 (0.01 %) | 903.1 (0.01 %) | 889.0 (0.04 %) | 1605.3 (0.44 %) | 775.2 (0.40 %) |
| | | | kernels | 723.9 | 850.5 | 906.3 | 891.6 | 1605.4 | 775.0 |
| 128 | causal | 2048 | call | 1363.5 (0.03 %) | 1494.3 (0.01 %) | 1550.2 (0.46 %) | 1549.4 (0.43 %) | 2931.2 (0.41 %) | 1450.3 (0.75 %) |
| | | | kernels | 1363.4 | 1494.4 | 1554.3 | 1554.9 | 2931.4 | 1444.8 |
| 128 | causal | 4096 | call | 2612.4 (0.03 %) | 2743.0 (0.03 %) | 2877.9 (0.02 %) | 2863.7 (0.50 %) | 5558.0 (0.01 %) | 2790.5 (0.37 %) |
| | | | kernels | 2612.1 | 2742.3 | 2870.1 | 2870.4 | 5559.4 | 2785.1 |
| 128 | causal | 8192 | call | 5131.6 (0.03 %) | 5262.0 (0.05 %) | 5508.1 (0.46 %) | 5507.5 (0.51 %) | 10815.6 (0.04 %) | 5487.3 (0.13 %) |
| | | | kernels | 5131.1 | 5261.7 | 5510.0 | 5508.1 | 10812.2 | 5481.2 |

### K and V stored in FP8, converted to bf16

Whole call in microseconds: the median over the three rounds of each round's median, in brackets the spread over the rounds in % (largest / smallest - 1). In the second line of each configuration: kernels only, from the Nsight Systems run.

| D | mask | S | | FKL | FKL, separate step | cuDNN, own choice | cuDNN, autotune() | CUTLASS | FlashInfer |
|---|---|---|---|---|---|---|---|---|---|
| 64 | none | 512 | call | 340.3 (0.44 %) | 394.1 (0.39 %) | 456.6 (0.16 %) | 449.3 (0.14 %) | 720.5 (0.04 %) | 378.5 (0.04 %) |
| | | | kernels | 340.2 | 392.2 | 454.7 | 446.7 | 718.1 | 378.1 |
| 64 | none | 1024 | call | 670.4 (0.45 %) | 696.5 (0.44 %) | 781.8 (0.03 %) | 755.9 (0.43 %) | 1356.4 (0.44 %) | 753.6 (0.04 %) |
| | | | kernels | 670.5 | 696.0 | 779.6 | 752.9 | 1355.5 | 752.7 |
| 64 | none | 2048 | call | 1325.4 (0.01 %) | 1322.8 (0.01 %) | 1370.1 (0.49 %) | 1372.0 (0.48 %) | 2631.5 (0.46 %) | 1497.2 (0.40 %) |
| | | | kernels | 1325.3 | 1322.6 | 1372.5 | 1372.4 | 2630.7 | 1495.6 |
| 64 | none | 4096 | call | 2630.9 (0.02 %) | 2575.1 (0.02 %) | 2609.4 (0.01 %) | 2609.5 (0.01 %) | 5178.6 (0.50 %) | 2991.2 (0.00 %) |
| | | | kernels | 2631.6 | 2577.0 | 2605.6 | 2605.0 | 5201.1 | 2988.2 |
| 64 | none | 8192 | call | 5238.7 (0.01 %) | 5073.9 (0.01 %) | 5075.9 (0.03 %) | 5075.4 (0.02 %) | 10327.5 (0.52 %) | 5967.0 (0.00 %) |
| | | | kernels | 5240.4 | 5074.3 | 5072.5 | 5072.1 | 10274.6 | 5961.8 |
| 64 | causal | 512 | call | 229.0 (0.53 %) | 258.0 (0.51 %) | 385.8 (0.02 %) | 343.3 (0.05 %) | 452.3 (0.07 %) | 256.3 (0.05 %) |
| | | | kernels | 230.3 | 260.9 | 384.0 | 341.1 | 451.2 | 256.0 |
| 64 | causal | 1024 | call | 403.3 (0.21 %) | 427.9 (0.02 %) | 563.1 (0.02 %) | 505.4 (0.04 %) | 780.0 (0.43 %) | 450.8 (0.18 %) |
| | | | kernels | 402.4 | 429.8 | 563.3 | 505.2 | 778.4 | 450.1 |
| 64 | causal | 2048 | call | 746.4 (0.15 %) | 742.6 (0.02 %) | 834.2 (0.44 %) | 834.2 (0.45 %) | 1437.8 (0.49 %) | 842.5 (0.51 %) |
| | | | kernels | 746.1 | 742.2 | 831.7 | 831.7 | 1435.0 | 842.0 |
| 64 | causal | 4096 | call | 1428.5 (0.42 %) | 1351.9 (0.03 %) | 1480.5 (0.46 %) | 1480.5 (0.46 %) | 2743.8 (0.66 %) | 1624.0 (0.27 %) |
| | | | kernels | 1427.5 | 1352.8 | 1477.5 | 1477.5 | 2753.0 | 1620.8 |
| 64 | causal | 8192 | call | 2783.3 (0.18 %) | 2595.3 (0.02 %) | 2774.2 (0.04 %) | 2774.4 (0.03 %) | 5372.4 (0.18 %) | 3184.4 (0.17 %) |
| | | | kernels | 2783.4 | 2595.4 | 2771.5 | 2771.3 | 5364.7 | 3187.5 |
| 128 | none | 512 | call | 729.4 (0.02 %) | 819.9 (0.00 %) | 878.4 (0.38 %) | 855.2 (0.39 %) | 1585.8 (0.02 %) | 716.1 (0.02 %) |
| | | | kernels | 729.2 | 818.3 | 880.7 | 858.2 | 1592.1 | 715.4 |
| 128 | none | 1024 | call | 1409.4 (0.00 %) | 1463.3 (0.01 %) | 1518.1 (0.48 %) | 1491.6 (0.43 %) | 2836.1 (0.47 %) | 1414.8 (0.47 %) |
| | | | kernels | 1408.9 | 1462.2 | 1523.7 | 1490.8 | 2835.5 | 1413.4 |
| 128 | none | 2048 | call | 2766.3 (0.01 %) | 2749.0 (0.01 %) | 2767.0 (0.31 %) | 2767.5 (0.53 %) | 5526.3 (0.47 %) | 2803.3 (0.03 %) |
| | | | kernels | 2765.4 | 2749.5 | 2764.3 | 2764.5 | 5524.5 | 2800.2 |
| 128 | none | 4096 | call | 5470.1 (0.00 %) | 5312.7 (0.01 %) | 5315.7 (0.06 %) | 5317.5 (0.47 %) | 10700.7 (0.04 %) | 5586.9 (0.45 %) |
| | | | kernels | 5469.2 | 5313.5 | 5312.0 | 5312.3 | 10699.8 | 5581.0 |
| 128 | none | 8192 | call | 10863.2 (0.01 %) | 10436.4 (0.03 %) | 10447.9 (0.03 %) | 10448.5 (0.06 %) | 21187.6 (0.01 %) | 11151.6 (0.02 %) |
| | | | kernels | 10861.4 | 10436.1 | 10455.1 | 10448.2 | 21184.8 | 11138.7 |
| 128 | causal | 512 | call | 481.2 (0.02 %) | 543.1 (0.01 %) | 649.0 (0.03 %) | 640.4 (0.05 %) | 1008.7 (0.42 %) | 478.2 (0.46 %) |
| | | | kernels | 484.6 | 544.6 | 651.2 | 642.9 | 1008.3 | 476.1 |
| 128 | causal | 1024 | call | 866.7 (0.02 %) | 865.6 (0.02 %) | 984.4 (0.02 %) | 970.5 (0.04 %) | 1676.5 (0.48 %) | 838.8 (0.47 %) |
| | | | kernels | 867.1 | 865.6 | 988.1 | 974.0 | 1675.8 | 837.5 |
| 128 | causal | 2048 | call | 1632.2 (0.05 %) | 1511.1 (0.05 %) | 1630.6 (0.38 %) | 1630.0 (0.47 %) | 3001.7 (0.48 %) | 1562.1 (0.50 %) |
| | | | kernels | 1630.2 | 1511.8 | 1635.2 | 1635.0 | 3003.0 | 1561.3 |
| 128 | causal | 4096 | call | 3116.3 (0.03 %) | 2757.6 (0.01 %) | 2959.6 (0.02 %) | 2958.7 (0.42 %) | 5628.6 (0.06 %) | 3016.0 (0.14 %) |
| | | | kernels | 3115.0 | 2757.9 | 2955.1 | 2955.9 | 5628.5 | 3022.6 |
| 128 | causal | 8192 | call | 6101.6 (0.04 %) | 5276.9 (0.03 %) | 5591.5 (0.50 %) | 5590.6 (0.54 %) | 10884.2 (0.07 %) | 5914.9 (0.16 %) |
| | | | kernels | 6099.6 | 5275.8 | 5585.2 | 5587.5 | 10885.8 | 5929.2 |

### The other plans and tiles (`*_alt`)

Only in the configurations in which a check before the rounds found one that is faster than the package's own choice (`window/plan-choices*.tsv`).

| row | D | mask | S | own choice, us | `*_alt`, us | ratio |
|---|---|---|---|---|---|---|
| `cudnn_python_alt` | 64 | none | 512 | 356.1 | 352.6 | 0.990 |
| `flashattn4_fp8in_compiled_alt` | 64 | causal | 512 | 311.6 | 289.2 | 0.928 |
| `flashattn4_fp8in_alt` | 64 | causal | 512 | 504.8 | 480.9 | 0.953 |
| `cudnn_fp8_python_alt` | 64 | causal | 512 | 148.5 | 140.8 | 0.948 |
| `cudnn_python_alt` | 64 | causal | 512 | 250.7 | 244.8 | 0.976 |
| `flash_attn4_alt` | 64 | causal | 512 | 214.7 | 191.7 | 0.893 |
| `flashattn4_fp8in_compiled_alt` | 64 | causal | 1024 | 471.3 | 449.1 | 0.953 |
| `flashattn4_fp8in_alt` | 64 | causal | 1024 | 664.2 | 641.8 | 0.966 |
| `cudnn_fp8_python_alt` | 64 | causal | 1024 | 232.5 | 224.4 | 0.965 |
| `cudnn_python_alt` | 64 | causal | 1024 | 400.3 | 393.3 | 0.982 |
| `flash_attn4_alt` | 64 | causal | 1024 | 376.8 | 355.1 | 0.942 |
| `flashattn4_fp8in_compiled_alt` | 64 | causal | 2048 | 796.3 | 775.0 | 0.973 |
| `flashattn4_fp8in_alt` | 64 | causal | 2048 | 991.2 | 970.1 | 0.979 |
| `cudnn_fp8_python_alt` | 64 | causal | 2048 | 402.0 | 393.8 | 0.980 |
| `cudnn_python_alt` | 64 | causal | 2048 | 699.3 | 692.0 | 0.990 |
| `flash_attn4_alt` | 64 | causal | 2048 | 702.3 | 682.6 | 0.972 |
| `flashattn4_fp8in_compiled_alt` | 64 | causal | 4096 | 1450.3 | 1429.1 | 0.985 |
| `flashattn4_fp8in_alt` | 64 | causal | 4096 | 1642.1 | 1621.3 | 0.987 |
| `cudnn_fp8_python_alt` | 64 | causal | 4096 | 737.9 | 730.0 | 0.989 |
| `cudnn_python_alt` | 64 | causal | 4096 | 1307.8 | 1299.9 | 0.994 |
| `flash_attn4_alt` | 64 | causal | 4096 | 1354.9 | 1334.3 | 0.985 |
| `flashattn4_fp8in_compiled_alt` | 64 | causal | 8192 | 2731.9 | 2712.7 | 0.993 |
| `flashattn4_fp8in_alt` | 64 | causal | 8192 | 2921.3 | 2903.2 | 0.994 |
| `cudnn_fp8_python_alt` | 64 | causal | 8192 | 1409.0 | 1401.1 | 0.994 |
| `cudnn_python_alt` | 64 | causal | 8192 | 2519.8 | 2511.8 | 0.997 |
| `flash_attn4_alt` | 64 | causal | 8192 | 2639.6 | 2621.0 | 0.993 |
| `cudnn_python_alt` | 128 | none | 512 | 694.7 | 685.7 | 0.987 |
| `cudnn_fp8_python_alt` | 128 | causal | 512 | 277.0 | 265.5 | 0.958 |
| `cudnn_python_alt` | 128 | causal | 512 | 488.6 | 471.4 | 0.965 |
| `cudnn_python_alt` | 128 | none | 1024 | 1299.5 | 1293.0 | 0.995 |
| `cudnn_fp8_python_alt` | 128 | causal | 1024 | 431.5 | 422.8 | 0.980 |
| `cudnn_python_alt` | 128 | causal | 1024 | 788.0 | 772.2 | 0.980 |
| `cudnn_fp8_python_alt` | 128 | causal | 2048 | 742.0 | 731.5 | 0.986 |
| `cudnn_python_alt` | 128 | causal | 2048 | 1379.4 | 1370.4 | 0.994 |
| `cudnn_fp8_python_alt` | 128 | causal | 4096 | 1361.8 | 1346.2 | 0.989 |
| `cudnn_python_alt` | 128 | causal | 4096 | 2568.2 | 2554.0 | 0.994 |
| `cudnn_fp8_python_alt` | 128 | causal | 8192 | 2597.8 | 2583.8 | 0.995 |
| `cudnn_python_alt` | 128 | causal | 8192 | 4956.7 | 4933.1 | 0.995 |

## Registers, occupancy and precision (D 64, no mask, S 512)

Nsight Compute, one untimed call per row; for a call with several kernels, the attention kernel. Kernels per call from the timed runs.

| row | kernels per call | registers | achieved occupancy, % | products computed in |
|---|---|---|---|---|
| `mma_raw` | 1 | 255 | 16.3 | bf16 |
| `mma_int8kv_fused` | 1 | 168 | 24.2 | bf16 |
| `mma_int8kv_separate` | 3 | 255 | 16.3 | bf16 |
| `mma_fp8kv_fused` | 1 | 168 | 24.2 | bf16 |
| `mma_fp8kv_separate` | 3 | 255 | 16.3 | bf16 |
| `mma_epilogue_fused` | 1 | 255 | 16.3 | bf16 |
| `mma_epilogue_separate` | 2 | 255 | 16.3 | bf16 |
| `simt_raw` | 1 | 36 | 41.5 | no matrix instruction (fp32) |
| `cudnn_sdpa` | 1 | 228 | 16.6 | bf16 |
| `cudnn_sdpa_autotune` | 1 | 168 | 18.2 | bf16 |
| `cudnn_epilogue` | 2 | 228 | 16.6 | bf16 |
| `cudnn_epilogue_autotune` | 2 | 168 | 18.2 | bf16 |
| `cudnn_fp8dequant` | 2 | 228 | 16.6 | bf16 |
| `cudnn_fp8dequant_autotune` | 2 | 168 | 18.2 | bf16 |
| `cutlass_fmha` | 1 | 121 | 32.5 | bf16 |
| `cutlass_epilogue` | 2 | 121 | 32.5 | bf16 |
| `cutlass_fp8dequant` | 2 | 121 | 32.5 | bf16 |
| `fkl_fp8` | 1 | 167 | 24.2 | fp8 |
| `fkl_bf16` | 1 | 255 | 16.3 | bf16 |
| `fkl_fp16` | 1 | 255 | 16.3 | fp16 |
| `cutlass_fp8in` | 2 | 121 | 32.5 | bf16 |
| `cudnn_fp8_python` | 1 | 168 | 18.5 | fp8 |
| `flashattn4_fp8in` | 7 | 255 | 16.3 | bf16 |
| `flashattn4_fp8in_compiled` | 4 | 255 | 16.3 | bf16 |
| `flashinfer` | 1 | 242 | 16.4 | bf16 |
| `flashinfer_epilogue_fused` | 1 | 240 | 16.4 | bf16 |
| `flashinfer_fp8kv` | 1 | 242 | 16.4 | bf16 |
| `flash_attn4` | 1 | 255 | 16.3 | bf16 |
| `cudnn_python` | 1 | 168 | 18.6 | bf16 |
| `cudnn_python_alt` | 1 | 168 | 18.2 | bf16 |

## Spread, clocks, errors

- 610 rows, each timed in three rounds. Largest spread of the rounds 1.3 %; 0 rows above 3 %.
- SM clock, median of the rows 2872 MHz (lowest row 2565); highest temperature 78 C; 23 rows with a run more than 5 % below the window's median clock (`analysis/row-clock.csv`).
- Error of the output against an fp32 attention of the row's own inputs, first and last head: `max_abs_err` and `mean_abs_err` in `analysis/rows.csv`, equal in the three rounds.

## What to know

- **`simt_raw` is 1.38 to 2.04 times slower than in `../e16-attention`** (November, FKL `c8fcbe81`), median 1.72 over its 12 configurations. For example D 64, no mask, S 512: 16.0 ms then, 27.1 ms now; D 128: 33.6 and 68.8 ms. Its kernel has 36 registers instead of 46 (D 64) and 37 instead of 44 (D 128), with the same grid and blocks. The RTX 4090 does not have this. The other rows of FKL that did not change: 0.977 to 1.007.
- **The checks before the rounds** (`window/check/`) time every other plan of cuDNN's Python engine and every other tile of flash-attention 4 that the package accepts, in three passes. `scripts/e16_plan_choices.py` writes the faster ones into `window/plan-choices*.tsv`; the rounds then have a row `*_alt` for them.
- **Nsight Compute and FlashInfer:** these runs use `--target-processes application-only`. The page `pytorch-attention/e16_flashinfer.md` at this commit still gave `all` (corrected in #135). With `all`, the profiler hung in 5 of 14 calls, because FlashInfer's program starts other programs; without them in 0 of 22.
- **Kernel-only times** come from one Nsight Systems run per program; registers, occupancy and opcodes from one Nsight Compute run at D 64, no mask, S 512.

## Files

| | |
|---|---|
| `window/` | the script, its console, and per run the CSV file, the output, the load and the processes; `gpu_clocks.csv` every 100 ms |
| `analysis/` | `rows.csv` (one line per row and configuration), `kernels.csv` (every profiled kernel), `row-clock.*`, `plans.csv` (cuDNN's plans), `notes.txt` |
| `scripts-used/` | the generator of the window script and the scripts of the analysis; they also use `e16_compose_clock.py` and `e16_compose_tables.py` of `results/rtx4090/e16-compose/scripts-used` |
| `mock/` | the tests of the window script with stubs, no GPU (86 passed, 0 failed) |
| `left-out.txt` | the files that are not here, with size, SHA-256 and the reason |
