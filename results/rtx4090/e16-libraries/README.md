# The attention section on the RTX 4090: FKL, cuDNN, CUTLASS, FlashInfer and four implementations in one session

- **Work:** 20 configurations (D 64 and 128, no mask and causal, S 512 to 8,192) with 262,144 tokens (BH x S) each, one head per sequence. The input files are those of the printed record. The sums of the input files are in `inputs-*-sha256.txt`.
- **Programs:** fkl-benchmarks main `cd1780de4360459acd0ded354509f8f0dfeb6feb`, FKL `413df91ae3d67e7adf07848c7888f46b28bacb28`, compiled for sm_89 (`manifest.sha256`). Every CSV of a C++ program names both commits. The CSV files of the Python programs name no commit: the hashes of these programs in `manifest.sha256` are those of the files at this commit.
- **Window:** 2026-12-26, 20:43:23 to 21:26:41 (+01:00), 31 of 31 runs, no stop and no other job. Oscar gave the machine for the official attention runs of the evening of 2026-12-26 (relayed by the coordinator).
- **Libraries:** `window/environment-before.txt` has all versions; FlashInfer runs in an environment of its own (`flashinfer-packages.txt`).

**What is new against the older records:** the library after FKL #452 to #454, whose fused conversion of an FP8 or int8 K and V is faster; the library's own conversion as the separate step (`mma_*_separate`, three kernels per call; the older records have `mma_*_unfused`, two kernels, with a conversion of the program); FKL's products in fp16 and FP8 next to bf16; FlashInfer.

## Summary: time of the other row / time of FKL (above 1: FKL is faster), RTX 4090

Whole call and kernels only; smallest / median / largest over the 20 configurations, and the number of configurations in which FKL is faster.

| case | row | whole call | FKL faster | kernels only | FKL faster |
|---|---|---|---|---|---|
| Attention alone (bf16) | cuDNN, own choice (`cudnn_sdpa`) | 0.982 / 1.049 / 1.320 | 17 of 20 | 0.983 / 1.050 / 1.303 | 18 of 20 |
| Attention alone (bf16) | cuDNN, autotune() (`cudnn_sdpa_autotune`) | 0.983 / 1.047 / 1.160 | 17 of 20 | 0.979 / 1.050 / 1.148 | 18 of 20 |
| Attention alone (bf16) | CUTLASS (`cutlass_fmha`) | 1.208 / 1.333 / 1.396 | 20 of 20 | 1.183 / 1.320 / 1.432 | 20 of 20 |
| Attention alone (bf16) | FlashInfer (`flashinfer`) | 0.948 / 1.046 / 1.087 | 15 of 20 | 0.910 / 1.043 / 1.083 | 14 of 20 |
| Attention alone (bf16) | PyTorch, FlashAttention (`flash`) | 0.961 / 1.011 / 1.092 | 14 of 20 | 0.949 / 1.003 / 1.073 | 13 of 20 |
| Attention alone (bf16) | PyTorch, cuDNN (`cudnn`) | 0.986 / 1.049 / 1.324 | 16 of 20 | 0.964 / 1.050 / 1.302 | 18 of 20 |
| Attention alone (bf16) | flash-attn (`flash_attn`) | 0.948 / 1.003 / 1.086 | 11 of 20 | 0.904 / 0.996 / 1.064 | 9 of 20 |
| Attention alone (bf16) | Triton (`triton`) | 0.951 / 1.012 / 1.101 | 12 of 20 | 0.926 / 1.002 / 1.096 | 10 of 20 |
| Attention, then o * a + b (affine step) | FKL, separate step (`mma_epilogue_separate`) | 1.013 / 1.073 / 1.383 | 20 of 20 | 1.013 / 1.085 / 1.388 | 20 of 20 |
| Attention, then o * a + b (affine step) | cuDNN, own choice (`cudnn_epilogue`) | 1.030 / 1.146 / 1.534 | 20 of 20 | 1.029 / 1.135 / 1.540 | 20 of 20 |
| Attention, then o * a + b (affine step) | cuDNN, autotune() (`cudnn_epilogue_autotune`) | 1.025 / 1.115 / 1.423 | 20 of 20 | 1.028 / 1.117 / 1.414 | 20 of 20 |
| Attention, then o * a + b (affine step) | CUTLASS (`cutlass_epilogue`) | 1.295 / 1.379 / 1.570 | 20 of 20 | 1.289 / 1.381 / 1.568 | 20 of 20 |
| Attention, then o * a + b (affine step) | FlashInfer (`flashinfer_epilogue_fused`) | 0.960 / 1.041 / 1.087 | 15 of 20 | 0.952 / 1.028 / 1.086 | 13 of 20 |
| K and V stored in FP8, converted to bf16 | FKL, separate step (`mma_fp8kv_separate`) | 0.915 / 1.053 / 1.467 | 14 of 20 | 0.920 / 1.045 / 1.464 | 14 of 20 |
| K and V stored in FP8, converted to bf16 | cuDNN, own choice (`cudnn_fp8dequant`) | 0.928 / 1.139 / 1.829 | 17 of 20 | 0.930 / 1.130 / 1.789 | 17 of 20 |
| K and V stored in FP8, converted to bf16 | cuDNN, autotune() (`cudnn_fp8dequant_autotune`) | 0.930 / 1.125 / 1.685 | 17 of 20 | 0.929 / 1.120 / 1.656 | 17 of 20 |
| K and V stored in FP8, converted to bf16 | CUTLASS (`cutlass_fp8dequant`) | 1.251 / 1.348 / 1.653 | 20 of 20 | 1.249 / 1.354 / 1.655 | 20 of 20 |
| K and V stored in FP8, converted to bf16 | FlashInfer (`flashinfer_fp8kv`) | 0.880 / 1.084 / 1.259 | 12 of 20 | 0.885 / 1.075 / 1.230 | 12 of 20 |
| The formats of the products in FKL | FKL, fp16 (`fkl_fp16`) | 0.991 / 1.000 / 1.007 | 7 of 20 | 0.970 / 0.999 / 1.041 | 8 of 20 |
| The formats of the products in FKL | FKL, FP8 products (`fkl_fp8`) | 0.543 / 0.578 / 0.616 | 0 of 20 | 0.535 / 0.563 / 0.616 | 0 of 20 |

- **Attention alone (bf16):** FKL is the fastest of all rows in 9 of 20 configurations; in the others the fastest one is Triton (6), flash-attn (4), FlashInfer (1), and it takes at least 0.948 of FKL's time.
- **Attention, then o * a + b (affine step):** FKL is the fastest of all rows in 15 of 20 configurations; in the others the fastest one is FlashInfer (5), and it takes at least 0.960 of FKL's time.
- **K and V stored in FP8, converted to bf16:** FKL is the fastest of all rows in 11 of 20 configurations; in the others the fastest one is FlashInfer (8), cuDNN (1), and it takes at least 0.880 of FKL's time.



## Per configuration

### Attention alone (bf16)

Whole call in microseconds: the median over the three rounds of each round's median, in brackets the spread over the rounds in % (largest / smallest - 1). In the second line of each configuration: kernels only, from the Nsight Systems run.

| D | mask | S | | FKL | cuDNN, own choice | cuDNN, autotune() | CUTLASS | FlashInfer | PyTorch, FlashAttention | PyTorch, cuDNN | flash-attn | Triton |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | none | 512 | call | 249.6 (4.11 %) | 255.2 (0.15 %) | 255.1 (0.03 %) | 312.7 (5.17 %) | 246.0 (2.12 %) | 246.8 (3.77 %) | 256.0 (0.11 %) | 246.3 (1.70 %) | 238.5 (0.84 %) |
| | | | kernels | 246.4 | 256.1 | 256.1 | 301.7 | 241.2 | 237.9 | 255.7 | 248.3 | 236.6 |
| 64 | none | 1024 | call | 455.9 (0.83 %) | 472.1 (0.15 %) | 472.2 (0.18 %) | 592.7 (4.74 %) | 464.4 (0.43 %) | 460.5 (0.69 %) | 474.0 (0.01 %) | 472.9 (1.90 %) | 446.7 (0.16 %) |
| | | | kernels | 464.1 | 474.1 | 474.0 | 609.0 | 461.6 | 461.1 | 472.8 | 457.9 | 445.2 |
| 64 | none | 2048 | call | 875.8 (1.86 %) | 911.5 (0.21 %) | 910.8 (0.25 %) | 1145.3 (5.08 %) | 907.4 (0.23 %) | 895.8 (1.71 %) | 914.1 (0.12 %) | 904.4 (0.53 %) | 866.0 (0.25 %) |
| | | | kernels | 868.1 | 912.1 | 912.7 | 1159.3 | 906.4 | 894.6 | 912.0 | 894.5 | 863.8 |
| 64 | none | 4096 | call | 1695.9 (0.28 %) | 1788.8 (0.24 %) | 1789.7 (0.08 %) | 2303.5 (4.47 %) | 1801.8 (0.19 %) | 1759.7 (0.44 %) | 1792.8 (0.15 %) | 1770.4 (0.35 %) | 1713.1 (0.13 %) |
| | | | kernels | 1696.5 | 1788.1 | 1790.2 | 2227.7 | 1801.1 | 1757.5 | 1792.1 | 1769.8 | 1711.0 |
| 64 | none | 8192 | call | 3351.0 (0.32 %) | 3550.0 (0.08 %) | 3550.0 (0.08 %) | 4570.5 (3.65 %) | 3590.7 (0.01 %) | 3488.8 (1.08 %) | 3562.2 (0.15 %) | 3527.8 (0.16 %) | 3416.6 (0.09 %) |
| | | | kernels | 3353.8 | 3549.7 | 3549.4 | 4428.1 | 3584.6 | 3450.2 | 3555.4 | 3518.8 | 3410.6 |
| 64 | causal | 512 | call | 164.3 (2.54 %) | 216.8 (0.09 %) | 190.6 (0.41 %) | 198.5 (4.18 %) | 176.8 (0.81 %) | 179.4 (0.31 %) | 217.6 (0.05 %) | 178.4 (0.55 %) | 164.3 (0.75 %) |
| | | | kernels | 166.4 | 216.7 | 191.0 | 196.8 | 175.7 | 178.5 | 216.6 | 177.1 | 162.5 |
| 64 | causal | 1024 | call | 283.9 (2.54 %) | 345.4 (0.23 %) | 314.0 (0.33 %) | 351.4 (3.63 %) | 295.8 (0.33 %) | 295.0 (1.65 %) | 346.5 (0.02 %) | 291.8 (0.11 %) | 288.1 (1.32 %) |
| | | | kernels | 287.4 | 345.8 | 314.5 | 345.1 | 294.2 | 295.4 | 345.9 | 291.4 | 284.4 |
| 64 | causal | 2048 | call | 518.0 (0.64 %) | 611.0 (0.31 %) | 565.1 (0.27 %) | 648.0 (4.27 %) | 545.9 (0.24 %) | 534.9 (0.16 %) | 613.1 (0.18 %) | 531.8 (0.41 %) | 534.2 (0.35 %) |
| | | | kernels | 520.0 | 611.2 | 565.1 | 659.6 | 545.0 | 533.2 | 613.0 | 530.1 | 530.4 |
| 64 | causal | 4096 | call | 973.4 (0.31 %) | 1143.9 (0.04 %) | 1066.1 (0.26 %) | 1241.6 (3.12 %) | 1047.5 (0.15 %) | 1013.8 (0.27 %) | 1147.5 (0.15 %) | 1011.4 (0.19 %) | 1028.5 (0.05 %) |
| | | | kernels | 973.7 | 1143.6 | 1067.0 | 1246.6 | 1045.9 | 1012.5 | 1145.7 | 1010.1 | 1029.2 |
| 64 | causal | 8192 | call | 1891.3 (0.22 %) | 2205.8 (0.25 %) | 2063.4 (0.21 %) | 2468.1 (3.65 %) | 2056.8 (0.10 %) | 1983.1 (0.15 %) | 2213.2 (0.14 %) | 1975.0 (0.25 %) | 2021.0 (0.23 %) |
| | | | kernels | 1892.2 | 2205.3 | 2062.5 | 2432.3 | 2050.0 | 1982.6 | 2210.3 | 1969.3 | 2018.1 |
| 128 | none | 512 | call | 500.0 (3.03 %) | 501.3 (1.59 %) | 501.4 (1.66 %) | 663.6 (5.15 %) | 474.2 (3.27 %) | 485.2 (3.03 %) | 494.5 (0.11 %) | 479.1 (3.05 %) | 475.6 (0.48 %) |
| | | | kernels | 512.4 | 503.7 | 501.4 | 660.9 | 466.2 | 486.1 | 494.1 | 463.3 | 474.7 |
| 128 | none | 1024 | call | 939.8 (4.05 %) | 923.2 (0.59 %) | 923.9 (0.54 %) | 1255.3 (5.20 %) | 901.7 (0.94 %) | 902.8 (1.48 %) | 926.6 (0.24 %) | 891.2 (1.96 %) | 893.5 (0.28 %) |
| | | | kernels | 921.7 | 924.7 | 925.1 | 1245.8 | 891.8 | 888.4 | 929.7 | 893.6 | 891.9 |
| 128 | none | 2048 | call | 1797.8 (1.38 %) | 1789.6 (0.32 %) | 1789.2 (0.29 %) | 2509.5 (4.47 %) | 1755.4 (0.20 %) | 1751.5 (0.08 %) | 1797.2 (0.15 %) | 1739.1 (0.13 %) | 1726.1 (0.27 %) |
| | | | kernels | 1805.8 | 1791.9 | 1791.9 | 2523.6 | 1753.4 | 1749.3 | 1792.9 | 1733.3 | 1723.2 |
| 128 | none | 4096 | call | 3549.5 (3.45 %) | 3523.0 (0.39 %) | 3523.2 (0.10 %) | 4849.1 (3.81 %) | 3485.3 (0.19 %) | 3480.4 (0.11 %) | 3536.2 (0.26 %) | 3458.8 (0.15 %) | 3416.4 (0.12 %) |
| | | | kernels | 3467.6 | 3525.5 | 3526.0 | 4965.9 | 3479.3 | 3475.3 | 3533.2 | 3450.7 | 3409.1 |
| 128 | none | 8192 | call | 6926.3 (1.02 %) | 7004.2 (0.47 %) | 7003.8 (0.45 %) | 9667.9 (1.85 %) | 6941.4 (0.21 %) | 6942.3 (0.02 %) | 7026.0 (0.09 %) | 6900.2 (0.02 %) | 6803.8 (0.04 %) |
| | | | kernels | 6962.8 | 6977.0 | 6996.7 | 9536.3 | 6935.8 | 6932.0 | 7013.3 | 6886.4 | 6790.1 |
| 128 | causal | 512 | call | 314.8 (1.95 %) | 344.3 (1.05 %) | 350.0 (1.18 %) | 418.6 (5.07 %) | 335.6 (1.09 %) | 316.5 (0.52 %) | 343.0 (0.16 %) | 316.2 (0.16 %) | 346.6 (0.20 %) |
| | | | kernels | 315.6 | 344.9 | 348.9 | 426.8 | 334.7 | 316.0 | 343.2 | 314.9 | 346.0 |
| 128 | causal | 1024 | call | 545.4 (1.41 %) | 580.0 (1.82 %) | 573.4 (1.39 %) | 728.8 (3.92 %) | 564.4 (0.20 %) | 538.8 (0.43 %) | 574.2 (0.35 %) | 533.5 (0.08 %) | 577.3 (0.14 %) |
| | | | kernels | 548.2 | 578.0 | 576.7 | 723.8 | 564.0 | 536.2 | 575.7 | 531.6 | 575.0 |
| 128 | causal | 2048 | call | 986.0 (1.99 %) | 1041.1 (0.14 %) | 1041.5 (0.13 %) | 1344.4 (4.45 %) | 1036.1 (0.14 %) | 997.3 (0.02 %) | 1045.3 (0.18 %) | 986.9 (0.51 %) | 1063.2 (0.18 %) |
| | | | kernels | 992.4 | 1042.3 | 1041.6 | 1322.4 | 1034.6 | 995.1 | 1044.7 | 984.3 | 1059.6 |
| 128 | causal | 4096 | call | 1905.9 (0.99 %) | 1977.8 (0.24 %) | 1977.6 (0.03 %) | 2617.1 (3.71 %) | 1999.6 (0.46 %) | 1916.8 (0.90 %) | 1985.1 (0.13 %) | 1881.0 (0.72 %) | 2046.8 (0.43 %) |
| | | | kernels | 1901.4 | 1980.1 | 1980.1 | 2627.0 | 1993.2 | 1916.5 | 1982.5 | 1880.9 | 2039.4 |
| 128 | causal | 8192 | call | 3685.4 (1.48 %) | 3841.4 (0.11 %) | 3839.6 (0.09 %) | 5002.8 (3.11 %) | 3916.9 (0.11 %) | 3731.5 (1.13 %) | 3855.8 (0.02 %) | 3655.0 (0.39 %) | 3990.6 (0.02 %) |
| | | | kernels | 3717.1 | 3842.8 | 3842.6 | 5086.2 | 3906.5 | 3730.1 | 3850.8 | 3671.8 | 3981.3 |

### Attention, then o * a + b (affine step)

Whole call in microseconds: the median over the three rounds of each round's median, in brackets the spread over the rounds in % (largest / smallest - 1). In the second line of each configuration: kernels only, from the Nsight Systems run.

| D | mask | S | | FKL | FKL, separate step | cuDNN, own choice | cuDNN, autotune() | CUTLASS | FlashInfer |
|---|---|---|---|---|---|---|---|---|---|
| 64 | none | 512 | call | 251.1 (0.79 %) | 289.6 (1.21 %) | 293.4 (0.07 %) | 292.9 (0.15 %) | 335.8 (4.62 %) | 242.1 (1.84 %) |
| | | | kernels | 254.2 | 293.6 | 293.2 | 292.9 | 346.2 | 241.9 |
| 64 | none | 1024 | call | 462.7 (2.91 %) | 496.8 (1.29 %) | 510.2 (0.32 %) | 510.1 (0.11 %) | 614.8 (5.00 %) | 467.0 (0.17 %) |
| | | | kernels | 459.4 | 502.9 | 510.6 | 510.5 | 616.8 | 465.8 |
| 64 | none | 2048 | call | 869.7 (1.31 %) | 912.2 (0.88 %) | 949.2 (0.21 %) | 948.8 (0.25 %) | 1174.9 (5.04 %) | 912.4 (0.23 %) |
| | | | kernels | 876.4 | 917.5 | 947.8 | 949.3 | 1181.1 | 910.8 |
| 64 | none | 4096 | call | 1695.7 (0.19 %) | 1739.5 (0.17 %) | 1829.1 (0.03 %) | 1827.3 (0.21 %) | 2336.1 (4.84 %) | 1808.9 (0.20 %) |
| | | | kernels | 1696.0 | 1742.3 | 1828.0 | 1827.6 | 2358.7 | 1808.1 |
| 64 | none | 8192 | call | 3350.9 (0.22 %) | 3393.7 (0.15 %) | 3586.7 (0.11 %) | 3586.2 (0.09 %) | 4600.8 (4.09 %) | 3604.5 (0.03 %) |
| | | | kernels | 3353.4 | 3398.3 | 3587.1 | 3587.5 | 4601.3 | 3597.8 |
| 64 | causal | 512 | call | 166.4 (2.53 %) | 209.5 (0.85 %) | 255.2 (0.05 %) | 232.7 (0.12 %) | 223.5 (2.37 %) | 178.5 (1.22 %) |
| | | | kernels | 165.9 | 212.5 | 255.4 | 232.4 | 222.4 | 178.4 |
| 64 | causal | 1024 | call | 288.8 (0.79 %) | 329.3 (3.58 %) | 384.2 (0.35 %) | 353.0 (0.23 %) | 376.2 (3.26 %) | 296.6 (0.28 %) |
| | | | kernels | 295.8 | 327.5 | 384.3 | 353.3 | 381.3 | 295.0 |
| 64 | causal | 2048 | call | 515.3 (2.63 %) | 559.3 (2.27 %) | 650.6 (0.18 %) | 603.7 (0.07 %) | 667.5 (4.29 %) | 546.6 (0.28 %) |
| | | | kernels | 516.7 | 564.4 | 649.8 | 603.8 | 676.4 | 545.2 |
| 64 | causal | 4096 | call | 972.8 (0.34 %) | 1014.5 (0.36 %) | 1181.9 (0.03 %) | 1105.0 (0.22 %) | 1279.7 (4.65 %) | 1048.2 (0.19 %) |
| | | | kernels | 974.3 | 1019.0 | 1183.1 | 1107.3 | 1259.5 | 1046.1 |
| 64 | causal | 8192 | call | 1887.0 (0.34 %) | 1933.8 (0.25 %) | 2241.0 (0.27 %) | 2101.1 (0.18 %) | 2517.3 (4.20 %) | 2051.2 (0.19 %) |
| | | | kernels | 1890.4 | 1936.3 | 2244.1 | 2103.8 | 2447.2 | 2052.8 |
| 128 | none | 512 | call | 503.4 (2.47 %) | 612.7 (1.43 %) | 620.9 (0.32 %) | 612.5 (0.18 %) | 751.0 (4.69 %) | 483.2 (1.07 %) |
| | | | kernels | 500.8 | 620.0 | 620.7 | 614.2 | 744.8 | 481.6 |
| 128 | none | 1024 | call | 933.4 (0.17 %) | 1062.7 (0.50 %) | 1050.0 (0.12 %) | 1041.6 (0.21 %) | 1366.2 (4.58 %) | 902.9 (2.11 %) |
| | | | kernels | 937.6 | 1068.3 | 1051.0 | 1051.1 | 1392.0 | 909.6 |
| 128 | none | 2048 | call | 1796.6 (2.29 %) | 1927.3 (2.75 %) | 1912.6 (0.03 %) | 1907.3 (0.25 %) | 2575.1 (3.52 %) | 1753.3 (0.19 %) |
| | | | kernels | 1795.8 | 1951.4 | 1916.8 | 1914.5 | 2597.9 | 1751.4 |
| 128 | none | 4096 | call | 3487.4 (0.02 %) | 3675.1 (1.06 %) | 3649.6 (0.11 %) | 3642.2 (0.11 %) | 5056.0 (4.22 %) | 3478.9 (0.21 %) |
| | | | kernels | 3494.1 | 3676.3 | 3645.5 | 3637.6 | 4873.7 | 3472.6 |
| 128 | none | 8192 | call | 6922.6 (0.54 %) | 7050.6 (0.56 %) | 7127.7 (0.34 %) | 7098.1 (0.41 %) | 9703.1 (2.21 %) | 6928.4 (0.22 %) |
| | | | kernels | 6922.7 | 7056.4 | 7121.2 | 7113.6 | 9717.8 | 6921.6 |
| 128 | causal | 512 | call | 324.7 (0.46 %) | 449.0 (0.33 %) | 467.6 (0.11 %) | 462.0 (0.30 %) | 509.8 (2.66 %) | 336.6 (0.38 %) |
| | | | kernels | 326.9 | 453.7 | 467.2 | 462.4 | 512.6 | 334.7 |
| 128 | causal | 1024 | call | 545.9 (1.88 %) | 656.1 (1.22 %) | 698.3 (0.21 %) | 690.1 (1.21 %) | 818.8 (3.69 %) | 568.1 (0.85 %) |
| | | | kernels | 547.5 | 665.3 | 697.4 | 688.3 | 806.6 | 565.1 |
| 128 | causal | 2048 | call | 997.7 (1.31 %) | 1124.8 (3.56 %) | 1165.3 (0.16 %) | 1158.5 (0.64 %) | 1442.1 (3.93 %) | 1038.5 (0.37 %) |
| | | | kernels | 1015.7 | 1099.3 | 1166.1 | 1157.5 | 1469.6 | 1036.0 |
| 128 | causal | 4096 | call | 1912.1 (1.62 %) | 2006.5 (2.03 %) | 2100.7 (0.05 %) | 2093.7 (0.40 %) | 2689.4 (3.46 %) | 1999.8 (0.13 %) |
| | | | kernels | 1906.7 | 2040.9 | 2101.6 | 2093.0 | 2708.3 | 1995.5 |
| 128 | causal | 8192 | call | 3685.6 (1.32 %) | 3786.4 (1.55 %) | 3964.1 (0.13 %) | 3960.5 (0.24 %) | 5084.2 (3.01 %) | 3925.9 (0.18 %) |
| | | | kernels | 3703.2 | 3752.5 | 3966.5 | 3950.9 | 5057.5 | 3923.0 |

### K and V stored in FP8, converted to bf16

Whole call in microseconds: the median over the three rounds of each round's median, in brackets the spread over the rounds in % (largest / smallest - 1). In the second line of each configuration: kernels only, from the Nsight Systems run.

| D | mask | S | | FKL | FKL, separate step | cuDNN, own choice | cuDNN, autotune() | CUTLASS | FlashInfer |
|---|---|---|---|---|---|---|---|---|---|
| 64 | none | 512 | call | 248.2 (2.72 %) | 330.0 (0.91 %) | 368.1 (0.13 %) | 368.2 (0.01 %) | 380.9 (3.22 %) | 289.5 (3.33 %) |
| | | | kernels | 253.0 | 329.1 | 365.6 | 365.6 | 378.5 | 288.8 |
| 64 | none | 1024 | call | 470.4 (4.33 %) | 538.0 (0.13 %) | 585.3 (0.11 %) | 585.3 (0.12 %) | 663.0 (4.41 %) | 567.6 (0.61 %) |
| | | | kernels | 459.1 | 541.4 | 581.8 | 583.2 | 650.4 | 563.5 |
| 64 | none | 2048 | call | 901.0 (1.77 %) | 953.9 (1.69 %) | 1021.8 (0.20 %) | 1021.9 (0.17 %) | 1225.7 (4.16 %) | 1106.9 (0.59 %) |
| | | | kernels | 911.6 | 952.2 | 1021.1 | 1021.1 | 1241.2 | 1109.2 |
| 64 | none | 4096 | call | 1778.4 (2.10 %) | 1783.0 (0.12 %) | 1902.1 (0.11 %) | 1902.3 (0.11 %) | 2372.9 (4.29 %) | 2194.0 (1.94 %) |
| | | | kernels | 1750.3 | 1795.5 | 1899.7 | 1899.3 | 2369.0 | 2153.0 |
| 64 | none | 8192 | call | 3464.2 (1.36 %) | 3442.5 (0.25 %) | 3660.6 (0.16 %) | 3660.6 (0.07 %) | 4669.2 (4.39 %) | 4361.0 (1.76 %) |
| | | | kernels | 3510.5 | 3443.2 | 3658.0 | 3658.8 | 4489.7 | 4296.6 |
| 64 | causal | 512 | call | 180.0 (1.88 %) | 250.7 (0.38 %) | 329.2 (0.15 %) | 303.3 (0.05 %) | 273.3 (0.53 %) | 206.7 (1.37 %) |
| | | | kernels | 181.6 | 249.3 | 324.7 | 300.7 | 272.5 | 206.4 |
| 64 | causal | 1024 | call | 303.4 (0.28 %) | 360.3 (2.46 %) | 457.1 (0.08 %) | 422.8 (0.14 %) | 419.9 (0.83 %) | 357.5 (0.06 %) |
| | | | kernels | 306.3 | 361.3 | 454.1 | 420.1 | 416.1 | 354.3 |
| 64 | causal | 2048 | call | 545.9 (1.33 %) | 590.5 (2.51 %) | 721.9 (0.08 %) | 672.4 (0.16 %) | 714.6 (4.03 %) | 645.8 (0.85 %) |
| | | | kernels | 550.3 | 591.2 | 717.7 | 669.6 | 712.8 | 641.3 |
| 64 | causal | 4096 | call | 1040.4 (0.15 %) | 1057.0 (0.15 %) | 1251.9 (0.18 %) | 1174.0 (0.10 %) | 1312.8 (2.71 %) | 1230.0 (0.22 %) |
| | | | kernels | 1043.2 | 1056.7 | 1250.0 | 1169.6 | 1337.8 | 1227.8 |
| 64 | causal | 8192 | call | 2025.0 (0.38 %) | 1979.7 (0.34 %) | 2314.7 (0.26 %) | 2171.6 (0.40 %) | 2532.8 (4.16 %) | 2407.8 (0.34 %) |
| | | | kernels | 2027.8 | 1979.5 | 2312.5 | 2173.0 | 2568.8 | 2405.2 |
| 128 | none | 512 | call | 551.7 (1.09 %) | 676.3 (0.64 %) | 711.0 (0.11 %) | 710.8 (0.12 %) | 838.1 (2.42 %) | 485.3 (0.55 %) |
| | | | kernels | 545.0 | 684.0 | 713.2 | 713.5 | 852.6 | 482.1 |
| 128 | none | 1024 | call | 1024.7 (0.28 %) | 1117.2 (0.92 %) | 1140.2 (0.18 %) | 1141.2 (0.10 %) | 1448.4 (3.71 %) | 925.9 (2.06 %) |
| | | | kernels | 1022.6 | 1122.7 | 1143.2 | 1142.7 | 1436.6 | 921.6 |
| 128 | none | 2048 | call | 1983.0 (0.48 %) | 1986.9 (1.56 %) | 2004.0 (0.51 %) | 2004.2 (0.31 %) | 2667.5 (3.44 %) | 1809.5 (0.18 %) |
| | | | kernels | 1981.7 | 1987.9 | 2005.2 | 2005.9 | 2604.9 | 1805.8 |
| 128 | none | 4096 | call | 3907.9 (0.74 %) | 3686.5 (0.98 %) | 3741.0 (0.10 %) | 3741.7 (0.09 %) | 5018.1 (3.02 %) | 3588.1 (0.20 %) |
| | | | kernels | 3907.2 | 3691.0 | 3745.1 | 3744.3 | 5021.1 | 3579.7 |
| 128 | none | 8192 | call | 7758.8 (0.37 %) | 7097.8 (1.28 %) | 7197.4 (0.35 %) | 7218.1 (0.43 %) | 9793.9 (2.18 %) | 7139.9 (0.16 %) |
| | | | kernels | 7756.3 | 7138.9 | 7213.6 | 7203.4 | 9899.6 | 7131.3 |
| 128 | causal | 512 | call | 359.1 (1.21 %) | 526.6 (0.02 %) | 559.5 (0.07 %) | 559.4 (0.07 %) | 593.5 (0.99 %) | 353.2 (0.13 %) |
| | | | kernels | 358.3 | 524.5 | 558.9 | 558.0 | 593.0 | 351.9 |
| 128 | causal | 1024 | call | 611.8 (3.30 %) | 717.7 (1.63 %) | 789.6 (0.25 %) | 789.5 (0.23 %) | 894.9 (2.40 %) | 603.6 (0.09 %) |
| | | | kernels | 612.6 | 715.5 | 788.0 | 788.0 | 916.2 | 603.4 |
| 128 | causal | 2048 | call | 1120.2 (0.50 %) | 1172.5 (1.57 %) | 1257.3 (0.08 %) | 1256.2 (0.18 %) | 1510.0 (3.25 %) | 1117.8 (0.24 %) |
| | | | kernels | 1122.4 | 1173.1 | 1256.3 | 1256.1 | 1521.0 | 1114.3 |
| 128 | causal | 4096 | call | 2117.3 (1.22 %) | 2094.0 (1.59 %) | 2191.8 (0.03 %) | 2191.9 (0.02 %) | 2769.7 (3.41 %) | 2144.4 (0.25 %) |
| | | | kernels | 2116.9 | 2085.7 | 2193.1 | 2188.8 | 2705.2 | 2142.2 |
| 128 | causal | 8192 | call | 4126.7 (0.30 %) | 3855.7 (1.04 %) | 4056.4 (0.12 %) | 4056.3 (0.13 %) | 5195.3 (2.41 %) | 4210.1 (0.13 %) |
| | | | kernels | 4148.6 | 3877.4 | 4057.0 | 4057.8 | 5179.7 | 4200.5 |

### The formats of the products in FKL

Whole call in microseconds: the median over the three rounds of each round's median, in brackets the spread over the rounds in % (largest / smallest - 1). In the second line of each configuration: kernels only, from the Nsight Systems run.

| D | mask | S | | FKL, bf16 | FKL, fp16 | FKL, FP8 products |
|---|---|---|---|---|---|---|
| 64 | none | 512 | call | 247.2 (3.21 %) | 248.9 (2.78 %) | 142.0 (4.91 %) |
| | | | kernels | 252.8 | 248.9 | 138.7 |
| 64 | none | 1024 | call | 454.0 (2.28 %) | 454.0 (2.34 %) | 263.1 (4.79 %) |
| | | | kernels | 453.7 | 453.3 | 270.0 |
| 64 | none | 2048 | call | 867.8 (1.71 %) | 866.9 (0.20 %) | 508.5 (4.35 %) |
| | | | kernels | 866.2 | 865.9 | 508.4 |
| 64 | none | 4096 | call | 1694.3 (0.71 %) | 1693.6 (0.07 %) | 996.8 (2.96 %) |
| | | | kernels | 1702.1 | 1693.7 | 971.6 |
| 64 | none | 8192 | call | 3348.8 (0.12 %) | 3349.0 (0.22 %) | 1961.8 (2.46 %) |
| | | | kernels | 3345.6 | 3345.6 | 1955.3 |
| 64 | causal | 512 | call | 161.9 (4.24 %) | 161.7 (4.24 %) | 99.8 (3.01 %) |
| | | | kernels | 160.6 | 167.3 | 97.4 |
| 64 | causal | 1024 | call | 283.7 (3.76 %) | 284.1 (3.34 %) | 160.3 (5.41 %) |
| | | | kernels | 292.1 | 283.2 | 157.8 |
| 64 | causal | 2048 | call | 508.1 (3.56 %) | 506.0 (4.11 %) | 292.8 (4.35 %) |
| | | | kernels | 506.2 | 499.7 | 298.4 |
| 64 | causal | 4096 | call | 972.4 (0.33 %) | 972.4 (0.16 %) | 549.5 (2.36 %) |
| | | | kernels | 970.8 | 971.3 | 545.3 |
| 64 | causal | 8192 | call | 1887.4 (0.13 %) | 1889.1 (0.31 %) | 1035.8 (0.10 %) |
| | | | kernels | 1886.6 | 1890.0 | 1032.3 |
| 128 | none | 512 | call | 494.6 (4.30 %) | 493.6 (4.28 %) | 288.3 (4.15 %) |
| | | | kernels | 488.8 | 504.6 | 287.6 |
| 128 | none | 1024 | call | 922.9 (3.60 %) | 922.7 (3.57 %) | 538.7 (4.11 %) |
| | | | kernels | 949.1 | 923.5 | 530.1 |
| 128 | none | 2048 | call | 1775.4 (3.50 %) | 1776.2 (3.53 %) | 977.0 (3.01 %) |
| | | | kernels | 1799.2 | 1754.8 | 993.1 |
| 128 | none | 4096 | call | 3530.6 (3.24 %) | 3528.7 (2.90 %) | 1925.1 (3.52 %) |
| | | | kernels | 3466.6 | 3507.1 | 1924.9 |
| 128 | none | 8192 | call | 6895.3 (1.67 %) | 6885.3 (1.57 %) | 3747.0 (2.37 %) |
| | | | kernels | 6896.0 | 6961.0 | 3686.8 |
| 128 | causal | 512 | call | 314.5 (3.67 %) | 314.6 (3.12 %) | 189.4 (2.82 %) |
| | | | kernels | 315.0 | 311.7 | 194.0 |
| 128 | causal | 1024 | call | 534.3 (4.28 %) | 535.6 (4.15 %) | 313.5 (3.98 %) |
| | | | kernels | 528.5 | 549.0 | 312.7 |
| 128 | causal | 2048 | call | 989.3 (3.56 %) | 983.4 (3.08 %) | 578.1 (4.22 %) |
| | | | kernels | 1010.1 | 987.6 | 567.3 |
| 128 | causal | 4096 | call | 1887.7 (2.92 %) | 1870.8 (2.82 %) | 1044.3 (3.51 %) |
| | | | kernels | 1872.5 | 1848.7 | 1057.3 |
| 128 | causal | 8192 | call | 3679.5 (2.60 %) | 3649.2 (1.57 %) | 1998.2 (2.22 %) |
| | | | kernels | 3616.3 | 3646.2 | 2014.4 |

## Registers, occupancy and precision (D 64, no mask, S 512)

Nsight Compute, one untimed call per row; for a call with several kernels, the attention kernel. Kernels per call from the timed runs.

| row | kernels per call | registers | achieved occupancy, % | products computed in |
|---|---|---|---|---|
| `mma_raw` | 1 | 255 | 16.3 | bf16 |
| `mma_int8kv_fused` | 1 | 168 | 23.8 | bf16 |
| `mma_int8kv_separate` | 3 | 255 | 16.3 | bf16 |
| `mma_fp8kv_fused` | 1 | 168 | 23.8 | bf16 |
| `mma_fp8kv_separate` | 3 | 255 | 16.3 | bf16 |
| `mma_epilogue_fused` | 1 | 255 | 16.3 | bf16 |
| `mma_epilogue_separate` | 2 | 255 | 16.3 | bf16 |
| `simt_raw` | 1 | 40 | 41.5 | no matrix instruction (fp32) |
| `cudnn_sdpa` | 1 | 229 | 16.6 | bf16 |
| `cudnn_sdpa_autotune` | 1 | 229 | 16.6 | bf16 |
| `cudnn_epilogue` | 2 | 229 | 16.6 | bf16 |
| `cudnn_epilogue_autotune` | 2 | 229 | 16.6 | bf16 |
| `cudnn_fp8dequant` | 2 | 229 | 16.6 | bf16 |
| `cudnn_fp8dequant_autotune` | 2 | 229 | 16.6 | bf16 |
| `cutlass_fmha` | 1 | 125 | 32.0 | bf16 |
| `cutlass_epilogue` | 2 | 125 | 32.0 | bf16 |
| `cutlass_fp8dequant` | 2 | 125 | 32.0 | bf16 |
| `fkl_fp8` | 1 | 166 | 24.0 | fp8 |
| `fkl_bf16` | 1 | 255 | 16.3 | bf16 |
| `fkl_fp16` | 1 | 255 | 16.4 | fp16 |
| `flashinfer` | 1 | 227 | 16.2 | bf16 |
| `flashinfer_epilogue_fused` | 1 | 228 | 16.2 | bf16 |
| `flashinfer_fp8kv` | 1 | 241 | 16.2 | bf16 |
| `flashinfer_fp16` | 1 | 227 | 16.2 | fp16 |
| `flash` | 1 | 255 | 16.1 | bf16 |
| `cudnn` | 1 | 229 | 16.6 | bf16 |
| `flash_attn` | 1 | 255 | 16.1 | bf16 |
| `triton` | 1 | 255 | 16.2 | bf16 |

## Spread, clocks, errors

- 552 rows, each timed in three rounds. Largest spread of the rounds 5.4 %; 96 rows above 3 %: `cutlass_fmha` 19, `cutlass_epilogue` 17, `fkl_fp8` 13, `cutlass_fp8dequant` 12, `fkl_bf16` 11, `fkl_fp16` 9, `mma_raw` 4, `flash` 2, `mma_fp8kv_fused` 2, `mma_epilogue_separate` 2, `flashinfer_fp8kv` 1, `mma_int8kv_separate` 1, `flashinfer_fp16` 1, `flashinfer` 1, `flash_attn` 1.
- SM clock, median of the rows 2648 MHz (lowest row 2265); highest temperature 76 C; 183 rows with a run more than 5 % below the window's median clock (`analysis/row-clock.csv`).
- Error of the output against an fp32 attention of the row's own inputs, first and last head: `max_abs_err` and `mean_abs_err` in `analysis/rows.csv`, equal in the three rounds (Triton's alternates between values that differ by less than 1 %, as in the older records).

## The bytes of K and V in the GPU memory

Computed, every byte once, with the function behind `scripts/e16_q2_table.py` (`analysis/kv-bytes-262144.csv`): the fused FP8 cache kernel reads 35.7 MB per call at D 64 and 69.2 MB at D 128; the composition (a conversion to bf16, then the attention) reads and writes 169.9 MB and 337.6 MB. They depend neither on S nor on the mask.

Measured with Nsight Compute at D 128, no mask, S 2048 (`e16-attention-bytes` in `analysis/kernels.csv`), read by the kernel minus the 67.1 MB of Q: fused FP8 cache 69.4 MB, fused int8 cache 69.3 MB (69.3 MB in `../e16-attention/ncu`). The separate conversion reads 69.3 MB, and its attention then 134.3 MB of K and V in bf16.

## FlashInfer has no FP8 products on this card

`probe-fp8/`: the program asked for the attention with Q, K and V in e4m3 in all 20 configurations, through both wrappers of the library. All 40 calls were refused; the CSV has the library's messages. The same call with a bf16 Q ran. The probe ran after the window, with the same commit and environment, and measured no time.

## What to know

- **`flash_attn` is 3 to 4 % slower than in `../e16-retime-ad1dbbb` (side B) in 4 of 20 configurations:** D 64, no mask, S 1024 (1.039); D 128, no mask, S 512 (1.033); D 128, causal, S 1024 (1.042) and 2048 (1.034). In that record it mostly ran after the row `math`, here after cuDNN or first. Its clock is lower here (0.977 to 0.989 of the old one). The clock explains all of the difference in one of the four (D 128, causal, S 2048) and about half in the others; 2 % stay without a reason.
- **The place in the order matters in the programs with three rows:** the first row of a configuration is 0.6 to 1.9 % faster than the median of the rounds, the second 1.4 to 2.2 % slower. Every row has every place once, so the comparison is fair, but it makes the spread of CUTLASS and of `e16_fp8`.
- **The power limit of the card (450 W) sets the clock, and not the same one for every row.** Median over the configurations of the SM clock and the power: `mma_raw` 2572 MHz, 448 W; `mma_epilogue_fused` 2550 MHz, 448 W; `mma_fp8kv_fused` 2610 MHz, 444 W; `cudnn_sdpa` 2662 MHz, 416 W; `cutlass_fmha` 2415 MHz, 432 W; `flashinfer` 2655 MHz, 428 W; `flash` 2595 MHz, 442 W; `cudnn` 2655 MHz, 428 W; `flash_attn` 2648 MHz, 422 W; `triton` 2655 MHz, 415 W. The times are those that a user gets, with this difference in them. 183 rows have a run more than 5 % below the median of the window (2,655 MHz): all 60 of CUTLASS, 55 of 152 of `e16_attention`, 41 of 60 of `e16_fp8`, none of cuDNN's 120 from C++. `analysis/row-clock.csv` has clock, power and temperature of every row; its power readings of short rows are a mean over a longer time.
- **All other rows that did not change** have the times of the older records: medians 0.999 to 1.010 (`scripts-used/oldnew.py`).
- **Nsight Compute and FlashInfer:** these runs use `--target-processes application-only`. The page `pytorch-attention/e16_flashinfer.md` at this commit still gave `all` (corrected in #135). With `all`, the profiler hung in 5 of 14 calls, because FlashInfer's program starts other programs; without them in 0 of 22.
- **Kernel-only times** come from one Nsight Systems run per program; registers, occupancy and opcodes from one Nsight Compute run at D 64, no mask, S 512.

## Files

| | |
|---|---|
| `window/` | the script, its console, and per run the CSV file, the output, the load and the processes; `gpu_clocks.csv` every 100 ms |
| `analysis/` | `rows.csv` (one line per row and configuration), `kernels.csv` (every profiled kernel), `row-clock.*`, `plans.csv` (cuDNN's plans), `notes.txt` |
| `code-counts/` | the statements that a user writes for each row, counted at this commit with the script and the rule of `../part-e-kernels/code-counts`; `regions-cd1780de.txt` has the counted lines. All counts are the printed ones; new are `mma_fp8kv_separate` (8) and `fkl_fp8` (6) |
| `probe-fp8/` | what FlashInfer answers to FP8 products |
| `scripts-used/` | the generator of the window script and the scripts of the analysis; they also use `e16_compose_clock.py` and `e16_compose_tables.py` of `results/rtx4090/e16-compose/scripts-used` |
| `mock/` | the tests of the window script with stubs, no GPU (71 passed, 1 failed; the one that failed had a wrong pattern in the test itself, `clean bytes run`, not in the script). After them three guards of the script changed: the reference of the summary scripts, the rule for FlashInfer's modules (new source files are allowed, new compiled files are not), and the commit. The changed script ran as a rehearsal with short blocks, 31 of 31 runs, before the window |
| `left-out.txt` | the files that are not here, with size, SHA-256 and the reason |
