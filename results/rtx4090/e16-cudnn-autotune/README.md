# cuDNN with its own choice of plan and after autotune(), against FKL (RTX 4090)

- **Work:** E16's 20 configurations with 262,144 tokens (BH x S) each, on the input files of the printed record (`inputs-262144-sha256.txt`; the programs also write size and SHA-256 of every file into their CSV files).
- **Programs:** fkl-benchmarks main `b358fa00635614f08ed8a83ca32a870b723c28a5`, FKL `37a47fd4a22beef3ef4fff6b51a71ede05655c0e`, for sm_89 (`manifest.sha256`). cuDNN 9.29.0 with cudnn-frontend 1.35.1.
- **Window:** 2026-12-26, 11:55:42 to 12:13:02 (+01:00). It ran alone, BEFORE any official run on the RTX 5050. The comment at the top of `window/window-script.sh` says "after the window on the RTX 5050": that was the plan when the script was written, and the script was not changed.
- **Decision:** Oscar agreed to this measurement on 2026-12-26 (relayed by the coordinator).

**What is new.** cuDNN offers a list of plans for a graph. The printed record E16-COMPOSE (`../e16-compose`) uses cuDNN's own choice, the first plan of the list. `autotune()` is cuDNN's own way to find the fastest plan of the list on the user's buffers. The rows `*_autotune` run after it; the rows with cuDNN's own choice are measured in the same rounds.

## Summary: time of cuDNN / time of FKL (above 1: FKL is faster)

Range over the 20 configurations; in brackets, the number of configurations in which cuDNN is faster than FKL.

| case | whole call, own choice | whole call, after autotune() | kernels only, own choice | kernels only, after autotune() |
|---|---|---|---|---|
| Attention alone (bf16) | 0.980 to 1.304 (2) | 0.981 to 1.149 (2) | 0.984 to 1.293 (2) | 0.984 to 1.140 (2) |
| Attention, then o * a + b (affine step) | 1.025 to 1.534 (0) | 1.024 to 1.431 (0) | 1.024 to 1.545 (0) | 1.024 to 1.435 (0) |
| K and V stored in FP8 (e4m3), converted to bf16 | 0.820 to 1.482 (11) | 0.820 to 1.366 (12) | 0.820 to 1.484 (11) | 0.819 to 1.371 (12) |

- **The attention itself:** with D = 64 the list has 3 plans. autotune() kept cuDNN's own choice in all not causal configurations and another plan in all causal ones, the same plan in every run. That plan saves 11.9, 8.9, 7.5, 6.5 and 6.3 % of the whole call for S = 512 to 8,192. With D = 128 the list has one plan.
- **The affine step** is a graph with 14 plans. autotune() kept another plan than cuDNN's own choice in 76 of 80 cases (20 configurations, 3 timed rounds and the nsys run). With D = 128 the plan it keeps changes from run to run.
- **The dequantisation** has one plan, so it is not tuned.
- `plans-kept.csv` has the length of every list, cuDNN's own choice and the plan that autotune() kept, for every configuration and run.

## Per configuration

### Attention alone (bf16)

FKL `mma_raw`, cuDNN `cudnn_sdpa` (own choice) and `cudnn_sdpa_autotune`. Whole call in microseconds: the median over the three rounds of each round's median, with the spread over the rounds in % (largest / smallest - 1). Kernels only: from the nsys run.

| D | causal | S | FKL | own choice | autotune() | own / FKL | autotune() / FKL | kernels only: FKL | own choice | autotune() | own / FKL | autotune() / FKL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | no | 512 | 251.1 (2.9 %) | 255.2 (0.2 %) | 255.1 (0.3 %) | 1.016 | 1.016 | 246.1 | 256.0 | 256.0 | 1.040 | 1.040 |
| 64 | no | 1024 | 457.2 (1.6 %) | 471.6 (0.1 %) | 471.7 (0.1 %) | 1.032 | 1.032 | 463.4 | 473.0 | 473.1 | 1.021 | 1.021 |
| 64 | no | 2048 | 875.6 (1.1 %) | 910.8 (0.1 %) | 910.8 (0.0 %) | 1.040 | 1.040 | 867.5 | 911.4 | 911.4 | 1.051 | 1.051 |
| 64 | no | 4096 | 1694.2 (0.1 %) | 1790.0 (0.0 %) | 1790.2 (0.0 %) | 1.057 | 1.057 | 1695.7 | 1789.0 | 1789.0 | 1.055 | 1.055 |
| 64 | no | 8192 | 3350.7 (0.3 %) | 3551.9 (0.0 %) | 3551.4 (0.2 %) | 1.060 | 1.060 | 3352.4 | 3551.5 | 3551.7 | 1.059 | 1.059 |
| 64 | yes | 512 | 166.1 (1.1 %) | 216.6 (0.1 %) | 190.9 (0.8 %) | 1.304 | 1.149 | 167.5 | 216.6 | 191.0 | 1.293 | 1.140 |
| 64 | yes | 1024 | 284.7 (3.1 %) | 344.7 (0.1 %) | 314.2 (0.1 %) | 1.211 | 1.104 | 286.8 | 345.5 | 314.5 | 1.205 | 1.097 |
| 64 | yes | 2048 | 515.8 (1.2 %) | 611.4 (0.3 %) | 565.3 (0.4 %) | 1.185 | 1.096 | 521.5 | 612.3 | 565.9 | 1.174 | 1.085 |
| 64 | yes | 4096 | 973.7 (0.3 %) | 1141.5 (0.1 %) | 1067.1 (0.1 %) | 1.172 | 1.096 | 972.3 | 1143.9 | 1066.5 | 1.176 | 1.097 |
| 64 | yes | 8192 | 1889.2 (0.1 %) | 2204.8 (0.3 %) | 2065.1 (0.2 %) | 1.167 | 1.093 | 1892.0 | 2205.2 | 2061.3 | 1.166 | 1.089 |
| 128 | no | 512 | 495.6 (3.4 %) | 500.3 (1.9 %) | 501.5 (1.3 %) | 1.009 | 1.012 | 506.8 | 503.6 | 499.4 | 0.994 | 0.985 |
| 128 | no | 1024 | 942.9 (3.5 %) | 923.7 (0.4 %) | 924.9 (0.2 %) | 0.980 | 0.981 | 917.2 | 922.4 | 924.1 | 1.006 | 1.008 |
| 128 | no | 2048 | 1804.8 (2.9 %) | 1790.6 (0.2 %) | 1789.6 (0.1 %) | 0.992 | 0.992 | 1817.7 | 1788.7 | 1788.3 | 0.984 | 0.984 |
| 128 | no | 4096 | 3508.8 (2.0 %) | 3529.9 (0.1 %) | 3528.9 (0.1 %) | 1.006 | 1.006 | 3485.4 | 3526.3 | 3526.0 | 1.012 | 1.012 |
| 128 | no | 8192 | 6925.4 (1.2 %) | 7005.2 (0.1 %) | 7010.6 (0.1 %) | 1.012 | 1.012 | 6962.3 | 6999.5 | 7008.2 | 1.005 | 1.007 |
| 128 | yes | 512 | 315.8 (2.6 %) | 344.0 (0.8 %) | 348.6 (1.0 %) | 1.090 | 1.104 | 317.3 | 345.0 | 350.6 | 1.087 | 1.105 |
| 128 | yes | 1024 | 546.3 (1.7 %) | 576.9 (1.4 %) | 577.2 (1.0 %) | 1.056 | 1.057 | 547.4 | 580.8 | 574.4 | 1.061 | 1.049 |
| 128 | yes | 2048 | 998.7 (2.3 %) | 1041.8 (0.1 %) | 1042.1 (0.2 %) | 1.043 | 1.043 | 994.3 | 1042.7 | 1040.5 | 1.049 | 1.046 |
| 128 | yes | 4096 | 1904.8 (0.5 %) | 1978.4 (0.1 %) | 1978.2 (0.1 %) | 1.039 | 1.038 | 1890.3 | 1979.9 | 1979.8 | 1.047 | 1.047 |
| 128 | yes | 8192 | 3666.8 (2.3 %) | 3845.2 (0.0 %) | 3844.1 (0.2 %) | 1.049 | 1.048 | 3719.0 | 3843.1 | 3843.6 | 1.033 | 1.033 |

### Attention, then o * a + b (affine step)

FKL `mma_epilogue_fused`, cuDNN `cudnn_epilogue` (own choice) and `cudnn_epilogue_autotune`. Whole call in microseconds: the median over the three rounds of each round's median, with the spread over the rounds in % (largest / smallest - 1). Kernels only: from the nsys run.

| D | causal | S | FKL | own choice | autotune() | own / FKL | autotune() / FKL | kernels only: FKL | own choice | autotune() | own / FKL | autotune() / FKL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | no | 512 | 251.2 (0.5 %) | 293.5 (0.3 %) | 293.1 (0.2 %) | 1.168 | 1.167 | 252.6 | 293.2 | 292.3 | 1.161 | 1.157 |
| 64 | no | 1024 | 461.9 (2.0 %) | 510.3 (0.1 %) | 509.9 (0.2 %) | 1.105 | 1.104 | 461.6 | 509.6 | 509.4 | 1.104 | 1.103 |
| 64 | no | 2048 | 875.8 (1.2 %) | 949.8 (0.2 %) | 948.9 (0.1 %) | 1.085 | 1.084 | 875.4 | 948.8 | 948.3 | 1.084 | 1.083 |
| 64 | no | 4096 | 1694.0 (0.1 %) | 1828.1 (0.0 %) | 1827.5 (0.0 %) | 1.079 | 1.079 | 1695.6 | 1826.7 | 1826.3 | 1.077 | 1.077 |
| 64 | no | 8192 | 3350.9 (0.3 %) | 3587.8 (0.2 %) | 3588.8 (0.1 %) | 1.071 | 1.071 | 3352.6 | 3588.7 | 3587.4 | 1.070 | 1.070 |
| 64 | yes | 512 | 166.3 (3.1 %) | 255.2 (0.1 %) | 232.8 (0.2 %) | 1.534 | 1.400 | 164.9 | 254.8 | 232.3 | 1.545 | 1.409 |
| 64 | yes | 1024 | 290.6 (1.1 %) | 383.6 (0.2 %) | 353.2 (0.4 %) | 1.320 | 1.215 | 294.9 | 383.4 | 353.7 | 1.300 | 1.200 |
| 64 | yes | 2048 | 521.1 (0.7 %) | 650.0 (0.1 %) | 604.2 (0.1 %) | 1.247 | 1.159 | 520.5 | 649.5 | 604.3 | 1.248 | 1.161 |
| 64 | yes | 4096 | 973.6 (0.2 %) | 1179.5 (0.1 %) | 1104.9 (0.1 %) | 1.211 | 1.135 | 971.3 | 1179.1 | 1104.0 | 1.214 | 1.137 |
| 64 | yes | 8192 | 1887.9 (0.2 %) | 2243.9 (0.4 %) | 2107.9 (0.1 %) | 1.189 | 1.117 | 1892.6 | 2245.2 | 2108.8 | 1.186 | 1.114 |
| 128 | no | 512 | 504.3 (1.8 %) | 620.3 (0.2 %) | 612.5 (1.2 %) | 1.230 | 1.215 | 500.7 | 620.5 | 615.9 | 1.239 | 1.230 |
| 128 | no | 1024 | 939.1 (0.1 %) | 1049.4 (0.1 %) | 1042.2 (0.2 %) | 1.117 | 1.110 | 933.5 | 1050.2 | 1044.5 | 1.125 | 1.119 |
| 128 | no | 2048 | 1818.5 (1.0 %) | 1917.2 (0.1 %) | 1909.5 (0.1 %) | 1.054 | 1.050 | 1816.7 | 1916.1 | 1916.7 | 1.055 | 1.055 |
| 128 | no | 4096 | 3549.9 (0.6 %) | 3654.8 (0.3 %) | 3656.5 (0.2 %) | 1.030 | 1.030 | 3548.2 | 3649.9 | 3648.8 | 1.029 | 1.028 |
| 128 | no | 8192 | 6955.9 (0.5 %) | 7131.5 (0.1 %) | 7124.6 (0.1 %) | 1.025 | 1.024 | 6963.0 | 7131.6 | 7130.7 | 1.024 | 1.024 |
| 128 | yes | 512 | 323.3 (0.4 %) | 467.9 (0.2 %) | 462.6 (1.2 %) | 1.447 | 1.431 | 324.9 | 467.9 | 466.3 | 1.440 | 1.435 |
| 128 | yes | 1024 | 546.1 (1.8 %) | 697.1 (0.1 %) | 688.4 (0.2 %) | 1.276 | 1.261 | 545.8 | 697.3 | 689.4 | 1.278 | 1.263 |
| 128 | yes | 2048 | 1001.1 (1.4 %) | 1166.4 (0.2 %) | 1157.8 (0.1 %) | 1.165 | 1.157 | 1015.6 | 1166.5 | 1158.4 | 1.149 | 1.141 |
| 128 | yes | 4096 | 1912.9 (0.5 %) | 2100.6 (0.1 %) | 2093.7 (0.1 %) | 1.098 | 1.094 | 1909.8 | 2103.5 | 2097.6 | 1.101 | 1.098 |
| 128 | yes | 8192 | 3676.3 (0.3 %) | 3968.9 (0.0 %) | 3959.2 (0.1 %) | 1.080 | 1.077 | 3707.3 | 3968.1 | 3959.1 | 1.070 | 1.068 |

### K and V stored in FP8 (e4m3), converted to bf16

FKL `mma_fp8kv_fused`, cuDNN `cudnn_fp8dequant` (own choice) and `cudnn_fp8dequant_autotune`. Whole call in microseconds: the median over the three rounds of each round's median, with the spread over the rounds in % (largest / smallest - 1). Kernels only: from the nsys run.

| D | causal | S | FKL | own choice | autotune() | own / FKL | autotune() / FKL | kernels only: FKL | own choice | autotune() | own / FKL | autotune() / FKL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | no | 512 | 313.3 (0.0 %) | 365.9 (0.1 %) | 366.0 (0.1 %) | 1.168 | 1.168 | 313.5 | 366.9 | 366.9 | 1.170 | 1.170 |
| 64 | no | 1024 | 567.5 (0.3 %) | 582.5 (0.1 %) | 582.5 (0.1 %) | 1.026 | 1.027 | 567.1 | 582.7 | 583.6 | 1.027 | 1.029 |
| 64 | no | 2048 | 1075.6 (0.1 %) | 1021.1 (0.2 %) | 1021.1 (0.2 %) | 0.949 | 0.949 | 1075.3 | 1022.0 | 1021.9 | 0.950 | 0.950 |
| 64 | no | 4096 | 2095.8 (0.2 %) | 1900.3 (0.1 %) | 1900.2 (0.0 %) | 0.907 | 0.907 | 2096.6 | 1899.9 | 1899.5 | 0.906 | 0.906 |
| 64 | no | 8192 | 4138.8 (0.2 %) | 3661.8 (0.1 %) | 3662.8 (0.0 %) | 0.885 | 0.885 | 4138.1 | 3653.2 | 3661.4 | 0.883 | 0.885 |
| 64 | yes | 512 | 220.4 (0.3 %) | 326.5 (0.1 %) | 301.0 (0.1 %) | 1.482 | 1.366 | 220.1 | 326.7 | 301.8 | 1.484 | 1.371 |
| 64 | yes | 1024 | 363.7 (0.2 %) | 454.1 (0.1 %) | 420.4 (0.1 %) | 1.249 | 1.156 | 363.0 | 454.8 | 420.8 | 1.253 | 1.159 |
| 64 | yes | 2048 | 650.5 (0.2 %) | 718.9 (0.2 %) | 670.2 (0.1 %) | 1.105 | 1.030 | 649.6 | 719.6 | 669.5 | 1.108 | 1.031 |
| 64 | yes | 4096 | 1213.1 (0.2 %) | 1247.8 (0.1 %) | 1171.3 (0.1 %) | 1.029 | 0.966 | 1211.3 | 1250.6 | 1171.4 | 1.032 | 0.967 |
| 64 | yes | 8192 | 2310.8 (0.1 %) | 2310.4 (0.1 %) | 2169.8 (0.2 %) | 1.000 | 0.939 | 2312.4 | 2308.5 | 2167.7 | 0.998 | 0.937 |
| 128 | no | 512 | 654.9 (2.1 %) | 712.3 (0.0 %) | 711.9 (0.1 %) | 1.088 | 1.087 | 642.9 | 712.7 | 712.6 | 1.109 | 1.108 |
| 128 | no | 1024 | 1210.1 (1.8 %) | 1142.2 (0.1 %) | 1141.9 (0.1 %) | 0.944 | 0.944 | 1207.3 | 1141.5 | 1141.6 | 0.945 | 0.946 |
| 128 | no | 2048 | 2302.1 (1.1 %) | 2009.0 (0.2 %) | 2008.6 (0.1 %) | 0.873 | 0.873 | 2283.5 | 2006.4 | 2006.6 | 0.879 | 0.879 |
| 128 | no | 4096 | 4494.3 (0.7 %) | 3744.6 (0.2 %) | 3745.0 (0.2 %) | 0.833 | 0.833 | 4490.8 | 3748.4 | 3745.7 | 0.835 | 0.834 |
| 128 | no | 8192 | 8817.2 (0.3 %) | 7226.4 (0.1 %) | 7225.9 (0.1 %) | 0.820 | 0.820 | 8815.6 | 7227.3 | 7223.6 | 0.820 | 0.819 |
| 128 | yes | 512 | 410.3 (0.4 %) | 559.6 (0.2 %) | 559.5 (0.2 %) | 1.364 | 1.364 | 410.5 | 559.7 | 559.6 | 1.363 | 1.363 |
| 128 | yes | 1024 | 697.4 (2.5 %) | 788.0 (0.1 %) | 788.1 (0.1 %) | 1.130 | 1.130 | 698.7 | 788.4 | 788.4 | 1.128 | 1.128 |
| 128 | yes | 2048 | 1261.4 (0.9 %) | 1257.5 (0.1 %) | 1257.3 (0.3 %) | 0.997 | 0.997 | 1273.6 | 1257.9 | 1258.0 | 0.988 | 0.988 |
| 128 | yes | 4096 | 2369.3 (1.4 %) | 2193.2 (0.1 %) | 2193.2 (0.1 %) | 0.926 | 0.926 | 2359.8 | 2190.1 | 2189.8 | 0.928 | 0.928 |
| 128 | yes | 8192 | 4554.8 (0.1 %) | 4060.4 (0.2 %) | 4061.0 (0.1 %) | 0.891 | 0.892 | 4560.6 | 4059.3 | 4059.4 | 0.890 | 0.890 |

## Against the printed record

Whole calls, the three timed rounds of `../e16-compose/window` against the three rounds of this window. `analysis/old-new.csv` has old, new, both spreads and the change for each of the 120 lines.

| row | change, smallest to largest | median change | above 3 % | larger than both spreads |
|---|---|---|---|---|
| `mma_raw` | -0.55 % to +1.06 % | +0.12 % | 0 of 20 | 0 of 20 |
| `mma_epilogue_fused` | -0.33 % to +1.05 % | +0.14 % | 0 of 20 | 1 of 20 |
| `mma_fp8kv_fused` | -0.11 % to +0.76 % | +0.08 % | 0 of 20 | 2 of 20 |
| `cudnn_sdpa` | -1.06 % to +0.70 % | +0.13 % | 0 of 20 | 4 of 20 |
| `cudnn_epilogue` | -0.22 % to +0.39 % | +0.14 % | 0 of 20 | 5 of 20 |
| `cudnn_fp8dequant` | -0.16 % to +0.19 % | +0.04 % | 0 of 20 | 3 of 20 |

No line changes by more than 3 %, so none is flagged. The 25 kernels of `e16_attention_cu` are in the printed record's binary with the same instructions (that binary has 18 more kernels, which this build does not have), and the 3 kernels of `e16_cudnn_cu` are identical (`device-code.txt`, last two lines).

## Errors against the reference

The programs compare the output with an fp32 attention of the same (dequantised) inputs, for two heads (the first and the last). The errors of a row are equal in all runs.

| row | program | largest absolute error, over the 20 configurations | mean absolute error, largest over the configurations | configurations |
|---|---|---|---|---|
| `mma_raw` | e16-attention | 0.00106 to 0.00766 | 0.000258 | 20 |
| `mma_int8kv_fused` | e16-attention | 0.00115 to 0.0111 | 0.000355 | 20 |
| `mma_int8kv_unfused` | e16-attention | 0.00115 to 0.0111 | 0.000356 | 20 |
| `mma_fp8kv_fused` | e16-attention | 0.00115 to 0.0104 | 0.000355 | 20 |
| `mma_fp8kv_unfused` | e16-attention | 0.00115 to 0.0104 | 0.000356 | 20 |
| `mma_epilogue_fused` | e16-attention | 0.00207 to 0.00892 | 0.000762 | 20 |
| `mma_epilogue_separate` | e16-attention | 0.00317 to 0.0134 | 0.000828 | 20 |
| `simt_raw` | e16-attention | 0.000976 to 0.00752 | 0.000203 | 12 |
| `cudnn_sdpa` | e16-cudnn | 0.00105 to 0.00766 | 0.000258 | 20 |
| `cudnn_sdpa_autotune` | e16-cudnn | 0.00105 to 0.00766 | 0.000258 | 20 |
| `cudnn_epilogue` | e16-cudnn | 0.00317 to 0.0134 | 0.000828 | 20 |
| `cudnn_epilogue_autotune` | e16-cudnn | 0.00317 to 0.0134 | 0.000828 | 20 |
| `cudnn_fp8dequant` | e16-cudnn | 0.00115 to 0.0104 | 0.000356 | 20 |
| `cudnn_fp8dequant_autotune` | e16-cudnn | 0.00115 to 0.0104 | 0.000356 | 20 |

Per configuration, largest absolute error (the columns are FKL / cuDNN's own choice / after autotune()):

| D | causal | S | Attention alone (bf16) | Attention, then o * a + b (affine step) | K and V stored in FP8 (e4m3), converted to bf16 |
|---|---|---|---|---|---|
| 64 | no | 512 | 0.00184 / 0.00184 / 0.00184 | 0.00408 / 0.00496 / 0.00496 | 0.0026 / 0.0026 / 0.0026 |
| 64 | no | 1024 | 0.0018 / 0.0018 / 0.0018 | 0.00391 / 0.00412 / 0.00412 | 0.00189 / 0.00189 / 0.00189 |
| 64 | no | 2048 | 0.00114 / 0.00114 / 0.00114 | 0.00388 / 0.00464 / 0.00464 | 0.00172 / 0.00172 / 0.00172 |
| 64 | no | 4096 | 0.0011 / 0.0011 / 0.0011 | 0.00394 / 0.00468 / 0.00468 | 0.0013 / 0.00127 / 0.00127 |
| 64 | no | 8192 | 0.00107 / 0.00107 / 0.00107 | 0.00388 / 0.00434 / 0.00434 | 0.00121 / 0.00121 / 0.00121 |
| 64 | yes | 512 | 0.00542 / 0.00542 / 0.00542 | 0.00781 / 0.0119 / 0.0119 | 0.0101 / 0.0101 / 0.0101 |
| 64 | yes | 1024 | 0.00752 / 0.00752 / 0.00752 | 0.00781 / 0.0134 / 0.0134 | 0.00815 / 0.00815 / 0.00815 |
| 64 | yes | 2048 | 0.00598 / 0.00598 / 0.00598 | 0.00798 / 0.0126 / 0.0126 | 0.00767 / 0.00767 / 0.00767 |
| 64 | yes | 4096 | 0.00472 / 0.00472 / 0.00472 | 0.00791 / 0.0114 / 0.0114 | 0.00785 / 0.00785 / 0.00785 |
| 64 | yes | 8192 | 0.00453 / 0.00453 / 0.00453 | 0.00836 / 0.0121 / 0.0121 | 0.00849 / 0.00849 / 0.00849 |
| 128 | no | 512 | 0.00182 / 0.00182 / 0.00182 | 0.00375 / 0.00456 / 0.00456 | 0.00237 / 0.00237 / 0.00237 |
| 128 | no | 1024 | 0.00121 / 0.00121 / 0.00121 | 0.00258 / 0.00347 / 0.00347 | 0.00179 / 0.00179 / 0.00179 |
| 128 | no | 2048 | 0.00114 / 0.00114 / 0.00114 | 0.00222 / 0.00325 / 0.00325 | 0.00144 / 0.00144 / 0.00144 |
| 128 | no | 4096 | 0.00106 / 0.00105 / 0.00105 | 0.00215 / 0.00321 / 0.00321 | 0.00121 / 0.00121 / 0.00121 |
| 128 | no | 8192 | 0.00106 / 0.00106 / 0.00106 | 0.00207 / 0.00317 / 0.00317 | 0.00115 / 0.00115 / 0.00115 |
| 128 | yes | 512 | 0.00572 / 0.00572 / 0.00572 | 0.00781 / 0.0102 / 0.0102 | 0.00943 / 0.00943 / 0.00943 |
| 128 | yes | 1024 | 0.00529 / 0.00529 / 0.00529 | 0.00821 / 0.0112 / 0.0112 | 0.00941 / 0.00941 / 0.00941 |
| 128 | yes | 2048 | 0.00687 / 0.00687 / 0.00687 | 0.00892 / 0.0119 / 0.0119 | 0.00751 / 0.00751 / 0.00751 |
| 128 | yes | 4096 | 0.00518 / 0.00518 / 0.00518 | 0.0081 / 0.0101 / 0.0101 | 0.0088 / 0.0088 / 0.0088 |
| 128 | yes | 8192 | 0.00766 / 0.00766 / 0.00766 | 0.00782 / 0.0118 / 0.0118 | 0.0104 / 0.0104 / 0.0104 |

## Statements that a user writes with cuDNN

| | attention alone | with the affine step | with K and V in FP8 |
|---|---|---|---|
| cuDNN's own choice | 20 | 32 | 36 |
| with autotune() | 21 | 34 | 37 |

Another way to count, which takes the line with the buffers that are handed to autotune() as a statement of its own, gives 22, 35 and 38 with autotune().

## How it was measured

- **Order:** three timed rounds of both programs, the second in the opposite order, and the order of the rows changes with the round. Then one run of each program under nsys for the kernel-only times.
- **All 8 runs** ended with exit code 0 and all rows: 152 for FKL, 120 for cuDNN. No row is incomplete, there is no NaN, and the monitor saw no foreign program.
- **Tuning is not timed:** the graphs are built and tuned once per configuration, before the measurements.
- **Kernel-only times of the rows `*_autotune`** come from the nsys run, where autotune() ran again. For the attention it kept the same plan as in the timed runs. For the affine step it can be another one of the 14; `analysis/notes.txt` lists these cases.
- **Spread and clock:** the largest spread over the rounds is 3.5 %, in an FKL row. In 32 of the 272 rows the clock was more than 5 % below the median of the window (2,655 MHz) in at least one run. All 32 are FKL rows; the power limit of the card is 450 W, and FKL's rows drew 434 to 440 W in the median of a run and up to 465 W. `analysis/row-clock.csv` has clock, power and temperature of every row.

## Files

| | |
|---|---|
| `window/` | the script, its console, and per run the CSV file, the output, the load and the processes; `gpu_clocks.csv` every 100 ms |
| `analysis/` | `rows.csv` (one line per row and configuration), `old-new.csv`, `notes.txt`, `row-clock.*` |
| `plans-kept.csv` | cuDNN's plans |
| `scripts-used/` | the scripts of the analysis; they also use `e16_compose_clock.py` and `e16_compose_tables.py` of `../e16-compose/scripts-used` |
| `mock/` | the tests of the window script with stubs (27 of 27 passed) |
| `guard-only.txt` | the check before the start |
| `left-out.txt` | the files that are not here (the nsys reports and the caches), with size and SHA-256 |
