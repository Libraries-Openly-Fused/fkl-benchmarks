| row | kernels per call | registers | whole call, ms | GPU time, ms | whole call / FKL's | GPU time / FKL's | code lines | own GPU code |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| **attention only** | | | | | | | | |
| `mma_raw` | 1 | 176 | 0.838 | 0.829 | 1.00 | 1.00 | 5 | no |
| `ck_fmha` | 1 | 168 | 0.975 | 0.967 | 1.16 | 1.17 | 32 | no |
| `ck_fmha_alt` | 1 | 232 | 0.908 | 0.899 | 1.08 | 1.08 | 40 | no |
| `flash_attn` | 1 | 168 | 1.017 | 1.008 | 1.21 | 1.22 |  |  |
| `flash` | 1 | 248 | 1.403 | 1.394 | 1.68 | 1.68 |  |  |
| `triton` | 1 | 208 | 1.041 | 1.031 | 1.24 | 1.24 |  |  |
| `aiter_triton` | 1 | 224 | 1.364 | 1.355 | 1.63 | 1.63 |  |  |
| `migraphx` | 1 | 160 | 1.089 | 1.078 | 1.30 | 1.30 | 24 | no |
| `migraphx_tuned` | 1 | 248 | 0.931 | 0.920 | 1.11 | 1.11 | 25 | no |
| **with the affine step** | | | | | | | | |
| `mma_epilogue_fused` | 1 | 176 | 0.843 | 0.834 | 1.00 | 1.00 | 5 | no |
| `mma_epilogue_separate` | 2 | 176, 8 | 1.088 | 1.078 | 1.29 | 1.29 | 10 | yes |
| `ck_epilogue` | 2 | 232, 32 | 1.090 | 1.079 | 1.29 | 1.29 | 53 | yes |
| `migraphx_epilogue` | 1 | 160 | 1.092 | 1.081 | 1.30 | 1.30 | 30 | no |
| `migraphx_epilogue_tuned` | 1 | 248 | 0.934 | 0.923 | 1.11 | 1.11 | 31 | no |
| **K and V in fp8** | | | | | | | | |
| `mma_fp8kv_fused` | 1 | 192 | 0.865 | 0.856 | 1.00 | 1.00 | 5 | no |
| `mma_fp8kv_separate` | 3 | 16, 16, 176 | 1.134 | 1.122 | 1.31 | 1.31 | 8 | no |
| `ck_fp8dequant` | 2 | 56, 232 | 1.197 | 1.185 | 1.38 | 1.38 | 64 | yes |
| `migraphx_fp8kv` | 3 | 16, 16, 160 | 1.652 | 1.638 | 1.91 | 1.91 | 34 | no |
| `migraphx_fp8kv_tuned` | 3 | 16, 16, 248 | 1.497 | 1.486 | 1.73 | 1.74 | 35 | no |
| `migraphx_fp8kv_inputfusion` | 1 | 176 | 3.399 | 3.390 | 3.93 | 3.96 | 34 | no |
| **K and V in int8** | | | | | | | | |
| `mma_int8kv_fused` | 1 | 192 | 0.874 | 0.866 | 1.00 | 1.00 | 5 | no |
| `mma_int8kv_separate` | 3 | 16, 16, 176 | 1.135 | 1.123 | 1.30 | 1.30 | 8 | no |
| `ck_int8dequant` | 2 | 56, 232 | 1.197 | 1.186 | 1.37 | 1.37 | 62 | yes |
| `migraphx_int8kv` | 3 | 32, 32, 160 | 1.363 | 1.347 | 1.56 | 1.56 | 34 | no |
| `migraphx_int8kv_tuned` | 3 | 32, 32, 248 | 1.205 | 1.190 | 1.38 | 1.37 | 35 | no |
| `migraphx_int8kv_inputfusion` | 1 | 168 | 1.597 | 1.587 | 1.83 | 1.83 | 34 | no |
