| restart | start | row | configuration | against the other four starts |
|---|---|---|---|--:|
| 23:30:22 | call/run1 | `migraphx_int8kv` | D 128, causal, S 2048 | +0.27 % |
| 23:30:22 | call/run1 | `migraphx_int8kv_inputfusion` | D 128, causal, S 2048 | +1.84 % |
| 23:30:22 | call/run1 | `migraphx_kvcache_int8kv` | D 128, causal, S 2048 | +0.32 % |
| 23:30:22 | call/run1 | `migraphx_kvcache_int8kv_tuned` | D 128, causal, S 2048 | +0.28 % |
| 00:30:23 | call/run2 | `migraphx_int8kv` | D 64, no mask, S 2048 | +0.41 % |
| 00:30:23 | call/run2 | `migraphx_epilogue_tuned` | D 64, no mask, S 2048 | +0.68 % |
| 00:30:23 | call/run2 | `migraphx_epilogue` | D 64, no mask, S 2048 | +0.49 % |
| 00:30:23 | call/run2 | `migraphx_fp8` | D 64, no mask, S 2048 | +0.47 % |
| 01:30:25 | gpu/run2 | `ck_fmha_fp8` | D 128, causal, S 2048 | +0.06 % |
| 01:30:25 | gpu/run2 | `flash_attn_fp16` | D 128, causal, S 2048 | +0.03 % |
| 01:30:25 | gpu/run2 | `ck_fmha_fp16_alt` | D 128, causal, S 2048 | -0.01 % |
| 01:30:25 | gpu/run2 | `ck_fmha_fp16` | D 128, causal, S 2048 | +0.25 % |
| 01:30:25 | gpu/run2 | `flash_attn` | D 128, causal, S 2048 | +0.35 % |
| 02:30:26 | gpu/run3 | `flash_attn_fp16` | D 64, causal, S 1024 | +0.12 % |
| 02:30:26 | gpu/run3 | `ck_fmha_fp8` | D 64, causal, S 1024 | +0.24 % |
| 02:30:26 | gpu/run3 | `ck_epilogue` | D 64, causal, S 1024 | +0.28 % |
| 02:30:26 | gpu/run3 | `ck_int8dequant` | D 64, causal, S 1024 | +0.17 % |
| 02:30:26 | gpu/run3 | `ck_fp8dequant` | D 64, causal, S 1024 | -0.10 % |
| 03:30:27 | call/run4 | `migraphx_fp16_tuned` | D 128, no mask, S 2048 | +0.47 % |
| 03:30:27 | call/run4 | `migraphx_fp16` | D 128, no mask, S 2048 | +0.61 % |
| 03:30:27 | call/run4 | `migraphx_tuned` | D 128, no mask, S 2048 | +0.12 % |
| 03:30:27 | call/run4 | `migraphx` | D 128, no mask, S 2048 | +0.62 % |
| 04:30:29 | call/run5 | `triton_fp8` | D 64, causal, S 1024 | +0.11 % |
| 04:30:29 | call/run5 | `aiter_triton_fp8` | D 64, causal, S 1024 | +0.08 % |
| 04:30:29 | call/run5 | `migraphx` | D 64, causal, S 1024 | -0.01 % |
| 04:30:29 | call/run5 | `migraphx_kvcache` | D 64, causal, S 1024 | +0.01 % |
| 05:30:30 | gpu/run5 | `mma_int8kv_separate` | D 128, no mask, S 2048 | -0.26 % |
| 05:30:30 | gpu/run5 | `mma_fp8kv_fused` | D 128, no mask, S 2048 | -1.77 % |
| 05:30:30 | gpu/run5 | `mma_fp8kv_separate` | D 128, no mask, S 2048 | +0.03 % |

29 rows, -1.77 to +1.84 %, 27 of them by less than 0.7 %.
All 8530 timed rows: median 0.10 %, 99 % of them below 0.71 %, largest 2.01 %; 25 by more than 1.5 %, 2 of these among the 29.
