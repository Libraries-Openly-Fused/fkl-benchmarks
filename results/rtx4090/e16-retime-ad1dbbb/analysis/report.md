# ATTN-OFFICIAL: E16 (attention) at main after the merge of FKL #448, RTX 4090, 2026-12-15

Data only; no cause is named for any change.

- **A** = fkl-benchmarks main 1eba1bd, FKL 94fd215: `scratch/attn-official/build-A/bin/e16_attention_cu`, sha256 7a5ee759..., commit strings 1eba1bd + 94fd215, no -dirty.
- **B** = fkl-benchmarks main c255433 (the merge of #107), FKL ad1dbbb (Oscar's merge of #448 into LTS-C++17): `scratch/attn-official/build-B/bin/e16_attention_cu`, sha256 089338f3..., commit strings c255433 + ad1dbbb, no -dirty.
- **old** = side B of RT-2 (`results/rtx4090/e16-retime-304492a/B/e16-summary`, FKL 304492a), the data behind the paper's printed E16 numbers.
- **The window:** 2026-12-15T19:59:13+01:00 to 2026-12-15T20:40:40+01:00, window.sh sha256 51812afd..., manifest 89c70273.... 12 of 12 runs exit 0, RT-2's order, 0 monitor lines in all 12, no STOPPED line.
- **The protocol is RT-2's** (ATTN-PRETIME's window.sh with only the sides and the folder changed): rounds 0, 1, 2 with the rotation; FKL A, FKL B, Python A, Python B; round 1 reversed; the same Python script on both sides; the same 10 input files.
- **How to read the numbers:** a time is the median of the three rounds' medians; spread = (max - min) / median of the rounds. "Exceeds" = the change is larger than the larger spread of the two sides. "Apart" = the two min-max ranges do not overlap. Every E16 row is GPU-bound (as in RT-2), so the flag is a change above 3 %; there is no host-bound row.
- **Precision:** bf16 = mma_raw, simt_raw, mma_epilogue_fused/separate and the Python rows flash, cudnn, efficient, math, flash_attn, triton, epilogue_flash; fp8 = mma_fp8kv_fused/unfused; int8 = mma_int8kv_fused/unfused, dequant_flash, dequant_compiled_flash. The int8 rows are counted in every table and are in `analysis-out/analysis/retime-numbers.csv`; they are not listed row by row.

## 1. B against old (the printed record)

**FKL, 152 rows:** 11 flags (10 in the 112 bf16 and fp8 rows, 1 in the 40 int8 rows). **Python baselines, 176 timed rows:** 0 flags (0 in the 136 bf16 rows, 0 in the 40 int8 rows).

FKL, by variant and D (negative: B is faster):

| variant | D | rows | change, % | median, % | faster / slower | exceed the larger spread | ranges apart | flags (> 3 %) |
|---|---|---|---|---|---|---|---|---|
| mma_epilogue_fused | 64 | 10 | -0.93 to +1.45 | -0.75 | 9 / 1 | 7 | 7 | 0 |
| mma_epilogue_fused | 128 | 10 | -1.15 to +0.20 | -0.11 | 9 / 1 | 0 | 0 | 0 |
| mma_epilogue_separate | 64 | 10 | -1.49 to +0.85 | -0.66 | 9 / 1 | 8 | 8 | 0 |
| mma_epilogue_separate | 128 | 10 | -0.77 to -0.15 | -0.34 | 10 / 0 | 1 | 1 | 0 |
| mma_fp8kv_fused | 64 | 10 | -6.40 to +0.28 | -2.63 | 9 / 1 | 10 | 10 | 5 |
| mma_fp8kv_fused | 128 | 10 | -4.95 to -0.94 | -2.91 | 10 / 0 | 7 | 8 | 5 |
| mma_fp8kv_unfused | 64 | 10 | -0.73 to +0.67 | -0.58 | 9 / 1 | 9 | 10 | 0 |
| mma_fp8kv_unfused | 128 | 10 | -0.56 to +0.22 | -0.10 | 7 / 3 | 2 | 4 | 0 |
| mma_raw | 64 | 10 | -1.50 to +1.37 | -0.65 | 9 / 1 | 6 | 6 | 0 |
| mma_raw | 128 | 10 | -0.60 to +0.44 | -0.11 | 7 / 3 | 0 | 0 | 0 |
| simt_raw | 64 | 6 | -1.63 to -1.03 | -1.35 | 6 / 0 | 6 | 6 | 0 |
| simt_raw | 128 | 6 | -0.88 to +0.07 | -0.51 | 5 / 1 | 4 | 4 | 0 |
| **bf16 and fp8** | | 112 | -6.40 to +1.45 | -0.55 | 99 / 13 | 60 | 64 | 10 |
| int8 (data only: mma_int8kv_fused, mma_int8kv_unfused) | | 40 | -1.34 to +3.60 | -0.47 | 29 / 11 | 24 | 28 | 1 |
| **all** | | 152 | -6.40 to +3.60 | -0.53 | 128 / 24 | 84 | 92 | 11 |

The flagged FKL rows:

| configuration | variant | precision | old, ms (spread) | B, ms (spread) | change | exceeds | ranges | SM clock old / B, MHz |
|---|---|---|---|---|---|---|---|---|
| D=64 S=2048 BH=128 non-causal | mma_fp8kv_fused | fp8 | 1.1218 (0.09 %) | 1.0741 (0.05 %) | -4.25 % | yes | apart | 2655 / 2655 |
| D=64 S=4096 BH=64 non-causal | mma_fp8kv_fused | fp8 | 2.2143 (0.06 %) | 2.0941 (0.25 %) | -5.43 % | yes | apart | 2655 / 2655 |
| D=64 S=8192 BH=32 non-causal | mma_fp8kv_fused | fp8 | 4.4127 (0.07 %) | 4.1304 (0.05 %) | -6.40 % | yes | apart | 2655 / 2655 |
| D=64 S=4096 BH=64 causal | mma_fp8kv_fused | fp8 | 1.2530 (0.32 %) | 1.2114 (0.05 %) | -3.32 % | yes | apart | 2655 / 2655 |
| D=64 S=8192 BH=32 causal | mma_fp8kv_fused | fp8 | 2.4346 (0.26 %) | 2.3106 (0.06 %) | -5.09 % | yes | apart | 2655 / 2655 |
| D=128 S=4096 BH=64 non-causal | mma_fp8kv_fused | fp8 | 4.6512 (0.19 %) | 4.4746 (0.16 %) | -3.80 % | yes | apart | 2655 / 2655 |
| D=128 S=8192 BH=32 non-causal | mma_fp8kv_fused | fp8 | 9.2057 (0.09 %) | 8.8108 (0.15 %) | -4.29 % | yes | apart | 2655 / 2640 |
| D=128 S=8192 BH=32 non-causal | mma_int8kv_fused | int8 | 9.0572 (0.10 %) | 9.3829 (0.07 %) | +3.60 % | yes | apart | 2655 / 2655 |
| D=128 S=2048 BH=128 causal | mma_fp8kv_fused | fp8 | 1.2936 (0.46 %) | 1.2542 (0.45 %) | -3.04 % | yes | apart | 2595 / 2580 |
| D=128 S=4096 BH=64 causal | mma_fp8kv_fused | fp8 | 2.4409 (0.45 %) | 2.3562 (1.04 %) | -3.47 % | yes | apart | 2640 / 2610 |
| D=128 S=8192 BH=32 causal | mma_fp8kv_fused | fp8 | 4.7452 (0.10 %) | 4.5105 (0.04 %) | -4.95 % | yes | apart | 2655 / 2610 |

Python baselines, by variant:

| variant | rows | change, % | median, % | faster / slower | exceed the larger spread | ranges apart | flags (> 3 %) |
|---|---|---|---|---|---|---|---|
| cudnn | 20 | -0.27 to +0.08 | -0.07 | 17 / 3 | 4 | 7 | 0 |
| efficient | 20 | -1.90 to +0.07 | -0.09 | 17 / 3 | 8 | 9 | 0 |
| epilogue_flash | 20 | -0.63 to +0.62 | -0.08 | 11 / 9 | 2 | 5 | 0 |
| flash | 20 | -0.82 to +0.26 | -0.13 | 15 / 5 | 2 | 2 | 0 |
| flash_attn | 20 | -0.41 to +0.07 | -0.06 | 18 / 2 | 2 | 6 | 0 |
| math | 16 | -0.09 to +0.66 | -0.04 | 15 / 1 | 2 | 7 | 0 |
| triton | 20 | -0.75 to +0.58 | -0.10 | 13 / 7 | 5 | 7 | 0 |
| **bf16** | 136 | -1.90 to +0.66 | -0.07 | 106 / 30 | 25 | 43 | 0 |
| int8 (data only: dequant_compiled_flash, dequant_flash) | 40 | -2.27 to +0.58 | -0.09 | 30 / 9 | 4 | 7 | 0 |
| **all** | 176 | -2.27 to +0.66 | -0.07 | 136 / 39 | 29 | 50 | 0 |

The flagged Python rows:

No row is flagged.

## 2. A against old (the control)

**FKL, 152 rows:** 0 flags (0 in the 112 bf16 and fp8 rows, 0 in the 40 int8 rows). **Python baselines, 176 timed rows:** 0 flags (0 in the 136 bf16 rows, 0 in the 40 int8 rows).

The timed code of A is RT-2's B's: SASS kernels: A 43, B 43; pairs 43 (renamed 9); identical 43, different 0, only in A 0, only in B 0; host TOTAL: functions A 346, B 346; pairs 346; identical 332, different 14; only in A 0, only in B 0; name collisions A 3, B 3 (13 of the 14 differ only by the build path's length; the other one is writeSystemInfoHeader, outside the timed intervals); all 76 timed host intervals are identical (`check/host-old-vs-A-intervals.csv`).

FKL, by variant and D (negative: A is faster):

| variant | D | rows | change, % | median, % | faster / slower | exceed the larger spread | ranges apart | flags (> 3 %) |
|---|---|---|---|---|---|---|---|---|
| mma_epilogue_fused | 64 | 10 | -0.55 to +0.36 | -0.04 | 7 / 3 | 2 | 1 | 0 |
| mma_epilogue_fused | 128 | 10 | -1.10 to -0.01 | -0.28 | 10 / 0 | 1 | 2 | 0 |
| mma_epilogue_separate | 64 | 10 | -1.49 to +0.10 | -0.11 | 9 / 1 | 1 | 2 | 0 |
| mma_epilogue_separate | 128 | 10 | -0.87 to +0.17 | -0.20 | 8 / 2 | 1 | 2 | 0 |
| mma_fp8kv_fused | 64 | 10 | -0.40 to +0.19 | +0.01 | 4 / 6 | 2 | 3 | 0 |
| mma_fp8kv_fused | 128 | 10 | -0.54 to +0.12 | -0.08 | 6 / 4 | 3 | 3 | 0 |
| mma_fp8kv_unfused | 64 | 10 | -0.26 to +0.13 | -0.07 | 9 / 1 | 2 | 3 | 0 |
| mma_fp8kv_unfused | 128 | 10 | -0.53 to +0.12 | -0.08 | 8 / 2 | 2 | 2 | 0 |
| mma_raw | 64 | 10 | -0.30 to +0.08 | -0.04 | 7 / 3 | 0 | 0 | 0 |
| mma_raw | 128 | 10 | -0.51 to +0.50 | -0.10 | 7 / 3 | 0 | 0 | 0 |
| simt_raw | 64 | 6 | -0.62 to +0.25 | -0.27 | 5 / 1 | 3 | 3 | 0 |
| simt_raw | 128 | 6 | -0.30 to +0.24 | -0.08 | 5 / 1 | 2 | 2 | 0 |
| **bf16 and fp8** | | 112 | -1.49 to +0.50 | -0.08 | 85 / 27 | 19 | 23 | 0 |
| int8 (data only: mma_int8kv_fused, mma_int8kv_unfused) | | 40 | -0.77 to +0.08 | -0.11 | 30 / 10 | 4 | 7 | 0 |
| **all** | | 152 | -1.49 to +0.50 | -0.09 | 115 / 37 | 23 | 30 | 0 |

The flagged FKL rows:

No row is flagged.

Python baselines, by variant:

| variant | rows | change, % | median, % | faster / slower | exceed the larger spread | ranges apart | flags (> 3 %) |
|---|---|---|---|---|---|---|---|
| cudnn | 20 | -0.28 to +0.04 | -0.05 | 17 / 3 | 4 | 3 | 0 |
| efficient | 20 | -1.60 to +0.06 | -0.09 | 17 / 3 | 8 | 9 | 0 |
| epilogue_flash | 20 | -0.61 to +0.57 | -0.12 | 15 / 5 | 3 | 6 | 0 |
| flash | 20 | -0.96 to +0.19 | -0.16 | 16 / 4 | 3 | 2 | 0 |
| flash_attn | 20 | -0.39 to +0.14 | -0.08 | 14 / 6 | 4 | 5 | 0 |
| math | 16 | -0.14 to +0.65 | -0.05 | 15 / 1 | 5 | 11 | 0 |
| triton | 20 | -0.71 to +0.11 | -0.09 | 14 / 6 | 6 | 9 | 0 |
| **bf16** | 136 | -1.60 to +0.65 | -0.07 | 108 / 28 | 33 | 45 | 0 |
| int8 (data only: dequant_compiled_flash, dequant_flash) | 40 | -2.17 to +0.37 | -0.06 | 28 / 12 | 2 | 5 | 0 |
| **all** | 176 | -2.17 to +0.65 | -0.07 | 136 / 40 | 35 | 50 | 0 |

The flagged Python rows:

No row is flagged.

## 3. B against A

**FKL, 152 rows:** 10 flags (9 in the 112 bf16 and fp8 rows, 1 in the 40 int8 rows). **Python baselines, 176 timed rows:** 0 flags (0 in the 136 bf16 rows, 0 in the 40 int8 rows).

FKL, by variant and D (negative: B is faster):

| variant | D | rows | change, % | median, % | faster / slower | exceed the larger spread | ranges apart | flags (> 3 %) |
|---|---|---|---|---|---|---|---|---|
| mma_epilogue_fused | 64 | 10 | -1.06 to +1.74 | -0.80 | 9 / 1 | 7 | 7 | 0 |
| mma_epilogue_fused | 128 | 10 | -0.56 to +1.10 | -0.00 | 5 / 5 | 0 | 0 | 0 |
| mma_epilogue_separate | 64 | 10 | -0.86 to +0.90 | -0.61 | 7 / 3 | 8 | 8 | 0 |
| mma_epilogue_separate | 128 | 10 | -0.47 to +0.37 | -0.13 | 6 / 4 | 0 | 0 | 0 |
| mma_fp8kv_fused | 64 | 10 | -6.57 to +0.19 | -2.68 | 9 / 1 | 10 | 10 | 5 |
| mma_fp8kv_fused | 128 | 10 | -4.85 to -0.66 | -2.66 | 10 / 0 | 8 | 8 | 4 |
| mma_fp8kv_unfused | 64 | 10 | -0.74 to +0.71 | -0.52 | 8 / 2 | 8 | 8 | 0 |
| mma_fp8kv_unfused | 128 | 10 | -0.22 to +0.52 | -0.04 | 6 / 4 | 1 | 3 | 0 |
| mma_raw | 64 | 10 | -1.43 to +1.68 | -0.65 | 9 / 1 | 5 | 6 | 0 |
| mma_raw | 128 | 10 | -0.55 to +0.48 | -0.05 | 6 / 4 | 0 | 0 | 0 |
| simt_raw | 64 | 6 | -1.27 to -0.79 | -1.10 | 6 / 0 | 6 | 6 | 0 |
| simt_raw | 128 | 6 | -0.78 to +0.37 | -0.62 | 5 / 1 | 4 | 4 | 0 |
| **bf16 and fp8** | | 112 | -6.57 to +1.74 | -0.46 | 86 / 26 | 57 | 60 | 9 |
| int8 (data only: mma_int8kv_fused, mma_int8kv_unfused) | | 40 | -1.03 to +3.62 | -0.33 | 25 / 15 | 26 | 27 | 1 |
| **all** | | 152 | -6.57 to +3.62 | -0.38 | 111 / 41 | 83 | 87 | 10 |

The flagged FKL rows:

| configuration | variant | precision | A, ms (spread) | B, ms (spread) | change | exceeds | ranges | SM clock A / B, MHz |
|---|---|---|---|---|---|---|---|---|
| D=64 S=2048 BH=128 non-causal | mma_fp8kv_fused | fp8 | 1.1173 (0.24 %) | 1.0741 (0.05 %) | -3.87 % | yes | apart | 2670 / 2655 |
| D=64 S=4096 BH=64 non-causal | mma_fp8kv_fused | fp8 | 2.2158 (0.16 %) | 2.0941 (0.25 %) | -5.49 % | yes | apart | 2655 / 2655 |
| D=64 S=8192 BH=32 non-causal | mma_fp8kv_fused | fp8 | 4.4210 (0.14 %) | 4.1304 (0.05 %) | -6.57 % | yes | apart | 2655 / 2655 |
| D=64 S=4096 BH=64 causal | mma_fp8kv_fused | fp8 | 1.2540 (0.08 %) | 1.2114 (0.05 %) | -3.40 % | yes | apart | 2655 / 2655 |
| D=64 S=8192 BH=32 causal | mma_fp8kv_fused | fp8 | 2.4343 (0.08 %) | 2.3106 (0.06 %) | -5.08 % | yes | apart | 2655 / 2655 |
| D=128 S=4096 BH=64 non-causal | mma_fp8kv_fused | fp8 | 4.6555 (0.21 %) | 4.4746 (0.16 %) | -3.88 % | yes | apart | 2655 / 2655 |
| D=128 S=8192 BH=32 non-causal | mma_fp8kv_fused | fp8 | 9.1941 (0.09 %) | 8.8108 (0.15 %) | -4.17 % | yes | apart | 2655 / 2640 |
| D=128 S=8192 BH=32 non-causal | mma_int8kv_fused | int8 | 9.0552 (0.03 %) | 9.3829 (0.07 %) | +3.62 % | yes | apart | 2655 / 2655 |
| D=128 S=4096 BH=64 causal | mma_fp8kv_fused | fp8 | 2.4425 (0.20 %) | 2.3562 (1.04 %) | -3.53 % | yes | apart | 2640 / 2610 |
| D=128 S=8192 BH=32 causal | mma_fp8kv_fused | fp8 | 4.7403 (0.04 %) | 4.5105 (0.04 %) | -4.85 % | yes | apart | 2655 / 2610 |

Python baselines, by variant:

| variant | rows | change, % | median, % | faster / slower | exceed the larger spread | ranges apart | flags (> 3 %) |
|---|---|---|---|---|---|---|---|
| cudnn | 20 | -0.15 to +0.12 | -0.00 | 10 / 9 | 2 | 2 | 0 |
| efficient | 20 | -0.56 to +0.09 | -0.01 | 12 / 8 | 0 | 2 | 0 |
| epilogue_flash | 20 | -0.27 to +0.66 | +0.05 | 8 / 12 | 0 | 0 | 0 |
| flash | 20 | -0.09 to +0.44 | +0.02 | 7 / 13 | 1 | 1 | 0 |
| flash_attn | 20 | -0.19 to +0.09 | +0.01 | 9 / 11 | 0 | 0 | 0 |
| math | 16 | -0.01 to +0.06 | +0.01 | 2 / 14 | 0 | 2 | 0 |
| triton | 20 | -0.13 to +0.69 | -0.01 | 12 / 8 | 2 | 2 | 0 |
| **bf16** | 136 | -0.56 to +0.69 | +0.01 | 60 / 75 | 5 | 9 | 0 |
| int8 (data only: dequant_compiled_flash, dequant_flash) | 40 | -0.33 to +0.44 | -0.01 | 21 / 19 | 0 | 2 | 0 |
| **all** | 176 | -0.56 to +0.69 | +0.00 | 81 / 94 | 5 | 11 | 0 |

The flagged Python rows:

No row is flagged.

## 4. The printed numbers, recomputed (official_numbers.py = ATTN-PRETIME's pretime_numbers.py with the labels changed)

The best library is the summary's: the best of {flash, cudnn, efficient, flash_attn, triton} at the same configuration. All values are the medians of the three rounds' medians, from each side's e16-summary.

### 4.1 FKL bf16 (mma_raw) against the best library, 20 points

| | old | A | B |
|---|---|---|---|
| fraction over all 20 points (text numbers) | 0.939 to 1.037 | 0.935 to 1.038 | 0.935 to 1.045 |
| points above the best library (median) | 5 of 20 | 5 of 20 | 6 of 20 |

The points above 1:

- old: D=64 non-causal S=4096 (1.004); D=64 non-causal S=8192 (1.014); D=64 causal S=2048 (1.026); D=64 causal S=4096 (1.032); D=64 causal S=8192 (1.037)
- A: D=64 non-causal S=4096 (1.005); D=64 non-causal S=8192 (1.014); D=64 causal S=2048 (1.023); D=64 causal S=4096 (1.032); D=64 causal S=8192 (1.038)
- B: D=64 non-causal S=4096 (1.011); D=64 non-causal S=8192 (1.020); D=64 causal S=1024 (1.009); D=64 causal S=2048 (1.037); D=64 causal S=4096 (1.039); D=64 causal S=8192 (1.045)

#### FKL bf16 (mma_raw) / best baseline, TFLOP/s ratio, 20 points (median [min-max] of the three rounds)

| D | | S | old (best) | A (best) | B (best) | B - A |
|---|---|---|---|---|---|---|
| 64 | non-causal | 512 | 0.9664 [0.9570-0.9733] (triton) | 0.9669 [0.9500-0.9691] (triton) | 0.9674 [0.9491-0.9730] (triton) | +0.0005 |
| 64 | non-causal | 1024 | 0.9665 [0.9605-0.9721] (triton) | 0.9671 [0.9666-0.9676] (triton) | 0.9723 [0.9666-0.9766] (triton) | +0.0052 |
| 64 | non-causal | 2048 | 0.9910 [0.9892-0.9914] (triton) | 0.9897 [0.9895-0.9916] (triton) | 0.9964 [0.9953-0.9975] (triton) | +0.0067 |
| 64 | non-causal | 4096 | 1.0045 [1.0041-1.0046] (triton) | 1.0050 [1.0050-1.0063] (triton) | 1.0108 [1.0107-1.0120] (triton) | +0.0058 |
| 64 | non-causal | 8192 | 1.0139 [1.0139-1.0145] (triton) | 1.0140 [1.0124-1.0141] (triton) | 1.0203 [1.0197-1.0203] (triton) | +0.0063 |
| 64 | causal | 512 | 0.9986 [0.9979-1.0133] (triton) | 0.9979 [0.9961-1.0091] (triton) | 0.9954 [0.9740-1.0032] (triton) | -0.0025 |
| 64 | causal | 1024 | 0.9946 [0.9814-1.0143] (triton) | 0.9972 [0.9794-1.0165] (triton) | 1.0086 [0.9825-1.0190] (triton) | +0.0114 |
| 64 | causal | 2048 | 1.0260 [1.0234-1.0373] (flash) | 1.0227 [1.0214-1.0355] (triton) | 1.0374 [1.0265-1.0403] (triton) | +0.0147 |
| 64 | causal | 4096 | 1.0321 [1.0312-1.0330] (flash_attn) | 1.0315 [1.0287-1.0332] (flash_attn) | 1.0386 [1.0382-1.0411] (flash_attn) | +0.0071 |
| 64 | causal | 8192 | 1.0374 [1.0365-1.0379] (flash_attn) | 1.0379 [1.0348-1.0398] (flash_attn) | 1.0446 [1.0423-1.0487] (flash_attn) | +0.0067 |
| 128 | non-causal | 512 | 0.9390 [0.9208-0.9484] (flash_attn) | 0.9352 [0.9207-0.9495] (flash_attn) | 0.9351 [0.9204-0.9492] (flash_attn) | -0.0001 |
| 128 | non-causal | 1024 | 0.9391 [0.9341-0.9664] (flash_attn) | 0.9440 [0.9395-0.9681] (flash_attn) | 0.9440 [0.9385-0.9670] (flash_attn) | +0.0000 |
| 128 | non-causal | 2048 | 0.9625 [0.9534-0.9768] (triton) | 0.9596 [0.9588-0.9822] (triton) | 0.9620 [0.9597-0.9815] (triton) | +0.0024 |
| 128 | non-causal | 4096 | 0.9785 [0.9678-0.9896] (triton) | 0.9720 [0.9669-0.9882] (triton) | 0.9778 [0.9768-0.9881] (triton) | +0.0058 |
| 128 | non-causal | 8192 | 0.9858 [0.9784-0.9934] (triton) | 0.9861 [0.9817-0.9915] (triton) | 0.9803 [0.9797-0.9910] (triton) | -0.0058 |
| 128 | causal | 512 | 0.9931 [0.9873-1.0023] (flash_attn) | 0.9974 [0.9935-1.0056] (flash_attn) | 0.9977 [0.9932-1.0052] (flash_attn) | +0.0003 |
| 128 | causal | 1024 | 0.9446 [0.9334-0.9524] (flash_attn) | 0.9447 [0.9379-0.9557] (flash_attn) | 0.9444 [0.9372-0.9597] (flash_attn) | -0.0003 |
| 128 | causal | 2048 | 0.9744 [0.9572-1.0020] (flash_attn) | 0.9683 [0.9594-1.0034] (flash_attn) | 0.9668 [0.9625-1.0034] (flash_attn) | -0.0015 |
| 128 | causal | 4096 | 0.9770 [0.9763-0.9781] (flash_attn) | 0.9764 [0.9732-0.9766] (flash_attn) | 0.9772 [0.9704-0.9931] (flash_attn) | +0.0008 |
| 128 | causal | 8192 | 0.9933 [0.9932-1.0049] (flash_attn) | 0.9967 [0.9904-1.0061] (flash_attn) | 0.9977 [0.9918-1.0072] (flash_attn) | +0.0010 |

| | old | A | B |
|---|---|---|---|
| range over the 20 points | 0.9390 to 1.0374 | 0.9352 to 1.0379 | 0.9351 to 1.0446 |
| points above 1 (median) | 5 of 20 | 5 of 20 | 6 of 20 |
| D=64 non-causal | 0.9664 to 1.0139 | 0.9669 to 1.0140 | 0.9674 to 1.0203 |
| D=64 causal | 0.9946 to 1.0374 | 0.9972 to 1.0379 | 0.9954 to 1.0446 |
| D=128 non-causal | 0.9390 to 0.9858 | 0.9352 to 0.9861 | 0.9351 to 0.9803 |
| D=128 causal | 0.9446 to 0.9933 | 0.9447 to 0.9974 | 0.9444 to 0.9977 |

### 4.2 The fused epilogue o*a+b at S = 512 and 8192

FKL separate / FKL fused and PyTorch composition (epilogue_flash) / FKL fused; > 1: the fused form is faster.

| D | | S | FKL separate / fused: old | A | B | B - old | PyTorch / FKL fused: old | A | B | B - old |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | non-causal | 512 | 1.1789 | 1.1745 | 1.1744 | -0.0045 | 1.1791 | 1.1744 | 1.1849 | +0.0058 |
| 64 | non-causal | 8192 | 1.0114 | 1.0111 | 1.0127 | +0.0013 | 1.0408 | 1.0387 | 1.0477 | +0.0069 |
| 64 | causal | 512 | 1.2638 | 1.2632 | 1.2569 | -0.0069 | 1.4418 | 1.4541 | 1.4271 | -0.0147 |
| 64 | causal | 8192 | 1.0222 | 1.0202 | 1.0233 | +0.0011 | 1.0728 | 1.0706 | 1.0795 | +0.0067 |
| 128 | non-causal | 512 | 1.2369 | 1.2263 | 1.2221 | -0.0148 | 1.2173 | 1.2139 | 1.2098 | -0.0075 |
| 128 | non-causal | 8192 | 1.0180 | 1.0131 | 1.0124 | -0.0056 | 1.0252 | 1.0270 | 1.0256 | +0.0004 |
| 128 | causal | 512 | 1.3966 | 1.3935 | 1.3938 | -0.0028 | 1.4201 | 1.4204 | 1.4216 | +0.0015 |
| 128 | causal | 8192 | 1.0295 | 1.0323 | 1.0266 | -0.0029 | 1.0456 | 1.0491 | 1.0505 | +0.0049 |

| range over D and causal | old | A | B |
|---|---|---|---|
| FKL separate / fused, S = 512 | 1.1789 to 1.3966 | 1.1745 to 1.3935 | 1.1744 to 1.3938 |
| FKL separate / fused, S = 8192 | 1.0114 to 1.0295 | 1.0111 to 1.0323 | 1.0124 to 1.0266 |
| FKL separate / fused, all these S | 1.0114 to 1.3966 | 1.0111 to 1.3935 | 1.0124 to 1.3938 |
| PyTorch / FKL fused, S = 512 | 1.1791 to 1.4418 | 1.1744 to 1.4541 | 1.1849 to 1.4271 |
| PyTorch / FKL fused, S = 8192 | 1.0252 to 1.0728 | 1.0270 to 1.0706 | 1.0256 to 1.0795 |
| PyTorch / FKL fused, all these S | 1.0252 to 1.4418 | 1.0270 to 1.4541 | 1.0256 to 1.4271 |

### 4.3 The fp8 e4m3 K,V prologue at S = 512 and at S = 2048 to 8192

FKL separate (dequantisation kernel, then attention) / FKL fused; > 1: the fused form is faster. There is no PyTorch fp8 composition in E16.

| D | | S | FKL separate / fused: old | A | B | B - old |
|---|---|---|---|---|---|---|
| 64 | non-causal | 512 | 1.1873 | 1.1848 | 1.1757 | -0.0116 |
| 64 | causal | 512 | 1.2761 | 1.2754 | 1.2868 | +0.0107 |
| 128 | non-causal | 512 | 1.1133 | 1.1121 | 1.1237 | +0.0104 |
| 128 | causal | 512 | 1.3907 | 1.3998 | 1.4099 | +0.0192 |

| range over D and causal | old | A | B |
|---|---|---|---|
| FKL separate / fused, S = 512 | 1.1133 to 1.3907 | 1.1121 to 1.3998 | 1.1237 to 1.4099 |

| D | | S | FKL separate / fused: old | A | B | B - old |
|---|---|---|---|---|---|---|
| 64 | non-causal | 2048 | 0.8890 | 0.8918 | 0.9232 | +0.0342 |
| 64 | non-causal | 4096 | 0.8262 | 0.8255 | 0.8683 | +0.0421 |
| 64 | non-causal | 8192 | 0.7921 | 0.7903 | 0.8407 | +0.0486 |
| 64 | causal | 2048 | 0.9378 | 0.9352 | 0.9460 | +0.0082 |
| 64 | causal | 4096 | 0.8790 | 0.8785 | 0.9028 | +0.0238 |
| 64 | causal | 8192 | 0.8311 | 0.8319 | 0.8699 | +0.0388 |
| 128 | non-causal | 2048 | 0.8676 | 0.8647 | 0.8924 | +0.0248 |
| 128 | non-causal | 4096 | 0.8087 | 0.8052 | 0.8365 | +0.0278 |
| 128 | non-causal | 8192 | 0.7792 | 0.7780 | 0.8106 | +0.0314 |
| 128 | causal | 2048 | 0.9458 | 0.9490 | 0.9735 | +0.0277 |
| 128 | causal | 4096 | 0.8695 | 0.8694 | 0.8997 | +0.0302 |
| 128 | causal | 8192 | 0.8215 | 0.8193 | 0.8593 | +0.0378 |

| range over D and causal | old | A | B |
|---|---|---|---|
| FKL separate / fused, S = 2048 | 0.8676 to 0.9458 | 0.8647 to 0.9490 | 0.8924 to 0.9735 |
| FKL separate / fused, S = 4096 | 0.8087 to 0.8790 | 0.8052 to 0.8785 | 0.8365 to 0.9028 |
| FKL separate / fused, S = 8192 | 0.7792 to 0.8311 | 0.7780 to 0.8319 | 0.8106 to 0.8699 |
| FKL separate / fused, all these S | 0.7792 to 0.9458 | 0.7780 to 0.9490 | 0.8106 to 0.9735 |

### 4.4 Every S, bf16 epilogue and fp8 prologue (paper-numbers.md; the int8 table is in that file)

#### epilogue o*a+b: separate time / fused time (> 1: fused faster), median [min-max] of the three rounds

| D | | S | old | A | B | B - A | fused ms A -> B | separate ms A -> B |
|---|---|---|---|---|---|---|---|---|
| 64 | non-causal | 512 | 1.1789 [1.1492-1.1825] * | 1.1745 [1.1617-1.1772] | 1.1744 [1.1503-1.1750] * | -0.0001 | 0.2476 -> 0.2450 (-1.06 %) | 0.2902 -> 0.2877 (-0.86 %) |
| 64 | non-causal | 1024 | 1.0926 [1.0921-1.0931] | 1.0916 [1.0905-1.0923] | 1.0926 [1.0921-1.0960] | +0.0010 | 0.4568 -> 0.4529 (-0.86 %) | 0.4983 -> 0.4949 (-0.68 %) |
| 64 | non-causal | 2048 | 1.0478 [1.0478-1.0481] | 1.0471 [1.0469-1.0473] | 1.0490 [1.0489-1.0491] | +0.0019 | 0.8738 -> 0.8668 (-0.81 %) | 0.9149 -> 0.9093 (-0.61 %) |
| 64 | non-causal | 4096 | 1.0231 [1.0222-1.0233] | 1.0225 [1.0223-1.0228] | 1.0254 [1.0251-1.0255] | +0.0029 | 1.7081 -> 1.6933 (-0.86 %) | 1.7465 -> 1.7359 (-0.61 %) |
| 64 | non-causal | 8192 | 1.0114 [1.0112-1.0114] | 1.0111 [1.0109-1.0112] | 1.0127 [1.0126-1.0128] | +0.0016 | 3.3748 -> 3.3487 (-0.77 %) | 3.4123 -> 3.3910 (-0.62 %) |
| 64 | causal | 512 | 1.2638 [1.2454-1.2678] * | 1.2632 [1.2454-1.2705] * | 1.2569 [1.2422-1.2585] * | -0.0063 | 0.1621 -> 0.1650 (+1.74 %) | 0.2047 -> 0.2066 (+0.90 %) |
| 64 | causal | 1024 | 1.1291 [1.1010-1.1292] * | 1.1132 [1.0966-1.1293] * | 1.1131 [1.0943-1.1301] * | -0.0001 | 0.2888 -> 0.2885 (-0.11 %) | 0.3198 -> 0.3198 (+0.00 %) |
| 64 | causal | 2048 | 1.0400 [1.0399-1.0686] * | 1.0409 [1.0398-1.0700] * | 1.0439 [1.0389-1.0686] * | +0.0030 | 0.5187 -> 0.5179 (-0.17 %) | 0.5399 -> 0.5406 (+0.13 %) |
| 64 | causal | 4096 | 1.0412 [1.0390-1.0431] | 1.0429 [1.0423-1.0438] | 1.0453 [1.0416-1.0474] | +0.0024 | 0.9793 -> 0.9715 (-0.80 %) | 1.0220 -> 1.0154 (-0.64 %) |
| 64 | causal | 8192 | 1.0222 [1.0192-1.0249] | 1.0202 [1.0198-1.0212] | 1.0233 [1.0215-1.0244] | +0.0031 | 1.9034 -> 1.8879 (-0.82 %) | 1.9424 -> 1.9313 (-0.57 %) |
| 128 | non-causal | 512 | 1.2369 [1.1944-1.2440] * | 1.2263 [1.1893-1.2317] * | 1.2221 [1.1899-1.2285] * | -0.0042 | 0.5003 -> 0.5002 (-0.01 %) | 0.6104 -> 0.6110 (+0.10 %) |
| 128 | non-causal | 1024 | 1.1310 [1.1256-1.1329] | 1.1365 [1.1306-1.1376] | 1.1313 [1.1310-1.1374] | -0.0052 | 0.9278 -> 0.9281 (+0.03 %) | 1.0493 -> 1.0500 (+0.07 %) |
| 128 | non-causal | 2048 | 1.0530 [1.0307-1.0599] * | 1.0586 [1.0302-1.0642] | 1.0595 [1.0304-1.0962] * | +0.0009 | 1.7975 -> 1.7874 (-0.56 %) | 1.9026 -> 1.8938 (-0.46 %) |
| 128 | non-causal | 4096 | 1.0312 [1.0263-1.0360] | 1.0320 [1.0319-1.0359] | 1.0268 [1.0236-1.0424] * | -0.0052 | 3.4893 -> 3.5275 (+1.10 %) | 3.6142 -> 3.6137 (-0.01 %) |
| 128 | non-causal | 8192 | 1.0180 [1.0133-1.0185] | 1.0131 [1.0105-1.0179] * | 1.0124 [1.0111-1.0180] * | -0.0007 | 6.8922 -> 6.8873 (-0.07 %) | 6.9850 -> 7.0109 (+0.37 %) |
| 128 | causal | 512 | 1.3966 [1.3894-1.3987] * | 1.3935 [1.3890-1.3963] * | 1.3938 [1.3889-1.4004] * | +0.0003 | 0.3215 -> 0.3214 (-0.02 %) | 0.4480 -> 0.4480 (+0.00 %) |
| 128 | causal | 1024 | 1.2047 [1.1728-1.2064] * | 1.2064 [1.1792-1.2074] * | 1.2063 [1.1799-1.2070] * | -0.0001 | 0.5426 -> 0.5426 (+0.00 %) | 0.6541 -> 0.6517 (-0.38 %) |
| 128 | causal | 2048 | 1.1187 [1.0817-1.1271] * | 1.1207 [1.0817-1.1221] * | 1.1163 [1.0782-1.1196] | -0.0044 | 0.9926 -> 0.9941 (+0.16 %) | 1.1124 -> 1.1087 (-0.33 %) |
| 128 | causal | 4096 | 1.0552 [1.0320-1.0675] | 1.0625 [1.0339-1.0673] * | 1.0492 [1.0340-1.0640] * | -0.0133 | 1.8889 -> 1.9039 (+0.79 %) | 2.0069 -> 1.9975 (-0.46 %) |
| 128 | causal | 8192 | 1.0295 [1.0253-1.0398] * | 1.0323 [1.0238-1.0326] | 1.0266 [1.0253-1.0312] * | -0.0057 | 3.6478 -> 3.6425 (-0.14 %) | 3.7652 -> 3.7561 (-0.24 %) |

(*: the summary marks the pair DIFFERENT CLOCKS, the SM clocks of its two members differ by more than 2 % in a round.)

| first S at which the fused form is slower (median ratio < 1) | old | A | B |
|---|---|---|---|
| D=64 non-causal | none up to 8192 | none up to 8192 | none up to 8192 |
| D=64 causal | none up to 8192 | none up to 8192 | none up to 8192 |
| D=128 non-causal | none up to 8192 | none up to 8192 | none up to 8192 |
| D=128 causal | none up to 8192 | none up to 8192 | none up to 8192 |

#### fp8 e4m3 K,V prologue: separate time / fused time (> 1: fused faster), median [min-max] of the three rounds

| D | | S | old | A | B | B - A | fused ms A -> B | separate ms A -> B |
|---|---|---|---|---|---|---|---|---|
| 64 | non-causal | 512 | 1.1873 [1.1869-1.1875] | 1.1848 [1.1847-1.1849] | 1.1757 [1.1755-1.1765] | -0.0091 | 0.3134 -> 0.3140 (+0.19 %) | 0.3713 -> 0.3691 (-0.59 %) |
| 64 | non-causal | 1024 | 1.0029 [1.0027-1.0032] | 1.0016 [1.0015-1.0021] | 1.0176 [1.0175-1.0179] | +0.0160 | 0.5786 -> 0.5673 (-1.95 %) | 0.5795 -> 0.5772 (-0.40 %) |
| 64 | non-causal | 2048 | 0.8890 [0.8890-0.8890] | 0.8918 [0.8914-0.8919] | 0.9232 [0.9230-0.9236] | +0.0314 | 1.1173 -> 1.0741 (-3.87 %) | 0.9964 -> 0.9919 (-0.45 %) |
| 64 | non-causal | 4096 | 0.8262 [0.8260-0.8268] | 0.8255 [0.8255-0.8257] | 0.8683 [0.8678-0.8685] | +0.0428 | 2.2158 -> 2.0941 (-5.49 %) | 1.8291 -> 1.8182 (-0.60 %) |
| 64 | non-causal | 8192 | 0.7921 [0.7915-0.7923] | 0.7903 [0.7902-0.7905] | 0.8407 [0.8406-0.8411] | +0.0504 | 4.4210 -> 4.1304 (-6.57 %) | 3.4937 -> 3.4727 (-0.60 %) |
| 64 | causal | 512 | 1.2761 [1.2755-1.2762] | 1.2754 [1.2745-1.2763] | 1.2868 [1.2861-1.2870] | +0.0114 | 0.2203 -> 0.2200 (-0.13 %) | 0.2811 -> 0.2831 (+0.70 %) |
| 64 | causal | 1024 | 1.0876 [1.0874-1.0884] | 1.0865 [1.0861-1.0868] | 1.0876 [1.0869-1.0885] | +0.0011 | 0.3630 -> 0.3626 (-0.12 %) | 0.3944 -> 0.3946 (+0.04 %) |
| 64 | causal | 2048 | 0.9378 [0.9374-0.9379] | 0.9352 [0.9345-0.9368] | 0.9460 [0.9459-0.9468] | +0.0108 | 0.6576 -> 0.6496 (-1.21 %) | 0.6151 -> 0.6145 (-0.10 %) |
| 64 | causal | 4096 | 0.8790 [0.8773-0.8795] | 0.8785 [0.8771-0.8791] | 0.9028 [0.9022-0.9030] | +0.0243 | 1.2540 -> 1.2114 (-3.40 %) | 1.1019 -> 1.0937 (-0.74 %) |
| 64 | causal | 8192 | 0.8311 [0.8304-0.8340] | 0.8319 [0.8308-0.8320] | 0.8699 [0.8691-0.8701] | +0.0380 | 2.4343 -> 2.3106 (-5.08 %) | 2.0241 -> 2.0093 (-0.73 %) |
| 128 | non-causal | 512 | 1.1133 [1.1110-1.1415] | 1.1121 [1.1109-1.1466] * | 1.1237 [1.1221-1.1539] * | +0.0116 | 0.6574 -> 0.6508 (-1.01 %) | 0.7314 -> 0.7314 (-0.01 %) |
| 128 | non-causal | 1024 | 0.9650 [0.9542-0.9776] * | 0.9643 [0.9468-0.9754] | 0.9790 [0.9668-0.9928] * | +0.0147 | 1.2169 -> 1.1995 (-1.43 %) | 1.1734 -> 1.1746 (+0.10 %) |
| 128 | non-causal | 2048 | 0.8676 [0.8599-0.8739] * | 0.8647 [0.8629-0.8679] * | 0.8924 [0.8869-0.8969] * | +0.0277 | 2.3536 -> 2.2893 (-2.73 %) | 2.0322 -> 2.0429 (+0.52 %) |
| 128 | non-causal | 4096 | 0.8087 [0.8045-0.8091] | 0.8052 [0.8043-0.8075] | 0.8365 [0.8340-0.8370] * | +0.0313 | 4.6555 -> 4.4746 (-3.88 %) | 3.7446 -> 3.7422 (-0.06 %) |
| 128 | non-causal | 8192 | 0.7792 [0.7771-0.7802] | 0.7780 [0.7776-0.7780] | 0.8106 [0.8029-0.8110] | +0.0326 | 9.1941 -> 8.8108 (-4.17 %) | 7.1493 -> 7.1424 (-0.10 %) |
| 128 | causal | 512 | 1.3907 [1.3858-1.3908] * | 1.3998 [1.3997-1.4040] * | 1.4099 [1.4067-1.4109] * | +0.0101 | 0.4093 -> 0.4067 (-0.66 %) | 0.5730 -> 0.5736 (+0.11 %) |
| 128 | causal | 1024 | 1.0969 [1.0899-1.1262] | 1.0967 [1.0949-1.1304] * | 1.1135 [1.1108-1.1476] | +0.0168 | 0.7033 -> 0.6942 (-1.30 %) | 0.7724 -> 0.7731 (+0.09 %) |
| 128 | causal | 2048 | 0.9458 [0.9442-0.9562] | 0.9490 [0.9488-0.9522] | 0.9735 [0.9680-0.9795] | +0.0245 | 1.2876 -> 1.2543 (-2.59 %) | 1.2219 -> 1.2208 (-0.08 %) |
| 128 | causal | 4096 | 0.8695 [0.8665-0.8702] | 0.8694 [0.8675-0.8724] * | 0.8997 [0.8993-0.9142] * | +0.0303 | 2.4425 -> 2.3562 (-3.53 %) | 2.1235 -> 2.1199 (-0.17 %) |
| 128 | causal | 8192 | 0.8215 [0.8205-0.8215] | 0.8193 [0.8191-0.8198] | 0.8593 [0.8582-0.8600] | +0.0400 | 4.7403 -> 4.5105 (-4.85 %) | 3.8842 -> 3.8758 (-0.22 %) |

(*: the summary marks the pair DIFFERENT CLOCKS, the SM clocks of its two members differ by more than 2 % in a round.)

| first S at which the fused form is slower (median ratio < 1) | old | A | B |
|---|---|---|---|
| D=64 non-causal | 2048 | 2048 | 2048 |
| D=64 causal | 2048 | 2048 | 2048 |
| D=128 non-causal | 1024 | 1024 | 1024 |
| D=128 causal | 2048 | 2048 | 2048 |

The diffs of `e16_text_numbers.txt`: `analysis-out/analysis/text-numbers-old-vs-A.diff`, `-old-vs-B.diff` and `-A-vs-B.diff`.

## 5. The checks

**The error columns** (max_abs_err, mean_abs_err), row by row and round by round

- FKL, B against A: equal in 456 of 456 rows
- FKL, A against old: equal in 456 of 456 rows
- Python, B against A: equal in 533 of 540 rows; the rows that differ are of: {'triton': 7}
  - round 1 triton D=64 S=512 causal=1: A 0.00542438 / 0.000256174, B 0.00542438 / 0.000257714
  - round 1 triton D=128 S=8192 causal=1: A 0.00766397 / 0.000117555, B 0.00766397 / 0.000117687
  - round 2 triton D=64 S=512 causal=0: A 0.00183594 / 0.000181272, B 0.00183594 / 0.000181683
  - round 2 triton D=128 S=4096 causal=1: A 0.00517488 / 0.000131916, B 0.00517488 / 0.000131636
  - round 2 triton D=128 S=8192 causal=1: A 0.00766397 / 0.000117687, B 0.00766397 / 0.000117555
  - round 3 triton D=64 S=8192 causal=1: A 0.00453222 / 0.000143307, B 0.00453222 / 0.000143408
  - round 3 triton D=128 S=4096 causal=1: A 0.00517488 / 0.000131636, B 0.00517488 / 0.000131916
- Python, A against old: equal in 537 of 540 rows; the rows that differ are of: {'triton': 3}
  - round 1 triton D=128 S=4096 causal=1: old 0.00517488 / 0.000131636, A 0.00517488 / 0.000131916
  - round 1 triton D=128 S=8192 causal=1: old 0.00766397 / 0.000117687, A 0.00766397 / 0.000117555
  - round 2 triton D=128 S=4096 causal=1: old 0.00517488 / 0.000131636, A 0.00517488 / 0.000131916

- Both Python sides run the same script and environment. Every Python row whose error columns differ is a triton row.
- The FKL columns schedule, block_q, block_kv, num_warps, split_kv, kernels: A against B equal in 456 of 456 rows, old against A in 456 of 456 (three rounds).
- The program's kernel facts (grid, block, regs, local bytes, shared memory, blocks per SM, occupancy), kernel names masked: old against A equal in 456 of 456 rows; A against B equal in 48 of 456, and in 456 of 456 with the registers masked too. The registers that differ, A -> B: mma_epilogue_fused: 158 -> 139 (D=64), 244 -> 255 (D=64), 254 -> 253 (D=128); mma_epilogue_separate: 158+8 -> 139+8 (D=64), 244+8 -> 255+8 (D=64), 254+8 -> 253+8 (D=128); mma_fp8kv_fused: 174 -> 168 (D=128), 196 -> 195 (D=64); mma_fp8kv_unfused: 10+158 -> 10+139 (D=64), 10+244 -> 10+255 (D=64), 10+254 -> 10+253 (D=128); mma_int8kv_fused: 174 -> 168 (D=128), 196 -> 195 (D=64); mma_int8kv_unfused: 10+158 -> 10+139 (D=64), 10+244 -> 10+255 (D=64), 10+254 -> 10+253 (D=128); mma_raw: 158 -> 139 (D=64), 244 -> 255 (D=64), 254 -> 253 (D=128); simt_raw: 44 -> 40 (D=64).
- The position of every variant in every round is RT-2's, on both sides.
- The Python stderr: 352 lines in each of the 6 runs (176 profiler_start / profiler_stop pairs of the CUPTI kernel counts), as in ATTN-PRETIME; 30,800 B against ATTN-PRETIME's 31,504 B, the same lines with the time stamp and the PID masked (the PIDs have 5 digits instead of 6).
- The FKL stderr: 0 B in all 6 runs.

**The code (CPU only, before the window, `scratch/attn-official/check/`):**

- A against ATTN-PRETIME's A (2efafb4f...): SASS kernels: A 43, B 43; pairs 43 (renamed 9); identical 43, different 0, only in A 0, only in B 0; host TOTAL: functions A 346, B 346; pairs 346; identical 346, different 0; only in A 0, only in B 0; name collisions A 3, B 3; 76 of 76 timed intervals identical.
- B against ATTN-PRETIME's B (09357f90..., #107 146bdf9, FKL f4c91be): SASS kernels: A 43, B 43; pairs 43 (renamed 9); identical 43, different 0, only in A 0, only in B 0; host TOTAL: functions A 352, B 352; pairs 352; identical 352, different 0; only in A 0, only in B 0; name collisions A 5, B 5; 78 of 78 timed intervals identical.
- A against B: SASS kernels: A 43, B 43; pairs 13 (renamed 9); identical 13, different 0, only in A 30, only in B 30. The tool pairs kernels by name and the 30 have new names. A's SASS is ATTN-PRETIME's A's and B's is ATTN-PRETIME's B's (above), so ATTN-CODE's pairing holds: 30 of the 43 kernels have different SASS (14 unsplit MMA, 14 split MMA, 2 SIMT).

### The host preparation of a call (prep_us_per_call, FKL; outside the timed interval), median of the three rounds, per variant the range over its rows

| variant | rows | old, us | A, us | B, us |
|---|---|---|---|---|
| mma_epilogue_fused | 20 | 0.0031 to 0.0148 | 0.0029 to 0.0148 | 0.0040 to 0.0152 |
| mma_epilogue_separate | 20 | 0.0024 to 0.0128 | 0.0024 to 0.0140 | 0.0040 to 0.0147 |
| mma_fp8kv_fused | 20 | 0.0025 to 0.0162 | 0.0026 to 0.0147 | 0.0047 to 0.0165 |
| mma_fp8kv_unfused | 20 | 0.0026 to 0.0165 | 0.0025 to 0.0138 | 0.0041 to 0.0150 |
| mma_int8kv_fused | 20 | 0.0024 to 0.0148 | 0.0025 to 0.0142 | 0.0047 to 0.0160 |
| mma_int8kv_unfused | 20 | 0.0027 to 0.0150 | 0.0026 to 0.0140 | 0.0041 to 0.0145 |
| mma_raw | 20 | 0.0023 to 0.0137 | 0.0023 to 0.0132 | 0.0038 to 0.0153 |
| simt_raw | 12 | 0.0158 to 0.0467 | 0.0125 to 0.0367 | 0.0150 to 0.0317 |

## 6. The clocks

- gpu_clocks.csv: 24778 readings; gpu_clocks.err 0 B; temperature 41 to 75 C
- the whole window: 18229 readings with utilisation >= 50 %, P-states {'P2': 18229}; SM clock 2280 to 2685 MHz, median 2655, most often 2655 MHz (8480), 2670 MHz (3771), 2610 MHz (849)
- A, FKL runs: 3174 readings with utilisation >= 50 %, P-states {'P2': 3174}; SM clock 2355 to 2685 MHz, median 2655, most often 2655 MHz (1178), 2670 MHz (679), 2610 MHz (236)
- A, Python runs: 5935 readings with utilisation >= 50 %, P-states {'P2': 5935}; SM clock 2280 to 2685 MHz, median 2655, most often 2655 MHz (2984), 2670 MHz (1299), 2685 MHz (290)
- B, FKL runs: 3138 readings with utilisation >= 50 %, P-states {'P2': 3138}; SM clock 2370 to 2685 MHz, median 2655, most often 2655 MHz (1295), 2670 MHz (481), 2595 MHz (218)
- B, Python runs: 5933 readings with utilisation >= 50 %, P-states {'P2': 5933}; SM clock 2280 to 2685 MHz, median 2655, most often 2655 MHz (3001), 2670 MHz (1312), 2685 MHz (271)

| the rows' SM clock (sm_mhz_median, median of the rounds), MHz | old | A | B |
|---|---|---|---|
| FKL rows: median (min to max), rows | 2640 (2355 to 2670), 152 | 2655 (2445 to 2670), 152 | 2655 (2430 to 2670), 152 |
| Python rows: median (min to max), rows | 2655 (2400 to 2670), 176 | 2655 (2415 to 2685), 176 | 2655 (2415 to 2670), 176 |

## Files

| path (scratch/attn-official/) | content |
|---|---|
| `window.sh`, `window-files.sha256` | the window script and its manifest |
| `window/` | the window: console, environment, gpu_clocks.csv, load.log, {A,B}/e16-{attention,baselines}/run1..3 |
| `build_check.sh`, `check/` | the builds' checks: A and B against ATTN-PRETIME's binaries and against RT-2's B, device and host code |
| `after.sh`, `official_summaries.sh`, `official_report.py`, `official_numbers.py` | ATTN-PRETIME's after-window scripts, only the names, labels and folders changed |
| `analysis-out/A,B/e16-summary/` | each side's summary (the repository's e16_join_clock.py and e16_summary.py, f27c605's) |
| `analysis-out/analysis/` | retime-report.md and retime-numbers.csv (every row, int8 included), paper-numbers.md and its CSVs, the text-number diffs |

## Appendix: every bf16 and fp8 row

old, A and B in ms: median (min-max; spread). A change: % (exceeds the larger spread? / ranges apart?) and FLAG above 3 %. The configurations are D, S, BH and causal or not.

### FKL program, 112 bf16 and fp8 rows

| configuration | variant | old (RT-2 B) | A | B | B vs old | A vs old | B vs A | SM MHz old / A / B |
|---|---|---|---|---|---|---|---|---|
| D=64 S=512 BH=512 non-causal | mma_epilogue_fused | 0.2467 (0.2464-0.2522; 2.36 %) | 0.2476 (0.2465-0.2498; 1.32 %) | 0.2450 (0.2449-0.2493; 1.80 %) | -0.70 % (within, overlap) | +0.36 % (within, overlap) | -1.06 % (within, overlap) | 2655 / 2670 / 2670 |
| D=64 S=512 BH=512 non-causal | mma_epilogue_separate | 0.2909 (0.2898-0.2913; 0.52 %) | 0.2902 (0.2902-0.2908; 0.23 %) | 0.2877 (0.2868-0.2878; 0.34 %) | -1.08 % (exceeds, apart) | -0.23 % (within, overlap) | -0.86 % (exceeds, apart) | 2610 / 2655 / 2640 |
| D=64 S=512 BH=512 non-causal | mma_fp8kv_fused | 0.3132 (0.3130-0.3132; 0.06 %) | 0.3134 (0.3132-0.3137; 0.16 %) | 0.3140 (0.3138-0.3141; 0.10 %) | +0.28 % (exceeds, apart) | +0.09 % (within, apart) | +0.19 % (exceeds, apart) | 2670 / 2670 / 2670 |
| D=64 S=512 BH=512 non-causal | mma_fp8kv_unfused | 0.3717 (0.3717-0.3718; 0.04 %) | 0.3713 (0.3711-0.3717; 0.16 %) | 0.3692 (0.3691-0.3693; 0.03 %) | -0.69 % (exceeds, apart) | -0.10 % (within, overlap) | -0.59 % (exceeds, apart) | 2670 / 2670 / 2670 |
| D=64 S=512 BH=512 non-causal | mma_raw | 0.2489 (0.2471-0.2506; 1.41 %) | 0.2487 (0.2479-0.2492; 0.50 %) | 0.2482 (0.2447-0.2483; 1.42 %) | -0.28 % (within, overlap) | -0.06 % (within, overlap) | -0.22 % (within, overlap) | 2610 / 2670 / 2595 |
| D=64 S=512 BH=512 non-causal | simt_raw | 15.5612 (15.5244-15.5725; 0.31 %) | 15.4696 (15.4301-15.4771; 0.30 %) | 15.3082 (15.2807-15.3282; 0.31 %) | -1.63 % (exceeds, apart) | -0.59 % (exceeds, apart) | -1.04 % (exceeds, apart) | 2670 / 2670 / 2670 |
| D=64 S=1024 BH=256 non-causal | mma_epilogue_fused | 0.4570 (0.4570-0.4572; 0.05 %) | 0.4568 (0.4563-0.4570; 0.14 %) | 0.4529 (0.4521-0.4530; 0.18 %) | -0.91 % (exceeds, apart) | -0.05 % (within, overlap) | -0.86 % (exceeds, apart) | 2670 / 2670 / 2670 |
| D=64 S=1024 BH=256 non-causal | mma_epilogue_separate | 0.4993 (0.4993-0.4996; 0.06 %) | 0.4983 (0.4981-0.4990; 0.16 %) | 0.4949 (0.4946-0.4956; 0.20 %) | -0.88 % (exceeds, apart) | -0.19 % (exceeds, apart) | -0.68 % (exceeds, apart) | 2670 / 2670 / 2670 |
| D=64 S=1024 BH=256 non-causal | mma_fp8kv_fused | 0.5785 (0.5784-0.5786; 0.05 %) | 0.5786 (0.5782-0.5786; 0.08 %) | 0.5673 (0.5663-0.5673; 0.18 %) | -1.94 % (exceeds, apart) | +0.01 % (within, overlap) | -1.95 % (exceeds, apart) | 2670 / 2670 / 2670 |
| D=64 S=1024 BH=256 non-causal | mma_fp8kv_unfused | 0.5802 (0.5802-0.5802; 0.01 %) | 0.5795 (0.5794-0.5795; 0.02 %) | 0.5772 (0.5765-0.5773; 0.15 %) | -0.51 % (exceeds, apart) | -0.12 % (exceeds, apart) | -0.40 % (exceeds, apart) | 2670 / 2670 / 2670 |
| D=64 S=1024 BH=256 non-causal | mma_raw | 0.4571 (0.4571-0.4600; 0.65 %) | 0.4569 (0.4568-0.4575; 0.15 %) | 0.4552 (0.4530-0.4562; 0.70 %) | -0.41 % (within, apart) | -0.05 % (within, overlap) | -0.37 % (within, apart) | 2670 / 2670 / 2670 |
| D=64 S=1024 BH=256 non-causal | simt_raw | 27.1718 (27.1555-27.1730; 0.06 %) | 27.1341 (27.1071-27.1628; 0.21 %) | 26.8186 (26.8093-26.8544; 0.17 %) | -1.30 % (exceeds, apart) | -0.14 % (within, overlap) | -1.16 % (exceeds, apart) | 2670 / 2670 / 2670 |
| D=64 S=2048 BH=128 non-causal | mma_epilogue_fused | 0.8742 (0.8740-0.8747; 0.09 %) | 0.8738 (0.8724-0.8741; 0.20 %) | 0.8668 (0.8664-0.8669; 0.06 %) | -0.85 % (exceeds, apart) | -0.04 % (within, overlap) | -0.81 % (exceeds, apart) | 2655 / 2670 / 2655 |
| D=64 S=2048 BH=128 non-causal | mma_epilogue_separate | 0.9162 (0.9157-0.9165; 0.09 %) | 0.9149 (0.9134-0.9155; 0.23 %) | 0.9093 (0.9088-0.9094; 0.07 %) | -0.75 % (exceeds, apart) | -0.14 % (within, apart) | -0.61 % (exceeds, apart) | 2655 / 2670 / 2655 |
| D=64 S=2048 BH=128 non-causal | mma_fp8kv_fused | 1.1218 (1.1214-1.1224; 0.09 %) | 1.1173 (1.1154-1.1181; 0.24 %) | 1.0741 (1.0739-1.0744; 0.05 %) | -4.25 % (exceeds, apart) **FLAG** | -0.40 % (exceeds, apart) | -3.87 % (exceeds, apart) **FLAG** | 2655 / 2670 / 2655 |
| D=64 S=2048 BH=128 non-causal | mma_fp8kv_unfused | 0.9973 (0.9969-0.9977; 0.08 %) | 0.9964 (0.9948-0.9967; 0.19 %) | 0.9919 (0.9912-0.9920; 0.08 %) | -0.55 % (exceeds, apart) | -0.10 % (within, apart) | -0.45 % (exceeds, apart) | 2655 / 2670 / 2655 |
| D=64 S=2048 BH=128 non-causal | mma_raw | 0.8731 (0.8727-0.8735; 0.09 %) | 0.8731 (0.8715-0.8733; 0.21 %) | 0.8671 (0.8667-0.8672; 0.05 %) | -0.69 % (exceeds, apart) | +0.00 % (within, overlap) | -0.69 % (exceeds, apart) | 2655 / 2670 / 2655 |
| D=64 S=2048 BH=128 non-causal | simt_raw | 50.4641 (50.3910-50.5938; 0.40 %) | 50.5897 (50.5303-50.5999; 0.14 %) | 49.9456 (49.9452-49.9514; 0.01 %) | -1.03 % (exceeds, apart) | +0.25 % (within, overlap) | -1.27 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 non-causal | mma_epilogue_fused | 1.7088 (1.7084-1.7090; 0.04 %) | 1.7081 (1.7068-1.7084; 0.10 %) | 1.6934 (1.6926-1.6954; 0.17 %) | -0.90 % (exceeds, apart) | -0.04 % (within, overlap) | -0.86 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 non-causal | mma_epilogue_separate | 1.7478 (1.7469-1.7486; 0.10 %) | 1.7465 (1.7448-1.7474; 0.15 %) | 1.7359 (1.7357-1.7386; 0.17 %) | -0.68 % (exceeds, apart) | -0.07 % (within, overlap) | -0.61 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 non-causal | mma_fp8kv_fused | 2.2143 (2.2132-2.2146; 0.06 %) | 2.2158 (2.2123-2.2159; 0.16 %) | 2.0941 (2.0925-2.0978; 0.25 %) | -5.43 % (exceeds, apart) **FLAG** | +0.07 % (within, overlap) | -5.49 % (exceeds, apart) **FLAG** | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 non-causal | mma_fp8kv_unfused | 1.8294 (1.8291-1.8298; 0.04 %) | 1.8291 (1.8268-1.8292; 0.13 %) | 1.8182 (1.8174-1.8205; 0.17 %) | -0.61 % (exceeds, apart) | -0.02 % (within, overlap) | -0.60 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 non-causal | mma_raw | 1.7056 (1.7048-1.7058; 0.06 %) | 1.7053 (1.7032-1.7055; 0.13 %) | 1.6936 (1.6931-1.6956; 0.15 %) | -0.70 % (exceeds, apart) | -0.02 % (within, overlap) | -0.69 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 non-causal | mma_epilogue_fused | 3.3741 (3.3739-3.3761; 0.06 %) | 3.3748 (3.3744-3.3776; 0.10 %) | 3.3487 (3.3464-3.3487; 0.07 %) | -0.75 % (exceeds, apart) | +0.02 % (within, overlap) | -0.77 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 non-causal | mma_epilogue_separate | 3.4127 (3.4123-3.4140; 0.05 %) | 3.4123 (3.4121-3.4145; 0.07 %) | 3.3910 (3.3891-3.3914; 0.07 %) | -0.64 % (exceeds, apart) | -0.01 % (within, overlap) | -0.62 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 non-causal | mma_fp8kv_fused | 4.4127 (4.4112-4.4141; 0.07 %) | 4.4210 (4.4192-4.4254; 0.14 %) | 4.1304 (4.1290-4.1312; 0.05 %) | -6.40 % (exceeds, apart) **FLAG** | +0.19 % (exceeds, apart) | -6.57 % (exceeds, apart) **FLAG** | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 non-causal | mma_fp8kv_unfused | 3.4942 (3.4939-3.4961; 0.06 %) | 3.4937 (3.4932-3.4968; 0.10 %) | 3.4727 (3.4714-3.4743; 0.08 %) | -0.62 % (exceeds, apart) | -0.02 % (within, overlap) | -0.60 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 non-causal | mma_raw | 3.3699 (3.3689-3.3710; 0.06 %) | 3.3702 (3.3695-3.3724; 0.09 %) | 3.3492 (3.3466-3.3493; 0.08 %) | -0.61 % (exceeds, apart) | +0.01 % (within, overlap) | -0.62 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=512 BH=512 causal | mma_epilogue_fused | 0.1626 (0.1616-0.1641; 1.55 %) | 0.1621 (0.1611-0.1636; 1.54 %) | 0.1649 (0.1644-0.1663; 1.17 %) | +1.45 % (within, apart) | -0.28 % (within, overlap) | +1.74 % (exceeds, apart) | 2475 / 2445 / 2505 |
| D=64 S=512 BH=512 causal | mma_epilogue_separate | 0.2049 (0.2044-0.2055; 0.54 %) | 0.2047 (0.2038-0.2048; 0.49 %) | 0.2066 (0.2066-0.2076; 0.49 %) | +0.85 % (exceeds, apart) | -0.06 % (within, overlap) | +0.90 % (exceeds, apart) | 2625 / 2625 / 2625 |
| D=64 S=512 BH=512 causal | mma_fp8kv_fused | 0.2203 (0.2203-0.2204; 0.02 %) | 0.2203 (0.2203-0.2205; 0.13 %) | 0.2200 (0.2199-0.2200; 0.04 %) | -0.16 % (exceeds, apart) | -0.03 % (within, overlap) | -0.13 % (exceeds, apart) | 2670 / 2670 / 2670 |
| D=64 S=512 BH=512 causal | mma_fp8kv_unfused | 0.2812 (0.2811-0.2812; 0.03 %) | 0.2811 (0.2809-0.2811; 0.06 %) | 0.2831 (0.2830-0.2831; 0.04 %) | +0.67 % (exceeds, apart) | -0.03 % (within, overlap) | +0.71 % (exceeds, apart) | 2670 / 2670 / 2670 |
| D=64 S=512 BH=512 causal | mma_raw | 0.1625 (0.1594-0.1628; 2.09 %) | 0.1620 (0.1598-0.1623; 1.52 %) | 0.1648 (0.1620-0.1660; 2.41 %) | +1.37 % (within, overlap) | -0.30 % (within, overlap) | +1.68 % (within, overlap) | 2355 / 2445 / 2430 |
| D=64 S=512 BH=512 causal | simt_raw | 7.0560 (7.0530-7.0560; 0.04 %) | 7.0120 (7.0114-7.0137; 0.03 %) | 6.9568 (6.9455-6.9588; 0.19 %) | -1.41 % (exceeds, apart) | -0.62 % (exceeds, apart) | -0.79 % (exceeds, apart) | 2670 / 2670 / 2670 |
| D=64 S=1024 BH=256 causal | mma_epilogue_fused | 0.2893 (0.2876-0.2915; 1.38 %) | 0.2888 (0.2873-0.2915; 1.45 %) | 0.2885 (0.2873-0.2911; 1.31 %) | -0.27 % (within, overlap) | -0.16 % (within, overlap) | -0.11 % (within, overlap) | 2460 / 2460 / 2445 |
| D=64 S=1024 BH=256 causal | mma_epilogue_separate | 0.3247 (0.3210-0.3267; 1.76 %) | 0.3198 (0.3196-0.3262; 2.05 %) | 0.3198 (0.3186-0.3261; 2.35 %) | -1.49 % (within, overlap) | -1.49 % (within, overlap) | +0.00 % (within, overlap) | 2580 / 2610 / 2595 |
| D=64 S=1024 BH=256 causal | mma_fp8kv_fused | 0.3631 (0.3631-0.3632; 0.04 %) | 0.3630 (0.3630-0.3632; 0.06 %) | 0.3626 (0.3625-0.3629; 0.09 %) | -0.16 % (exceeds, apart) | -0.04 % (within, overlap) | -0.12 % (exceeds, apart) | 2670 / 2670 / 2670 |
| D=64 S=1024 BH=256 causal | mma_fp8kv_unfused | 0.3950 (0.3950-0.3952; 0.05 %) | 0.3944 (0.3944-0.3945; 0.02 %) | 0.3946 (0.3941-0.3947; 0.15 %) | -0.09 % (within, apart) | -0.13 % (exceeds, apart) | +0.04 % (within, overlap) | 2640 / 2670 / 2655 |
| D=64 S=1024 BH=256 causal | mma_raw | 0.2845 (0.2798-0.2891; 3.29 %) | 0.2841 (0.2794-0.2894; 3.53 %) | 0.2831 (0.2801-0.2887; 3.05 %) | -0.49 % (within, overlap) | -0.15 % (within, overlap) | -0.35 % (within, overlap) | 2475 / 2520 / 2520 |
| D=64 S=1024 BH=256 causal | simt_raw | 12.8157 (12.8082-12.8256; 0.14 %) | 12.7734 (12.7456-12.7749; 0.23 %) | 12.6618 (12.6602-12.6648; 0.04 %) | -1.20 % (exceeds, apart) | -0.33 % (exceeds, apart) | -0.87 % (exceeds, apart) | 2655 / 2655 / 2640 |
| D=64 S=2048 BH=128 causal | mma_epilogue_fused | 0.5216 (0.5195-0.5217; 0.43 %) | 0.5187 (0.5183-0.5190; 0.14 %) | 0.5178 (0.5176-0.5204; 0.53 %) | -0.72 % (exceeds, overlap) | -0.55 % (exceeds, apart) | -0.17 % (within, overlap) | 2475 / 2490 / 2490 |
| D=64 S=2048 BH=128 causal | mma_epilogue_separate | 0.5425 (0.5425-0.5551; 2.33 %) | 0.5399 (0.5397-0.5546; 2.76 %) | 0.5406 (0.5406-0.5532; 2.33 %) | -0.35 % (within, overlap) | -0.48 % (within, overlap) | +0.13 % (within, overlap) | 2595 / 2655 / 2595 |
| D=64 S=2048 BH=128 causal | mma_fp8kv_fused | 0.6575 (0.6568-0.6580; 0.18 %) | 0.6576 (0.6569-0.6577; 0.12 %) | 0.6496 (0.6489-0.6497; 0.13 %) | -1.20 % (exceeds, apart) | +0.01 % (within, overlap) | -1.21 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=2048 BH=128 causal | mma_fp8kv_unfused | 0.6167 (0.6156-0.6171; 0.23 %) | 0.6151 (0.6139-0.6160; 0.35 %) | 0.6145 (0.6144-0.6146; 0.05 %) | -0.36 % (exceeds, apart) | -0.26 % (within, overlap) | -0.10 % (within, overlap) | 2625 / 2625 / 2625 |
| D=64 S=2048 BH=128 causal | mma_raw | 0.5163 (0.5110-0.5171; 1.17 %) | 0.5160 (0.5100-0.5166; 1.29 %) | 0.5086 (0.5072-0.5148; 1.49 %) | -1.50 % (exceeds, overlap) | -0.07 % (within, overlap) | -1.43 % (within, overlap) | 2550 / 2565 / 2535 |
| D=64 S=2048 BH=128 causal | simt_raw | 24.5094 (24.3968-24.6272; 0.94 %) | 24.4562 (24.3999-24.4603; 0.25 %) | 24.1488 (24.0865-24.1952; 0.45 %) | -1.47 % (exceeds, apart) | -0.22 % (within, overlap) | -1.26 % (exceeds, apart) | 2640 / 2640 / 2610 |
| D=64 S=4096 BH=64 causal | mma_epilogue_fused | 0.9806 (0.9799-0.9808; 0.09 %) | 0.9793 (0.9790-0.9799; 0.09 %) | 0.9715 (0.9700-0.9731; 0.32 %) | -0.93 % (exceeds, apart) | -0.14 % (exceeds, overlap) | -0.80 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 causal | mma_epilogue_separate | 1.0210 (1.0191-1.0222; 0.30 %) | 1.0220 (1.0205-1.0221; 0.16 %) | 1.0154 (1.0136-1.0160; 0.24 %) | -0.55 % (exceeds, apart) | +0.10 % (within, overlap) | -0.64 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 causal | mma_fp8kv_fused | 1.2530 (1.2504-1.2544; 0.32 %) | 1.2540 (1.2534-1.2543; 0.08 %) | 1.2114 (1.2108-1.2114; 0.05 %) | -3.32 % (exceeds, apart) **FLAG** | +0.08 % (within, overlap) | -3.40 % (exceeds, apart) **FLAG** | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 causal | mma_fp8kv_unfused | 1.1005 (1.0997-1.1014; 0.16 %) | 1.1019 (1.0999-1.1020; 0.19 %) | 1.0937 (1.0924-1.0940; 0.14 %) | -0.62 % (exceeds, apart) | +0.13 % (within, overlap) | -0.74 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 causal | mma_raw | 0.9794 (0.9792-0.9797; 0.05 %) | 0.9791 (0.9790-0.9799; 0.09 %) | 0.9720 (0.9718-0.9728; 0.10 %) | -0.76 % (exceeds, apart) | -0.03 % (within, overlap) | -0.73 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 causal | mma_epilogue_fused | 1.9021 (1.9016-1.9039; 0.12 %) | 1.9034 (1.9027-1.9046; 0.10 %) | 1.8879 (1.8872-1.8886; 0.07 %) | -0.75 % (exceeds, apart) | +0.07 % (within, overlap) | -0.82 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 causal | mma_epilogue_separate | 1.9437 (1.9405-1.9495; 0.46 %) | 1.9424 (1.9418-1.9430; 0.06 %) | 1.9313 (1.9293-1.9339; 0.24 %) | -0.64 % (exceeds, apart) | -0.07 % (within, overlap) | -0.57 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 causal | mma_fp8kv_fused | 2.4346 (2.4312-2.4376; 0.26 %) | 2.4343 (2.4329-2.4348; 0.08 %) | 2.3106 (2.3092-2.3106; 0.06 %) | -5.09 % (exceeds, apart) **FLAG** | -0.01 % (within, overlap) | -5.08 % (exceeds, apart) **FLAG** | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 causal | mma_fp8kv_unfused | 2.0241 (2.0235-2.0277; 0.21 %) | 2.0241 (2.0223-2.0256; 0.16 %) | 2.0093 (2.0082-2.0099; 0.08 %) | -0.73 % (exceeds, apart) | -0.00 % (within, overlap) | -0.73 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 causal | mma_raw | 1.9020 (1.9010-1.9048; 0.20 %) | 1.9035 (1.9001-1.9035; 0.18 %) | 1.8886 (1.8819-1.8900; 0.43 %) | -0.71 % (exceeds, apart) | +0.08 % (within, overlap) | -0.78 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=128 S=512 BH=512 non-causal | mma_epilogue_fused | 0.5003 (0.4950-0.5075; 2.50 %) | 0.5003 (0.4956-0.5066; 2.22 %) | 0.5002 (0.4973-0.5068; 1.89 %) | -0.02 % (within, overlap) | -0.01 % (within, overlap) | -0.01 % (within, overlap) | 2460 / 2505 / 2520 |
| D=128 S=512 BH=512 non-causal | mma_epilogue_separate | 0.6158 (0.6062-0.6188; 2.06 %) | 0.6104 (0.6025-0.6135; 1.80 %) | 0.6110 (0.6030-0.6113; 1.36 %) | -0.77 % (within, overlap) | -0.87 % (within, overlap) | +0.10 % (within, overlap) | 2550 / 2550 / 2550 |
| D=128 S=512 BH=512 non-causal | mma_fp8kv_fused | 0.6570 (0.6462-0.6583; 1.84 %) | 0.6574 (0.6437-0.6577; 2.12 %) | 0.6508 (0.6403-0.6518; 1.77 %) | -0.94 % (within, overlap) | +0.06 % (within, overlap) | -1.00 % (within, overlap) | 2580 / 2625 / 2580 |
| D=128 S=512 BH=512 non-causal | mma_fp8kv_unfused | 0.7315 (0.7314-0.7377; 0.86 %) | 0.7314 (0.7304-0.7381; 1.06 %) | 0.7314 (0.7313-0.7388; 1.02 %) | -0.02 % (within, overlap) | -0.01 % (within, overlap) | -0.01 % (within, overlap) | 2595 / 2580 / 2580 |
| D=128 S=512 BH=512 non-causal | mma_raw | 0.4944 (0.4889-0.5053; 3.32 %) | 0.4941 (0.4882-0.5037; 3.14 %) | 0.4944 (0.4885-0.5041; 3.15 %) | -0.01 % (within, overlap) | -0.07 % (within, overlap) | +0.06 % (within, overlap) | 2475 / 2475 / 2535 |
| D=128 S=512 BH=512 non-causal | simt_raw | 27.8159 (27.7709-27.9020; 0.47 %) | 27.7328 (27.3828-27.8958; 1.85 %) | 27.8342 (27.6961-27.9047; 0.75 %) | +0.07 % (within, overlap) | -0.30 % (within, overlap) | +0.37 % (within, overlap) | 2655 / 2670 / 2655 |
| D=128 S=1024 BH=256 non-causal | mma_epilogue_fused | 0.9330 (0.9298-0.9342; 0.47 %) | 0.9278 (0.9223-0.9280; 0.61 %) | 0.9281 (0.9228-0.9332; 1.12 %) | -0.53 % (within, overlap) | -0.56 % (within, apart) | +0.03 % (within, overlap) | 2535 / 2535 / 2550 |
| D=128 S=1024 BH=256 non-causal | mma_epilogue_separate | 1.0516 (1.0515-1.0571; 0.53 %) | 1.0493 (1.0490-1.0547; 0.55 %) | 1.0500 (1.0496-1.0554; 0.56 %) | -0.16 % (within, overlap) | -0.22 % (within, overlap) | +0.07 % (within, overlap) | 2550 / 2550 / 2535 |
| D=128 S=1024 BH=256 non-causal | mma_fp8kv_fused | 1.2154 (1.2057-1.2205; 1.22 %) | 1.2169 (1.2052-1.2225; 1.42 %) | 1.1995 (1.1834-1.1998; 1.37 %) | -1.31 % (within, apart) | +0.12 % (within, overlap) | -1.43 % (exceeds, apart) | 2580 / 2595 / 2580 |
| D=128 S=1024 BH=256 non-causal | mma_fp8kv_unfused | 1.1728 (1.1646-1.1786; 1.20 %) | 1.1734 (1.1575-1.1756; 1.54 %) | 1.1746 (1.1596-1.1748; 1.30 %) | +0.15 % (within, overlap) | +0.05 % (within, overlap) | +0.10 % (within, overlap) | 2595 / 2625 / 2625 |
| D=128 S=1024 BH=256 non-causal | mma_raw | 0.9380 (0.9122-0.9438; 3.38 %) | 0.9335 (0.9111-0.9384; 2.93 %) | 0.9333 (0.9120-0.9393; 2.93 %) | -0.50 % (within, overlap) | -0.48 % (within, overlap) | -0.02 % (within, overlap) | 2550 / 2535 / 2550 |
| D=128 S=1024 BH=256 non-causal | simt_raw | 47.4319 (47.1699-47.5055; 0.71 %) | 47.4225 (47.2892-47.4672; 0.38 %) | 47.1337 (47.0518-47.2637; 0.45 %) | -0.63 % (within, overlap) | -0.02 % (within, overlap) | -0.61 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=128 S=2048 BH=128 non-causal | mma_epilogue_fused | 1.8083 (1.7979-1.8198; 1.21 %) | 1.7975 (1.7877-1.8182; 1.69 %) | 1.7874 (1.7558-1.8184; 3.50 %) | -1.15 % (within, overlap) | -0.59 % (within, overlap) | -0.56 % (within, overlap) | 2565 / 2580 / 2580 |
| D=128 S=2048 BH=128 non-causal | mma_epilogue_separate | 1.9041 (1.8756-1.9056; 1.58 %) | 1.9026 (1.8731-1.9030; 1.57 %) | 1.8937 (1.8737-1.9247; 2.70 %) | -0.54 % (within, overlap) | -0.08 % (within, overlap) | -0.46 % (within, overlap) | 2595 / 2580 / 2610 |
| D=128 S=2048 BH=128 non-causal | mma_fp8kv_fused | 2.3547 (2.3485-2.3628; 0.61 %) | 2.3536 (2.3499-2.3551; 0.22 %) | 2.2893 (2.2784-2.2913; 0.56 %) | -2.78 % (exceeds, apart) | -0.05 % (within, overlap) | -2.73 % (exceeds, apart) | 2640 / 2610 / 2610 |
| D=128 S=2048 BH=128 non-causal | mma_fp8kv_unfused | 2.0431 (2.0318-2.0523; 1.01 %) | 2.0322 (2.0319-2.0428; 0.53 %) | 2.0429 (2.0321-2.0434; 0.55 %) | -0.01 % (within, overlap) | -0.53 % (within, overlap) | +0.52 % (within, overlap) | 2565 / 2580 / 2565 |
| D=128 S=2048 BH=128 non-causal | mma_raw | 1.7908 (1.7659-1.8081; 2.36 %) | 1.7964 (1.7562-1.7975; 2.30 %) | 1.7929 (1.7563-1.7970; 2.27 %) | +0.12 % (within, overlap) | +0.31 % (within, overlap) | -0.19 % (within, overlap) | 2580 / 2565 / 2595 |
| D=128 S=2048 BH=128 non-causal | simt_raw | 86.4215 (86.4092-86.5567; 0.17 %) | 86.6294 (86.4952-86.6372; 0.16 %) | 86.0867 (86.0506-86.2104; 0.19 %) | -0.39 % (exceeds, apart) | +0.24 % (exceeds, overlap) | -0.63 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=128 S=4096 BH=64 non-causal | mma_epilogue_fused | 3.5282 (3.5118-3.5299; 0.51 %) | 3.4893 (3.4891-3.5083; 0.55 %) | 3.5275 (3.4666-3.5290; 1.77 %) | -0.02 % (within, overlap) | -1.10 % (exceeds, apart) | +1.10 % (within, overlap) | 2595 / 2595 / 2580 |
| D=128 S=4096 BH=64 non-causal | mma_epilogue_separate | 3.6214 (3.6211-3.6569; 0.99 %) | 3.6142 (3.6007-3.6206; 0.55 %) | 3.6137 (3.6123-3.6219; 0.26 %) | -0.21 % (within, overlap) | -0.20 % (within, apart) | -0.01 % (within, overlap) | 2580 / 2610 / 2595 |
| D=128 S=4096 BH=64 non-causal | mma_fp8kv_fused | 4.6512 (4.6451-4.6539; 0.19 %) | 4.6555 (4.6488-4.6585; 0.21 %) | 4.4746 (4.4710-4.4784; 0.16 %) | -3.80 % (exceeds, apart) **FLAG** | +0.09 % (within, overlap) | -3.88 % (exceeds, apart) **FLAG** | 2655 / 2655 / 2655 |
| D=128 S=4096 BH=64 non-causal | mma_fp8kv_unfused | 3.7564 (3.7443-3.7632; 0.50 %) | 3.7446 (3.7431-3.7618; 0.50 %) | 3.7422 (3.7350-3.7431; 0.21 %) | -0.38 % (within, apart) | -0.31 % (within, overlap) | -0.06 % (within, overlap) | 2610 / 2640 / 2595 |
| D=128 S=4096 BH=64 non-causal | mma_raw | 3.4927 (3.4505-3.5273; 2.20 %) | 3.5077 (3.4496-3.5282; 2.24 %) | 3.4884 (3.4495-3.4932; 1.25 %) | -0.12 % (within, overlap) | +0.43 % (within, overlap) | -0.55 % (within, overlap) | 2595 / 2618 / 2595 |
| D=128 S=8192 BH=32 non-causal | mma_epilogue_fused | 6.8942 (6.8908-6.9311; 0.58 %) | 6.8922 (6.8915-6.8949; 0.05 %) | 6.8873 (6.8837-6.9342; 0.73 %) | -0.10 % (within, overlap) | -0.03 % (within, overlap) | -0.07 % (within, overlap) | 2610 / 2610 / 2610 |
| D=128 S=8192 BH=32 non-causal | mma_epilogue_separate | 7.0215 (6.9827-7.0560; 1.05 %) | 6.9849 (6.9639-7.0153; 0.74 %) | 7.0109 (6.9693-7.0116; 0.60 %) | -0.15 % (within, overlap) | -0.52 % (within, overlap) | +0.37 % (within, overlap) | 2640 / 2625 / 2625 |
| D=128 S=8192 BH=32 non-causal | mma_fp8kv_fused | 9.2057 (9.2010-9.2095; 0.09 %) | 9.1941 (9.1891-9.1976; 0.09 %) | 8.8108 (8.8084-8.8221; 0.15 %) | -4.29 % (exceeds, apart) **FLAG** | -0.13 % (exceeds, apart) | -4.17 % (exceeds, apart) **FLAG** | 2655 / 2655 / 2640 |
| D=128 S=8192 BH=32 non-causal | mma_fp8kv_unfused | 7.1731 (7.1499-7.1854; 0.49 %) | 7.1493 (7.1492-7.1557; 0.09 %) | 7.1424 (7.0833-7.1437; 0.85 %) | -0.43 % (within, apart) | -0.33 % (within, overlap) | -0.10 % (within, apart) | 2640 / 2655 / 2655 |
| D=128 S=8192 BH=32 non-causal | mma_raw | 6.8946 (6.8417-6.9389; 1.41 %) | 6.8921 (6.8563-6.9284; 1.05 %) | 6.9249 (6.8512-6.9280; 1.11 %) | +0.44 % (within, overlap) | -0.04 % (within, overlap) | +0.48 % (within, overlap) | 2610 / 2610 / 2625 |
| D=128 S=512 BH=512 causal | mma_epilogue_fused | 0.3218 (0.3217-0.3229; 0.36 %) | 0.3215 (0.3211-0.3221; 0.33 %) | 0.3214 (0.3203-0.3222; 0.57 %) | -0.11 % (within, overlap) | -0.09 % (within, overlap) | -0.02 % (within, overlap) | 2505 / 2460 / 2460 |
| D=128 S=512 BH=512 causal | mma_epilogue_separate | 0.4494 (0.4486-0.4500; 0.30 %) | 0.4480 (0.4474-0.4483; 0.20 %) | 0.4480 (0.4475-0.4486; 0.25 %) | -0.31 % (exceeds, apart) | -0.31 % (exceeds, apart) | +0.00 % (within, overlap) | 2565 / 2580 / 2595 |
| D=128 S=512 BH=512 causal | mma_fp8kv_fused | 0.4116 (0.4116-0.4130; 0.34 %) | 0.4094 (0.4080-0.4096; 0.39 %) | 0.4067 (0.4067-0.4078; 0.28 %) | -1.20 % (exceeds, apart) | -0.54 % (exceeds, apart) | -0.66 % (exceeds, apart) | 2565 / 2625 / 2610 |
| D=128 S=512 BH=512 causal | mma_fp8kv_unfused | 0.5724 (0.5723-0.5724; 0.03 %) | 0.5730 (0.5728-0.5733; 0.08 %) | 0.5736 (0.5734-0.5737; 0.07 %) | +0.22 % (exceeds, apart) | +0.12 % (exceeds, apart) | +0.11 % (exceeds, apart) | 2640 / 2655 / 2610 |
| D=128 S=512 BH=512 causal | mma_raw | 0.3159 (0.3133-0.3178; 1.41 %) | 0.3146 (0.3122-0.3161; 1.24 %) | 0.3147 (0.3124-0.3162; 1.22 %) | -0.38 % (within, overlap) | -0.41 % (within, overlap) | +0.03 % (within, overlap) | 2445 / 2460 / 2430 |
| D=128 S=512 BH=512 causal | simt_raw | 11.3207 (11.3198-11.3224; 0.02 %) | 11.2926 (11.2845-11.3075; 0.20 %) | 11.2911 (11.2906-11.2938; 0.03 %) | -0.26 % (exceeds, apart) | -0.25 % (exceeds, apart) | -0.01 % (within, overlap) | 2655 / 2670 / 2655 |
| D=128 S=1024 BH=256 causal | mma_epilogue_fused | 0.5432 (0.5420-0.5524; 1.91 %) | 0.5426 (0.5418-0.5490; 1.33 %) | 0.5426 (0.5399-0.5490; 1.68 %) | -0.11 % (within, overlap) | -0.11 % (within, overlap) | +0.00 % (within, overlap) | 2550 / 2520 / 2535 |
| D=128 S=1024 BH=256 causal | mma_epilogue_separate | 0.6530 (0.6479-0.6553; 1.14 %) | 0.6541 (0.6474-0.6546; 1.10 %) | 0.6517 (0.6478-0.6546; 1.04 %) | -0.21 % (within, overlap) | +0.17 % (within, overlap) | -0.38 % (within, overlap) | 2565 / 2550 / 2550 |
| D=128 S=1024 BH=256 causal | mma_fp8kv_fused | 0.7044 (0.6931-0.7068; 1.93 %) | 0.7033 (0.6908-0.7043; 1.93 %) | 0.6942 (0.6812-0.6943; 1.89 %) | -1.45 % (within, overlap) | -0.15 % (within, overlap) | -1.30 % (within, overlap) | 2625 / 2640 / 2610 |
| D=128 S=1024 BH=256 causal | mma_fp8kv_unfused | 0.7726 (0.7703-0.7806; 1.34 %) | 0.7724 (0.7700-0.7809; 1.40 %) | 0.7731 (0.7711-0.7817; 1.37 %) | +0.06 % (within, overlap) | -0.03 % (within, overlap) | +0.09 % (within, overlap) | 2610 / 2580 / 2610 |
| D=128 S=1024 BH=256 causal | mma_raw | 0.5423 (0.5386-0.5489; 1.89 %) | 0.5416 (0.5351-0.5457; 1.95 %) | 0.5417 (0.5335-0.5466; 2.42 %) | -0.11 % (within, overlap) | -0.14 % (within, overlap) | +0.03 % (within, overlap) | 2460 / 2475 / 2505 |
| D=128 S=1024 BH=256 causal | simt_raw | 20.1380 (20.1358-20.1636; 0.14 %) | 20.1288 (20.1243-20.1331; 0.04 %) | 19.9955 (19.9920-19.9975; 0.03 %) | -0.71 % (exceeds, apart) | -0.05 % (within, apart) | -0.66 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=128 S=2048 BH=128 causal | mma_epilogue_fused | 0.9959 (0.9929-1.0103; 1.74 %) | 0.9925 (0.9921-1.0086; 1.67 %) | 0.9941 (0.9932-1.0085; 1.54 %) | -0.18 % (within, overlap) | -0.34 % (within, overlap) | +0.16 % (within, overlap) | 2550 / 2550 / 2580 |
| D=128 S=2048 BH=128 causal | mma_epilogue_separate | 1.1141 (1.0928-1.1192; 2.37 %) | 1.1124 (1.0910-1.1131; 1.99 %) | 1.1087 (1.0874-1.1130; 2.30 %) | -0.48 % (within, overlap) | -0.15 % (within, overlap) | -0.33 % (within, overlap) | 2610 / 2610 / 2595 |
| D=128 S=2048 BH=128 causal | mma_fp8kv_fused | 1.2936 (1.2881-1.2941; 0.46 %) | 1.2876 (1.2875-1.2900; 0.19 %) | 1.2542 (1.2541-1.2598; 0.45 %) | -3.04 % (exceeds, apart) **FLAG** | -0.46 % (exceeds, overlap) | -2.59 % (exceeds, apart) | 2595 / 2610 / 2580 |
| D=128 S=2048 BH=128 causal | mma_fp8kv_unfused | 1.2234 (1.2219-1.2318; 0.80 %) | 1.2219 (1.2217-1.2283; 0.54 %) | 1.2209 (1.2194-1.2285; 0.74 %) | -0.21 % (within, overlap) | -0.13 % (within, overlap) | -0.08 % (within, overlap) | 2625 / 2610 / 2625 |
| D=128 S=2048 BH=128 causal | mma_raw | 0.9804 (0.9750-0.9977; 2.32 %) | 0.9854 (0.9742-0.9971; 2.32 %) | 0.9822 (0.9727-0.9921; 1.97 %) | +0.18 % (within, overlap) | +0.50 % (within, overlap) | -0.32 % (within, overlap) | 2520 / 2580 / 2580 |
| D=128 S=2048 BH=128 causal | simt_raw | 40.0086 (39.9555-40.0128; 0.14 %) | 39.9657 (39.9329-40.0156; 0.21 %) | 39.6554 (39.6022-39.6646; 0.16 %) | -0.88 % (exceeds, apart) | -0.11 % (within, overlap) | -0.78 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=128 S=4096 BH=64 causal | mma_epilogue_fused | 1.9000 (1.8902-1.9179; 1.46 %) | 1.8889 (1.8803-1.9107; 1.61 %) | 1.9039 (1.8887-1.9084; 1.03 %) | +0.20 % (within, overlap) | -0.58 % (within, overlap) | +0.79 % (within, overlap) | 2595 / 2565 / 2580 |
| D=128 S=4096 BH=64 causal | mma_epilogue_separate | 2.0048 (1.9794-2.0177; 1.91 %) | 2.0069 (1.9755-2.0069; 1.57 %) | 1.9975 (1.9732-2.0096; 1.82 %) | -0.36 % (within, overlap) | +0.10 % (within, overlap) | -0.47 % (within, overlap) | 2625 / 2640 / 2625 |
| D=128 S=4096 BH=64 causal | mma_fp8kv_fused | 2.4409 (2.4398-2.4509; 0.45 %) | 2.4425 (2.4390-2.4438; 0.20 %) | 2.3562 (2.3324-2.3569; 1.04 %) | -3.47 % (exceeds, apart) **FLAG** | +0.07 % (within, overlap) | -3.53 % (exceeds, apart) **FLAG** | 2640 / 2640 / 2610 |
| D=128 S=4096 BH=64 causal | mma_fp8kv_unfused | 2.1238 (2.1213-2.1239; 0.12 %) | 2.1235 (2.1200-2.1279; 0.37 %) | 2.1199 (2.1196-2.1324; 0.60 %) | -0.18 % (within, overlap) | -0.01 % (within, overlap) | -0.17 % (within, overlap) | 2655 / 2625 / 2655 |
| D=128 S=4096 BH=64 causal | mma_raw | 1.8928 (1.8896-1.8947; 0.27 %) | 1.8880 (1.8823-1.8933; 0.58 %) | 1.8841 (1.8573-1.8983; 2.18 %) | -0.46 % (within, overlap) | -0.26 % (within, overlap) | -0.21 % (within, overlap) | 2595 / 2580 / 2625 |
| D=128 S=8192 BH=32 causal | mma_epilogue_fused | 3.6562 (3.6502-3.6647; 0.40 %) | 3.6478 (3.6464-3.6511; 0.13 %) | 3.6425 (3.6401-3.6683; 0.77 %) | -0.37 % (within, overlap) | -0.23 % (within, overlap) | -0.14 % (within, overlap) | 2610 / 2610 / 2595 |
| D=128 S=8192 BH=32 causal | mma_epilogue_separate | 3.7728 (3.7489-3.7955; 1.23 %) | 3.7652 (3.7345-3.7690; 0.92 %) | 3.7561 (3.7321-3.7658; 0.90 %) | -0.44 % (within, overlap) | -0.20 % (within, overlap) | -0.24 % (within, overlap) | 2610 / 2655 / 2640 |
| D=128 S=8192 BH=32 causal | mma_fp8kv_fused | 4.7452 (4.7442-4.7491; 0.10 %) | 4.7403 (4.7391-4.7409; 0.04 %) | 4.5105 (4.5103-4.5119; 0.04 %) | -4.95 % (exceeds, apart) **FLAG** | -0.10 % (within, apart) | -4.85 % (exceeds, apart) **FLAG** | 2655 / 2655 / 2610 |
| D=128 S=8192 BH=32 causal | mma_fp8kv_unfused | 3.8975 (3.8967-3.8984; 0.04 %) | 3.8842 (3.8820-3.8859; 0.10 %) | 3.8758 (3.8707-3.8804; 0.25 %) | -0.56 % (exceeds, apart) | -0.34 % (exceeds, apart) | -0.22 % (within, apart) | 2610 / 2655 / 2655 |
| D=128 S=8192 BH=32 causal | mma_raw | 3.6649 (3.6194-3.6744; 1.50 %) | 3.6461 (3.6096-3.6719; 1.71 %) | 3.6430 (3.6058-3.6656; 1.64 %) | -0.60 % (within, overlap) | -0.51 % (within, overlap) | -0.09 % (within, overlap) | 2640 / 2640 / 2655 |

### Python baselines, 136 bf16 timed rows (4 `math` rows at S = 8192 are skipped by the script on every side)

| configuration | variant | old (RT-2 B) | A | B | B vs old | A vs old | B vs A | SM MHz old / A / B |
|---|---|---|---|---|---|---|---|---|
| D=64 S=512 BH=512 non-causal | cudnn | 0.2556 (0.2556-0.2557; 0.05 %) | 0.2552 (0.2552-0.2558; 0.25 %) | 0.2554 (0.2550-0.2558; 0.32 %) | -0.09 % (within, overlap) | -0.15 % (within, overlap) | +0.05 % (within, overlap) | 2670 / 2685 / 2670 |
| D=64 S=512 BH=512 non-causal | efficient | 0.3165 (0.3165-0.3233; 2.16 %) | 0.3158 (0.3139-0.3167; 0.90 %) | 0.3140 (0.3137-0.3144; 0.22 %) | -0.79 % (within, apart) | -0.22 % (within, overlap) | -0.56 % (within, overlap) | 2400 / 2415 / 2415 |
| D=64 S=512 BH=512 non-causal | epilogue_flash | 0.2914 (0.2905-0.2917; 0.43 %) | 0.2902 (0.2894-0.2934; 1.38 %) | 0.2921 (0.2903-0.2933; 1.01 %) | +0.23 % (within, overlap) | -0.43 % (within, overlap) | +0.66 % (within, overlap) | 2655 / 2625 / 2655 |
| D=64 S=512 BH=512 non-causal | flash | 0.2441 (0.2364-0.2457; 3.81 %) | 0.2432 (0.2356-0.2443; 3.61 %) | 0.2442 (0.2368-0.2443; 3.08 %) | +0.07 % (within, overlap) | -0.37 % (within, overlap) | +0.44 % (within, overlap) | 2580 / 2625 / 2625 |
| D=64 S=512 BH=512 non-causal | flash_attn | 0.2435 (0.2435-0.2444; 0.39 %) | 0.2432 (0.2431-0.2434; 0.09 %) | 0.2434 (0.2434-0.2436; 0.09 %) | -0.04 % (within, overlap) | -0.13 % (within, apart) | +0.09 % (within, overlap) | 2640 / 2655 / 2655 |
| D=64 S=512 BH=512 non-causal | math | 6.3519 (6.3506-6.3531; 0.04 %) | 6.3482 (6.3471-6.3524; 0.08 %) | 6.3478 (6.3473-6.3535; 0.10 %) | -0.06 % (within, overlap) | -0.06 % (within, overlap) | -0.01 % (within, overlap) | 2670 / 2670 / 2670 |
| D=64 S=512 BH=512 non-causal | triton | 0.2422 (0.2421-0.2422; 0.05 %) | 0.2405 (0.2403-0.2415; 0.50 %) | 0.2404 (0.2356-0.2415; 2.44 %) | -0.75 % (within, apart) | -0.71 % (exceeds, apart) | -0.04 % (within, overlap) | 2580 / 2580 / 2595 |
| D=64 S=1024 BH=256 non-causal | cudnn | 0.4730 (0.4727-0.4745; 0.39 %) | 0.4731 (0.4728-0.4736; 0.16 %) | 0.4733 (0.4731-0.4736; 0.10 %) | +0.05 % (within, overlap) | +0.02 % (within, overlap) | +0.03 % (within, overlap) | 2655 / 2670 / 2670 |
| D=64 S=1024 BH=256 non-causal | efficient | 0.6142 (0.6065-0.6180; 1.87 %) | 0.6044 (0.6042-0.6161; 1.97 %) | 0.6025 (0.6022-0.6104; 1.37 %) | -1.90 % (exceeds, overlap) | -1.60 % (within, overlap) | -0.31 % (within, overlap) | 2400 / 2415 / 2415 |
| D=64 S=1024 BH=256 non-causal | epilogue_flash | 0.5049 (0.5043-0.5097; 1.07 %) | 0.5021 (0.5020-0.5030; 0.20 %) | 0.5030 (0.5022-0.5045; 0.45 %) | -0.39 % (within, overlap) | -0.55 % (within, apart) | +0.17 % (within, overlap) | 2610 / 2640 / 2610 |
| D=64 S=1024 BH=256 non-causal | flash | 0.4597 (0.4574-0.4598; 0.53 %) | 0.4575 (0.4529-0.4578; 1.07 %) | 0.4575 (0.4555-0.4577; 0.48 %) | -0.48 % (within, overlap) | -0.49 % (within, overlap) | +0.01 % (within, overlap) | 2595 / 2565 / 2550 |
| D=64 S=1024 BH=256 non-causal | flash_attn | 0.4554 (0.4553-0.4625; 1.57 %) | 0.4550 (0.4547-0.4621; 1.63 %) | 0.4550 (0.4547-0.4560; 0.27 %) | -0.09 % (within, overlap) | -0.10 % (within, overlap) | +0.02 % (within, overlap) | 2655 / 2648 / 2655 |
| D=64 S=1024 BH=256 non-causal | math | 11.7906 (11.7850-11.7940; 0.08 %) | 11.7802 (11.7802-11.7804; 0.00 %) | 11.7827 (11.7817-11.7843; 0.02 %) | -0.07 % (within, apart) | -0.09 % (exceeds, apart) | +0.02 % (within, apart) | 2670 / 2670 / 2670 |
| D=64 S=1024 BH=256 non-causal | triton | 0.4418 (0.4418-0.4443; 0.56 %) | 0.4420 (0.4416-0.4424; 0.17 %) | 0.4424 (0.4410-0.4426; 0.38 %) | +0.14 % (within, overlap) | +0.04 % (within, overlap) | +0.10 % (within, overlap) | 2655 / 2655 / 2670 |
| D=64 S=2048 BH=128 non-causal | cudnn | 0.9140 (0.9139-0.9141; 0.01 %) | 0.9122 (0.9121-0.9122; 0.02 %) | 0.9120 (0.9119-0.9124; 0.06 %) | -0.21 % (exceeds, apart) | -0.19 % (exceeds, apart) | -0.02 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=2048 BH=128 non-causal | efficient | 1.1752 (1.1751-1.1756; 0.04 %) | 1.1680 (1.1677-1.1692; 0.13 %) | 1.1682 (1.1678-1.1749; 0.61 %) | -0.59 % (within, apart) | -0.61 % (exceeds, apart) | +0.01 % (within, overlap) | 2655 / 2415 / 2415 |
| D=64 S=2048 BH=128 non-causal | epilogue_flash | 0.9389 (0.9330-0.9472; 1.52 %) | 0.9332 (0.9305-0.9455; 1.60 %) | 0.9379 (0.9309-0.9457; 1.58 %) | -0.10 % (within, overlap) | -0.61 % (within, overlap) | +0.51 % (within, overlap) | 2625 / 2625 / 2625 |
| D=64 S=2048 BH=128 non-causal | flash | 0.8867 (0.8719-0.8870; 1.71 %) | 0.8822 (0.8715-0.8861; 1.66 %) | 0.8819 (0.8716-0.8909; 2.19 %) | -0.54 % (within, overlap) | -0.51 % (within, overlap) | -0.03 % (within, overlap) | 2595 / 2655 / 2610 |
| D=64 S=2048 BH=128 non-causal | flash_attn | 0.8919 (0.8918-0.8930; 0.13 %) | 0.8900 (0.8896-0.8901; 0.06 %) | 0.8902 (0.8899-0.8915; 0.18 %) | -0.19 % (exceeds, apart) | -0.21 % (exceeds, apart) | +0.02 % (within, overlap) | 2670 / 2670 / 2655 |
| D=64 S=2048 BH=128 non-causal | math | 22.6169 (22.6134-22.6324; 0.08 %) | 22.6046 (22.5976-22.6057; 0.04 %) | 22.6070 (22.6047-22.6094; 0.02 %) | -0.04 % (within, apart) | -0.05 % (within, apart) | +0.01 % (within, overlap) | 2670 / 2670 / 2670 |
| D=64 S=2048 BH=128 non-causal | triton | 0.8648 (0.8640-0.8656; 0.18 %) | 0.8642 (0.8640-0.8643; 0.04 %) | 0.8637 (0.8631-0.8649; 0.21 %) | -0.14 % (within, overlap) | -0.07 % (within, overlap) | -0.06 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 non-causal | cudnn | 1.7945 (1.7942-1.7967; 0.14 %) | 1.7942 (1.7931-1.7945; 0.08 %) | 1.7934 (1.7919-1.7940; 0.12 %) | -0.07 % (within, apart) | -0.02 % (within, overlap) | -0.05 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 non-causal | efficient | 2.3110 (2.3096-2.3219; 0.53 %) | 2.3106 (2.3079-2.3125; 0.20 %) | 2.3103 (2.3001-2.3104; 0.45 %) | -0.03 % (within, overlap) | -0.02 % (within, overlap) | -0.01 % (within, overlap) | 2415 / 2415 / 2430 |
| D=64 S=4096 BH=64 non-causal | epilogue_flash | 1.8053 (1.8015-1.8065; 0.28 %) | 1.7953 (1.7892-1.7965; 0.41 %) | 1.7938 (1.7899-1.7950; 0.28 %) | -0.63 % (exceeds, apart) | -0.55 % (exceeds, apart) | -0.08 % (within, overlap) | 2640 / 2625 / 2625 |
| D=64 S=4096 BH=64 non-causal | flash | 1.7491 (1.7339-1.7504; 0.94 %) | 1.7419 (1.7309-1.7419; 0.63 %) | 1.7408 (1.7319-1.7446; 0.73 %) | -0.48 % (within, overlap) | -0.42 % (within, overlap) | -0.06 % (within, overlap) | 2625 / 2655 / 2655 |
| D=64 S=4096 BH=64 non-causal | flash_attn | 1.7678 (1.7670-1.7682; 0.07 %) | 1.7665 (1.7662-1.7672; 0.05 %) | 1.7664 (1.7662-1.7697; 0.20 %) | -0.08 % (within, overlap) | -0.07 % (exceeds, overlap) | -0.00 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 non-causal | math | 44.0153 (44.0137-44.0196; 0.01 %) | 44.0031 (43.9952-44.0050; 0.02 %) | 44.0069 (44.0005-44.0095; 0.02 %) | -0.02 % (within, apart) | -0.03 % (exceeds, apart) | +0.01 % (within, overlap) | 2670 / 2625 / 2670 |
| D=64 S=4096 BH=64 non-causal | triton | 1.7133 (1.7118-1.7137; 0.11 %) | 1.7140 (1.7138-1.7140; 0.01 %) | 1.7134 (1.7119-1.7136; 0.10 %) | +0.00 % (within, overlap) | +0.04 % (within, apart) | -0.03 % (within, apart) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 non-causal | cudnn | 3.5620 (3.5575-3.5622; 0.13 %) | 3.5583 (3.5561-3.5634; 0.20 %) | 3.5588 (3.5572-3.5619; 0.13 %) | -0.09 % (within, overlap) | -0.10 % (within, overlap) | +0.01 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 non-causal | efficient | 4.5915 (4.5902-4.5959; 0.12 %) | 4.5884 (4.5779-4.5890; 0.24 %) | 4.5881 (4.5668-4.5884; 0.47 %) | -0.07 % (within, apart) | -0.07 % (within, apart) | -0.01 % (within, overlap) | 2415 / 2430 / 2430 |
| D=64 S=8192 BH=32 non-causal | epilogue_flash | 3.5127 (3.5118-3.5225; 0.30 %) | 3.5082 (3.5054-3.5113; 0.17 %) | 3.5079 (3.5076-3.5084; 0.02 %) | -0.14 % (within, apart) | -0.13 % (within, apart) | -0.01 % (within, overlap) | 2640 / 2655 / 2655 |
| D=64 S=8192 BH=32 non-causal | flash | 3.4542 (3.4537-3.4706; 0.49 %) | 3.4551 (3.4519-3.4576; 0.16 %) | 3.4543 (3.4534-3.4544; 0.03 %) | +0.00 % (within, overlap) | +0.03 % (within, overlap) | -0.02 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 non-causal | flash_attn | 3.5238 (3.5212-3.5268; 0.16 %) | 3.5253 (3.5222-3.5267; 0.13 %) | 3.5228 (3.5225-3.5255; 0.08 %) | -0.03 % (within, overlap) | +0.04 % (within, overlap) | -0.07 % (within, overlap) | 2655 / 2595 / 2595 |
| D=64 S=8192 BH=32 non-causal | triton | 3.4179 (3.4156-3.4188; 0.09 %) | 3.4169 (3.4143-3.4174; 0.09 %) | 3.4153 (3.4146-3.4170; 0.07 %) | -0.08 % (within, overlap) | -0.03 % (within, overlap) | -0.05 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=512 BH=512 causal | cudnn | 0.2174 (0.2170-0.2174; 0.17 %) | 0.2172 (0.2169-0.2175; 0.28 %) | 0.2174 (0.2171-0.2175; 0.15 %) | +0.02 % (within, overlap) | -0.10 % (within, overlap) | +0.12 % (within, overlap) | 2670 / 2670 / 2670 |
| D=64 S=512 BH=512 causal | efficient | 0.2049 (0.2045-0.2067; 1.05 %) | 0.2040 (0.2032-0.2054; 1.04 %) | 0.2036 (0.2032-0.2052; 0.95 %) | -0.61 % (within, overlap) | -0.44 % (within, overlap) | -0.18 % (within, overlap) | 2640 / 2445 / 2430 |
| D=64 S=512 BH=512 causal | epilogue_flash | 0.2344 (0.2344-0.2345; 0.06 %) | 0.2357 (0.2348-0.2359; 0.47 %) | 0.2359 (0.2346-0.2360; 0.62 %) | +0.62 % (within, apart) | +0.57 % (exceeds, apart) | +0.06 % (within, overlap) | 2670 / 2670 / 2670 |
| D=64 S=512 BH=512 causal | flash | 0.1761 (0.1759-0.1780; 1.20 %) | 0.1753 (0.1751-0.1769; 1.01 %) | 0.1754 (0.1752-0.1768; 0.91 %) | -0.42 % (within, overlap) | -0.44 % (within, overlap) | +0.02 % (within, overlap) | 2670 / 2670 / 2670 |
| D=64 S=512 BH=512 causal | flash_attn | 0.1768 (0.1768-0.1770; 0.12 %) | 0.1766 (0.1766-0.1769; 0.18 %) | 0.1766 (0.1766-0.1768; 0.14 %) | -0.11 % (within, apart) | -0.14 % (within, overlap) | +0.02 % (within, overlap) | 2670 / 2670 / 2670 |
| D=64 S=512 BH=512 causal | math | 7.5165 (7.5153-7.5196; 0.06 %) | 7.5127 (7.5126-7.5143; 0.02 %) | 7.5134 (7.5126-7.5181; 0.07 %) | -0.04 % (within, overlap) | -0.05 % (within, apart) | +0.01 % (within, overlap) | 2670 / 2670 / 2670 |
| D=64 S=512 BH=512 causal | triton | 0.1622 (0.1615-0.1625; 0.64 %) | 0.1617 (0.1613-0.1617; 0.26 %) | 0.1617 (0.1613-0.1653; 2.47 %) | -0.31 % (within, overlap) | -0.33 % (within, overlap) | +0.01 % (within, overlap) | 2520 / 2535 / 2535 |
| D=64 S=1024 BH=256 causal | cudnn | 0.3465 (0.3460-0.3466; 0.17 %) | 0.3464 (0.3460-0.3464; 0.12 %) | 0.3459 (0.3459-0.3463; 0.11 %) | -0.17 % (within, overlap) | -0.05 % (within, overlap) | -0.12 % (exceeds, overlap) | 2655 / 2655 / 2670 |
| D=64 S=1024 BH=256 causal | efficient | 0.3609 (0.3564-0.3622; 1.61 %) | 0.3595 (0.3556-0.3597; 1.13 %) | 0.3593 (0.3592-0.3595; 0.08 %) | -0.46 % (within, overlap) | -0.38 % (within, overlap) | -0.08 % (within, overlap) | 2445 / 2445 / 2625 |
| D=64 S=1024 BH=256 causal | epilogue_flash | 0.3439 (0.3434-0.3439; 0.16 %) | 0.3430 (0.3413-0.3431; 0.53 %) | 0.3422 (0.3419-0.3426; 0.21 %) | -0.49 % (exceeds, apart) | -0.25 % (within, apart) | -0.24 % (within, overlap) | 2655 / 2655 / 2670 |
| D=64 S=1024 BH=256 causal | flash | 0.2913 (0.2912-0.2913; 0.05 %) | 0.2893 (0.2890-0.2921; 1.07 %) | 0.2897 (0.2883-0.2904; 0.74 %) | -0.55 % (within, apart) | -0.66 % (within, overlap) | +0.11 % (within, overlap) | 2655 / 2655 / 2670 |
| D=64 S=1024 BH=256 causal | flash_attn | 0.2915 (0.2909-0.2925; 0.55 %) | 0.2915 (0.2909-0.2926; 0.59 %) | 0.2914 (0.2910-0.2927; 0.57 %) | -0.05 % (within, overlap) | -0.02 % (within, overlap) | -0.03 % (within, overlap) | 2655 / 2670 / 2655 |
| D=64 S=1024 BH=256 causal | math | 14.0948 (14.0911-14.0959; 0.03 %) | 14.0892 (14.0825-14.0901; 0.05 %) | 14.0908 (14.0905-14.0920; 0.01 %) | -0.03 % (within, overlap) | -0.04 % (within, apart) | +0.01 % (within, apart) | 2670 / 2670 / 2670 |
| D=64 S=1024 BH=256 causal | triton | 0.2838 (0.2830-0.2838; 0.29 %) | 0.2834 (0.2833-0.2840; 0.25 %) | 0.2854 (0.2837-0.2855; 0.64 %) | +0.58 % (within, overlap) | -0.11 % (within, overlap) | +0.69 % (exceeds, overlap) | 2505 / 2520 / 2520 |
| D=64 S=2048 BH=128 causal | cudnn | 0.6133 (0.6130-0.6135; 0.07 %) | 0.6130 (0.6122-0.6131; 0.13 %) | 0.6121 (0.6115-0.6132; 0.27 %) | -0.20 % (within, overlap) | -0.05 % (within, overlap) | -0.15 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=2048 BH=128 causal | efficient | 0.6611 (0.6598-0.6618; 0.31 %) | 0.6588 (0.6576-0.6595; 0.28 %) | 0.6588 (0.6583-0.6599; 0.24 %) | -0.34 % (exceeds, overlap) | -0.33 % (exceeds, apart) | -0.00 % (within, overlap) | 2445 / 2460 / 2460 |
| D=64 S=2048 BH=128 causal | epilogue_flash | 0.5837 (0.5835-0.5843; 0.14 %) | 0.5834 (0.5829-0.5848; 0.33 %) | 0.5838 (0.5837-0.5851; 0.23 %) | +0.02 % (within, overlap) | -0.05 % (within, overlap) | +0.06 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=2048 BH=128 causal | flash | 0.5298 (0.5292-0.5301; 0.17 %) | 0.5298 (0.5294-0.5298; 0.07 %) | 0.5295 (0.5293-0.5304; 0.21 %) | -0.05 % (within, overlap) | +0.01 % (within, overlap) | -0.06 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=2048 BH=128 causal | flash_attn | 0.5307 (0.5302-0.5312; 0.18 %) | 0.5307 (0.5305-0.5308; 0.06 %) | 0.5302 (0.5299-0.5307; 0.16 %) | -0.10 % (within, overlap) | -0.00 % (within, overlap) | -0.09 % (within, overlap) | 2670 / 2670 / 2670 |
| D=64 S=2048 BH=128 causal | math | 27.3115 (27.2989-27.3129; 0.05 %) | 27.4884 (27.3236-27.4972; 0.63 %) | 27.4918 (27.3318-27.5051; 0.63 %) | +0.66 % (exceeds, apart) | +0.65 % (exceeds, apart) | +0.01 % (within, overlap) | 2670 / 2670 / 2670 |
| D=64 S=2048 BH=128 causal | triton | 0.5306 (0.5306-0.5310; 0.08 %) | 0.5277 (0.5276-0.5280; 0.07 %) | 0.5276 (0.5276-0.5284; 0.15 %) | -0.56 % (exceeds, apart) | -0.55 % (exceeds, apart) | -0.01 % (within, overlap) | 2535 / 2535 / 2550 |
| D=64 S=4096 BH=64 causal | cudnn | 1.1464 (1.1462-1.1465; 0.03 %) | 1.1462 (1.1461-1.1465; 0.03 %) | 1.1461 (1.1448-1.1462; 0.11 %) | -0.03 % (within, apart) | -0.01 % (within, overlap) | -0.01 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 causal | efficient | 1.2674 (1.2655-1.3087; 3.41 %) | 1.2682 (1.2663-1.2963; 2.36 %) | 1.2683 (1.2671-1.2998; 2.58 %) | +0.07 % (within, overlap) | +0.06 % (within, overlap) | +0.00 % (within, overlap) | 2505 / 2475 / 2475 |
| D=64 S=4096 BH=64 causal | epilogue_flash | 1.0677 (1.0667-1.0692; 0.23 %) | 1.0684 (1.0669-1.0686; 0.16 %) | 1.0680 (1.0676-1.0693; 0.17 %) | +0.03 % (within, overlap) | +0.07 % (within, overlap) | -0.04 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 causal | flash | 1.0130 (1.0124-1.0132; 0.08 %) | 1.0119 (1.0118-1.0124; 0.06 %) | 1.0133 (1.0128-1.0136; 0.08 %) | +0.03 % (within, overlap) | -0.11 % (exceeds, apart) | +0.14 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=64 S=4096 BH=64 causal | flash_attn | 1.0106 (1.0103-1.0117; 0.14 %) | 1.0099 (1.0079-1.0116; 0.37 %) | 1.0103 (1.0091-1.0117; 0.26 %) | -0.03 % (within, overlap) | -0.08 % (within, overlap) | +0.05 % (within, overlap) | 2655 / 2670 / 2670 |
| D=64 S=4096 BH=64 causal | math | 57.7394 (57.7343-57.7401; 0.01 %) | 57.7324 (57.7263-57.7345; 0.01 %) | 57.7326 (57.7263-57.7404; 0.02 %) | -0.01 % (within, overlap) | -0.01 % (within, overlap) | +0.00 % (within, overlap) | 2670 / 2670 / 2670 |
| D=64 S=4096 BH=64 causal | triton | 1.0224 (1.0211-1.0240; 0.28 %) | 1.0170 (1.0169-1.0177; 0.07 %) | 1.0172 (1.0169-1.0176; 0.07 %) | -0.51 % (exceeds, apart) | -0.52 % (exceeds, apart) | +0.01 % (within, overlap) | 2550 / 2550 / 2565 |
| D=64 S=8192 BH=32 causal | cudnn | 2.2095 (2.2088-2.2135; 0.21 %) | 2.2103 (2.2090-2.2132; 0.19 %) | 2.2112 (2.2105-2.2150; 0.20 %) | +0.08 % (within, overlap) | +0.04 % (within, overlap) | +0.04 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 causal | efficient | 2.4857 (2.4784-2.4868; 0.34 %) | 2.4772 (2.4728-2.4798; 0.28 %) | 2.4794 (2.4724-2.4817; 0.38 %) | -0.25 % (within, overlap) | -0.34 % (exceeds, overlap) | +0.09 % (within, overlap) | 2475 / 2490 / 2490 |
| D=64 S=8192 BH=32 causal | epilogue_flash | 2.0400 (2.0371-2.0416; 0.22 %) | 2.0370 (2.0348-2.0386; 0.19 %) | 2.0385 (2.0380-2.0386; 0.03 %) | -0.07 % (within, overlap) | -0.15 % (within, overlap) | +0.08 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 causal | flash | 1.9821 (1.9818-1.9836; 0.09 %) | 1.9825 (1.9805-1.9843; 0.20 %) | 1.9850 (1.9820-1.9851; 0.16 %) | +0.14 % (within, overlap) | +0.02 % (within, overlap) | +0.13 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 causal | flash_attn | 1.9732 (1.9731-1.9743; 0.06 %) | 1.9756 (1.9698-1.9756; 0.29 %) | 1.9729 (1.9699-1.9736; 0.19 %) | -0.02 % (within, overlap) | +0.12 % (within, overlap) | -0.14 % (within, overlap) | 2655 / 2655 / 2655 |
| D=64 S=8192 BH=32 causal | triton | 1.9989 (1.9968-1.9999; 0.15 %) | 1.9968 (1.9958-1.9979; 0.11 %) | 1.9988 (1.9969-2.0080; 0.56 %) | -0.01 % (within, overlap) | -0.11 % (within, overlap) | +0.10 % (within, overlap) | 2565 / 2565 / 2610 |
| D=128 S=512 BH=512 non-causal | cudnn | 0.4953 (0.4947-0.4957; 0.19 %) | 0.4950 (0.4950-0.4950; 0.01 %) | 0.4950 (0.4944-0.4953; 0.19 %) | -0.06 % (within, overlap) | -0.05 % (within, overlap) | -0.00 % (within, overlap) | 2670 / 2670 / 2670 |
| D=128 S=512 BH=512 non-causal | efficient | 0.7406 (0.7405-0.7445; 0.53 %) | 0.7360 (0.7325-0.7361; 0.48 %) | 0.7360 (0.7360-0.7361; 0.02 %) | -0.62 % (exceeds, apart) | -0.63 % (exceeds, apart) | +0.01 % (within, overlap) | 2670 / 2670 / 2655 |
| D=128 S=512 BH=512 non-causal | epilogue_flash | 0.6063 (0.6025-0.6119; 1.55 %) | 0.6056 (0.6016-0.6109; 1.53 %) | 0.6039 (0.6017-0.6107; 1.49 %) | -0.40 % (within, overlap) | -0.13 % (within, overlap) | -0.27 % (within, overlap) | 2655 / 2610 / 2640 |
| D=128 S=512 BH=512 non-causal | flash | 0.4818 (0.4721-0.4837; 2.39 %) | 0.4810 (0.4698-0.4828; 2.70 %) | 0.4811 (0.4718-0.4830; 2.33 %) | -0.15 % (within, overlap) | -0.16 % (within, overlap) | +0.01 % (within, overlap) | 2625 / 2610 / 2550 |
| D=128 S=512 BH=512 non-causal | flash_attn | 0.4642 (0.4637-0.4653; 0.35 %) | 0.4635 (0.4621-0.4637; 0.36 %) | 0.4636 (0.4623-0.4640; 0.37 %) | -0.13 % (within, overlap) | -0.16 % (within, overlap) | +0.03 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=512 BH=512 non-causal | math | 7.3479 (7.3469-7.3531; 0.08 %) | 7.3446 (7.3444-7.3468; 0.03 %) | 7.3472 (7.3442-7.3483; 0.06 %) | -0.01 % (within, overlap) | -0.04 % (within, apart) | +0.04 % (within, overlap) | 2670 / 2670 / 2670 |
| D=128 S=512 BH=512 non-causal | triton | 0.4734 (0.4723-0.4737; 0.31 %) | 0.4712 (0.4710-0.4715; 0.10 %) | 0.4711 (0.4710-0.4711; 0.03 %) | -0.49 % (exceeds, apart) | -0.46 % (exceeds, apart) | -0.03 % (within, overlap) | 2655 / 2625 / 2655 |
| D=128 S=1024 BH=256 non-causal | cudnn | 0.9268 (0.9253-0.9270; 0.18 %) | 0.9257 (0.9256-0.9259; 0.03 %) | 0.9253 (0.9238-0.9265; 0.29 %) | -0.17 % (within, overlap) | -0.12 % (within, overlap) | -0.05 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=1024 BH=256 non-causal | efficient | 1.3960 (1.3952-1.3978; 0.18 %) | 1.3959 (1.3948-1.3960; 0.09 %) | 1.3953 (1.3949-1.3956; 0.06 %) | -0.05 % (within, overlap) | -0.01 % (within, overlap) | -0.04 % (within, overlap) | 2670 / 2655 / 2655 |
| D=128 S=1024 BH=256 non-causal | epilogue_flash | 1.0247 (1.0235-1.0328; 0.90 %) | 1.0254 (1.0244-1.0254; 0.09 %) | 1.0255 (1.0231-1.0282; 0.50 %) | +0.08 % (within, overlap) | +0.07 % (within, overlap) | +0.01 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=1024 BH=256 non-causal | flash | 0.8992 (0.8905-0.8995; 1.00 %) | 0.8983 (0.8891-0.9039; 1.64 %) | 0.8982 (0.8890-0.8993; 1.14 %) | -0.12 % (within, overlap) | -0.11 % (within, overlap) | -0.01 % (within, overlap) | 2640 / 2655 / 2625 |
| D=128 S=1024 BH=256 non-causal | flash_attn | 0.8815 (0.8809-0.8817; 0.09 %) | 0.8816 (0.8813-0.8821; 0.09 %) | 0.8816 (0.8811-0.8819; 0.10 %) | +0.01 % (within, overlap) | +0.01 % (within, overlap) | -0.01 % (within, overlap) | 2670 / 2655 / 2655 |
| D=128 S=1024 BH=256 non-causal | math | 13.0036 (13.0018-13.0117; 0.08 %) | 12.9971 (12.9855-13.0009; 0.12 %) | 12.9979 (12.9888-12.9992; 0.08 %) | -0.04 % (within, apart) | -0.05 % (within, apart) | +0.01 % (within, overlap) | 2670 / 2655 / 2670 |
| D=128 S=1024 BH=256 non-causal | triton | 0.8851 (0.8851-0.8875; 0.27 %) | 0.8836 (0.8831-0.8839; 0.09 %) | 0.8834 (0.8831-0.8839; 0.08 %) | -0.19 % (within, apart) | -0.18 % (within, apart) | -0.02 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=2048 BH=128 non-causal | cudnn | 1.7942 (1.7937-1.7963; 0.15 %) | 1.7940 (1.7932-1.7956; 0.13 %) | 1.7942 (1.7933-1.7942; 0.05 %) | -0.00 % (within, overlap) | -0.01 % (within, overlap) | +0.01 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=2048 BH=128 non-causal | efficient | 2.7368 (2.7365-2.7378; 0.05 %) | 2.7370 (2.7334-2.7378; 0.16 %) | 2.7371 (2.7316-2.7372; 0.20 %) | +0.01 % (within, overlap) | +0.01 % (within, overlap) | +0.00 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=2048 BH=128 non-causal | epilogue_flash | 1.8829 (1.8821-1.8832; 0.06 %) | 1.8821 (1.8818-1.8836; 0.10 %) | 1.8831 (1.8826-1.8837; 0.06 %) | +0.01 % (within, overlap) | -0.04 % (within, overlap) | +0.05 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=2048 BH=128 non-causal | flash | 1.7491 (1.7479-1.7510; 0.18 %) | 1.7488 (1.7475-1.7502; 0.15 %) | 1.7491 (1.7489-1.7504; 0.09 %) | -0.00 % (within, overlap) | -0.02 % (within, overlap) | +0.02 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=2048 BH=128 non-causal | flash_attn | 1.7364 (1.7361-1.7374; 0.07 %) | 1.7354 (1.7349-1.7366; 0.09 %) | 1.7358 (1.7358-1.7364; 0.03 %) | -0.03 % (within, overlap) | -0.06 % (within, overlap) | +0.02 % (within, overlap) | 2655 / 2655 / 2670 |
| D=128 S=2048 BH=128 non-causal | math | 24.3826 (24.3682-24.3980; 0.12 %) | 24.3551 (24.3367-24.3667; 0.12 %) | 24.3644 (24.3426-24.3663; 0.10 %) | -0.07 % (within, apart) | -0.11 % (within, apart) | +0.04 % (within, overlap) | 2670 / 2670 / 2670 |
| D=128 S=2048 BH=128 non-causal | triton | 1.7238 (1.7236-1.7249; 0.08 %) | 1.7237 (1.7235-1.7249; 0.08 %) | 1.7245 (1.7238-1.7247; 0.05 %) | +0.04 % (within, overlap) | -0.00 % (within, overlap) | +0.04 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=4096 BH=64 non-causal | cudnn | 3.5367 (3.5332-3.5413; 0.23 %) | 3.5361 (3.5339-3.5382; 0.12 %) | 3.5330 (3.5329-3.5368; 0.11 %) | -0.10 % (within, overlap) | -0.02 % (within, overlap) | -0.09 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=4096 BH=64 non-causal | efficient | 5.4213 (5.4204-5.4215; 0.02 %) | 5.4173 (5.4160-5.4201; 0.07 %) | 5.4170 (5.4154-5.4172; 0.03 %) | -0.08 % (exceeds, apart) | -0.07 % (within, apart) | -0.01 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=4096 BH=64 non-causal | epilogue_flash | 3.6124 (3.6118-3.6153; 0.10 %) | 3.6080 (3.6079-3.6082; 0.01 %) | 3.6093 (3.6080-3.6105; 0.07 %) | -0.08 % (within, apart) | -0.12 % (exceeds, apart) | +0.04 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=4096 BH=64 non-causal | flash | 3.4788 (3.4782-3.4816; 0.10 %) | 3.4736 (3.4731-3.4739; 0.02 %) | 3.4741 (3.4731-3.4765; 0.10 %) | -0.14 % (exceeds, apart) | -0.15 % (exceeds, apart) | +0.01 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=4096 BH=64 non-causal | flash_attn | 3.4561 (3.4557-3.4564; 0.02 %) | 3.4532 (3.4526-3.4558; 0.09 %) | 3.4555 (3.4529-3.4559; 0.09 %) | -0.02 % (within, overlap) | -0.08 % (within, overlap) | +0.07 % (within, overlap) | 2655 / 2670 / 2655 |
| D=128 S=4096 BH=64 non-causal | math | 46.9001 (46.9000-46.9161; 0.03 %) | 46.8919 (46.8783-46.9049; 0.06 %) | 46.8970 (46.8569-46.9042; 0.10 %) | -0.01 % (within, overlap) | -0.02 % (within, overlap) | +0.01 % (within, overlap) | 2655 / 2670 / 2580 |
| D=128 S=4096 BH=64 non-causal | triton | 3.4148 (3.4137-3.4178; 0.12 %) | 3.4095 (3.4091-3.4114; 0.07 %) | 3.4108 (3.4083-3.4120; 0.11 %) | -0.12 % (within, apart) | -0.15 % (exceeds, apart) | +0.04 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=8192 BH=32 non-causal | cudnn | 7.0216 (7.0106-7.0280; 0.25 %) | 7.0136 (7.0120-7.0168; 0.07 %) | 7.0081 (7.0080-7.0112; 0.05 %) | -0.19 % (within, overlap) | -0.11 % (within, overlap) | -0.08 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=128 S=8192 BH=32 non-causal | efficient | 10.7369 (10.7352-10.7371; 0.02 %) | 10.7359 (10.7354-10.7392; 0.04 %) | 10.7333 (10.7328-10.7337; 0.01 %) | -0.03 % (exceeds, apart) | -0.01 % (within, overlap) | -0.02 % (within, apart) | 2655 / 2655 / 2655 |
| D=128 S=8192 BH=32 non-causal | epilogue_flash | 7.0643 (7.0634-7.0714; 0.11 %) | 7.0774 (7.0636-7.0785; 0.21 %) | 7.0643 (7.0634-7.0657; 0.03 %) | +0.00 % (within, overlap) | +0.19 % (within, overlap) | -0.19 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=8192 BH=32 non-causal | flash | 6.9310 (6.9298-6.9385; 0.13 %) | 6.9308 (6.9304-6.9431; 0.18 %) | 6.9306 (6.9286-6.9312; 0.04 %) | -0.00 % (within, overlap) | -0.00 % (within, overlap) | -0.00 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=8192 BH=32 non-causal | flash_attn | 6.8902 (6.8889-6.8943; 0.08 %) | 6.8919 (6.8831-6.8941; 0.16 %) | 6.8858 (6.8847-6.8864; 0.02 %) | -0.06 % (within, apart) | +0.02 % (within, overlap) | -0.09 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=8192 BH=32 non-causal | triton | 6.7965 (6.7891-6.7966; 0.11 %) | 6.7977 (6.7963-6.8016; 0.08 %) | 6.7887 (6.7875-6.7894; 0.03 %) | -0.12 % (exceeds, overlap) | +0.02 % (within, overlap) | -0.13 % (exceeds, apart) | 2655 / 2655 / 2655 |
| D=128 S=512 BH=512 causal | cudnn | 0.3415 (0.3414-0.3416; 0.04 %) | 0.3405 (0.3404-0.3406; 0.06 %) | 0.3406 (0.3404-0.3409; 0.13 %) | -0.27 % (exceeds, apart) | -0.28 % (exceeds, apart) | +0.01 % (within, overlap) | 2670 / 2670 / 2670 |
| D=128 S=512 BH=512 causal | efficient | 0.4823 (0.4819-0.4824; 0.10 %) | 0.4794 (0.4793-0.4797; 0.09 %) | 0.4795 (0.4794-0.4797; 0.06 %) | -0.57 % (exceeds, apart) | -0.59 % (exceeds, apart) | +0.02 % (within, overlap) | 2610 / 2595 / 2655 |
| D=128 S=512 BH=512 causal | epilogue_flash | 0.4574 (0.4570-0.4574; 0.10 %) | 0.4570 (0.4561-0.4571; 0.24 %) | 0.4570 (0.4564-0.4574; 0.21 %) | -0.10 % (within, overlap) | -0.09 % (within, overlap) | -0.00 % (within, overlap) | 2580 / 2595 / 2595 |
| D=128 S=512 BH=512 causal | flash | 0.3165 (0.3165-0.3171; 0.20 %) | 0.3171 (0.3169-0.3174; 0.16 %) | 0.3174 (0.3169-0.3175; 0.17 %) | +0.26 % (exceeds, overlap) | +0.19 % (within, overlap) | +0.07 % (within, overlap) | 2565 / 2565 / 2550 |
| D=128 S=512 BH=512 causal | flash_attn | 0.3138 (0.3137-0.3140; 0.11 %) | 0.3140 (0.3138-0.3141; 0.09 %) | 0.3140 (0.3140-0.3141; 0.04 %) | +0.07 % (within, overlap) | +0.06 % (within, overlap) | +0.01 % (within, overlap) | 2625 / 2625 / 2670 |
| D=128 S=512 BH=512 causal | math | 8.5195 (8.5166-8.5241; 0.09 %) | 8.5171 (8.5156-8.5211; 0.06 %) | 8.5160 (8.5125-8.5189; 0.08 %) | -0.04 % (within, overlap) | -0.03 % (within, overlap) | -0.01 % (within, overlap) | 2670 / 2670 / 2670 |
| D=128 S=512 BH=512 causal | triton | 0.3462 (0.3461-0.3464; 0.08 %) | 0.3454 (0.3452-0.3460; 0.24 %) | 0.3453 (0.3450-0.3455; 0.13 %) | -0.27 % (exceeds, apart) | -0.25 % (exceeds, apart) | -0.01 % (within, overlap) | 2670 / 2655 / 2655 |
| D=128 S=1024 BH=256 causal | cudnn | 0.5745 (0.5744-0.5746; 0.02 %) | 0.5743 (0.5743-0.5744; 0.03 %) | 0.5743 (0.5743-0.5743; 0.01 %) | -0.03 % (exceeds, apart) | -0.03 % (exceeds, overlap) | +0.01 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=1024 BH=256 causal | efficient | 0.8116 (0.8115-0.8118; 0.04 %) | 0.8112 (0.8111-0.8112; 0.01 %) | 0.8111 (0.8109-0.8113; 0.05 %) | -0.06 % (exceeds, apart) | -0.05 % (exceeds, apart) | -0.01 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=1024 BH=256 causal | epilogue_flash | 0.6492 (0.6486-0.6506; 0.31 %) | 0.6493 (0.6486-0.6493; 0.12 %) | 0.6502 (0.6474-0.6505; 0.48 %) | +0.16 % (within, overlap) | +0.01 % (within, overlap) | +0.15 % (within, overlap) | 2550 / 2550 / 2550 |
| D=128 S=1024 BH=256 causal | flash | 0.5347 (0.5338-0.5350; 0.22 %) | 0.5317 (0.5316-0.5344; 0.53 %) | 0.5320 (0.5317-0.5349; 0.59 %) | -0.50 % (within, overlap) | -0.56 % (exceeds, overlap) | +0.06 % (within, overlap) | 2475 / 2535 / 2490 |
| D=128 S=1024 BH=256 causal | flash_attn | 0.5123 (0.5122-0.5130; 0.14 %) | 0.5116 (0.5114-0.5118; 0.07 %) | 0.5120 (0.5116-0.5122; 0.13 %) | -0.07 % (within, apart) | -0.14 % (exceeds, apart) | +0.07 % (within, overlap) | 2670 / 2595 / 2618 |
| D=128 S=1024 BH=256 causal | math | 15.3221 (15.3133-15.3284; 0.10 %) | 15.3050 (15.3004-15.3120; 0.08 %) | 15.3120 (15.3119-15.3187; 0.04 %) | -0.07 % (within, overlap) | -0.11 % (exceeds, apart) | +0.05 % (within, overlap) | 2670 / 2670 / 2670 |
| D=128 S=1024 BH=256 causal | triton | 0.5759 (0.5758-0.5760; 0.05 %) | 0.5763 (0.5760-0.5768; 0.15 %) | 0.5760 (0.5758-0.5762; 0.06 %) | +0.03 % (within, overlap) | +0.07 % (within, overlap) | -0.04 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=2048 BH=128 causal | cudnn | 1.0440 (1.0431-1.0443; 0.11 %) | 1.0440 (1.0439-1.0444; 0.05 %) | 1.0440 (1.0439-1.0441; 0.02 %) | -0.00 % (within, overlap) | -0.00 % (within, overlap) | +0.00 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=2048 BH=128 causal | efficient | 1.4949 (1.4942-1.4950; 0.05 %) | 1.4938 (1.4937-1.4947; 0.07 %) | 1.4944 (1.4940-1.4944; 0.03 %) | -0.03 % (within, overlap) | -0.08 % (exceeds, overlap) | +0.04 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=2048 BH=128 causal | epilogue_flash | 1.1149 (1.1087-1.1170; 0.74 %) | 1.1146 (1.1033-1.1152; 1.07 %) | 1.1123 (1.0995-1.1160; 1.49 %) | -0.23 % (within, overlap) | -0.03 % (within, overlap) | -0.20 % (within, overlap) | 2565 / 2580 / 2565 |
| D=128 S=2048 BH=128 causal | flash | 0.9901 (0.9855-0.9918; 0.64 %) | 0.9806 (0.9799-0.9901; 1.04 %) | 0.9820 (0.9812-0.9913; 1.02 %) | -0.82 % (within, overlap) | -0.96 % (within, overlap) | +0.14 % (within, overlap) | 2565 / 2565 / 2565 |
| D=128 S=2048 BH=128 causal | flash_attn | 0.9553 (0.9550-0.9770; 2.29 %) | 0.9566 (0.9541-0.9776; 2.45 %) | 0.9548 (0.9496-0.9760; 2.77 %) | -0.05 % (within, overlap) | +0.14 % (within, overlap) | -0.19 % (within, overlap) | 2625 / 2625 / 2625 |
| D=128 S=2048 BH=128 causal | math | 29.0771 (29.0610-29.0827; 0.07 %) | 29.0357 (29.0350-29.0444; 0.03 %) | 29.0522 (29.0437-29.0604; 0.06 %) | -0.09 % (exceeds, apart) | -0.14 % (exceeds, apart) | +0.06 % (within, overlap) | 2670 / 2670 / 2670 |
| D=128 S=2048 BH=128 causal | triton | 1.0618 (1.0617-1.0631; 0.13 %) | 1.0620 (1.0614-1.0634; 0.18 %) | 1.0636 (1.0628-1.0653; 0.23 %) | +0.16 % (within, overlap) | +0.01 % (within, overlap) | +0.15 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=4096 BH=64 causal | cudnn | 1.9826 (1.9826-1.9827; 0.01 %) | 1.9813 (1.9807-1.9817; 0.05 %) | 1.9813 (1.9813-1.9817; 0.02 %) | -0.07 % (exceeds, apart) | -0.07 % (exceeds, apart) | +0.00 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=4096 BH=64 causal | efficient | 2.8592 (2.8591-2.8592; 0.01 %) | 2.8561 (2.8560-2.8563; 0.01 %) | 2.8562 (2.8562-2.8564; 0.01 %) | -0.11 % (exceeds, apart) | -0.11 % (exceeds, apart) | +0.00 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=4096 BH=64 causal | epilogue_flash | 2.0377 (2.0068-2.0402; 1.64 %) | 2.0281 (2.0084-2.0312; 1.13 %) | 2.0323 (2.0105-2.0330; 1.11 %) | -0.27 % (within, overlap) | -0.47 % (within, overlap) | +0.20 % (within, overlap) | 2610 / 2580 / 2610 |
| D=128 S=4096 BH=64 causal | flash | 1.8829 (1.8790-1.8884; 0.50 %) | 1.8794 (1.8623-1.8860; 1.26 %) | 1.8806 (1.8772-1.8852; 0.42 %) | -0.12 % (within, overlap) | -0.19 % (within, overlap) | +0.06 % (within, overlap) | 2610 / 2595 / 2625 |
| D=128 S=4096 BH=64 causal | flash_attn | 1.8497 (1.8462-1.8514; 0.28 %) | 1.8425 (1.8382-1.8434; 0.28 %) | 1.8422 (1.8411-1.8444; 0.18 %) | -0.41 % (exceeds, apart) | -0.39 % (exceeds, apart) | -0.02 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=4096 BH=64 causal | math | 60.6121 (60.5910-60.6251; 0.06 %) | 60.5876 (60.5856-60.5986; 0.02 %) | 60.6037 (60.5611-60.6163; 0.09 %) | -0.01 % (within, overlap) | -0.04 % (within, overlap) | +0.03 % (within, overlap) | 2610 / 2670 / 2670 |
| D=128 S=4096 BH=64 causal | triton | 2.0430 (2.0408-2.0434; 0.13 %) | 2.0453 (2.0448-2.0462; 0.07 %) | 2.0453 (2.0409-2.0457; 0.23 %) | +0.11 % (within, overlap) | +0.11 % (within, apart) | -0.00 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=8192 BH=32 causal | cudnn | 3.8513 (3.8506-3.8523; 0.04 %) | 3.8521 (3.8519-3.8570; 0.13 %) | 3.8502 (3.8501-3.8503; 0.00 %) | -0.03 % (within, apart) | +0.02 % (within, overlap) | -0.05 % (within, apart) | 2655 / 2655 / 2655 |
| D=128 S=8192 BH=32 causal | efficient | 5.5716 (5.5702-5.5732; 0.05 %) | 5.5746 (5.5741-5.5812; 0.13 %) | 5.5727 (5.5721-5.5729; 0.01 %) | +0.02 % (within, overlap) | +0.05 % (within, apart) | -0.03 % (within, apart) | 2655 / 2655 / 2655 |
| D=128 S=8192 BH=32 causal | epilogue_flash | 3.8313 (3.8228-3.8647; 1.09 %) | 3.8269 (3.8143-3.8522; 0.99 %) | 3.8355 (3.8241-3.8389; 0.39 %) | +0.11 % (within, overlap) | -0.12 % (within, overlap) | +0.23 % (within, overlap) | 2580 / 2595 / 2580 |
| D=128 S=8192 BH=32 causal | flash | 3.6704 (3.6694-3.7245; 1.50 %) | 3.6652 (3.6628-3.7019; 1.07 %) | 3.6618 (3.6598-3.7098; 1.36 %) | -0.23 % (within, overlap) | -0.14 % (within, overlap) | -0.09 % (within, overlap) | 2640 / 2655 / 2655 |
| D=128 S=8192 BH=32 causal | flash_attn | 3.6405 (3.6373-3.6495; 0.33 %) | 3.6340 (3.6317-3.6365; 0.13 %) | 3.6348 (3.6318-3.6357; 0.11 %) | -0.16 % (within, apart) | -0.18 % (within, apart) | +0.02 % (within, overlap) | 2655 / 2655 / 2655 |
| D=128 S=8192 BH=32 causal | triton | 3.9846 (3.9842-3.9902; 0.15 %) | 3.9842 (3.9835-3.9970; 0.34 %) | 3.9834 (3.9825-4.0137; 0.79 %) | -0.03 % (within, overlap) | -0.01 % (within, overlap) | -0.02 % (within, overlap) | 2655 / 2655 / 2655 |

