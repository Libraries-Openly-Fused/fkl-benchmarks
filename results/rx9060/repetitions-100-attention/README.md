# RX 9060: flash attention, the mean of 100 repetitions, whole call and GPU time (2027-01-01)

The flash attention experiment of the paper (E16) on an AMD GPU: bf16, fp16 and fp8 products, the affine step after the attention, and K and V stored in one byte, for FKL and for the libraries that this GPU has.
The program is `attention-rocm/`; its README says what every row runs. This record has both times of every row, from the same night.

- **Whole call:** wall time of a block of calls between two HIP events, divided by the calls. No profiler is in the process.
- **GPU time** of a call: the time in which at least one of its operations runs on the GPU. Without overlap it is the sum of the durations. From rocprofiler-sdk, in starts of their own (`common/gpu_time.h`).

It implements Oscar's order of 29 December 2026 ("We need the same experiments on the amd card, except for the clusters that amd does not have"), passed on word for word by the coordinator.

| | |
|---|---|
| window | 2027-01-01T23:00:01+01:00 to 2027-01-02T05:41:57+01:00, ten starts: call/run1, gpu/run1, call/run2, ... The runs 2 and 4 go through the rows backwards; all exit 0, no other job seen by the sampler |
| rows | 853 rows and points with both times, the same in all ten starts; 4 without a time (MIGraphX, fp8 products, S 8192); 6 untimed check rows |
| values | 853 x 2 series of exactly 5 x 20, 170,600 values |
| code | fkl-benchmarks 34e8a683167c5f42966b8ce03b44a8e979f8638f, FKL f6c69286c7cb9f82fe7251af457c560cd9382fda, clean checkout; all versions are in `versions.md` |
| repeated or left out | nothing |

## The tables

```
python3 -I results/rx9060/repetitions-100-attention/analysis/make_tables.py . results/rx9060/repetitions-100-attention/starts <new folder>
python3 -I attention-rocm/check_clocks.py results/rx9060/repetitions-100-attention/starts
python3 -I results/rx9060/repetitions-100-attention/code-counts/count_statements.py 390e31f6 --alternatives /dev/null
```

`analysis/tables/` has the output of the first command, `analysis/clocks.txt` that of the second one. The third one counts the code lines of the table below again and ends with exit 0 if they are those of
`code-counts/counts.csv`; 390e31f6 is the commit of this record, and the line numbers in `counts.csv` are those of its sources.

- `summary.txt`: every comparison with its smallest and largest ratio, for both times. `tables/old-and-new.csv`: every point of it.
- `tables/times.csv` and `tables/speedups.csv`: the times and the comparisons in the form of the other records of 100 repetitions, from `scripts/repetitions_tables.py`.
- `rows.csv`: every row and point with both times, the spread of the five starts, the errors against an fp32 attention and the GPU operations per call.
- `facts_d64_c0_s512.csv`: D 64, no mask, S 512: work-groups, registers and memory of every kernel.

## The results

FKL's time divided by the time of the fastest other library, at each of the 20 configurations (D 64 and 128, no mask and causal, S 512 to 8192). Below 1, FKL needs less time. Both times side by side; "largest change" is the
largest difference between the two ratios at one configuration. Means of 100 repetitions.

| | FKL's row | whole call | GPU time | largest change | FKL needs more time at | the fastest other one (whole call), points |
|---|---|--:|--:|---|--:|---|
| bf16 | `mma_raw` | 0.875 to 0.941 | 0.875 to 0.941 | 0.005 (D 64, causal, S 512) | 0 of 20 | CK 20 |
| fp16 | `fkl_fp16` | 0.922 to 1.029 | 0.921 to 1.028 | 0.003 (D 128, no mask, S 4096) | 8 of 20 | CK 20 |
| fp8 | `fkl_fp8` | 0.866 to 1.004 | 0.865 to 1.002 | 0.003 (D 64, causal, S 8192) | 3 of 20 | CK 20 |
| bf16 and the affine step | `mma_epilogue_fused` | 0.667 to 0.907 | 0.665 to 0.907 | 0.002 (D 128, no mask, S 8192) | 0 of 20 | CK 17, MIGraphX 3 |
| K and V in fp8 | `mma_fp8kv_fused` | 0.602 to 0.980 | 0.603 to 0.982 | 0.004 (D 64, no mask, S 4096) | 0 of 20 | CK 20 |
| K and V in int8 | `mma_int8kv_fused` | 0.615 to 1.006 | 0.617 to 1.008 | 0.006 (D 128, causal, S 4096) | 1 of 20 | CK 20 |

CK is Composable Kernel: its own choice or the fastest tile of its template (see below). With the affine step or with K and V in one byte, a GPU kernel of ours runs before or after CK's attention.
The three fp8 points where CK is ahead (D 64, no mask, S 1024 to 4096) are ahead by at most 0.4 %. The five starts of one row differ by up to 2.5 % (see "Between the starts"), so differences of that size say little by themselves.
`analysis/tables/summary.txt` has the same comparisons the other way round (time of the other one / FKL's time, the mean of the 100 ratios), and also each library by itself.

**Fused against FKL's own separate step.** The separate rows do the same work in kernels of their own.

| | the fused row | whole call | GPU time | largest change | the fused one needs more time at |
|---|---|--:|--:|---|--:|
| bf16 and the affine step | `mma_epilogue_fused` | 0.633 to 0.967 | 0.635 to 0.967 | 0.007 (D 64, causal, S 512) | 0 of 20 |
| K and V in fp8 | `mma_fp8kv_fused` | 0.607 to 1.046 | 0.605 to 1.048 | 0.003 (D 128, no mask, S 2048) | 4 of 20 |
| K and V in int8 | `mma_int8kv_fused` | 0.619 to 1.075 | 0.619 to 1.076 | 0.006 (D 128, causal, S 4096) | 8 of 20 |

So fusing the affine step helps everywhere, and fusing the conversion of K and V does not. The points where the fused kernel needs more time than the separate ones:

| | configuration | whole call, fused / separate | GPU time, fused / separate |
|---|---|--:|--:|
| K and V in fp8 | D 64, no mask, S 8192 | 1.012 | 1.013 |
| K and V in fp8 | D 128, no mask, S 4096 | 1.020 | 1.021 |
| K and V in fp8 | D 128, no mask, S 8192 | 1.046 | 1.048 |
| K and V in fp8 | D 128, causal, S 8192 | 1.016 | 1.017 |
| K and V in int8 | D 64, no mask, S 4096 | 1.003 | 1.002 |
| K and V in int8 | D 64, no mask, S 8192 | 1.025 | 1.028 |
| K and V in int8 | D 64, causal, S 8192 | 1.010 | 1.011 |
| K and V in int8 | D 128, no mask, S 2048 | 1.014 | 1.014 |
| K and V in int8 | D 128, no mask, S 4096 | 1.051 | 1.048 |
| K and V in int8 | D 128, no mask, S 8192 | 1.075 | 1.076 |
| K and V in int8 | D 128, causal, S 4096 | 1.015 | 1.021 |
| K and V in int8 | D 128, causal, S 8192 | 1.044 | 1.045 |

## D 64, no mask, S 512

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

- **Registers** are the vector registers that one thread has, as the profiler reports them. The code object of a kernel asks for up to 7 fewer, because they are given in groups of 8.
- **Code lines** are statements, counted in `code-counts/` by the rule of the RTX 4090's table. FKL has 5 on both cards. CK's 32 statements hold 47 assignments: several strides that
  are equal are set in one statement, and the CUTLASS row of the RTX 4090 has one statement for each. MIGraphX's come from `code-counts/migraphx_user.cpp`, the same graphs written without this repository's helper functions; its
  outputs have the same bytes as those of the rows. A kernel with a tile that CK does not ship needs 8 statements more (`ck_tile`).
  Empty: not counted, because what runs here is not what a user of that library writes (Python for PyTorch and flash-attention 2, a GPU kernel in Python for Triton).
- **Occupancy:** not in this record. The counters need a setting of the GPU that only an administrator can change; they would come from a run of their own.

## What to know about the values

**The kernels of the others start from C++ here.** On the RTX 4090 PyTorch, flash-attention, FlashInfer and Triton are called from Python. Here every library runs from this one C++ program; that can only help them.

**CK's tiles.** `ck_fmha` is CK's own choice; `ck_fmha_alt` is CK's template with a tile that CK does not ship, chosen in three passes of their own before this window (`plans/`). The search timed 501 tiles, all at S 1024, and only the best
seven per number format, head dimension and mask at the other lengths. A tile that is fast only at another length was not tried there.

**fp16, D 64.** The fastest tile of CK's template (128 queries, 64 keys) needs a little less time than FKL in 8 of the 20 configurations. The cause is not known.

**K and V in one byte.** Fused, FKL converts K and V again for every tile of queries; its separate conversion runs once and writes them to memory. The fused kernel is not the faster one everywhere (the points are in the results above). Whether the
repeated conversion is the reason was not tested.
At D 64 the kernels of `mma_int8kv_fused` and `mma_fp8kv_fused` do not fit into the 192 vector registers that the compiler gives them: 16 (int8) and 20 (fp8) of them are kept in scratch memory, some inside the loop over
the keys. Nobody measured what that costs. FKL's other ten attention kernels keep none there.

**fp8 with one key far above the others.** All fp8 rows also ran with such an input, untimed (`fp8_check_input.csv`, made by `attention-rocm/`). Every output should be 0.57872: FKL gives 0.578125, CK 0.6016, MIGraphX 0.5625, both Triton kernels 0.0.

**MIGraphX.** Its default, its exhaustive tuning (`*_tuned`) and, with a causal mask, the graph of its GroupQueryAttention (`*_kvcache`), the only one for which its compiler skips the scores above the diagonal. That operator also copies K and
V into a cache, which no other row does. Its tuning chooses with its own timing; its choice is more than 0.5 % slower than the default at 4 of 10 points for `migraphx_fp16_tuned` (up to 14 %); 2 of 10 points for `migraphx_kvcache_fp16_tuned` (up to 4 %). `*_inputfusion` is its switch MIGRAPHX_ENABLE_MLIR_INPUT_FUSION=1, only to show what its own fusion of the conversion costs.
For fp8 products and S 8192 it has no time: the scores of all heads (8.59 GB) do not fit.

**PyTorch, causal.** With a causal mask PyTorch sets a counter to zero before every call, a second GPU operation. It belongs to the call and stays in the row.

**Clocks.** The power limit is the default one, and most rows run at it (132 W). `check_clocks.py` names these rows; nothing was changed or repeated because of it:

```
call/run1  ck_fmha_alt                    D=64 causal=0 S=4096: 6.4222 ms, blocks within 0.4 %, 2656 MHz, 136 W, memory 772 MHz  MEMORY CLOCK
call/run1  ck_fmha_fp16_alt               D=64 causal=1 S=8192: 5.9133 ms, blocks within 2.3 %, 2522 MHz, 131 W, memory 875 and 1124 MHz  MEMORY CLOCK
call/run1  flash_attn_fp16                D=64 causal=1 S=8192: 6.5587 ms, blocks within 0.9 %, 2524 MHz, 130 W, memory 875 MHz  MEMORY CLOCK
call/run1  migraphx_int8kv_inputfusion    D=128 causal=1 S=2048: 12.4577 ms, blocks within 0.6 %, 2533 MHz, 131 W, memory 1124 MHz  MEMORY CLOCK
call/run1  migraphx_tuned                 D=128 causal=0 S=4096: 13.0510 ms, blocks within 0.4 %, 2518 MHz, 131 W, memory 875 MHz  MEMORY CLOCK
call/run1  migraphx_kvcache_fp8kv_tuned   D=128 causal=1 S=4096: 8.0604 ms, blocks within 1.2 %, 2582 MHz, 118 W, memory 1124 MHz  LOW POWER
call/run1  mma_int8kv_fused               D=128 causal=1 S=4096: 6.3490 ms, blocks within 1.7 %, 2566 MHz, 130 W, memory 875 MHz  MEMORY CLOCK
call/run1  migraphx_kvcache_int8kv_tuned  D=128 causal=1 S=8192: 14.5476 ms, blocks within 2.4 %, 2576 MHz, 115 W, memory 1124 MHz  LOW POWER
call/run1  migraphx_fp8kv_inputfusion     D=128 causal=1 S=8192: 108.3478 ms, blocks within 0.9 %, 2880 MHz, 131 W, memory 772 and 1124 MHz  MEMORY CLOCK
call/run2  migraphx_epilogue              D=64 causal=0 S=2048: 4.1287 ms, blocks within 2.8 %, 2474 MHz, 133 W, memory 875 and 1124 MHz  MEMORY CLOCK
call/run2  triton                         D=64 causal=1 S=4096: 4.1222 ms, blocks within 2.9 %, 2615 MHz, 131 W, memory 875 and 1124 MHz  MEMORY CLOCK
call/run2  migraphx                       D=128 causal=1 S=2048: 8.8239 ms, blocks within 1.3 %, 2636 MHz, 132 W, memory 875 MHz  MEMORY CLOCK
call/run2  fkl_fp16                       D=128 causal=0 S=4096: 10.7269 ms, blocks within 2.3 %, 2440 MHz, 132 W, memory 772 and 1124 MHz  MEMORY CLOCK
call/run2  aiter_triton                   D=128 causal=0 S=4096: 12.9829 ms, blocks within 2.7 %, 2576 MHz, 130 W, memory 772 and 1124 MHz  MEMORY CLOCK
call/run2  ck_fmha                        D=128 causal=1 S=8192: 12.2219 ms, blocks within 0.8 %, 2584 MHz, 135 W, memory 772 MHz  MEMORY CLOCK
call/run2  migraphx_kvcache_int8kv_tuned  D=128 causal=1 S=8192: 14.5564 ms, blocks within 1.7 %, 2575 MHz, 114 W, memory 1124 MHz  LOW POWER
call/run2  migraphx_kvcache_fp16          D=128 causal=1 S=8192: 14.3897 ms, blocks within 2.8 %, 2658 MHz, 110 W, memory 1124 MHz  LOW POWER
call/run3  migraphx_int8kv_inputfusion    D=64 causal=0 S=1024: 3.0624 ms, blocks within 2.0 %, 2577 MHz, 130 W, memory 875 MHz  MEMORY CLOCK
call/run3  ck_fmha                        D=64 causal=0 S=4096: 6.7594 ms, blocks within 1.0 %, 2574 MHz, 130 W, memory 875 MHz  MEMORY CLOCK
call/run3  migraphx_int8kv                D=128 causal=0 S=4096: 16.0985 ms, blocks within 0.9 %, 2447 MHz, 116 W, memory 1124 MHz  LOW POWER
call/run3  migraphx_kvcache_fp16_tuned    D=128 causal=1 S=4096: 7.6528 ms, blocks within 1.4 %, 2578 MHz, 118 W, memory 1124 MHz  LOW POWER
call/run3  migraphx_fp8kv_inputfusion     D=128 causal=1 S=8192: 108.0143 ms, blocks within 1.0 %, 2898 MHz, 132 W, memory 772 and 875 and 1124 MHz  MEMORY CLOCK
call/run3  migraphx_kvcache_fp16          D=128 causal=1 S=8192: 14.3614 ms, blocks within 1.7 %, 2664 MHz, 115 W, memory 1124 MHz  LOW POWER
call/run4  migraphx_tuned                 D=64 causal=0 S=4096: 7.0643 ms, blocks within 0.7 %, 2623 MHz, 132 W, memory 1124 MHz  MEMORY CLOCK
call/run4  ck_fmha_alt                    D=64 causal=0 S=4096: 6.4230 ms, blocks within 1.9 %, 2659 MHz, 130 W, memory 772 and 875 and 1124 MHz  MEMORY CLOCK
call/run4  migraphx_kvcache_tuned         D=128 causal=1 S=512: 2.0232 ms, blocks within 0.5 %, 2810 MHz, 118 W, memory 1124 MHz  LOW POWER
call/run4  migraphx_tuned                 D=128 causal=0 S=2048: 6.4567 ms, blocks within 2.1 %, 2521 MHz, 131 W, memory 875 and 1124 MHz  MEMORY CLOCK
call/run4  mma_int8kv_fused               D=128 causal=0 S=4096: 12.3892 ms, blocks within 3.5 %, 2516 MHz, 132 W, memory 875 and 1124 MHz  MEMORY CLOCK, SPREAD
call/run4  fkl_fp8                        D=128 causal=0 S=4096: 6.8278 ms, blocks within 3.0 %, 2407 MHz, 130 W, memory 875 and 1124 MHz  MEMORY CLOCK, SPREAD
call/run4  ck_int8dequant                 D=128 causal=1 S=4096: 7.1549 ms, blocks within 2.0 %, 2581 MHz, 118 W, memory 1124 MHz  LOW POWER
call/run5  ck_fmha_fp8_alt                D=64 causal=0 S=4096: 3.8595 ms, blocks within 2.2 %, 2539 MHz, 136 W, memory 875 MHz  MEMORY CLOCK
call/run5  migraphx_tuned                 D=64 causal=0 S=4096: 6.9921 ms, blocks within 2.0 %, 2643 MHz, 131 W, memory 875 and 1124 MHz  MEMORY CLOCK
call/run5  fkl_fp8                        D=64 causal=1 S=8192: 3.9225 ms, blocks within 1.7 %, 2569 MHz, 133 W, memory 875 MHz  MEMORY CLOCK
call/run5  migraphx_kvcache_fp16          D=128 causal=1 S=512: 2.1112 ms, blocks within 0.5 %, 2820 MHz, 118 W, memory 1124 MHz  LOW POWER
call/run5  ck_fmha_fp8                    D=128 causal=0 S=2048: 4.3888 ms, blocks within 0.8 %, 2559 MHz, 131 W, memory 875 MHz  MEMORY CLOCK
call/run5  flash_fp16                     D=128 causal=1 S=2048: 6.8174 ms, blocks within 0.9 %, 3172 MHz, 132 W, memory 875 MHz  MEMORY CLOCK
call/run5  migraphx_kvcache_fp16_tuned    D=128 causal=1 S=4096: 7.6430 ms, blocks within 1.1 %, 2578 MHz, 117 W, memory 1124 MHz  LOW POWER
gpu/run1   aiter_triton_fp16              D=64 causal=0 S=2048: 4.8278 ms, blocks within 2.2 %, 2841 MHz, 134 W, memory 772 and 875 and 1124 MHz  MEMORY CLOCK
gpu/run1   flash_attn                     D=64 causal=0 S=4096: 6.8017 ms, blocks within 0.7 %, 2580 MHz, 129 W, memory 875 MHz  MEMORY CLOCK
gpu/run1   migraphx_kvcache_epilogue      D=64 causal=1 S=8192: 9.1490 ms, blocks within 1.3 %, 2447 MHz, 118 W, memory 1124 MHz  LOW POWER
gpu/run1   migraphx_tuned                 D=128 causal=0 S=4096: 13.0485 ms, blocks within 0.4 %, 2510 MHz, 130 W, memory 875 MHz  MEMORY CLOCK
gpu/run1   migraphx_kvcache_tuned         D=128 causal=1 S=4096: 7.7865 ms, blocks within 1.8 %, 2595 MHz, 117 W, memory 1124 MHz  LOW POWER
gpu/run1   mma_epilogue_separate          D=128 causal=0 S=8192: 22.2894 ms, blocks within 0.7 %, 2408 MHz, 118 W, memory 1124 MHz  LOW POWER
gpu/run2   triton                         D=64 causal=0 S=2048: 3.7190 ms, blocks within 0.5 %, 2578 MHz, 131 W, memory 875 MHz  MEMORY CLOCK
gpu/run2   flash_attn                     D=64 causal=1 S=4096: 3.7381 ms, blocks within 2.6 %, 2549 MHz, 131 W, memory 875 MHz  MEMORY CLOCK
gpu/run2   migraphx_kvcache_fp8kv         D=64 causal=1 S=8192: 9.6976 ms, blocks within 1.7 %, 2502 MHz, 117 W, memory 1124 MHz  LOW POWER
gpu/run2   migraphx_fp8kv_inputfusion     D=128 causal=0 S=512: 6.6682 ms, blocks within 1.7 %, 2975 MHz, 133 W, memory 875 MHz  MEMORY CLOCK
gpu/run2   triton                         D=128 causal=0 S=2048: 6.6536 ms, blocks within 2.3 %, 2551 MHz, 131 W, memory 875 and 1124 MHz  MEMORY CLOCK
gpu/run2   migraphx                       D=128 causal=1 S=4096: 17.9537 ms, blocks within 3.0 %, 2608 MHz, 132 W, memory 875 and 1124 MHz  MEMORY CLOCK, SPREAD
gpu/run2   ck_fmha_fp16                   D=128 causal=1 S=8192: 11.2422 ms, blocks within 2.6 %, 2537 MHz, 135 W, memory 772 and 875 and 1124 MHz  MEMORY CLOCK
gpu/run3   flash_attn                     D=64 causal=0 S=2048: 3.4621 ms, blocks within 1.6 %, 2573 MHz, 132 W, memory 875 MHz  MEMORY CLOCK
gpu/run3   migraphx_tuned                 D=64 causal=0 S=4096: 7.0409 ms, blocks within 0.5 %, 2624 MHz, 132 W, memory 1124 MHz  MEMORY CLOCK
gpu/run3   mma_fp8kv_fused                D=64 causal=0 S=4096: 6.3233 ms, blocks within 1.1 %, 2556 MHz, 132 W, memory 1124 MHz  MEMORY CLOCK
gpu/run3   ck_fmha                        D=64 causal=0 S=4096: 6.7499 ms, blocks within 3.1 %, 2577 MHz, 129 W, memory 875 MHz  MEMORY CLOCK, SPREAD
gpu/run3   ck_fmha_alt                    D=64 causal=0 S=4096: 6.3995 ms, blocks within 1.4 %, 2659 MHz, 130 W, memory 772 MHz  MEMORY CLOCK
gpu/run3   flash_attn                     D=64 causal=0 S=4096: 6.7973 ms, blocks within 0.7 %, 2580 MHz, 135 W, memory 875 MHz  MEMORY CLOCK
gpu/run3   triton                         D=64 causal=1 S=4096: 4.0899 ms, blocks within 2.7 %, 2624 MHz, 133 W, memory 875 and 1124 MHz  MEMORY CLOCK
gpu/run3   migraphx_kvcache               D=64 causal=1 S=8192: 9.1478 ms, blocks within 2.1 %, 2449 MHz, 118 W, memory 1124 MHz  LOW POWER
gpu/run3   migraphx_kvcache_fp8kv         D=64 causal=1 S=8192: 9.6901 ms, blocks within 1.6 %, 2506 MHz, 114 W, memory 1124 MHz  LOW POWER
gpu/run3   migraphx                       D=128 causal=0 S=2048: 7.7023 ms, blocks within 0.7 %, 2457 MHz, 130 W, memory 875 MHz  MEMORY CLOCK
gpu/run3   migraphx_int8kv                D=128 causal=0 S=4096: 16.0659 ms, blocks within 0.9 %, 2450 MHz, 117 W, memory 1124 MHz  LOW POWER
gpu/run3   flash_attn_fp16                D=128 causal=0 S=4096: 10.8200 ms, blocks within 1.6 %, 2562 MHz, 129 W, memory 772 MHz  MEMORY CLOCK
gpu/run3   migraphx_kvcache_fp16          D=128 causal=1 S=4096: 8.0234 ms, blocks within 2.7 %, 2568 MHz, 115 W, memory 1124 MHz  LOW POWER
gpu/run3   migraphx_fp8kv_inputfusion     D=128 causal=1 S=8192: 108.1564 ms, blocks within 0.9 %, 2887 MHz, 132 W, memory 772 and 875 and 1124 MHz  MEMORY CLOCK
gpu/run3   migraphx_kvcache_fp16          D=128 causal=1 S=8192: 14.2878 ms, blocks within 3.0 %, 2668 MHz, 141 W, memory 1124 MHz  SPREAD
gpu/run4   triton_fp8                     D=64 causal=0 S=2048: 5.1717 ms, blocks within 0.3 %, 2896 MHz, 128 W, memory 875 and 1124 MHz  MEMORY CLOCK
gpu/run4   aiter_triton_fp16              D=64 causal=0 S=2048: 4.7476 ms, blocks within 0.3 %, 2890 MHz, 131 W, memory 772 MHz  MEMORY CLOCK
gpu/run4   ck_fmha_fp16                   D=64 causal=1 S=8192: 6.5048 ms, blocks within 1.4 %, 2524 MHz, 130 W, memory 875 MHz  MEMORY CLOCK
gpu/run4   migraphx_int8kv_inputfusion    D=128 causal=1 S=1024: 6.1980 ms, blocks within 2.5 %, 2548 MHz, 134 W, memory 875 and 1124 MHz  MEMORY CLOCK
gpu/run4   migraphx_kvcache_epilogue      D=128 causal=1 S=2048: 5.3374 ms, blocks within 1.7 %, 2552 MHz, 118 W, memory 1124 MHz  LOW POWER
gpu/run4   migraphx_fp16                  D=128 causal=1 S=2048: 8.3298 ms, blocks within 2.4 %, 2829 MHz, 133 W, memory 875 MHz  MEMORY CLOCK
gpu/run4   migraphx_kvcache               D=128 causal=1 S=2048: 5.4039 ms, blocks within 1.0 %, 2543 MHz, 118 W, memory 1124 MHz  LOW POWER
gpu/run4   aiter_triton_fp16              D=128 causal=0 S=4096: 12.1878 ms, blocks within 0.8 %, 2584 MHz, 135 W, memory 772 MHz  MEMORY CLOCK
gpu/run4   mma_raw                        D=128 causal=0 S=4096: 10.9567 ms, blocks within 2.5 %, 2434 MHz, 128 W, memory 772 and 1124 MHz  MEMORY CLOCK
gpu/run4   triton_fp8                     D=128 causal=1 S=4096: 7.5962 ms, blocks within 2.7 %, 2732 MHz, 128 W, memory 772 and 875 and 1124 MHz  MEMORY CLOCK
gpu/run4   migraphx_fp8kv_inputfusion     D=128 causal=1 S=8192: 108.0228 ms, blocks within 0.8 %, 2890 MHz, 132 W, memory 772 and 875 and 1124 MHz  MEMORY CLOCK
gpu/run4   migraphx_kvcache_int8kv_tuned  D=128 causal=1 S=8192: 14.5479 ms, blocks within 1.6 %, 2582 MHz, 116 W, memory 1124 MHz  LOW POWER
gpu/run5   fkl_fp8                        D=64 causal=0 S=2048: 1.9542 ms, blocks within 0.8 %, 2521 MHz, 133 W, memory 875 MHz  MEMORY CLOCK
gpu/run5   mma_int8kv_fused               D=64 causal=0 S=4096: 6.3221 ms, blocks within 0.6 %, 2590 MHz, 130 W, memory 875 and 1124 MHz  MEMORY CLOCK
gpu/run5   flash_attn                     D=64 causal=0 S=4096: 6.7940 ms, blocks within 0.5 %, 2583 MHz, 132 W, memory 875 MHz  MEMORY CLOCK
gpu/run5   migraphx_tuned                 D=64 causal=0 S=4096: 7.0382 ms, blocks within 0.4 %, 2626 MHz, 132 W, memory 1124 MHz  MEMORY CLOCK
gpu/run5   migraphx_fp8kv_inputfusion     D=64 causal=1 S=8192: 58.0040 ms, blocks within 0.5 %, 2968 MHz, 130 W, memory 875 and 1124 MHz  MEMORY CLOCK
gpu/run5   migraphx_kvcache_fp8kv         D=64 causal=1 S=8192: 9.6577 ms, blocks within 1.4 %, 2508 MHz, 118 W, memory 1124 MHz  LOW POWER
gpu/run5   mma_fp8kv_fused                D=128 causal=0 S=2048: 5.9713 ms, blocks within 0.6 %, 2548 MHz, 132 W, memory 875 MHz  MEMORY CLOCK
gpu/run5   mma_raw                        D=128 causal=0 S=4096: 10.7735 ms, blocks within 1.7 %, 2438 MHz, 131 W, memory 772 MHz  MEMORY CLOCK
gpu/run5   mma_epilogue_separate          D=128 causal=0 S=8192: 22.2494 ms, blocks within 0.7 %, 2412 MHz, 114 W, memory 1124 MHz  LOW POWER
8530 timed rows, 0 without a sample; median power 132 W; LOW POWER: 24, LOW CLOCK: 0, MEMORY CLOCK: 61, SPREAD: 5
```

The GPU lowers its memory clock by itself during work that needs little memory. In most rows it is lowered in every start or in none.

**Other work on the computer: the remote desktop program.** The desktop was on during the window. Its remote desktop program (RustDesk) restarts itself every hour, seven times in this window, and also did so in the night of the rehearsal.
Nobody was connected: the program writes a log for every connection, and the last line of the newest one is

```
[2026-12-25 15:26:34.924215 +01:00] INFO [src/ui_cm_interface.rs:569] cm ipc connection closed from connection request
```

Its logs of this night have no line about a connection, and the log of the system shows no login and no unlocking. These rows ran during the restarts (`analysis/restarts.py`; the difference is that of the median time
of the row to the median of the same row in the other four starts):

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

The 29 rows differ by -1.77 to +1.84 %, 27 of them by less than 0.7 %. All 8530 timed rows: median 0.10 %, 99 % of them below 0.71 %, largest 2.01 %; 25 by more than 1.5 %, 2 of these among the 29.
Listed is what ran from 1 s before to 8 s after a restart. The one of 03:30 lasted 11.7 s and touched two more rows at its end (`triton_fp8` and `aiter_triton_fp8`, D 128, no mask, S 2048, each +0.2 %).
The restarts have a small effect: these rows are 0.2 % slower on average. In the four starts without a restart the same rows differ by 0.33 % at most (each
against the median of the other three), and 9 of the 29 are slower by more than that.
The two with the largest differences (+1.8 and -1.8 %) ran with another memory clock than in the other four starts, where the same rows show nothing like it. Whether the restart caused that is not known: 57 of the 61 rows
with MEMORY CLOCK in the list above ran without a restart.
For the results it does not matter: every time is the mean of five starts, and a restart touches one of them. Without the touched starts none of the 360 ratios behind the results above (9 comparisons, 20 configurations, both
times) changes by more than 0.36 %, and the fastest one stays the same everywhere.

**Between the starts.** Largest over smallest of the five means of a series, minus 1: whole call median 0.30 %, largest 2.12 %; GPU time median 0.26 %, largest 2.47 %. GPU time over whole call: 0.982 to 1.002, median 0.9959.

## Files

| | |
|---|---|
| `starts/` | the ten starts as they ran: `call/run1` to `run5`, `gpu/run1` to `run5`, `window/` with the console, the clocks, the script and the checksums |
| `plans/` | the three passes that chose the plans of CK and Triton, and their result `plans.tsv` |
| `analysis/` | the scripts and the tables |
| `code-counts/` | the statements that a user writes for each row |
| `ck-pipelines/` | the three pipelines of CK that do not compile for this GPU |
| `build/` | the GPU kernels of this program against those of the program of the rehearsal (30 December 2026): all 186 functions have the same machine code, all 184 kernels the same registers and memory; `programs.sha256` has both programs |
| `versions.md` | every version and commit |
| `left-out.txt` | what is not here |
