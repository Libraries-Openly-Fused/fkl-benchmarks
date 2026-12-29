# RTX 5050: does the number of thread blocks explain the longer GPU times? (2026-12-29)

Not alone. Some rows have a GPU time that is longer than the whole call. CUPTI adds code of its own to every kernel that it records ("CUPTI instruments the kernel code to collect the timing information", CUPTI
documentation of CUDA 13.4, section 2.17.1.1, "Execution overhead"), so a recorded kernel takes longer. We expected a fixed cost in each thread block. This test does not support that: **the added time does not
grow with the number of blocks alone, and how large it is for a given kernel cannot be calculated in advance.**

The test ran after the official window, 23:39:30 to 23:53:38, on the free machine (driver 610.43.02, nvcc 13.4.92, CUPTI 130401). Starts with whole calls and starts with GPU times took turns
(whole, gpu, gpu, whole), so both kinds are minutes apart. Temperature and clock were not recorded. Its times are not results: no table or comparison of the record uses them.

**Table 1.** One simple kernel (`blocks.cu`), 4,194,304 elements with the same work, cut into blocks of 64 to 1,024 threads. us per call, mean of 12 values of each kind (`block-sizes.csv`).

| threads per block | thread blocks | whole call | GPU time | longer | longer |
|---|---|---|---|---|---|
| 64 | 65,536 | 75.43 | 82.32 | +6.88 | +9.1 % |
| 128 | 32,768 | 74.90 | 82.05 | +7.14 | +9.5 % |
| 256 | 16,384 | 76.24 | 82.63 | +6.39 | +8.4 % |
| 512 | 8,192 | 80.03 | 87.14 | +7.11 | +8.9 % |
| 1,024 | 4,096 | 116.43 | 134.58 | +18.15 | +15.6 % |

The difference does not fall with the number of blocks, and it is largest with the fewest. Every line starts the same number of threads (4,194,304), so the table does not exclude a cost per thread or per warp.
Alone, such a cost would not explain the last line.

**Table 2.** Rows of the attention programs, 65,536 tokens, D 128, S 512, causal, six starts of each kind (part A of `rows.csv`; tables 2 and 3 have the mean of the medians of the starts). The last two lines are the same row with another block size of its second
kernel, `affineBf16`, which starts 8,388,608 threads in both cases.

| row | thread blocks | whole call | GPU time | longer | longer |
|---|---|---|---|---|---|
| `flashattn4_fp8in` | 3 x 16,384 + 3 x 8,192 + 1,024 | 1,073.81 | 1,081.07 | +7.26 | +0.68 % |
| `flashattn4_fp8in_compiled` | 3 x 8,192 + 1,024 | 605.56 | 603.45 | -2.11 | -0.35 % |
| `mma_epilogue_fused` | 1,024 | 395.65 | 396.82 | +1.17 | +0.30 % |
| `mma_epilogue_separate`, blocks of 256 | 1,024 + 32,768 | 525.76 | 542.54 | +16.78 | +3.19 % |
| `mma_epilogue_separate`, blocks of 1,024 | 1,024 + 8,192 | 607.77 | 636.27 | +28.50 | +4.69 % |

**The kernels take longer while CUPTI records them.** The time from the start of the first kernel to the end of the last one of many calls in a row, per call, is longer than the whole call without CUPTI
too: 543.30 us with blocks of 256 and 637.03 with 1,024 (`span_us`).

**Table 3.** Rows of the official window, D 64, S 512, 2,048 and 8,192, four starts of each kind (part B of `rows.csv`). `python3 -I tables.py` prints it, and the full tables 1 and 2. At S 512 the GPU time is longer
in all rows: by 0.64 to 3.22 us in rows with 512 thread blocks and by 0.35 to 3.00 us in rows with 1,024. At S 8,192 it is shorter in 10 of the 17 rows.

## Files

`blocks.cu`; `changes.diff`, the two changes to files of the repository (the block size of `affineBf16` from a variable, and the thread blocks of every kernel from the records of CUPTI; the machine code of the
kernels is the same); `commands.txt`; `block-sizes.csv` and `rows.csv`, every start; `tables.py`. The programs of the repository are not changed. The programs of tables 1 and 2 are of the branch
b300-gpu-time, 5a0cffabc202bb56e42d35b9bfefb29021429226, whose `common/gpu_time.*` and `e16_attention.cu` are those of 00aba4da; the programs of table 3 are those of the official window.
