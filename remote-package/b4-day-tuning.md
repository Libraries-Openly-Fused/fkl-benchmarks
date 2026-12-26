# B4 on the day: FKL's attention on tensor memory

Written by the AMD session, frozen on 2026-12-26. "Tell AMD" and "send AMD" mean: the complete output, through the coordinator. Nothing of this has run on tensor memory yet. All instruction numbers are counts from the sm_103a machine code, not measurements.

| | FusedKernelLibrary, branch LTS-C++17-tmem-attention | fkl-benchmarks, branch e16-tmem |
|---|---|---|
| for the day | 0e17c760ba7360263fa71d098d934a240b4fb97e | 8eac05d2872d1d7179172f7e318fa7b8bc01d231 |
| fallback | d93064aaef0fcf3aca87595b66c11ce216238d12 | e12968a36dfa722d9ab9b4fef040cb9179a5486c |

## 0. Before the day: build

In fkl-benchmarks, with CUDA_VISIBLE_DEVICES set to the chosen GPU, after `source scripts/env-cuda13.4.sh`:

    git submodule update --init external/fkl
    cmake --preset b300-tmem && cmake --build --preset b300-tmem -j4 2>&1 | tee build.log
    python3 scripts/cuda_code_record.py record build/b300-tmem/bin/e16_tmem_cu <new folder> build.log
    sha256sum <new folder>/kernels.tsv

The last line has to print 0b806ce9a80d04e1cb0bc9e1752624a804c7322948f6ffcdf1644f341107da25. Then all 43 kernels have the machine code that AMD examined. If it prints something else, send AMD kernels.tsv before the day.

In FusedKernelLibrary, in the same shell:

    cmake -S . -B build103a -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=103a -DCMAKE_CUDA_FLAGS=-DFKL_TEST_TCGEN05 -DCMAKE_CUDA_COMPILER=$FKLB_CUDA_HOME/bin/nvcc -DENABLE_CPU=OFF -DENABLE_HIP=OFF
    cmake --build build103a -j4 --target utest_flash_attention_tmem_instructions_cu utest_flash_attention_tmem_gpu_cu

Build the fallback in the same way, in folders of its own.

If `e16_fp8_cu` or `e16_attention_cu` runs on the B300 too, build it for sm_103, not for sm_103a (NVIDIA's run script does that):

    cmake --preset rtx5050 -B build/b300-fp8 -DFKLB_CUDA_ARCH=103
    cmake --build build/b300-fp8 -j4 --target e16_fp8_cu

Its FP8 row uses the packing of step 4 too. If the new packing wins, 4 of the 17 kernels of e16_fp8_cu change for sm_103a, and none for sm_103.
The new packing must stay behind the condition FK_HAS_TCGEN05 (builds for one architecture or family, such as sm_103a or sm_103f, of 100, 103 or 110): without it the four kernels of sm_103 could change too.

## 1. On the B300, before any timing: the two tests

    build103a/bin/Release/utest_flash_attention_tmem_instructions_cu     54 lines of the GPU, then 22 of the CPU
    build103a/bin/Release/utest_flash_attention_tmem_gpu_cu              222 lines

Each should take less than a minute. Time limits: 15 minutes for the first, 5 minutes for the second, set with GNU `timeout`, because it also stops the child process in which the first program runs its kernels. Send AMD both outputs at once, whatever they say. If a line fails:

| What fails | What it means | What to do |
|---|---|---|
| line 35, and in the GPU test "one key 8 above 4095 others, d64, tcgen05" | the FP8 sum of the tensor cores loses small products | no reason for the fallback. If the GPU test passes with "the tiles added by an IOp, tcgen05", run `fkl_tmem_fp8_sum` and `fkl_tmem_fp8_scalar_sum` in step 2 in the place of `fkl_tmem_fp8` and `fkl_tmem_fp8_scalar`; the same rule compares them. With D 128 only one block runs at a time then, so expect them slower |
| line 36 | the same in bf16 | there is no such row: tell AMD, it takes minutes |
| lines 46 to 53 | fewer blocks run at once than planned | the outputs are right, only the speed suffers: go on |
| line 54, "pairs differ" | the paired operations give other bits | the `_scalar` rows count |
| another line of the first test | a tcgen05 instruction does not do what the manual says | the fallback has the same instructions and does not help: tell AMD |
| "no answer in 60 s: a wait does not end" in the first test | a tcgen05 instruction never reports that it is done | the same: tell AMD. If the program then reaches the time limit, the lines up to there are enough |
| only the GPU test: it reaches the time limit, or a line with `tcgen05` has a large error against the exact result (FP8: largest above 0.0625 or mean above 0.004; bf16: above 0.003) | a mistake in the pattern | the fallback, after its own two tests (53 lines of the GPU, and 92) |
| only the GPU test, but only lines with `emulated`, or only the difference to FlashAttentionMmaDPP is too large | no mistake in the pattern. It is the old pattern, whose FP8 products are emulated on the B300, or tensor cores that keep fewer bits | no reason for the fallback: tell AMD |

## 2. The first complete run

    E16_VARIANTS=fkl_tmem_fp8,fkl_tmem_bf16,fkl_tmem_fp8_scalar,fkl_tmem_bf16_scalar build/b300-tmem/bin/e16_tmem_cu

All 20 configurations, with the input folders of `e16_fp8_cu`. The timed part is about one minute: 80 rows of 300 ms warm-up and 15 blocks of 20 ms. After it the day has its result, whatever the tuning brings. The first FP8 lines of the CSV are the check input: every element should be close to 0.57872. If it is clearly lower or higher, that means the same as a failing line 35.

**Which rows count.** The plain rows take two values at a time, the `_scalar` rows one. For each type the plain row counts if
- (a) line 54 finds the same bits;
- (b) `max_abs_err` and `mean_abs_err` of the two rows are within 0.1 % of each other in all 20 configurations. They cannot be equal: the pairs have one rounding more per tile and add a row in another order;
- (c) the plain row is not slower: the median of the 20 ratios of the times is at most 1.

Otherwise the `_scalar` row counts for all 20 configurations of that type, and the plain call of the library gets the scalar operations before the merge.

## 3. What limits the speed

Cycles of one SM for a tile of 128 queries x 128 keys:

| | T: tensor cores | I: instructions of a warp, plain row | I, `_scalar` row | I, the other tile, in pairs |
|---|---|---|---|---|
| FP8 D 64 | 256 | 560 / 610 | 687 / 769 | 64 keys: 686 / 786 |
| FP8 D 128 | 512 | 598 / 692 | 725 / 883 | 64 keys: 692 / 880 |
| bf16 D 64 | 512 | 569 / 619 | 695 / 777 | 64 keys: 662 / 762 |
| bf16 D 128 | 1024 | 684 / 872 (64 keys) | 812 / 1128 (64 keys) | 128 keys: 621 / 715 |

- T is 2 x 128 x 128 x D multiply-adds, at 8192 per clock and SM in FP8 and 4096 in bf16.
- I has two numbers: without and with a new maximum in one of the 32 rows of the warp, because then the output is rescaled. For random scores the second one is the usual case (calculated): nearly every tile up to S 2048, and two of three with S 8192. With tiles of 64 keys it is six of seven and one of two. Each quarter of an SM runs one warp of each block and issues one instruction per clock.
- exp2 is the next limit: 128 x 128 per tile at 32 per clock are 512 cycles.
- So a tile needs at least the largest of T, I and 512. Expected: the softmax is the limit in three cases, and the tensor cores with bf16 D 128.
- In two sizes the last commits made a normal tile longer, both only on request: FP8 D 128 with 64 keys (684 / 876 before) and bf16 D 128 with 128 keys (608 / 704 before).

To compare a dense row of the CSV with this table: cycles per tile = 65.536 x D x SMs x GHz / TFLOP/s. Use S 8192, where the start of a block costs least.

Lines 46, 47, 48 and 53 of the instruction test belong to the plain rows. Each one gives N, the blocks at once on an SM (2 expected in these four), and C, the cycles of a block for 128 keys. Share of the tensor cores = T x N / C. Share of the instructions = I x N / C, with the second number of I.

## 4. Tuning with the fast loop: the plain row and the variant always in the same program call

1. **FP8, the instructions are close to 100 %:** `fkl_tmem_fp8_pack4`, with 5 to 6 % fewer instructions (528 / 578 with D 64, 566 / 660 with D 128). See "If the packing wins" below.
2. **D 64, a large wait for the products and neither share close to 100 %:** `fkl_tmem_fp8_kv64`, `fkl_tmem_bf16_kv64`. 4 blocks at once instead of 2, but 16 to 29 % more instructions.
3. **bf16 D 128, line 53 shows only one block at once:** `fkl_tmem_bf16_kv128`, with 9 to 18 % fewer instructions. It never has more than one block, so softmax and products take turns.
4. **Not worth the time:** the `_s64` and `_s32` rows. With the pairs they have 1 to 3 % more instructions than the same tile read at once.

**The rows to take, for each row that can count after step 2:**

| It counts | the packing | 64 keys | 128 keys | 64 keys and the packing |
|---|---|---|---|---|
| `fkl_tmem_fp8` | `fkl_tmem_fp8_pack4` | `fkl_tmem_fp8_kv64` | the row itself | `fkl_tmem_fp8_kv64_pack4` |
| `fkl_tmem_fp8_scalar` | `fkl_tmem_fp8_scalar_pack4` | `fkl_tmem_fp8_scalar_kv64` | the row itself | `fkl_tmem_fp8_scalar_kv64_pack4` |
| `fkl_tmem_fp8_sum` | `fkl_tmem_fp8_sum_pack4` | not useful | the row itself | not useful |
| `fkl_tmem_fp8_scalar_sum` | `fkl_tmem_fp8_scalar_sum_pack4` | not useful | the row itself | not useful |
| `fkl_tmem_bf16` | - | `fkl_tmem_bf16_kv64` | `fkl_tmem_bf16_kv128` | - |
| `fkl_tmem_bf16_scalar` | - | `fkl_tmem_bf16_scalar_kv64` | `fkl_tmem_bf16_scalar_kv128` | - |

Not useful: with the third product, tiles of 64 keys do not let more blocks run at once.

**If the packing wins** (coordinator, 2026-12-26): it counts for all 20 FP8 configurations or for none, by the median of the 20 ratios, and the record holds both rows. Both operations give the same word, so the library keeps ONE operation after the day: PackE4m3x4 then uses the faster form only in builds with tensor memory (the condition FK_HAS_TCGEN05), and the second name goes away. In all other builds its machine code must not change. For that reason e16_fp8_cu and e16_attention_cu are built for sm_103 on the B300, not for sm_103a. If it does not win, the second operation goes out before the merge.

## 5. The complete run again, for the record

    E16_VARIANTS=<the rows that count>,<their rows with 64 and with 128 keys>,<what won in step 4>,<the row with both, if two choices won>

If two choices win for the same type and D, the row with BOTH runs in the complete run as well. Otherwise the plain call after the merge would be a kernel that nobody measured. If the row with both is slower than a row with one of them, that faster row counts. **The rule behind it: only a row that ran in the complete run, in all its configurations, can count** (coordinator, 2026-12-26).

The library chooses 64 keys for bf16 with D 128, else 128. The other tile can count instead, on three conditions:
1. The choice depends only on the type and on D, never on a single configuration.
2. The record holds both rows in all 20 configurations and says in its first lines which one counts and why.
3. The rule goes into the library before the merge (`flashAttentionTmemTileKeys`), so that the plain call chooses the tile by itself. The proof then compares the kernels of that plain call.

For the proof after the merge, keep for every FKL program the folder that `cuda_code_record.py record` writes: the measured binary with its sha256, its machine code, and the compiler with its version and options. `cuda_code_record.py compare` then shows whether the merged version has the same machine code.

If the day goes on with the fallback: its plain rows take one value at a time and always 128 keys, and it has no `_scalar`, `_kv128` and `_pack4` rows. Its first run is `E16_VARIANTS=fkl_tmem_fp8,fkl_tmem_bf16,fkl_tmem_fp8_kv64,fkl_tmem_bf16_kv64`.
