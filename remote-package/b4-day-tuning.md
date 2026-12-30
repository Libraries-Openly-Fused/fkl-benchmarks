# B4 on the day: FKL's attention on tensor memory

Written by the AMD session, frozen on 2026-12-26. Changed on 2026-12-28 by NVIDIA's session after AMD's answer of that day and on the word of the coordinator: the two commits of fkl-benchmarks, which now write every repetition (the machine code is the same), the rows that run, and sections 1, 2, 4 and 5 with the last paragraph. AMD read the result on the same day, and its nine changes are in. Later on that day came the last section, with the affine step, and its commit in the table: 541e6591 and one more program. Changed again on 2026-12-29 in the same way, with AMD's words: what to do after a failed test (section 1), the minutes and the fallback (section 5), and the lists in double quotes. Changed on 2026-12-29: the two commits, which now have NVIDIA's code for the GPU time. Changed on 2026-12-30 on the word of the coordinator: lines 35 and 54 in section 1 (line 35 with AMD's words), the calls after a failed test, which now stand in the README, the rows of the second run in section 5, and which `b4` counts for `printed`. "Tell AMD" and "send AMD" mean: the complete output, through the coordinator. Nothing of this has run on tensor memory yet. All instruction numbers are counts from the sm_103a machine code, not measurements.

| | FusedKernelLibrary, branch LTS-C++17-tmem-attention | fkl-benchmarks, branches e16-tmem and e16-tmem-fallback |
|---|---|---|
| for the day | 0e17c760ba7360263fa71d098d934a240b4fb97e | 5dfd88f92995499c305ee646a02dda706adc2489 (branch e16-tmem-affine) |
| fallback | d93064aaef0fcf3aca87595b66c11ce216238d12 | c57b35b508c7ee76d1512f0439a81de36016b00f |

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

Its FP8 row uses the packing of section 4 too. If the new packing wins, 4 of the 17 kernels of e16_fp8_cu change for sm_103a, and none for sm_103.
The new packing must stay behind the condition FK_HAS_TCGEN05 (builds for one architecture or family, such as sm_103a or sm_103f, of 100, 103 or 110): without it the four kernels of sm_103 could change too.

## 1. On the B300, before any timing: the two tests

    build103a/bin/Release/utest_flash_attention_tmem_instructions_cu     54 lines of the GPU, then 22 of the CPU
    build103a/bin/Release/utest_flash_attention_tmem_gpu_cu              222 lines

Each should take less than a minute. Time limits: 15 minutes for the first, 5 minutes for the second, set with GNU `timeout`, because it also stops the child process in which the first program runs its kernels. Send AMD both outputs at once, whatever they say. If a line fails:

| What fails | What it means | What to do |
|---|---|---|
| line 35, and in the GPU test "one key 8 above 4095 others, d64, tcgen05" | the FP8 sum of the tensor cores loses small products | no reason for the fallback. If the GPU test passes with "the tiles added by an IOp, tcgen05", the `_sum` rows take the place of the rows without it: list C. The same rules compare them. With D 128 only one block runs at a time then, so expect them slower. With 2^14 in line 35 the largest error in that line of the GPU test is about 0.065 (calculated); with another number it is another one. It can be above the 0.0625 in the row for the fallback, but that row is only for the case that the first test passed. If line 36 or line 54 failed too, or line 35 without this line of the GPU test: no list, ask AMD |
| line 36 | the same in bf16 | there is no such row: tell AMD, it takes minutes |
| lines 46 to 53 | fewer blocks run at once than planned | the outputs are right, only the speed suffers: go on |
| line 54, "pairs differ": of its five counts only "word of four e4m3" is not zero. The line names only the counts that are not zero (probability, edge probability, sum, product with a factor, word of four e4m3): a count that is not named is 0. The words "the fma differ" come after them | the packing of four values at once gives other bits | the plain rows still count, and only the two `_pack4` rows go out: list A |
| line 54, "pairs differ": another count is not zero, or "the fma differ". The line names only the counts that are not zero (probability, edge probability, sum, product with a factor, word of four e4m3): a count that is not named is 0. The words "the fma differ" come after them | the paired operations give other bits | the `_scalar` rows count: list B, and if "word of four e4m3" is not zero either, list B without the two `_pack4` rows |
| another line of the first test | a tcgen05 instruction does not do what the manual says | the fallback has the same instructions and does not help: tell AMD |
| "no answer in 60 s: a wait does not end" in the first test | a tcgen05 instruction never reports that it is done | the same: tell AMD. If the program then reaches the time limit, the lines up to there are enough |
| only the GPU test: it reaches the time limit, or a line with `tcgen05` has a large error against the exact result (FP8: largest above 0.0625 or mean above 0.004; bf16: above 0.003) | a mistake in the pattern | the fallback, after its own two tests (53 lines of the GPU, and 92) |
| only the GPU test, but only lines with `emulated`, or only the difference to FlashAttentionMmaDPP is too large | no mistake in the pattern. It is the old pattern, whose FP8 products are emulated on the B300, or tensor cores that keep fewer bits | no reason for the fallback: tell AMD |

**After one of these lines** the step `b4` waits for a word, and `timed`, `gputime` and `ncu` do not start. AMD's word is enough, and it comes through the coordinator. The complete calls stand in the README, in "After a failed test", which follows call 9: `check pipelines` for the time in which AMD reads (26 minutes, calculated), then the one that the word names: only lines 46 to 53, list A, list B, list B without the two `_pack4` rows, list C, or the fallback. `check` has to run before the others: without it, `timed` has only the libraries' own choices. In a list the part before the `|` are the main rows, the part after it the other rows (section 2). `B4_GO=1` says that a test failed and we go on, and a list has to be named again at every later start of `timed`, `gputime` and `ncu`.

If all lines passed and the log says OTHER MACHINE CODE, `b4` waits in the same way: send AMD `build/code/kernels.tsv` of the step `b4test` together with both outputs.

## 2. Which rows are right, and which count

    bash run.sh <work folder> b4

This step comes before the libraries are timed. It says which rows of FKL are right, and only these run in `timed`, `gputime` and `ncu`. None of its times is printed.

1. The main rows, `fkl_tmem_fp8`, `fkl_tmem_bf16`, `fkl_tmem_fp8_scalar` and `fkl_tmem_bf16_scalar`, run in one program call, in three rounds. If a round does not end well, there is no further one: each of the four runs again alone, one round, and only these runs count for them.
2. Then each other row runs alone, one round, so that a bad row takes only itself away: `fkl_tmem_fp8_kv64`, `fkl_tmem_bf16_kv64`, `fkl_tmem_bf16_kv128`, `fkl_tmem_fp8_pack4`, `fkl_tmem_fp8_kv64_pack4`. They are all choices of section 4 for the plain rows. Two of them are the kernel of `fkl_tmem_bf16` itself (128 keys with D 64, 64 keys with D 128): their difference to it shows the noise of the run.
3. The step adds the variants of a `_scalar` row by itself, for each type: if the median of the 60 ratios plain / `_scalar` (three rounds, 20 configurations, `time_ms_median`) is above 0.98, or if rule (b) below fails, or if there are not 60 ratios. In FP8 these are `fkl_tmem_fp8_scalar_kv64`, `fkl_tmem_fp8_scalar_pack4` and `fkl_tmem_fp8_scalar_kv64_pack4`, in bf16 `fkl_tmem_bf16_scalar_kv64` and `fkl_tmem_bf16_scalar_kv128`. The 0.98 is a margin, because this step is short. With `B4_ROWS` nothing is added.

**A row passes** if it is right in all 20 configurations of all its runs: `mean_abs_err` below 0.005 in FP8 and below 0.001 in bf16 (FKL's rows on the RTX 4090 have at most 0.0022 and 0.00026), and every element of the check input within 0.02 of 0.57872. If the check input is clearly lower or higher, that means the same as a failing line 35 (list C). A program call may take 180 s and 120 s more for each of its rows, here and in the later steps. After three runs that were stopped by this limit, `b4` starts no further one. After this step the smoke programs run again, as after `b4test`.

`timed`, `gputime` and `ncu` do not start if FP8 or bf16 has no row that passed. `B4_ROWS=none` runs the libraries alone. If a main row is stopped by the limit, or its `mean_abs_err` is too large, tell AMD: it can mean the same as a failed GPU test, and then the fallback is the way.

**Which rows count.** The plain rows take two values at a time, the `_scalar` rows one. For each type the plain row counts if
- (a) line 54 finds the same bits (known after `b4test`);
- (b) (known after `b4`) `max_abs_err` and `mean_abs_err` of the two rows are within 0.1 % of each other in all 20 configurations. They cannot be equal: the pairs have one rounding more per tile and add a row in another order;
- (c) (known after `timed`) the plain row is not slower: the median of the 20 ratios plain / `_scalar` is at most 1. In `timed` the ratio of a configuration is the mean of its 100 ratios, as in `tables/speedups.csv`.

If one of the three does not hold, the `_scalar` row counts for all 20 configurations of that type, and the plain call of the library gets the scalar operations before the merge. If only one of the two rows passed `b4`, that one counts, and AMD gets the output.

The step `timed` decides, not `b4`. After it the day has its result.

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

## 4. The variants, and what a result means

The rows of the points 1 to 3 that passed `b4` run in `timed` in the same program call as the plain rows, unless a list of section 1 leaves them out. So the conditions in this section only explain a result. They do not decide which rows run. The rows of point 4 only run if `B4_ROWS` names them.

1. **FP8, the instructions are close to 100 %:** `fkl_tmem_fp8_pack4`, with 5 to 6 % fewer instructions (528 / 578 with D 64, 566 / 660 with D 128). See "If the packing wins" below.
2. **D 64, a large wait for the products and neither share close to 100 %:** `fkl_tmem_fp8_kv64`, `fkl_tmem_bf16_kv64`. 4 blocks at once instead of 2, but 16 to 29 % more instructions.
3. **bf16 D 128, line 53 shows only one block at once:** `fkl_tmem_bf16_kv128`, with 9 to 18 % fewer instructions. It never has more than one block, so softmax and products take turns.
4. **Not worth the time:** the `_s64` and `_s32` rows. With the pairs they have 1 to 3 % more instructions than the same tile read at once.

**The rows to take, for each row that can count after section 2:**

| It counts | the packing | 64 keys | 128 keys | 64 keys and the packing |
|---|---|---|---|---|
| `fkl_tmem_fp8` | `fkl_tmem_fp8_pack4` | `fkl_tmem_fp8_kv64` | the row itself | `fkl_tmem_fp8_kv64_pack4` |
| `fkl_tmem_fp8_scalar` | `fkl_tmem_fp8_scalar_pack4` | `fkl_tmem_fp8_scalar_kv64` | the row itself | `fkl_tmem_fp8_scalar_kv64_pack4` |
| `fkl_tmem_fp8_sum` | `fkl_tmem_fp8_sum_pack4` | not useful | the row itself | not useful |
| `fkl_tmem_fp8_scalar_sum` | `fkl_tmem_fp8_scalar_sum_pack4` | not useful | the row itself | not useful |
| `fkl_tmem_bf16` | - | `fkl_tmem_bf16_kv64` | `fkl_tmem_bf16_kv128` | - |
| `fkl_tmem_bf16_scalar` | - | `fkl_tmem_bf16_scalar_kv64` | `fkl_tmem_bf16_scalar_kv128` | - |

Not useful: with the third product, tiles of 64 keys do not let more blocks run at once.

**If the packing wins** (coordinator, 2026-12-26; section 5 says when it wins): it counts for all 20 FP8 configurations or for none, and the record holds both rows. Both operations give the same word, so the library keeps ONE operation after the day: PackE4m3x4 then uses the faster form only in builds with tensor memory (the condition FK_HAS_TCGEN05), and the second name goes away. In all other builds its machine code must not change. For that reason e16_fp8_cu and e16_attention_cu are built for sm_103 on the B300, not for sm_103a. If it does not win, the second operation goes out before the merge.

## 5. The decision, from the step `timed`

The complete run for the record is the step `timed`: all rows of FKL that passed `b4`, in turn with all rows of the libraries, five starts with 20 repetitions of every row, 69 minutes for the whole step with the nine rows of FKL that `run.sh` takes by itself (calculated). Every further row adds about 2 minutes in `timed`, and 2 more in `gputime`. A second `timed` is only needed if rows count that the first one did not have. Then all rows that can count run, the plain and the `_scalar` ones with the variants of both, so nobody chooses rows on the day (call 11 of the README, 186 minutes):

    B4_ROWS="fkl_tmem_fp8,fkl_tmem_bf16,fkl_tmem_fp8_scalar,fkl_tmem_bf16_scalar|fkl_tmem_fp8_kv64,fkl_tmem_fp8_pack4,fkl_tmem_fp8_kv64_pack4,fkl_tmem_fp8_scalar_kv64,fkl_tmem_fp8_scalar_pack4,fkl_tmem_fp8_scalar_kv64_pack4,fkl_tmem_bf16_kv64,fkl_tmem_bf16_kv128,fkl_tmem_bf16_scalar_kv64,fkl_tmem_bf16_scalar_kv128" bash run.sh <work folder> b4 timed pack gputime ncu pack

and this second one alone is the record and alone decides. No ratio mixes two runs.

**Before any decision** AMD and the coordinator compare errors in the record: `max_abs_err` and `mean_abs_err` have to be equal to the last digit for a `_pack4` row and the same row without it, for the two pairs of bf16 rows with the same kernel, and for each row in all its runs. If they are not equal, nothing is decided, and AMD gets the CSV files.

**How the tile and the packing are decided** (AMD, 2026-12-28, before there is any number). A ratio is the mean of the 100 ratios of one configuration, `mean_of_a_over_b` in `tables/speedups.csv`, and the median goes over the configurations. The variant is always on top, over today's choice of the library, and it counts if the median is below 1. At 1 or above, today's choice stays.
- bf16: for each D, the median of the 10 ratios other tile / library's tile. With D 64 the other tile is `fkl_tmem_bf16_kv64`, with D 128 `fkl_tmem_bf16_kv128`.
- FP8: first the tile for each D in the same way, `fkl_tmem_fp8_kv64` / `fkl_tmem_fp8`, and once more with the packing, `fkl_tmem_fp8_kv64_pack4` / `fkl_tmem_fp8_pack4`. Then the packing: the median of the 20 ratios of `_pack4` with its tiles / the row without it with its tiles. Below 1, `_pack4` counts for all 20 configurations.
- If the `_scalar` rows count after section 2, the same with their variants.

The rows with both choices are in the run, and the comparison above includes them. Nothing else decides, the GPU times of `gputime` neither. A choice is made only between rows that passed `b4`: without `fkl_tmem_fp8_kv64_pack4`, for example, the tile with the packing is 128 keys. **The rule behind it: only a row that ran in the complete run, in all its configurations, can count** (coordinator, 2026-12-26).

The library chooses 64 keys for bf16 with D 128, else 128. The other tile can count instead, on three conditions:
1. The choice depends only on the type and on D, never on a single configuration.
2. The record holds both rows in all 20 configurations and says in its first lines which one counts and why.
3. The rule goes into the library before the merge (`flashAttentionTmemTileKeys`), so that the plain call chooses the tile by itself. The proof then compares the kernels of that plain call.

For the proof after the merge, keep for every FKL program the folder that `cuda_code_record.py record` writes: the measured binary with its sha256, its machine code, and the compiler with its version and options. `cuda_code_record.py compare` then shows whether the merged version has the same machine code.

If the day goes on with the fallback: its plain rows take one value at a time and always 128 keys, and it has no `_scalar`, `_kv128` and `_pack4` rows. Every step has to name it: `B4_VERSION=fallback bash run.sh <work folder> b4test b4 timed pack gputime ncu pack`. `check` has to run before it, as in section 1. It does not depend on the version of FKL, so it does not run again. Its four rows, all main rows, are `fkl_tmem_fp8,fkl_tmem_bf16,fkl_tmem_fp8_kv64,fkl_tmem_bf16_kv64`, and nothing is added to them. Its plain rows count; (a) to (c), the lists A to C and the packing do not apply. The tile: for each type and each D, the median of the 10 ratios `_kv64` / plain row. Below 1, 64 keys count.

## The affine step on tensor memory (E16 with o * a + b, bf16)

Written by the AMD session on 2026-12-28, before there is any number. Changed on the same day by NVIDIA's session on the word of the coordinator, with AMD's yes: a wrong row takes only itself away, and the script decides which rows run. Nothing of this has run on tensor memory yet.

fkl-benchmarks, branch e16-tmem-affine, commit 5dfd88f92995499c305ee646a02dda706adc2489. It is commit 541e6591 plus one new program, `e16_tmem_affine_cu`, and NVIDIA's code for the GPU time. FusedKernelLibrary stays at 0e17c760. This commit takes the place of 541e6591 in the clone of the final version: the preset `b300-tmem` now builds both programs, and `e16_tmem_cu` still has the machine code of 0b806ce9.

    python3 scripts/cuda_code_record.py record build/b300-tmem/bin/e16_tmem_affine_cu <another new folder> build.log
    sha256sum <another new folder>/kernels.tsv

The last line has to print 5244569b3471e74ab78a5bb68ca029ce223dad173e1eaa2c3bce80bb573cfef5 (20 kernels). If it prints something else, send AMD this kernels.tsv before the day.

**The rows.** The name is the row of `e16_tmem_cu` with the same attention, then the ending:
- `_epilogue_fused`: o * a + b is part of the last operation of the attention kernel, in fp32, before the only rounding to bf16. One kernel.
- `_epilogue_separate`: the same attention kernel as the row without the ending, then the kernel affineBf16 of `e16_attention_cu`. Two kernels.

Without E16_VARIANTS the program runs four rows for each D, in turn, in all 20 configurations: both endings with the library's tile (`fkl_tmem_bf16_epilogue_fused`, `fkl_tmem_bf16_epilogue_separate`) and both with the other tile (D 64: `fkl_tmem_bf16_kv64_epilogue_...`, D 128: `fkl_tmem_bf16_kv128_epilogue_...`).

**When.** In the step `printed`, beside the other rows with the affine step, after `b4` and `timed`. The heat-up is also the check: a row that is wrong there is named and goes out, the five starts run the others, and AMD gets the CSV. Then one small case with CUPTI, and five more starts with the GPU time, as in `gputime`. If the heat-up crashes, reaches its time limit (900 s) or has no right row, all rows of this program call go out, and the smoke programs run at once. If every program that was right in the step `smoke` is still right, the other programs of `printed` go on. If one is not, `run.sh` stops there and names it, and the next step waits for the word (README, "If the script stops"). At the end of `printed` the smoke programs run again, as after `b4`.

**Which rows run.** The script decides it from the step `b4`, nobody has to on the day. For every row the newest `b4` that had this row counts:
- the default rows (folder `tmem_affine`), if `fkl_tmem_bf16` passed `b4`;
- the `_scalar` rows of the list below (folder `tmem_affine_scalar`), if `fkl_tmem_bf16_scalar` passed `b4` and its variants ran there too, or if it passed and `fkl_tmem_bf16` did not;
- none with `B4_ROWS=none`, with the fallback, or if no bf16 row passed.

They are two calls of the program, because with E16_VARIANTS it runs every name for both D. The same happens after a wrong row in the heat-up, because the right ones are then named: a tile that is the library's own for one D repeats the plain row there. That costs time. The repeat is the same kernel, so it is as right or as wrong as the plain row for that D. If the plain row went out, every start says OUTPUTS WRONG for its repeat with the D where it was wrong, and these numbers do not count. With the other D the repeat takes the place of the plain row.

**Which rows count.** The affine rows decide nothing. For each D they follow the choice that `timed` made for bf16: the same tile, and the plain or the `_scalar` form. If `_scalar` counts, the rows of this list count, and the plain affine rows do not:

    E16_VARIANTS=fkl_tmem_bf16_scalar_epilogue_fused,fkl_tmem_bf16_scalar_epilogue_separate,fkl_tmem_bf16_scalar_kv64_epilogue_fused,fkl_tmem_bf16_scalar_kv64_epilogue_separate,fkl_tmem_bf16_scalar_kv128_epilogue_fused,fkl_tmem_bf16_scalar_kv128_epilogue_separate

With this list two of the three tiles are the same kernel for each D. The gain of the fusion is `_epilogue_separate` over `_epilogue_fused` with the same tile and form.

**How they pass.** `mean_abs_err` against the fp32 reference with the same a and b (1.25 and 0.5) is below 0.0015 in all configurations of the row and in every start. These are 20, but 10 for a `_kv64` or `_kv128` row of the default call, which runs only for the D where it is the other tile. The limit of 0.001 for the rows without the affine step does not fit here: the outputs lie around 0.5, where the rounding to bf16 alone gives a mean error of about 0.00073 (0.00081 with two roundings). 0.0015 is the limit of 0.001 carried through the affine step, plus this rounding. An output without one tile of 64 keys has at least 0.0017. Expected, from FKL's rows on the RTX 4090: fused 0.00072 to 0.00076, separate 0.00074 to 0.00083. `max_abs_err` and `mean_abs_err` of a row are the same to the last digit in every start.

The fallback has no affine rows. If the day goes on with the fallback, `printed` has to name it too: `B4_VERSION=fallback bash run.sh <work folder> printed`. Without the name, the script follows the rows of the final version that passed `b4` before, and this program can run.
