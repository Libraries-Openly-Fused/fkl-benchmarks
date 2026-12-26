# FKL attention with both products in int8: development files

Development only (branch `scratch-int8`), nothing here is for `main`. No official row and no number for the paper: Oscar's decision of 2026-12-26, through the coordinator session.

- `0001-int8-operations-for-FlashAttentionMmaDPP.patch`: the commit for FKL, on top of 3c349426 (`LTS-C++17-fp8kv-conversion`). Use `git am`.
- `expected-output.txt`: what the int8 part of `utest_flash_attention_mma` prints, computed on a CPU: the test's own code and the library's operations, with only `mma.sync` written in C++. On a GPU the lines "wrong integers" must be the same. The errors of the others can differ in the last digits, because `ex2.approx` is not `exp2`.
- `../fkl-self/attention/e16_int8.cu` (target `e16_int8_cu`, sm_89 or newer): time and error of int8 next to FP8 and bf16, with E16's inputs and the check input. Its header has the rows. The variables are those of `e16_fp8_cu`.
