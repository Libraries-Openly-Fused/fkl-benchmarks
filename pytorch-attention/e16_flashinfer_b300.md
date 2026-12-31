# E16: FlashInfer 0.7.8 on the B300 and the H200

`e16_flashinfer_b300.py` measures FlashInfer on compute capability 10.3 with its own choice of a back-end and with its own kernels on tensor memory, in bf16 and with Q, K and V in FP8.
Decisions: Oscar, 2026-12-28, "Yes, add it (Recommended)" and, for the row with the affine step, "Yes, add this row (Recommended)", both relayed by the coordinator session.
The environment (56 packages), the mapping of the tensors and the facts about the library are in `e16_flashinfer.md`. Statements about the library come from its sources, tag v0.7.8. This page has no times: the
program was written without a B300, and nothing here has run on one.

## Rows

| row | what is called | kernel |
|---|---|---|
| `flashinfer_bf16` | the wrapper with `backend="auto"` | D = 64: fa2; D = 128: cuDNN |
| `flashinfer_fp8` | the same with e4m3 and three scales | fa2, which has none for these types: the row has the library's message and no time |
| `flashinfer_tmem_bf16` | the wrapper with `backend="cute-dsl"` | D = 64: "modular"; D = 128: "fmha" |
| `flashinfer_tmem_fp8` | D = 128: the same with e4m3 and three scales; D = 64: the library's function `cute_dsl_fmha_ragged_prefill` | "fmha" |
| `flashinfer_tmem_bf16@fmha` (named only) | the function `cute_dsl_fmha_ragged_prefill` | D = 64: "fmha" |
| `flashinfer_tmem_bf16@modular` (named only) | the wrapper `BatchPrefillCuteDSLWrapper` | D = 128: "modular" |
| `flashinfer_tmem_bf16_epilogue_fused` (named only) | the same wrapper with the variant `AffineAttention` | "modular", for both D |

The wrapper is `BatchPrefillWithRaggedKVCacheWrapper`. "fmha" and "modular" are the library's two kernels on tensor memory, in `cute_dsl/attention/fmha` and `cute_dsl/attention/prefill.py`; both have tiles of
128 queries and 128 keys. The two @ rows are the kernel that the wrapper does not take, so a D where it does take it has no such row.

- **`flashinfer_tmem_fp8`, D = 64.** The wrapper sends D = 64 to the modular kernel and then refuses the scales: "cute-dsl backend does not support FP8 scale parameters". The function under it takes them.
- **`flashinfer_fp8`.** The module that nvcc compiles for it has no GPU function, for either D, so this is no question of the GPU: "Invalid configuration : NUM_MMA_Q=2 ...".
- **The copy.** The wrapper of the modular kernel lets it write into a buffer of its own and then copies this buffer into the output. This copy is inside every timed call. The column `schedule` has the number of
  copies per call, and the header says it.
- **The affine step.** The fused row compares with the same kernel without the step: `flashinfer_tmem_bf16` for D = 64, `flashinfer_tmem_bf16@modular` for D = 128. a and b are constants of the kernel. The library's
  form for values of the call (`extra_params`, read as `self.params`) does not compile in this hook: "TypeError: 'NoneType' object is not subscriptable". The prefill kernel hands them to the hooks of the
  softmax and not to `transform_output`.
- **`enable_pdl`** stays at the library's default, True on this GPU, for fa2 and "fmha": in the blocks of back-to-back calls the GPU may launch a call before the one before it has ended. The modular kernel has no PDL.

## Commands

The variables of `e16_flashinfer.md`, section "Commands". Both input folders are those of FKL's programs, 262144 tokens per configuration.

    ROWS=flashinfer_bf16,flashinfer_fp8,flashinfer_tmem_bf16,flashinfer_tmem_fp8,flashinfer_tmem_bf16@fmha,flashinfer_tmem_bf16@modular,flashinfer_tmem_bf16_epilogue_fused      # the default is the first four

1. **Compile, before the timed runs.** It makes the three modules of nvcc, and it calls every row once on the GPU, untimed.

       python -W ignore pytorch-attention/e16_flashinfer_b300.py --compile-only --rows $ROWS --keep-kernels <new folder>
       (cd <new folder> && sha256sum -c $OLDPWD/pytorch-attention/e16_flashinfer_b300_kernels.sha256)

   The second line compares the 16 kernels of cute-dsl with those that this program compiled for sm_103a without a GPU. Their compiler is inside the pinned packages: another toolkit in `CUDA_HOME` and another
   number of SMs gave the same files. A difference is no error of the measurement, but it must be explained.
2. **The types of the products.** `cuobjdump -sass <kernel>.cubin` has only `UTCQMMA` as matrix instruction in the four files with `fp8` in their names, and only `UTCHMMA` in the other twelve.
3. **Time**, once for each `--rotate` 0 to 4.

       python -W ignore pytorch-attention/e16_flashinfer_b300.py --rows $ROWS --rotate 0 --out e16_flashinfer_b300.csv --input-dir <bf16 files> --fp8-input-dir <FP8 files>

`--profile` works as in `e16_flashinfer.py`. On a GPU other than these two the program stops, except with `--own-choice-test`, which runs only `flashinfer_bf16` and `flashinfer_fp8` and writes TEST into the CSV and into every row.

## On compute capability 9.0 (H200)

The same program runs one row there: `flashinfer_fp8`, the wrapper with `backend="auto"`, which takes the library's Hopper kernel, fa3, with FP8 products. `flashinfer_bf16` runs only if `--rows` names it (it is
the row `flashinfer` of `e16_flashinfer.py`). The rows on tensor memory are refused. Decision: Oscar, 2026-12-31, the rented GPU is an H200, relayed by the coordinator session. Nothing here has run on one.

    python -W ignore pytorch-attention/e16_flashinfer_b300.py --compile-only
    python -W ignore pytorch-attention/e16_flashinfer_b300.py --rows flashinfer_fp8 --rotate 0 --out e16_flashinfer_fp8.csv --fp8-input-dir <FP8 files>

- **The scales.** `run(q, k, v, scale_q, scale_k, scale_v)`, tensors of one fp32 value per head, as in the library's `tests/attention/test_hopper_fp8_attention.py`. The keywords `q_scale`, `k_scale` and `v_scale`
  do not reach this kernel in 0.7.8: with them alone the call stops with "Mismatched number of arguments".
- **The tiles.** D = 64: 192 queries, 128 keys, 16 warps; D = 128: 128 queries, 192 keys, 12 warps. The program reads them from the name of the kernel in a start for the GPU time.
- **The products.** `cuobjdump -sass` on the two modules has `QGMMA` as the only matrix instruction. `HGMMA` is the one of the bf16 kernels.
- **The check input.** 0.578720 is exact. The accumulation of these products may give a lower value.

## No compilation and no download in a timed call

- The modules of nvcc must be in the library's cache, else the run stops before it opens the CSV, as in `e16_flashinfer.py`.
- cute-dsl has no cache on disk. Every process compiles its kernels before the first timed row, with one small call for every row, D and mask: 2 to 3 s each on our CPU. The header has the checksum of every kernel.
  The program counts them after every row and stops if a new one appears.
- A row that is refused in this first call is not tried again. It gets the library's message, and the run goes on.
- For "fmha" the library asks NVIDIA's server for a ready kernel, in every call, unless `FLASHINFER_DSL_FMHA_LOCAL_DIR` names a folder. The program sets it to an empty one, so the library compiles its own source. The
  search in the empty folder repeats in every call; its cost is in the column `start_us_per_call`. If the start takes more
  than 0.8 of the time of a call, the note says THE CPU IS THE LIMIT.
- The name of the kernel that ran, its tiles and the copies per call are only in the CSV of a start for the GPU time (`E16_GPU_TIME`, see `e16_gpu_time.py`): no profiler runs in the starts for the whole call.

## Lines that the user writes

By the rule of `results/rtx4090/part-e-kernels/code-counts/count_statements.py`, as in `e16_flashinfer.md`: 3 statements (wrapper, `plan()`, call) for the rows with a wrapper, 1 for those that call the function, and 7
for the fused row: these 3 and 4 in the variant, which is GPU code of the user.
