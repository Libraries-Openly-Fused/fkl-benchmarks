# E16: FlashInfer 0.7.8, a first test on the RTX 4090 (development only)

`e16_flashinfer.py` runs FlashInfer in the three cases of the attention section: plain bf16 attention, the affine step `o * a + b` on the output, and K and V in FP8.
Decision: Oscar, 2026-12-26, to a question of the fkl-paper session, relayed by the coordinator session ("Do you want the NVIDIA session to run a first test of FlashInfer on the RTX 4090, in the three cases of the attention section?" - "Yes").
The program was written without an NVIDIA GPU (commit 57d04be1). The NVIDIA session then ran it unchanged on the RTX 4090: 60 of 60 rows, one kernel per call. Statements about the library come from its sources, tag v0.7.8 (00fe7abc3).

## Environment and commands

An environment of its own (FlashInfer brings cuda-python, the CUTLASS DSL and others; they should not go into `venv-torch`). Python 3.12, `torch 2.14.1+cu130`, `flashinfer-python 0.7.8`; all 56
packages are pinned in `e16_flashinfer_requirements.txt`. One command:

    uv venv -p 3.12 venv-flashinfer && VIRTUAL_ENV=$PWD/venv-flashinfer uv pip install --index-strategy unsafe-best-match -r pytorch-attention/e16_flashinfer_requirements.txt

The optional packages `flashinfer-jit-cache` and `flashinfer-cubin` (precompiled kernels) are not installed: the library compiles its kernels with the nvcc of `CUDA_HOME`.

    export CUDA_HOME=<CUDA 13.4>  FLASHINFER_WORKSPACE_BASE=<a scratch folder>  MAX_JOBS=4
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 venv-flashinfer/bin/python -W ignore pytorch-attention/e16_flashinfer.py --out e16_flashinfer.csv --input-dir <E16 input files>

- The first run compiles six modules (three cases, two values of D), about one minute each with `MAX_JOBS=2` on the AMD machine; later runs load them from `$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer`
  (without the variable: from the home folder). `CC` and `CXX` select the host compiler.
- To see the nvcc commands, set **both** `FLASHINFER_JIT_VERBOSE=1` and `FLASHINFER_JIT_DEBUG=0`. `FLASHINFER_JIT_VERBOSE=1` alone also makes a debug build (`-O0 -g --device-debug`): on the RTX 4090 a call
  then took 388 ms instead of 0.47 ms. The program reads the options from the library's own functions, writes them into the CSV and stops before the first compilation if they make a debug build.
  A debug build that is already in the cache does no harm: the library compiles again when the options change.
- `--tokens N` runs another number of tokens; it needs the input files of an FKL program with the same number. `--profile` makes one call per row in an NVTX range for Nsight Compute, untimed.
- The columns are those of `e16_baselines.py`, whose functions for the timing, the reference and the errors the program imports.

## The mapping: no copy

`BatchPrefillWithRaggedKVCacheWrapper` with one head and `kv_layout="NHD"` takes Q, K, V as (BH x S, 1, D): a view of our (BH, S, D), as a ragged batch of BH requests of S tokens. The scales are a view
(BH x S, 1), and the output goes into a buffer with our layout. It serves all three cases, so there is one way per case.

The single call, `single_prefill_with_kv_cache`, would not need a copy of Q either: it reads Q through its strides, so the view `q.transpose(0, 1)` is enough, and K and V fit as `kv_layout="HND"`. But it
always returns a new contiguous (S, heads, D) tensor, which is not our layout. It is not used.

## What a user prepares once, outside the timed call

1. the workspace of 128 MiB (the size that the documentation recommends) and the wrapper object, which allocates another 8 MiB on the GPU and two pinned buffers;
2. `plan()`, once per set of offsets, mask and type: it cuts the batch into blocks on the host and copies the lists to the GPU. Its time is in the column `schedule`;
3. the compilation of the kernels (at the first `plan()` of a type and D; for the variant of the user, in the constructor).

## Options

| option | used | why |
|---|---|---|
| `backend` | `fa2` | the only one of this class for compute capability 8.9. `auto` resolves to it, but a variant of the user must name it. `fa3` is for 9.0; `cute-dsl*`, `cutile`, `cutlass` and `fmha_v2` are described for Blackwell or later; `cudnn` would time cuDNN's kernel |
| `q_data_type`, `kv_data_type` | bf16; bf16 or e4m3 | `plan()` assumes fp16 for Q if it is not given |
| `use_fp16_qk_reduction` | False (default) | Q K^T accumulates in fp32. With a bf16 query the option has no effect in this kernel: it accumulates in fp32 in both cases |
| `use_token_head_sf` | True for FP8 | one fp32 scale per token and head, as our input has |
| `fixed_split_size`, `disable_split_kv` | defaults | the library splits the keys only when all blocks then fit into two per SM. With 262,144 tokens (2,048 blocks) it does not |
| tile | no option | the library takes it from S, D and the shared memory (table below) |
| `enable_pdl` | default | no effect below compute capability 9.0 |

## Kernels per call

`flashinfer::BatchPrefillWithRaggedKVCacheKernel<KernelTraits<mask, 128, 2, keys / 16, D / 16, D / 16, 4, 1, ...>, RaggedParams>`, one per call at 262,144 tokens, grid 2,048 x 1 x 1, 128 threads:

| row | D = 64: tile, shared memory | D = 128: tile, shared memory |
|---|---|---|
| `flashinfer`, `flashinfer_epilogue_fused` | 128 x 64, 32,768 B | 128 x 32, 49,152 B |
| `flashinfer_fp8kv` | 128 x 64, 25,088 B | 128 x 32, 49,408 B |

With few tokens (4,096 checked) the library splits the keys and a second kernel runs, `PersistentVariableLengthMergeStatesKernel`. The program writes the tile (from the kernel's name), the split and the number
of kernels into every row, and the full names into `kernel_facts`.

## Lines that the user writes

Counted by the rule of `results/rtx4090/part-e-kernels/code-counts/count_statements.py`: the wrapper, `plan()`, the call, and for the affine step its arguments and the C++ struct.

| row | statements | physical lines | GPU code of the user |
|---|--:|--:|---|
| `flashinfer` | 3 | 3 | no |
| `flashinfer_epilogue_fused` | 18 = 4 in Python + 14 in C++ | 23 = 5 + 18 | yes, the struct `AffineAttention` |
| `flashinfer_fp8kv` | 3 | 3 | no |

- The script alone gives 11 for the struct, because the hook's body is inside the parentheses of the macro `REGISTER_OUTPUT_TRANSFORM`. The 14 count the hook as what it is, a function with two statements.
- Not counted, as for the other libraries: the workspace (a buffer), the array of offsets, and `sm_scale`, which only the affine row needs. Each would add 1. FKL's rows do count their two scale lines.
- The Python lines are up to 200 characters long, so compare statements, not physical lines.

## FP8: is it the same arithmetic as ours?

No. FKL multiplies every K and V value by the scale of its token in fp32 and rounds the product once to bf16, before the matrix products. FlashInfer converts e4m3 to bf16 without the scale, which is exact.
The scale of K then multiplies the fp32 **scores** of its column, after Q K^T, so K times scale is never rounded. The scale of V is applied **before** the product P V: it is first rounded to bf16 and then
multiplied with V in bf16, so there are two roundings where we have one. With E16's scales, 23.2 % of the products V x scale have other bits than ours (largest relative error 0.0059 against 0.0038;
calculated on the CPU for this arithmetic, not with FlashInfer's kernel). Our reference is the fp32 attention of value times scale, so the error columns compare both fairly. K is more exact in FlashInfer, V
less. At D = 128 it converts a whole tile inside the shared memory into a bf16 buffer; at D = 64 it converts every fragment after the load.

## Checked without a GPU

On the AMD machine, with this environment, nvcc 13.4 and g++ 13.4:
- the import, and the compilation of all six modules for sm_89;
- the machine code of the 12 kernels that run (three rows, two D, two masks): the matrix products are `HMMA.16816.F32.BF16` in every row, no spills, and the affine step adds 72 (D = 64) and 128 to 136
  (D = 128) instructions to the plain kernel;
- the program from start to end, all 60 rows, with a stand-in for the CUDA runtime that answers as an RTX 4090 and records the launches: the library's real host code accepted all shapes and types, and the
  numbers of kernels, grids, tiles and shared-memory sizes above come from it. a, b and the scale arrive in the kernel's parameters. The outputs were computed on the CPU from the arguments of the call, which
  checks the mapping and the references, **not** the kernels' results.

Not checked: any result or time of a kernel, the profiler's kernel names (the parser of the tile knows the two usual notations), the real time of `plan()`, and the link against the real `libcuda`.
