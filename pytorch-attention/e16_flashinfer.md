# E16: FlashInfer 0.7.8 on the RTX 4090

`e16_flashinfer.py` runs FlashInfer in the three cases of the attention section: plain bf16 attention, the affine step `o * a + b` on the output, and K and V in FP8.
FlashInfer is the third library of the official attention measurement on the RTX 4090, after cuDNN and CUTLASS: Oscar's decision of 2026-12-26 (his "yes" to the fkl-paper session's question), relayed by the
coordinator session. This page has the facts about the library, the mapping, the options and the arithmetic. The numbers are in the record of the measurement under `results/`.
Statements about the library come from its sources, tag v0.7.8 (00fe7abc3).

## Environment

An environment of its own (FlashInfer brings cuda-python, the CUTLASS DSL and others; they should not go into `venv-torch`). Python 3.12, `torch 2.14.1+cu130`, `flashinfer-python 0.7.8`; all 56
packages are pinned in `e16_flashinfer_requirements.txt`. One command:

    uv venv -p 3.12 venv-flashinfer && VIRTUAL_ENV=$PWD/venv-flashinfer uv pip install --index-strategy unsafe-best-match -r pytorch-attention/e16_flashinfer_requirements.txt

The optional packages `flashinfer-jit-cache` and `flashinfer-cubin` (precompiled kernels) must not be installed: the library compiles its kernels with the nvcc of `CUDA_HOME`, as the other programs do.

## Commands

The same variables for all of them. The library starts `ninja` from `PATH`; the environment has one in its `bin` folder. `cuobjdump` must be in `$CUDA_HOME/bin` or in `PATH`.

    export CUDA_HOME=<CUDA 13.4>  FLASHINFER_WORKSPACE_BASE=<a scratch folder>  MAX_JOBS=4  PATH=$PWD/venv-flashinfer/bin:$PATH
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1

1. **Compile, before the window.** Six modules (three cases, two values of D), each 20 to 30 s with `MAX_JOBS=6` on a 16-thread CPU. They stay in `$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer`.

       python -W ignore pytorch-attention/e16_flashinfer.py --compile-only

2. **Time.** `--rotate 0`, `1` and `2` for the three runs: the order of the rows is then that of `e16_cutlass.cu` and `e16_cudnn.cu` with `E16_ROTATE` 0, 1 and 2.

       python -W ignore pytorch-attention/e16_flashinfer.py --out e16_flashinfer.csv --input-dir <E16 input files> --rotate 0

3. **Registers and achieved occupancy**, for the table of the paper (D = 64, dense, S = 512). `--profile` makes one call per row in an NVTX range, untimed.

       ncu --section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --cache-control all --clock-control base \
           --target-processes all --nvtx --nvtx-include 'regex:E16.*/' --export e16_flashinfer \
           python -W ignore pytorch-attention/e16_flashinfer.py --profile --dims 64 --seqs 512 --causal 0 --out e16_flashinfer_profile.csv --input-dir <E16 input files>

**A timed or profiled run never compiles.** Before the CSV is opened, the program asks for every module of the selected rows and D. If one is not in the cache, or if the library would compile it again now
(other options, another compiler or path, other sources, another text of the variant), it names the module and the reason, and stops. Ninja decides that, as in the library itself. At the end the program checks
that no library in the cache has changed.

A debug build stops the program too. `FLASHINFER_JIT_VERBOSE=1` alone makes one (`-O0 -g --device-debug`); to only see the nvcc commands, set `FLASHINFER_JIT_DEBUG=0` with it. `CC` and `CXX` select the host
compiler. `--tokens N` runs another number of tokens and needs the input files of an FKL program with the same number.

## What the CSV says

- The columns are those of `e16_baselines.py`, whose functions for the timing, the reference and the errors the program imports.
- The header has the tag and commit of FlashInfer, torch, all package versions and their differences from the pinned list, the compilers that are set now, the nvcc options, the library's environment variables,
  and the checksums of the input files.
- One header line per module: the checksum of the library, the checksum of the instructions of its GPU functions, and the nvcc and the host compiler that made it, read from the module. Equal library checksums
  show that two runs used the same file. The checksum of the instructions is also equal after a new compilation in the same way; the one of the library is not.
- The time of `plan()` is in the column `schedule`, as `plan() <ms> ms`: `re.search(r"plan\(\) ([\d.]+) ms", schedule)`.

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

In the machine code for sm_89 the matrix products are `HMMA.16816.F32.BF16` in all three rows, and none of the kernels that run here spills.

## Lines that the user writes

Counted by the rule of `results/rtx4090/part-e-kernels/code-counts/count_statements.py`: the wrapper, `plan()`, the call, and for the affine step its scale, its arguments and the C++ struct.

| row | statements | physical lines | GPU code of the user | regions of `e16_flashinfer.py` |
|---|--:|--:|---|---|
| `flashinfer` | 3 | 3 | no | lines 316, 405, 408 |
| `flashinfer_epilogue_fused` | 19 = 5 in Python + 14 in C++ | 24 = 6 + 18 | yes, the struct `AffineAttention` | lines 402, 324-325, 326, 411, 414; C++ 78-97 |
| `flashinfer_fp16` (development) | 3 | 3 | no | lines 320, 423, 426 |
| `flashinfer_fp8kv` | 3 | 3 | no | lines 317, 417, 420 |

- **11 or 14 for the struct.** The script alone gives 11, because the body of the hook is inside the parentheses of the macro `REGISTER_OUTPUT_TRANSFORM`. The table has 14: the hook counted as what it is, a
  function (1) with two statements (2). CUTLASS's GPU functions are counted in the same way. With 11 the row has 16 statements.
- `sm_scale` counts, because the user must hand it to a variant; FKL's rows count their two lines of the scale too. The other rows leave it to the library.
- Not counted, as for the other libraries: the workspace (a buffer) and the array of offsets. Each would add 1.
- The Python lines are up to 200 characters long, so compare statements, not physical lines.

## FP8: is it the same arithmetic as ours?

No. FKL multiplies every K and V value by the scale of its token in fp32 and rounds the product once to bf16, before the matrix products. FlashInfer converts e4m3 to bf16 without the scale, which is exact.
The scale of K then multiplies the fp32 **scores** of its column, after Q K^T, so K times scale is never rounded. The scale of V is applied **before** the product P V: it is first rounded to bf16 and then
multiplied with V in bf16, so there are two roundings where we have one. With E16's scales, 23.2 % of the products V x scale have other bits than ours (largest relative error 0.0059 against 0.0038;
calculated on the CPU for this arithmetic, not with FlashInfer's kernel). Our reference is the fp32 attention of value times scale, so the error columns compare both fairly. K is more exact in FlashInfer, V
less. At D = 128 it converts a whole tile inside the shared memory into a bf16 buffer; at D = 64 it converts every fragment after the load.

## Development only: fp16

`flashinfer_fp16` runs only if `--rows` names it, also for `--compile-only` (two more modules). Oscar's decision of 2026-12-26, relayed by the coordinator session: a first test, next to FKL's fp16 row.

    python -W ignore pytorch-attention/e16_flashinfer.py --rows flashinfer,flashinfer_epilogue_fused,flashinfer_fp8kv,flashinfer_fp16 --compile-only

- Inputs: the bf16 Q, K and V of the input file rounded to fp16, made once before the timing. The output is fp16. The error columns compare with the fp32 attention of these fp16 values.
- The call differs from the bf16 one in one statement: `plan()` gets fp16 as the two types. They are its defaults, so a user can also leave them out.
- `use_fp16_qk_reduction` stays at False, so Q K^T accumulates in fp32, as in our row. For an fp16 query this option does change the kernel.
- Tile, shared memory, grid and number of kernels are those of the bf16 row. The products are `HMMA.16816.F32`, and the kernels do not spill.

## No row with FP8 products

FlashInfer 0.7.8 has no attention with both products on FP8 tensor cores for D = 64 or 128 on compute capability 8.9. A row for it was planned in the same test; the library refuses all 20 configurations.

- The kernel with these products exists in `fa2` (`KernelTraits::USE_FP8_MMA` in `prefill.cuh`: e4m3 Q, K and V). Its conditions are one row of query warps, a tile of 64 keys, and output dimensions per warp in
  multiples of 64. This layout has four key warps, so **D must be at least 256**. Up to D = 256 the library also takes this layout only for requests of up to 16 queries on average.
- `BatchPrefillWithRaggedKVCacheWrapper` never launches it. With an e4m3 query, `run()` converts Q, K and V to fp16 and then stops: `Invalid configuration : NUM_MMA_Q=2 ... NUM_WARPS_Q=4 NUM_WARPS_KV=1`.
- `BatchPrefillWithPagedKVCacheWrapper` accepts an e4m3 query in `fa2` only on compute capability 12.0 (an assertion in `prefill.py`), and there D = 64 and 128 stop with the same `Invalid configuration`.
- Other backends: `fa3` is compiled only for sm_90a, `fmha_v2` only for major versions 9 and 12, and `cutlass` needs sm_100a or sm_110a. By the documentation `cute-dsl` is for SM100 or later, `cutile` for
  Blackwell and `cute-dsl-prims` for SM120 only. `cudnn` would time cuDNN's kernel.

The refusals of `fa2`, `fmha_v2` and `cutlass` come from the library's own host code, run with a stand-in for the CUDA runtime that answers as an RTX 4090 (for the paged wrapper also as compute capability 12.0).
As a control, D = 256 with 8 queries per request does launch the FP8 kernel in the same test. `cute-dsl` and `cutile` could not be tried in this way: for them only the documentation says so.
