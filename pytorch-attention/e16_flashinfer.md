# E16: FlashInfer 0.7.8 on the RTX 4090 and the RTX 5050

`e16_flashinfer.py` runs FlashInfer in the three cases of the attention section: plain bf16 attention, the affine step `o * a + b` on the output, and K and V in FP8.
`e16_flashinfer_prims.py` runs it with Q, K and V in FP8, both products on FP8 tensor cores, on the RTX 5050 only: section "Both products in FP8".
`e16_flashinfer_b300.py` runs it on the B300: `e16_flashinfer_b300.md`.
FlashInfer is the third library of the official attention measurement, after cuDNN and CUTLASS: Oscar's decisions of 2026-12-26 (his "yes" to the fkl-paper session's questions, for the RTX 4090 and then for
the RTX 5050), relayed by the coordinator session. The official run on the RTX 4090 also names the row in fp16. This page has the facts about the library, the mapping, the options and the arithmetic.
The numbers are in the records of the measurements under `results/`.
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

1. **Compile, before the window**, with the same `--rows` as the timed run. One module per row and D, each 20 to 30 s with `MAX_JOBS=6` on a 16-thread CPU. They stay in
   `$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer`, in one folder per GPU architecture.

       ROWS=flashinfer,flashinfer_epilogue_fused,flashinfer_fp8kv,flashinfer_fp16      # RTX 4090. RTX 5050: without the last one, which is also the default
       python -W ignore pytorch-attention/e16_flashinfer.py --compile-only --rows $ROWS

2. **Time.** `--rotate 0`, `1` and `2` for the three runs. The rows rotate by the rule of `e16_cutlass.cu` and `e16_cudnn.cu` with `E16_ROTATE` 0, 1 and 2, modulo the number of rows. On the RTX 5050 add
   `--tokens 65536`, with input files of that size.

       python -W ignore pytorch-attention/e16_flashinfer.py --rows $ROWS --out e16_flashinfer.csv --input-dir <E16 input files> --rotate 0

3. **Registers and achieved occupancy**, for the table of the paper (D = 64, dense, S = 512). `--profile` makes one call per row in an NVTX range, untimed.

       ncu --section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --cache-control all --clock-control base \
           --target-processes application-only --nvtx --nvtx-include 'regex:E16.*/' --export e16_flashinfer \
           python -W ignore pytorch-attention/e16_flashinfer.py --profile --rows $ROWS --dims 64 --seqs 512 --causal 0 --out e16_flashinfer_profile.csv --input-dir <E16 input files>

   `--target-processes application-only` is needed, although we use `all` for the other libraries: this program starts child processes (`ninja`, `cuobjdump`), and `ncu` hangs at random when it follows them.
   Measured with this program: 5 of 14 calls hung with `all`, 0 of 22 with `application-only`.
4. **The probe of the FP8 products** (section "Both products in FP8"): one line per try, no times, no input files.

       python -W ignore pytorch-attention/e16_flashinfer.py --probe-fp8 --compile-only
       python -W ignore pytorch-attention/e16_flashinfer.py --probe-fp8 --out e16_flashinfer_fp8_probe.csv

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
| `backend` | `auto` (default) | the library chooses; the column `schedule` says what: `fa2` in the three rows and in fp16, on compute capability 8.9 and on 12.0. Only the variant of the user names `fa2`, because the library demands a name there |
| `q_data_type`, `kv_data_type` | bf16; bf16 or e4m3 | `plan()` assumes fp16 for Q if it is not given |
| `use_fp16_qk_reduction` | False (default) | Q K^T accumulates in fp32. With a bf16 query the option does not change the arithmetic. On 12.0 it changes the choice of `auto` (section "RTX 5050") |
| `use_token_head_sf` | True for FP8 | one fp32 scale per token and head, as our input has |
| `fixed_split_size`, `disable_split_kv` | defaults | the library splits the keys only when all blocks then fit into two per SM. With 262,144 tokens on 128 SMs (2,048 blocks) and with 65,536 on 20 SMs (512 blocks) it does not, in any configuration |
| tile | no option | the library takes it from S, D and the shared memory (table below) |
| `enable_pdl` | default | no effect below compute capability 9.0 |

## Kernels per call

`flashinfer::BatchPrefillWithRaggedKVCacheKernel<KernelTraits<mask, 128, 2, keys / 16, D / 16, D / 16, 4, 1, ...>, RaggedParams>`, one per call, 128 threads. The grid is 2,048 blocks at 262,144 tokens and 512 at 65,536. The tiles are the same on both GPUs:

| row | D = 64: tile, shared memory | D = 128: tile, shared memory |
|---|---|---|
| `flashinfer`, `flashinfer_epilogue_fused`, `flashinfer_fp16` | 128 x 64, 32,768 B | 128 x 32, 49,152 B |
| `flashinfer_fp8kv` | 128 x 64, 25,088 B | 128 x 32, 49,408 B |

With few tokens (4,096 checked) the library splits the keys and a second kernel runs, `PersistentVariableLengthMergeStatesKernel`. The program writes the tile (from the kernel's name), the split and the number
of kernels into every row, and the full names into `kernel_facts`.

In the machine code for sm_89 and sm_120 the matrix products are `HMMA.16816.F32.BF16` in the three rows and `HMMA.16816.F32` in fp16, and none of these kernels spills.

## RTX 5050: the library's other kernel

With the arguments of our rows, `auto` takes `fa2` on compute capability 12.0 as on 8.9. The library has a second kernel there, `fmha_v2`, and a comment in `prefill.py` says that it "outperforms FA2 at longer
sequences (S>=256) on SM120". `auto` takes it only if the caller passes `use_fp16_qk_reduction=True`, only for plain attention with Q, K and V all in bf16 or all in fp16, and never for the FP8 cache or a variant
of the user. For bf16 it accumulates in fp32 all the same (`fmha_v2_run.cu`), so with bf16 the option gives up no precision. Two more rows, which run only if `--rows` names them, and only on 12.x:

- `flashinfer_fmha_v2`: the plain row with that option. On SM120 the kernel wants K and V interleaved per token, so `run()` **first copies K and V into one new tensor, inside every timed call** (`torch.stack`).
- `flashinfer_fmha_v2_direct`: the same kernel through the public function `trtllm_fmha_v2_prefill`, without a plan. K and V are interleaved once before the timing (that time is in `schedule`), so the timed
  call is one kernel. It is the kernel without the copy, but it asks the user for another layout of the cache. Separate K and V are refused on SM120: the library generates no such kernel.

**`fmha_v2` is slower in every configuration on the RTX 5050**, contrary to that comment: 1.28 to 3.19 times the time of the plain row through the wrapper, and 1.20 to 2.90 times through the function, without
the copy (65,536 tokens, a development run of the NVIDIA session on 2026-12-26 at 110b55ae). So neither is a row of the official run.

One tile for both D: 64 x 64, blocks of 128 threads. The library always runs the kernel with ALiBi and the statistics of the softmax built in (`..._alibi_softmax_...`), although nobody asks for them: the first of
several equal conditions wins in its generated code. In the machine code for sm_120 the products are `HMMA.16816.F32.BF16`; the kernel for D = 64 has about 300 instructions that use local memory, the one for
D = 128 none. This module includes `cublasLt.h`, so `CUDA_HOME` must be a complete toolkit.

## Lines that the user writes

Counted by the rule of `results/rtx4090/part-e-kernels/code-counts/count_statements.py`: the wrapper, `plan()`, the call, and for the affine step its scale, its arguments and the C++ struct.

| row | statements | physical lines | GPU code of the user | regions of `e16_flashinfer.py` |
|---|--:|--:|---|---|
| `flashinfer` | 3 | 3 | no | lines 427, 526, 529 |
| `flashinfer_epilogue_fused` | 19 = 5 in Python + 14 in C++ | 24 = 6 + 18 | yes, the struct `AffineAttention` | lines 522, 437-438, 439, 532, 535; C++ 90-109 |
| `flashinfer_fp16` | 3 | 3 | no | lines 431, 544, 547 |
| `flashinfer_fp8kv` | 3 | 3 | no | lines 428, 538, 541 |
| `flashinfer_fmha_v2` | 3 | 3 | no | lines 433, 550, 553 |
| `flashinfer_fmha_v2_direct` | 3 | 4 | no | lines 522, 556, 559-560 |
| `flashinfer_prims_fp8` | 3 | 3 | no | `e16_flashinfer_prims.py`, lines 198, 199, 204 |
| `flashinfer_prims_fp8@q<Q>kv<K>` | 1 | 1 | no | `e16_flashinfer_prims.py`, line 210 |

- **11 or 14 for the struct.** The script alone gives 11, because the body of the hook is inside the parentheses of the macro `REGISTER_OUTPUT_TRANSFORM`. The table has 14: the hook counted as what it is, a
  function (1) with two statements (2). CUTLASS's GPU functions are counted in the same way. With 11 the row has 16 statements.
- `sm_scale` counts where the user must hand it over, that is for a variant and for `trtllm_fmha_v2_prefill`; FKL's rows count their two lines of the scale too. The other rows leave it to the library.
- `flashinfer_fmha_v2_direct` has no wrapper and no `plan()`: its three statements are the scale, the interleaving of K and V, and the call.
- `flashinfer_prims_fp8`: the wrapper, which names the back-end, `plan()` with the types, and `run()` with the three scales. The rows with another tile are one call of the function `sm120_fmha_fp8_ragged_prefill`,
  without a wrapper and a plan; it takes the product of the scales of Q and K inside `sm_scale`.
- Not counted, as for the other libraries: the buffers (workspace, output, interleaved K and V) and the arrays of offsets and lengths. Each would add 1.
- The Python lines are up to 200 characters long, so compare statements, not physical lines.

## FP8: is it the same arithmetic as ours?

No. FKL multiplies every K and V value by the scale of its token in fp32 and rounds the product once to bf16, before the matrix products. FlashInfer converts e4m3 to bf16 without the scale, which is exact.
The scale of K then multiplies the fp32 **scores** of its column, after Q K^T, so K times scale is never rounded. The scale of V is applied **before** the product P V: it is first rounded to bf16 and then
multiplied with V in bf16, so there are two roundings where we have one. With E16's scales, 23.2 % of the products V x scale have other bits than ours (largest relative error 0.0059 against 0.0038;
calculated on the CPU for this arithmetic, not with FlashInfer's kernel). Our reference is the fp32 attention of value times scale, so the error columns compare both fairly. K is more exact in FlashInfer, V
less. At D = 128 it converts a whole tile inside the shared memory into a bf16 buffer; at D = 64 it converts every fragment after the load.

## The row in fp16

`flashinfer_fp16` runs only if `--rows` names it, as the official run on the RTX 4090 does.

- Inputs: the bf16 Q, K and V of the input file rounded to fp16, made once before the timing. The output is fp16. The error columns compare with the fp32 attention of these fp16 values.
- The call differs from the bf16 one in one statement: `plan()` gets fp16 as the two types. They are its defaults, so a user can also leave them out.
- `use_fp16_qk_reduction` stays at False, so Q K^T accumulates in fp32, as in our row. For an fp16 query this option does change the arithmetic.

## Both products in FP8

On compute capability 12.0 FlashInfer has an attention with both products on FP8 tensor cores, in a back-end that the user must name. On 8.9 it has none for D = 64 and 128.

### 12.0: the back-end `cute-dsl-prims`, `e16_flashinfer_prims.py`

`backend="auto"` never takes it; the documentation calls it "an explicit SM120-only packed FP8 prefill backend". The program calls the same wrapper as the other rows, with the same views of our inputs (section
"The mapping"). Its inputs, reference and check input are those of `e16_fp8_baselines.py`.

- **Kernel.** One per call, written in the CuTe DSL and compiled by the package `nvidia-cutlass-dsl`, not by nvcc; all of it is in the 56 packages. Blocks of 12 warps: 8 compute, one
  loads with the TMA unit, three are idle.
- **Arithmetic.** The products are `QMMA.16832.F32.E4M3.E4M3` with fp32 accumulation. The probabilities are multiplied by 2^8 before they become e4m3, as in FKL and in cuDNN's engine. The scales of Q and K go
  into the scale of the scores, the one of V multiplies the output, so no scaled value is rounded before a product. The output is bf16.
- **Tiles.** The wrapper always takes 128 x 128. The library's function under it, `sm120_fmha_fp8_ragged_prefill`, also has 128 x 64, 64 x 128 and 64 x 64 (queries x keys). `--tiles all` runs them as rows
  `flashinfer_prims_fp8@q<Q>kv<K>`, so every configuration has the library's own tile and its fastest one.
- **What it refuses**, each with a message of its own; `--refusals` prints them: Q, K and V in any other type than e4m3, or Q in another type than K and V; an output in FP8; a scale that is a tensor, so also one
  scale per token or head; `o_scale`; more arguments of `run()`, which a variant of the user needs, so **the affine step cannot be fused**; `kv_layout="HND"`; `use_fp16_qk_reduction=True`; sliding windows. In the
  sources also custom masks, position encodings, a soft cap of the logits, and D other than 32, 64, 128 and 256. It accepts an fp16 output.

Commands, with the variables of the section "Commands". The library finds the target `sm_120a` itself; `CUTE_DSL_ARCH=sm_120` does not work, because the kernel uses an instruction that needs `sm_120a`.

1. **Compile, before the window**, with the same `--tiles`, `--dims` and `--causal` as the timed run: 16 kernels, 1 to 3 s each.

       python -W ignore pytorch-attention/e16_flashinfer_prims.py --compile-only --tiles all

2. **Time**, with `--rotate 0`, `1` and `2`. The input files are those of `e16_fp8_cu` (`E16_FP8_INPUT_DIR`) with the same number of tokens; 65,536 is the default here.

       python -W ignore pytorch-attention/e16_flashinfer_prims.py --tiles all --out e16_flashinfer_prims.csv --input-dir <E16 FP8 input files> --rotate 0

3. **Registers and achieved occupancy** (D = 64, dense, S = 512). `application-only` for the reason given above.

       ncu --section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --cache-control all --clock-control base \
           --target-processes application-only --nvtx --nvtx-include 'regex:E16.*/' --export e16_flashinfer_prims \
           python -W ignore pytorch-attention/e16_flashinfer_prims.py --profile --tiles all --dims 64 --seqs 512 --causal 0 --out e16_flashinfer_prims_profile.csv --input-dir <E16 FP8 input files>

**A timed or profiled run never compiles.** The program sets `FLASHINFER_DISABLE_JIT`, with which the library loads these kernels from its cache and refuses to compile. If one is missing, or if other versions of
the packages made it, the program names it and stops before the CSV is opened. Should the library want yet another kernel during the run, it raises an error: the
program stops, or the row says that it did not run.

The header of the CSV has the facts of `e16_flashinfer.csv` (tag and commit of FlashInfer, the package versions and their check against the pinned list, the checksums of the input files), the commit of this
repository, and one line per kernel with the checksum of its object file, which is the same after a new compilation. The column `schedule` has the tile and the time of the wrapper and `plan()`. The first
configuration is the check input, not timed. If starting a call takes the CPU longer than 0.8 of the call's time, the column `note` says so.

### 8.9: none, and the probe

FlashInfer 0.7.8 has no attention with both products on FP8 tensor cores for D = 64 or 128 on compute capability 8.9. `--probe-fp8` of `e16_flashinfer.py` records that on the GPU itself: it asks both wrappers,
with their default back-end, for it, with Q, K and V in e4m3, in all configurations, and writes the library's own message into the column `note` (`REFUSED: ...`). In a check with a stand-in for the CUDA runtime,
40 of 40 tries were refused, as an RTX 4090 and as an RTX 5050 (there too, because the default back-end is not `cute-dsl-prims`).

- The kernel with these products exists in `fa2` (`KernelTraits::USE_FP8_MMA` in `prefill.cuh`: e4m3 Q, K and V). Its conditions are one row of query warps, a tile of 64 keys, and output dimensions per warp in
  multiples of 64. This layout has four key warps, so **D must be at least 256**. Up to D = 256 the library also takes this layout only for requests of up to 16 queries on average.
- `BatchPrefillWithRaggedKVCacheWrapper` never launches it. With an e4m3 query, `run()` converts Q, K and V to fp16 and then stops: `Invalid configuration : NUM_MMA_Q=2 ... NUM_WARPS_Q=4 NUM_WARPS_KV=1`.
- `BatchPrefillWithPagedKVCacheWrapper` accepts an e4m3 query in `fa2` only on compute capability 12.0: elsewhere an assertion in `prefill.py` stops it, and there D = 64 and 128 stop with the same
  `Invalid configuration`.
- Two controls show that the probe can see a kernel. `flashinfer_fp8q_control_d256_q8`: D = 256 with 8 queries per request, a shape for which the FP8 kernel exists. It runs on 12.0, but **on 8.9 the assertion
  refuses this one too**. `flashinfer_fp8q_control_bf16q`: the same paged call with a bf16 query, which runs on both.
- Other backends, not tried by the probe: `fa3` is compiled only for sm_90a, `fmha_v2` only for major versions 9 and 12 (and refuses e4m3 on SM120), and `cutlass` needs sm_100a or sm_110a. By the documentation
  `cute-dsl` is for SM100 or later, `cutile` for Blackwell and `cute-dsl-prims` for SM120 only (above). `cudnn` would time cuDNN's kernel.
