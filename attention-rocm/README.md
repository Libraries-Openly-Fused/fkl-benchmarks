# E16 on AMD GPUs

`e16_attention_rocm` is the flash attention experiment of the paper (E16) on an AMD GPU with matrix instructions in its work groups (RDNA4, gfx1200): the rows of `fkl-self/attention/e16_attention.cu`,
`fkl-self/attention/e16_fp8.cu`, `attention-libraries/` and `pytorch-attention/` with the libraries that AMD GPUs have. One program, so all rows of a configuration run in the same process, one after the other.

| Row | What runs |
| --- | --- |
| `mma_raw`, `fkl_fp16`, `fkl_fp8` | FKL, `fk::FlashAttentionMmaDPP<fk::ParArch::GPU_AMD, D>`: Q, K, V and both products in bf16; in fp16; in fp8 (e4m3, one scale for each of Q, K and V) |
| `ck_fmha`, `ck_fmha_fp16`, `ck_fmha_fp8` | Composable Kernel (CK), its own choice of the kernel (`fmha_fwd`) |
| `ck_fmha_alt`, `ck_fmha_fp16_alt`, `ck_fmha_fp8_alt` | CK's template with a tile that CK does not ship and with CK's compiler options, only where the pass over the tiles found a faster one |
| `flash_attn`, `flash_attn_fp16` | flash-attention 2: on this GPU its kernels are those of CK, always with the log-sum output. The row runs the kernels of CK f8d3f0da, as `ck_fmha`; flash-attention's repository itself has CK 6ea412f8 of 1 December 2026. In the design runs both gave the same times (FKL's time divided by theirs: 0.767 to 0.927 with f8d3f0da, 0.766 to 0.926 with 6ea412f8) |
| `flash`, `flash_fp16` | PyTorch's own flash attention (`scaled_dot_product_attention` with `SDPBackend.FLASH_ATTENTION`): the kernels of AOTriton 0.13.0 (commit 6e00ef3e) in the package of PyTorch 2.14.1, started with AOTriton's function `attn_fwd` and PyTorch's arguments. PyTorch itself uses them on this GPU only with `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`. It has no fp8 |
| `triton`, `triton_fp16`, `triton_fp8` | E16's Triton kernel with the fastest plan of its autotuner's list |
| `aiter_triton`, `aiter_triton_fp16`, `aiter_triton_fp8` | the Triton kernel of AMD's aiter library, with aiter's own tile |
| `migraphx`, `migraphx_fp16`, `migraphx_fp8` | MIGraphX, its own choices; `*_tuned` after its exhaustive tuning |
| `migraphx_kvcache*` | causal only: MIGraphX's graph for GroupQueryAttention, the only one for which its compiler skips the scores above the diagonal. The operator also copies K and V into a KV cache (two kernels, their times are in `kernel_facts`), which no other row does |
| `mma_epilogue_fused`, `mma_epilogue_separate`, `ck_epilogue`, `ck_epilogue_fused`, `migraphx*_epilogue*` | the attention in bf16 and an affine step on its output: in the attention kernel (FKL fused, CK fused, MIGraphX) or in a kernel after it |
| `mma_int8kv_fused`, `mma_int8kv_separate`, `ck_int8dequant`, `migraphx*_int8kv*` | K and V in int8 with one fp32 scale per token, products in bf16: converted in the attention kernel (FKL fused) or in kernels before it. `migraphx_int8kv_inputfusion`: with MIGraphX's switch that fuses them |
| `mma_fp8kv_fused`, `mma_fp8kv_separate`, `ck_fp8dequant`, `migraphx*_fp8kv*` | the same with K and V in e4m3 |

FKL's separate steps are those of the NVIDIA programs: `affineBf16` (one value per thread) and the library's own conversion (8 values per thread). CK's separate steps are the fast hand-written kernels of the CUTLASS
rows: 8 values per thread for the affine step, 16 for the conversion, K and V in one kernel.

`ck_epilogue_fused` has the affine step inside CK's attention kernel. CK's kernel template takes the epilogue, the part that stores the output, as a template parameter, and its README names steps after the attention as the
use of it. The row's epilogue (`CkAffineEpilogue` in `e16_rocm_ck_tile.h`) computes o * 1.25 + 0.5 on the fp32 sums and then calls CK's own epilogue, so there is one rounding to bf16, as in FKL's fused row. CK's sources are
unchanged. Every configuration has the tile that `ck_epilogue` uses there, CK's own choice included, put together from CK's template (`bf16affine` in `ck_tiles.txt`). The kernel passes no arguments to an epilogue, so 1.25 and 0.5
are constants of CK's kernel. They are constants in MIGraphX's graph too (literals). In FKL's kernel they are values at run time, read from the kernel's arguments. So this difference can only help the others, not FKL.

CK's attention kernel has no such place for K and V in one byte with one scale per token: its matrix products take the same kind of format for Q and K and for the probabilities and V, the functions per element that the kernel
passes for K and V are the identity, and its scales for fp8 are one per tensor or one per block of N0 keys or more. So the conversion for CK is a kernel before the attention.

Inputs (byte for byte the files of the NVIDIA programs, the SHA-256 are in the notes of the CSV), configurations, error against an fp32 attention, columns, files and the two kinds of starts are those of E16
(`common/gpu_time.h`). Two things are different:

- **The kernels of Triton, aiter and PyTorch are started from C++**, on NVIDIA GPUs from Python. This takes Python's part out of their whole call and can only make them faster. The output of `flash` and `flash_fp16` is that of
  PyTorch's own call bit for bit, and the code of the 288 Triton kernels is the code that Triton's own launcher makes.
- **The warm-up.** The clock of this GPU follows its power, and after a pause it needs more than a second of the same work until it stays. Every row runs for at least 2 s of GPU time and until two windows of 0.25 s agree
  within 2 percent (10 s at most, the note says so). After a pause the GPU sometimes stays at 1.9 GHz and 90 W for 0.3 to 0.9 s, and two windows can agree in that state too. In a rehearsal of four starts (3,412 timed rows) this
  happened at the beginning of two warm-ups, was over 0.7 s after their start, and never reached a timed block.

## Build

Needs ROCm 10.1 with rocprofiler-sdk, CK's source tree, MIGraphX, the PyTorch package for ROCm and AOTriton's headers of the same commit.

```bash
git clone https://github.com/ROCm/composable_kernel.git && (cd composable_kernel && git checkout f8d3f0da)
attention-rocm/build_ck.sh composable_kernel ck-build        # CK's kernels, from its own generator, with its own options
git clone https://github.com/ROCm/aotriton.git && (cd aotriton && git checkout 6e00ef3e)   # only its headers: the library is the one of PyTorch
cmake -S . -B build -G Ninja -DFKLB_ENABLE_CUDA=OFF -DFKLB_BUILD_ATTENTION_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1200 \
      -DFKLB_CK_DIR=$PWD/composable_kernel -DFKLB_CK_FMHA_LIB=$PWD/ck-build/libck_fmha.a -DFKLB_MIGRAPHX_ROOT=<MIGraphX> \
      -DFKLB_AOTRITON_DIR=$PWD/aotriton -DFKLB_AOTRITON_LIB=<site-packages>/torch/lib/libaotriton_v2.so
ninja -C build
```

## The kernels that are made before

The program loads the kernels of Triton, aiter and MIGraphX from `E16_KERNEL_DIR`; nothing is compiled in a timed start. MIGraphX opens its parts by their names, so its two `lib` folders and the one of ROCm have to be
in `LD_LIBRARY_PATH`, for its compiler and for the program.

```bash
mkdir -p kernels/migraphx
python3 attention-rocm/compile_triton.py kernels                                            # needs torch and Triton, no GPU
TRITON_CACHE_DIR=$(mktemp -d) python3 attention-rocm/compile_aiter.py <aiter> kernels       # runs aiter once per configuration
python3 attention-rocm/compile_migraphx.py build/bin/e16_rocm_migraphx_compile $E16_INPUT_DIR kernels own
python3 attention-rocm/compile_migraphx.py build/bin/e16_rocm_migraphx_compile $E16_INPUT_DIR kernels tuned    # times its candidates on the GPU: hours, and nothing else may use it
```

The input files have to be there for the third and the fourth command (the scales of the fp8 graphs are constants of the graph): any start of the program writes them.

## The plans, then the timed starts

CK's tiles (`ck_tiles.txt`) and the plans of E16's Triton kernel are chosen in three passes of their own, from the median of the three. Their times are no results.

```bash
for i in 0 1 2; do
    mkdir -p pass$i
    (cd pass$i && E16_ROTATE=$i E16_PLANS=all E16_VARIANTS=ck_fmha,triton E16_ITERS=5 E16_WARMUP_MS=1000 ../build/bin/e16_attention_rocm_hip)
done
python3 attention-rocm/choose_plans.py -o plans.tsv pass?/e16_attention_rocm.csv
```

Then the ten timed starts, `starts/call/run1` to `run5` for the whole call and `starts/gpu/run1` to `run5` for the GPU time. 5 starts x 20 blocks are the 100 repetitions of a result. The first row moves from start to start,
and the runs 2 and 4 go through the rows backwards, so a row does not always have the same one before it. The ten starts take 6 hours and 45 minutes.

```bash
E16_PLAN_CHOICES=plans.tsv attention-rocm/run_starts.sh build starts
```

`python3 attention-rocm/check_clocks.py starts` then shows every row that did not run at the clock that the GPU keeps under load, and every row whose memory clock was not
that of most starts. It changes no result.

## Limits

- **CK's tiles.** The pass that made `ck_tiles.txt` timed 501 tiles, all at S = 1024. Only the best seven per number format, head dimension and mask ran at the other lengths. A tile that is fast only at another length was
  not tried there, and nothing is known about sizes outside the list in the head of that file. The kernel of an `*_alt` row is CK's template with a tile that CK does not ship.
- **fp16, D = 64.** CK's template with a tile that CK does not ship (M 128, N 64) was a little faster than FKL in most of these configurations. The cause is not known.
- **fp8 with one key far above the others.** Every fp8 row also runs once with such an input (S = 4096, one key above 4095 equal ones; every output should be 0.57872). These check rows have no time; the column `note` has what each library gives.
- **aiter's FlyDSL kernel** is not here: its wrapper refuses this GPU (`flydsl_flash_attn_func requires gfx1201`).
- **MIGraphX's tuning in fp16.** MIGraphX chooses the kernel with its own timing. In fp16 its choice was slower than its default in 6 of 20 configurations of the rehearsal. Both rows stay in the record.
- **MIGraphX, fp8, S = 8192.** No time: its graph for fp8 products keeps the fp32 scores of all heads, 8.59 GB.
- **Tokens of K and V in one byte.** The conversion in FKL's attention kernel runs again for every tile of Q, the one in a kernel of its own runs once. The fused row is not the faster one in every configuration; whether this is the reason was not tested.
