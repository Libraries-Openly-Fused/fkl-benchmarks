# fkl-benchmarks

Benchmarks and measurement tooling for the Fused Kernel Library (FKL) paper (IEEE TPDS, revision 2) and its two wrapper
libraries, cvGPUSpeedup-FastOpenCV and FastNPP. Apache-2.0 (see `LICENSE`); moved code keeps its original licence headers.
The libraries are pinned as submodules; the benchmarks were moved here from their `benchmarks/` directories (see
`PROVENANCE.md` for the source commit and checksum of every moved file, and `git log -p` for what was changed).

## Layout

| folder | content |
|---|---|
| `external/` | submodules, pinned: `fkl` (FusedKernelLibrary, LTS-C++17), `cvGPUSpeedup` (cvGPUSpeedup-FastOpenCV, LTS-C++17), `FastNPP` (LTS-C++17) |
| `cmake/` | the CUDA 13.4 pin, target helpers (every target declares its back-ends `cu` / `hip` / `cpp`), build info |
| `common/` | shared harness: `main`, one-block CSV writers (C++ and Python), `system_info.h` (the CSV header), device-attribute dump |
| `fkl-self/` | FKL against itself: horizontal fusion (+ CUDA Graphs), thread fusion, latency hiding, instructions per operation, compile-time seed |
| `opencv-cuda/` | cvGPUSpeedup against OpenCV-CUDA: vertical fusion chains (generated), data size, CPU time, wrapper overhead, batched DNN preprocessing |
| `opencv-cpu/` | FKL CPU back-end against OpenCV on the CPU (`-DFKLB_BUILD_OPENCV_CPU=ON`; needs only OpenCV core and imgproc, any 4.x) |
| `npp/` | FastNPP against NPP |
| `handwritten-cuda/`, `triton/`, `torch-inductor/`, `pytorch-attention/` | baselines added in revision 2 (to come) |
| `cross-library/` | E21: one pre-processing sequence (crop, bilinear resize, swap, normalise) in FKL, a hand-written kernel, Thrust (`-DFKLB_BUILD_CROSS_LIBRARY`, default ON), and in PyTorch eager, torch.compile, JAX/XLA and TVM (Python, their own virtual environments); see `results/rtx4090/e21-cross-library/README.md` |
| `attention-libraries/` | E16-COMPOSE: E16's plain, epilogue and fp8 rows composed from cuDNN (cudnn-frontend graphs) and from CUTLASS's example-41 attention kernel with hand CUDA kernels for the separate steps (`-DFKLB_BUILD_ATTENTION_LIBRARIES`, default OFF; needs `FKLB_CUDNN_ROOT`, `FKLB_CUDNN_FRONTEND_DIR`, `FKLB_NVRTC_LIB`, `FKLB_CUTLASS_DIR`; `e16_cudnn_cu` checks the cuDNN and NVRTC it loads, so run it without an `LD_LIBRARY_PATH`, e.g. under `env -i`); the matching Python rows are in `pytorch-attention/e16_baselines.py`, in their own invocation (`--backends epilogue_flashattn,fp8dequant_flash,fp8dequant_compiled_flash,fp8dequant_flashattn,fp8dequant_compiled_flashattn`); `--backends rows4` selects the rows of flash-attention 4 and of cuDNN's Python engine, for the RTX 5050 |
| `fkl-self/attention/e16_attention.cu` | E16 with FKL: plain bf16 attention, K and V in int8 or FP8 converted in the kernel (`*_fused`) or in a step of its own (`*_separate`), the epilogue fused or separate. A call of a `*_separate` row launches three kernels: the library's conversion (`fk::TransformDPP` with `fk::makeTokenBytesRead`) for K and for V, then the attention |
| `fkl-self/attention/e16_fp8.cu`, `attention-libraries/e16_fp8_cutlass.cu`, `pytorch-attention/e16_fp8_baselines.py` | E16 with Q, K and V in FP8 (e4m3, one scale each), for GPUs with FP8 tensor cores: FKL and cuDNN compute both products in FP8, CUTLASS and flash-attention convert to bf16 first. `e16_fp8_cu` also has the same attention in bf16 and in fp16, the same call with other operations. It writes the input files (`E16_FP8_INPUT_DIR`) and runs first; the format is in `attention-libraries/e16_fp8_common.h` |
| `attention-libraries/e16_fp8_cudnn.cu`, `attention-libraries/e16_cutlass77.cu`, `pytorch-attention/e16_fp8_baselines.py --rows native` | the other libraries on a GPU with tensor memory (sm_103a: B300), each in FP8 and in bf16 on the same inputs: cuDNN from C++ (it also prints the plans that the library offers), CUTLASS's example 77 (built only with `FKLB_CUDA_ARCH=100a` or `103a`), cuDNN from Python and flash-attention 4 |
| `attention-libraries/e16_cutlass88.cu`, `pytorch-attention/e16_flashinfer_b300.py` | two libraries on an H200 (sm_90a), on the same inputs: CUTLASS's example 88 in bf16 (built only with `FKLB_CUDA_ARCH=90a`), three rows for each kernel of its driver: alone, with the affine step in its epilogue (`e16_cutlass88_epilogue.h`), and after a separate conversion of K and V from FP8 (the fused rows do not write the log-sum-exp, one fp32 per query, and the other two do, because the example's own epilogue has no option without it: so a fused row can be faster than its plain one); and FlashInfer with both products in FP8 (`pytorch-attention/e16_flashinfer_b300.md`). A user writes 45 statements for the fused affine row of example 88; a shorter form, 33 statements, loops over the registers and then calls the example's own epilogue, and its price is one more multiply-add per output value and the log-sum-exp, which it still writes: it is not in the program |
| `attention-libraries/e16_cudnn_fusion.cu` | no row and no times: asks cuDNN whether it does the affine step, or the conversion of K and V from FP8, in one graph with the attention on this GPU; the answers so far are in `attention-libraries/e16_cudnn_fusion.md` |
| `scripts/` | SASS/PTX tools, system-info dump, one script per figure (to come) |
| `results/` | committed CSVs: `results/<system>/<experiment>/`, plus `results/<system>/system-info/` |

## Build

Everything is built with CUDA 13.4 and strict C++17. Source the environment file first, then use a preset:

```bash
export FKLB_CUDA_HOME=/usr/local/cuda-13.4 CUDA_VISIBLE_DEVICES=0   # the CUDA 13.4 toolkit root and the GPU (nvidia-smi index)
source scripts/env-cuda13.4.sh                                       # PATH, LD_LIBRARY_PATH, PCI_BUS_ID order
git submodule update --init --recursive     # external/fkl (and its thread-pool, for ParArch::CPU_MULTITHREAD), external/cvGPUSpeedup, external/FastNPP
cmake --preset rtx4090 -DOPENCV_DIR=<OpenCV install prefix>
cmake --build build/rtx4090 -j 16
```

- The presets (`rtx4090`: sm_89, `rtx4090-fmad-off`: the same with `-fmad=false` for the numerics experiment, `rtx5050`:
  sm_120, flash attention only) take the `nvcc` from `$FKLB_CUDA_HOME`, and the configure fails if the nvcc is not 13.4
  (`FKLB_REQUIRED_NVCC`), so a different CUDA on `PATH` or in `/usr/local/cuda` can never be picked up silently.
- A `CMakeUserPresets.json` (ignored by git) can inherit a preset and set `OPENCV_DIR` for the machine.
- Targets are named `<benchmark>_<backend>` (`benchmark_latency_hiding_cu`, `..._cpp`, `..._hip`). A benchmark builds only the
  back-ends it declares: the `opencv-cuda/` and `npp/` ones are `cu` only; the `fkl-self/` ones also build for `cpp` and `hip`.
  The HIP back-end needs `amdclang++` and an AMD GPU (it was not built on the NVIDIA machine).
- The vertical fusion chains generate one translation unit per experiment (`NUM_EXPERIMENTS`, 200 by default = the paper's
  19,902 operations; nvcc writes the phase times of each to `build/.../kernelN.csv`) and take hours to build. The three used
  by the paper (`mul_add1`, `mul1`, `mul_add`) are built by default; `-DFKLB_BUILD_VF_EXTRA=ON` adds the other four.

## Run

Run a benchmark from the directory where its CSV should go (`ctest` does it from `build/<preset>/run/<target>/`). Every CSV
starts with `# key: value` lines: the commits of this repository and of the three submodules (with `-dirty` when the working
tree is not clean), nvcc, flags, the GPU, driver, CUDA driver API and runtime versions and the clocks. Read them with
`pandas.read_csv(path, comment='#', skipinitialspace=True)`. A CSV has one block per type combination; the warm-up sweep
that used to write a first block of junk is no longer written.

Serialise the GPU jobs: one benchmark at a time on the GPU being measured. `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
`CUDA_VISIBLE_DEVICES` (set by the environment file) select it.

### Compiling while a run is measuring

`scripts/run_e0.sh` runs the E0 experiments one after the other and holds between two experiments while the directory
`results/rtx4090/.pause` exists (a file inside it keeps it held; whoever creates one removes it). Anything else that needs the GPU
(a test run, a profiler, a new experiment) happens inside such a paused window, never while an experiment is measuring.
Compile-only work does not need a window and may run at the same time on other CPU cores: the E0 runs are pinned to cores 0-3 and
their SMT siblings 16-19, builds use 4-15 and 20-31 (`taskset`, `nice`), and `scripts/e3_sweep.py` (compile-time sweep) uses one
core of its own and never executes the programs it builds. **Do not execute a binary you have just built to see if it works while
a run is measuring**: a CUDA context on the GPU being measured disturbs the row that is being measured (this happened once, on
2026-10-30, and is recorded in `results/rtx4090/e0-run.log`; that experiment was run again).

## Environment of the reported results

- GPU: RTX 4090 (sm_89, `results/rtx4090/system-info/`); the RTX 5050 (sm_120) is used for the flash-attention experiment only.
- Toolkit: CUDA 13.4.3 (nvcc 13.4.92); driver 610.43.02 (nvidia-smi reports "CUDA 13.3" for the driver; the 13.4 runtime runs
  on it through CUDA minor-version compatibility, and the CSV header records both the driver API and the runtime version).
- OpenCV 4.14.0 with the contrib CUDA modules, built against CUDA 13.4 for sm_89 only (`CUDA_ARCH_BIN=8.9`, no PTX), as a
  system build outside this repository. Consequence: the `opencv-cuda/` benchmarks run on the RTX 4090 only.
- Host: AMD Ryzen 9 5950X, g++ 15.2, Ubuntu 26.04.
- Python baselines: `venv-torch` (see `PROVENANCE.md`): torch 2.14.1+cu130, triton 3.8.0 using the 13.4 `ptxas`, flash-attn 2.8.3.
  On the RTX 5050 `venv-bw`: the same versions, with flash-attention 4 (`flash-attn-4` 4.0.0b45) and cuDNN's Python frontend 1.35.1.

## Fixes made while moving the benchmarks

Latency hiding (`StaticLoop<X, 0>` runs X once, so the labels 1, 21, 41... ran 20, 20, 40... operations), the shadowed
bit-exact check and the mismatching `BatchRead` of the wrapper-overhead benchmark, the junk first CSV block, and the sweep
sizes of horizontal fusion (120 x 10), instructions per operation (100 points, 500 instructions) and latency hiding (60 points).
Details are in the commit messages.
