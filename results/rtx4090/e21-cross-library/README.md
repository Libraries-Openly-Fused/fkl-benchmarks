# E21 cross-library pre-processing (RTX 4090): FKL, a hand-written kernel, Thrust, PyTorch, torch.compile, JAX/XLA and TVM

**Status: the record of the official RTX 4090 E21 window** of 2026-12-04, 21:58:37-22:27:02, run from fkl-benchmarks main 145e6f0 (the
merge of #93, which added these programs and scripts) on the coordinator's GO. The results are at the end.

Decision: Oscar ordered E21 on 2026-12-04, through the paper agent and the coordinator (task E21-XLIB): "discard only the libraries that do
not provide resize ... That means thrust is in."
- **In:** FKL, a hand-written C++ CUDA kernel, Thrust, PyTorch eager, torch.compile, JAX/XLA, TVM.
- **Out:** Halide and nvFuser (no resize operation), cuDNN, CUTLASS, cuBLAS, OpenCV-CUDA and NPP.

The written inventory of these libraries (INVENTORY-XLIB, 2026-12-04) is not part of this record.

## The sequence (every row)

- **The frame:** one 3840 x 2160 8UC3 frame on the GPU. It is E4's seeded noise: the LCG of E4, E18, E19 and E20 with seed 12345, bytes
  31..24, 23..16 and 15..8 of every state, row by row. It is the frame of E19 and E20.
  - The generator function is textually the same in E4, E20 and E21; `seededNoise` hashes to the same sha256 in the three sources.
  - The window writes the frame once (`e21_cross_library_cu` with `E21_WRITE_FRAME`) to its scratch folder:
    24,883,200 bytes, **sha256 `ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82`**.
  - Every process of every run reads that file and checks its sha256. The C++ program also checks it byte for byte against the
    generator.
- **The crops:** N crops of 280 x 280, with N = 10 and N = 150, at run-time positions.
  - **P0:** the first N of E20's table of 150. Crop i, with c = i mod 6, r = (i div 6) mod 5 and k = i div 30, starts at
    x = 64 + 600 c + SX[k] and y = 64 + 400 r + SY[k], where SX = {0, 320, 0, 320, 192} and SY = {0, 0, 200, 200, 100}.
  - **P1:** P0 moved by (-7, -5) pixels.
  - **P2:** P0 moved by (-3, -2), for the first call only (below).
  - Every crop of the three sets lies inside the frame; every program checks it before any GPU call.
- **Each crop:** bilinear resize to 224 x 224, RGB to BGR, conversion to float, then multiply by 0.3, subtract {1, 4, 3.2} and divide by
  {3.2, 0.6, 11.8}. These are E4's constants, per output channel, as float32 values in every row.
- **The output:** three float planes per crop, one N x 3 x 224 x 224 tensor (planes contiguous).
- **Positions per call:** every timed call starts from the host integers of its positions. Each row builds what it needs from them inside
  the call: FKL's crop views, hand_cuda's parameter block, Thrust's functor or table, the torch index tensor, the JAX int32 array, and the
  TVM boxes with their upload. No row can specialise on constant positions.

## The rows

| row | library (version) | the call | sampling | pair |
|---|---|---|---|---|
| fkl | FKL aa5a538 (the submodule) | E4's `fkl_fused` at these sizes. The call builds the N `crop2D` views and every operation (whose constant values exist before), then makes one `fk::executeOperations<TransformDPP<GPU_NVIDIA, TF::DISABLED>>` (TF::DISABLED is TransformDPP's default): batched read `.then(Resize<INTER_LINEAR>)`, `VectorReorder<2,1,0>`, `Mul`, `Sub`, `Div`, `TensorSplit`. One kernel | ASYMMETRIC (FKL's default) | - |
| fkl_half_pixel | FKL | the same with `ResizeSampling::HALF_PIXEL` | HALF_PIXEL | - |
| hand_cuda | CUDA runtime | E4's `hand_roi` kernel and its CPU parameter function at these sizes. Per call: the crop pointers, sizes, pitches and resize factors (FKL's formula written out) into a `__grid_constant__` block, then one launch with FKL's block (32 x 8), one grid z plane per crop | ASYMMETRIC | fkl |
| thrust_per_crop | Thrust 3.4.3 (CCCL of CUDA 13.4.3) | E20's hand-written functor (the crop, FKL's ASYMMETRIC bilinear arithmetic written out, the swap and the normalisation into the three planes), with Thrust's map idiom: `thrust::for_each_n` over a `counting_iterator`, `thrust::cuda::par.on(stream)`, **one call per crop** | ASYMMETRIC | fkl |
| thrust_batch | Thrust | the same functor for the batch: **one** `for_each_n` over N x 224 x 224, the functor holding the N positions **by value** | ASYMMETRIC | fkl |
| thrust_batch_table | Thrust | the same for the batch, with the positions in a **device table**: a `thrust::device_vector<int>` of 2 N ints allocated once before the timing, filled in every call from the host integers (`thrust::copy`, a host-to-device copy), the functor holding its `thrust::raw_pointer_cast` (added at the coordinator's request after development run d1) | ASYMMETRIC | fkl |
| torch_slices | PyTorch 2.14.1+cu130 (venv-torch) | Python-int slices of the frame (views) and `torch.stack`, then `.float()`, `F.interpolate(mode="bilinear", align_corners=False)` (antialias False, the default), `flip` of the channels, the normalisation, `.contiguous()` | HALF_PIXEL | fkl_half_pixel |
| torch_gather | PyTorch | the crops by tensor indexing (a gather): the call uploads the positions (`torch.tensor(pos, device=cuda)`), then the same | HALF_PIXEL | fkl_half_pixel |
| compile_slices | torch.compile (triton 3.8.0) | `torch.compile(torch_slices)` with the default settings (default mode, default dynamic) | HALF_PIXEL | fkl_half_pixel |
| compile_gather | torch.compile | `torch.compile(torch_gather)`, the same | HALF_PIXEL | fkl_half_pixel |
| jax | JAX/XLA 0.12.1, jax[cuda13] (venv-xlib-jax) | one `jax.jit` of `vmap(lax.dynamic_slice)`, `astype(float32)`, `jax.image.resize(..., "linear", antialias=False)`, the channels reversed, the normalisation, the transpose to NCHW. Positions as an int32 numpy array (the same dtype on every call; JAX copies it). `XLA_PYTHON_CLIENT_PREALLOCATE=false` | HALF_PIXEL | fkl_half_pixel |
| tvm | Apache TVM 0.27.0.post1, apache-tvm-ffi 0.1.16, the `[cuda]` extra (venv-xlib-tvm) | a Relax module: `emit_te(topi.image.crop_and_resize)` with boxes transformed to half-pixel positions (below), then `flip`, multiply, subtract, divide and `permute_dims`. Built once per N with `relax.build` for `{"kind": "cuda", "arch": "sm_89"}` inside `with target:` (outside it, TVM's NVRTC path asks the GPU for the arch). Default pipeline (DLight); TVM's default compiler (NVRTC, which always adds `--use_fast_math`). The call makes the boxes and uploads them | HALF_PIXEL (up to the box rounding) | fkl_half_pixel |

The C++ rows are in `cross-library/e21_cross_library.cu` (C++17, nvcc 13.4.3, sm_89; target `e21_cross_library_cu`, option
`FKLB_BUILD_CROSS_LIBRARY`, default ON). The Python rows are in `cross-library/e21_torch.py`, `e21_jax.py` and `e21_tvm.py`, with their
harness in `e21_harness.py`, which holds no library call. Each row is one function, as a user of the library writes it.

**Rules of every row** (the coordinator's brief and answers, 2026-12-04):
- Each library uploads its own copy of the frame before the timing, owns its buffers and crops its own way. The baselines use no FKL
  object; the only FKL use outside the FKL rows is a compile-time check that hand_cuda's block is FKL's.
- No helper around library calls. Every library is as shipped, with its default settings and no tuning.
- Constants made once before the timing:
  - torch: two 1 x 3 x 1 x 1 float32 CUDA tensors;
  - JAX: arrays closed over by the jitted function;
  - TVM: module constants (and the box indices, all 0);
  - hand_cuda: compile-time constants, as in E4;
  - Thrust: functor members.
  - FKL builds its operations inside the timed call from their constant values, as E4's `fkl_fused` does.
- **TVM's boxes:** for a crop at (X0, Y0), x1 = (X0 + 0.125) / (W - 1) and x2 = x1 + 278.75 / (W - 1), and likewise for y with H - 1, in
  double, then float32. TensorFlow's convention then samples X0 + 0.125 + 1.25 x, the half-pixel position X0 + (x + 0.5) * 1.25 - 0.5, up to
  the rounding of the float32 boxes.

## The order of the calls at every N

Each process does N = 10, then N = 150. At every N:
1. **The first call of every row uses P2.** It is never checked or timed (the coordinator, 2026-12-04). This way torch.compile's first
   graph, specialised on the first positions it sees, is specialised on P2, and its guards fail for P0 and P1. Every checked and timed call of
   compile_* then goes through the dynamic graph that the change from P2 to P0 compiles. Every row does the same, for uniformity.
2. **The checks**, P0 then P1 (below). The remaining compilation happens here.
3. **For every row in its order:** a warm-up of untimed calls of the row itself, alternating P0 and P1, for at least 500 ms; then **100
   timed calls alternating P0 and P1** (P0 first).

The order in every run is fixed:
- the C++ program: fkl, fkl_half_pixel, hand_cuda, thrust_per_crop, thrust_batch, thrust_batch_table;
- then torch: torch_slices, torch_gather, compile_slices, compile_gather;
- then jax;
- then tvm.

**Compilation and recompilation:**
- The compile counters are recorded before the warm-up and after the timed calls of every N:
  - torch.compile: `torch._dynamo.utils.counters["stats"]["unique_graphs"]`, and Dynamo's cache entries of the function
    (`torch._dynamo.eval_frame._debug_get_cache_entry_list`);
  - JAX: `jax_row._cache_size()`;
  - TVM compiles ahead of time.
- A change during the timing marks the row **NOT COMPARABLE** in the timing CSV (`recompiled_during_timing`); the window does not stop for
  it. A CPU test of the order with P2 shows, at each N: the P2 call compiles a graph; P0 compiles the second one (dynamic); P1 compiles
  nothing. The cache entries stay the same during the timing (2 -> 2 at N = 10, 4 -> 4 at N = 150).
- `torch._inductor.metrics.generated_kernel_count` is recorded after every compile (`e21_torch_compiles.csv`).

## Timing (one definition for every row)

- **whole_call:** the host steady clock (`std::chrono::steady_clock`, `time.perf_counter_ns`) around ONE call plus the row's full
  synchronisation: `cudaDeviceSynchronize`, `torch.cuda.synchronize()`, `block_until_ready()` of JAX's output, or TVM's device `sync()`.
  JAX launches on its own streams, hence one definition for all.
  - Every timed call is inside an NVTX range `call:<row>:<N>:P<p>`, pushed **before** the clock starts and popped **after** it stops.
  - The Python programs call `nvtxRangePushA`/`nvtxRangePop` of `libnvtx3interop.so.1` of the CUDA 13.4.3 toolkit through ctypes, so no
    package is added to any venv.
  - Per run: the mean, minimum and maximum of the 100 calls, and every call in `e21_<program>_calls.csv`.
- **kernel_only and the counts:** from the nsys runs (`cross-library/e21_nsys_calls.py`).
  - A host API call (CUDA runtime or driver, any thread of the process) belongs to the call when it starts inside the call's range. A GPU
    operation belongs to the call of the API call that launched it, joined by correlation id.
  - nsys records CUDA graphs node by node (`--cuda-graph-trace=node`).
  - Per call:
    - kernel_only = the sum of the durations of the call's kernels, memory copies and memory sets;
    - the span from its first GPU operation to its last;
    - the GPU counts: kernels, memcpy, memset;
    - the API counts: kernel launches, graph launches, memcpy, memset, waits.
- **Intermediate memory per call**, where it is cheap:
  - torch: on one extra untimed call after the timed calls, `max_memory_allocated()` during it minus the memory allocated before it minus
    the output;
  - JAX: `memory_analysis().temp_size_in_bytes` of the compiled function;
  - the C++ rows: 0 by construction;
  - TVM: not measured (the Relax VM does not report it).

**Defaults that make a call wait** (stated plainly):
- **Thrust's default policy waits:** `thrust::cuda::par` synchronises the stream after every algorithm (CCCL 3.4.3,
  `thrust/system/cuda/detail/for_each.h`: `cub::DeviceFor::ForEachN`, then `synchronize_optional`).
  - So thrust_per_crop has N host waits inside its call, and thrust_batch one, at its end.
  - thrust_batch_table's `thrust::copy` of the positions is a synchronous host-to-device copy.
- **The position uploads** of torch_gather, compile_gather, jax, tvm and thrust_batch_table are pageable host-to-device copies at the start
  of the call. They are counted per call (memcpy) and are not a "host sync inside the call" (the coordinator, 2026-12-04).

## Checks and the pair comparison

- **The checks**, at every N, for P0 and P1, before the timing. Every row's output is read back and compared with a double-precision host
  reference: the scalar bilinear resize of every crop in its own sampling (`fklb::resizeBilinear` of `common/resize_reference.h` in C++, the
  same arithmetic in numpy in `e21_harness.py`), then the chain in double.
  - The C++ rows must be within **1e-4** of their own reference (E4's tolerance). One that is not stops the program before any timing.
    That covers fkl and fkl_half_pixel, and the extra ASYMMETRIC checks of hand_cuda and the Thrust rows (agreed by the coordinator).
  - The Python rows are compared with the half-pixel reference and flagged above 1e-4. **A flag is not a verdict:** the paper agent decides
    what is comparable.
  - **tvm** also gets a double-precision reference of `crop_and_resize` itself from the **same float32 boxes**: TOPI's arithmetic in double,
    with the neighbours clamped to the frame as `get_2d_pixel` does. Its difference from tvm is what the kernel adds (float32 arithmetic of
    the source positions and the interpolation, and fast math on the GPU). The difference between the two references is the box rounding
    alone.
- **The check pass**, the window's first step: every row's outputs for N = 10 and 150, P0 and P1, are written to the scratch folder
  (float32 files, not committed), each with its sha256 in `e21_<program>_dump.csv`.
  - `cross-library/e21_compare_outputs.py` then gives, for every row against its pair: the largest |difference| in output units, whether the
    two are bitwise equal, the number of elements above 1e-4, and the flag.

**TVM's factors, as shown so far** (CPU probe on the llvm target, 480 x 640 frame and the 3840 x 2160 frame; the window's numbers will
replace these):
- Largest |diff| against the half-pixel reference at N = 150: **0.0246** output units (P0) and 0.0151 (P1).
- Between the double references from the float32 boxes and from the exact positions (the box rounding alone): **0.0159** and 0.0153.
- Against `crop_and_resize`'s own double reference from the same boxes (TVM's float32 arithmetic of the positions): **0.0209** and 0.0191.
- Fast math adds to it on the GPU only.

## Data from the development runs (not results; the window's record replaces them)

- **thrust_batch's kernel** (CUB's `for_each` kernel with the functor that holds the positions by value) has a stack frame of **1,232 bytes
  per thread at N = 150** and **112 bytes at N = 10** (`cuobjdump --dump-resource-usage`). thrust_per_crop's and thrust_batch_table's
  kernels have 0.
  - No cause is claimed. `build.sh` records the official binary's resource usage in `compile/resource-usage.txt`.
- **jax, per call** (nsys, development run d2): 3 kernel launches + 1 graph launch + 1 memcpy on the API side, 0 CUDA wait calls; 8 kernels
  (graph nodes) + 1 memcpy on the GPU side. Completion goes through `block_until_ready()`.
- **compile_gather at N = 150:** Inductor generated **452** kernels per compile (`generated_kernel_count`), while nsys shows **2** kernels
  per call. Both are stated as they are, with no cause.

## Environment and caches

- **The venvs** stay outside the repository; every CSV header holds the venv's packages (`# pip freeze:`, read with `importlib.metadata`):
  - `venv-torch`: torch 2.14.1+cu130, triton 3.8.0;
  - `venv-xlib-jax`: jax/jaxlib 0.12.1 and jax-cuda13-plugin/pjrt 0.12.1 with pip's CUDA 13.5 components;
  - `venv-xlib-tvm`: apache-tvm 0.27.0.post1, apache-tvm-ffi 0.1.16, cuda-bindings 13.5.0.
- The CSV headers also hold the versions and the driver.
- **Driver:** 610.43.02; `cuDriverGetVersion` gives CUDA 13.3. The libraries of CUDA 13.4 and 13.5 run under minor-version compatibility.
- **Fresh caches, per process and per run:** new empty folders under the window's scratch folder, never /tmp (a RAM disk). They are
  `TMPDIR`, `CUDA_CACHE_PATH` (the driver's JIT cache) and `XDG_CACHE_HOME`, and for torch `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` and
  `TRITON_HOME`. The programs check that they exist and start empty.
  - JAX's persistent compilation cache is off (its default; checked).
  - Paths: `scratch/e21/window/caches/<run>/<program>/`.
  - The compile times are not results.
- **Every process runs with a clean environment** (`env -i`): `HOME`, `PATH=/usr/bin:/bin` (each library uses the tools it ships), the cache
  variables, `E21_FRAME` and `E21_FRAME_SHA256`, and per process:
  - cpp: `LD_LIBRARY_PATH` = the toolkit's lib64;
  - jax: `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `JAX_PLATFORMS=cuda`;
  - tvm: `LD_LIBRARY_PATH` = the toolkit's lib64 and `CUDA_PATH` = the toolkit (TVM's wheel needs a system `libcudart.so.13` and the
    toolkit's NVRTC headers);
  - every process: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` (the RTX 4090).

## The window (`window-script.sh`)

- **Runs**, each the four processes in order (cpp, torch, jax, tvm), each in its own folder:
  1. `check-pass`: no timing;
  2. `unused`;
  3. `quiet-run1..3`: whole_call;
  4. `nsys-run1..3`: kernel_only and the counts. Every process runs under nsys (`--trace=cuda,nvtx --cuda-graph-trace=node`); the reports go
     to `archive/e21-cross-library-window-nsys/` (outside the record), their SQLite exports to the scratch folder.
- **Before every run**, wait_idle: no measurement, build or compile job, a 1-minute load below 0.5, and nothing else on the RTX 4090.
- **During every process**, a monitor every 2 s looks for another job.
  - Every process starts in a **new session** (`setsid`), and a process counts as the run's own when its PID or its parent's PID is in
    the run's tree, or when its session is a session of the tree. All of these come from **one `ps` snapshot**.
  - That way a compiler that Inductor, Triton or XLA starts and ends between two readings is not taken for another job. Development run d1
    stopped on exactly such a `cc1plus` (below).
- **After every process**, still_quiet.
- **The window stops** at the first process that does not:
  - exit 0;
  - print its final line;
  - leave complete CSV files (no "# INCOMPLETE", no nan);
  - pass the C++ checks.
- **Sampler:** nvidia-smi every 100 ms (`gpu_clocks.csv`).
- **Pinning:** cores 0-3,16-19, 2,700 s per process.
- **The guards:**
  - the lock;
  - no blocked program;
  - the manifest and build.sh's record;
  - the binary carries HEAD and FKL aa5a538, with no -dirty;
  - HEAD in main's first-parent history;
  - this script and `cross-library/` committed at HEAD;
  - the three venvs at their versions;
  - new folders;
  - nothing else running.
- **Modes:** `GUARD_ONLY=1` runs the guards only; `DEV=<name>` makes a development run from the branch's worktree; `MOCK=<name>` makes a test
  without the GPU (stubs).
- **The checkout:** `worktrees/fkl-benchmarks-e21-main`, detached at the merged main commit. The E19 worktrees, `fkl-benchmarks-win4090`
  among them, stay as they are until the tpds-r2 tag.
- **Expected length:** about 35 min with the idle waits and the nsys exports. Development run d2's check pass and two runs took 9 min 37 s
  of GPU steps.

## Build and analysis

- **`scripts-used/build.sh <main commit>`** (compile only): the binary from the checkout above.
  - It is configured with the reference build's FKLB_* options, OPENCV_DIR and nvcc, as the E19 and E20 records are.
  - It checks the commits the binary carries.
  - It records the options, the logs and the resource usage of every kernel in `compile/`, then writes the manifest `binaries.sha256`.
- **`scripts-used/after.sh <record folder>`** (CPU only), into `analysis/`:
  - the provenance (one repository commit, FKL aa5a538, the frame's sha256 in every CSV);
  - the pair comparison of the check pass;
  - the nsys analysis of every call of the three nsys runs;
  - `scripts-used/e21_summary.py`: whole_call over the quiet runs (the median of the run means and their spread), kernel_only and the span
    over the nsys runs, the counts, the ratios to the pair, the pair differences, the compile flags, the intermediate memory, Inductor's
    kernel counts, and the SM clock inside every process.

## How the programs and scripts were tested

- **CPU tests of the Python programs** (`E21_TEST_CPU=1`, CUDA_VISIBLE_DEVICES empty), at N = 10 and 150, with the check-pass dumps and the
  pair comparison:
  - torch's rows within 5.4e-6 and JAX within 9.9e-6 of the half-pixel reference;
  - the recompilation behaviour as above.
- **Mocks of the window script** (MOCK: stub nvidia-smi and C++ binary, the Python rows on the CPU):
  - **mock-t1 stopped:** Inductor's short-lived `g++`/`cc1plus` was taken for another job. It led to the parent-PID rule.
  - **mock-t2:** clean.
  - **mock-t3:** clean, after the session-based attribution. Every root's session is its own PID, so `setsid` did not fork.
  - **A unit test of the attribution** (`scratch/e21/mock/stress/unit_test_others.sh`): about 300 short-lived `g++` -> `cc1plus` pairs in a
    run's own session, 0 reported in 51 readings; a `cc1plus` in another session, reported 20 times in 20.
- **Development runs on the GPU** (the coordinator's GO; the branch's development build; scratch/e21/dev-*; not results):
  - **d1, 2026-12-04, 21:16:04-21:21:36:** the check pass and run1/cpp and run1/torch completed; then it STOPPED on a monitor false positive.
    A `cc1plus` whose `g++` parent had also exited before the PID lookup was taken for another job. That led to the session-based
    attribution.
  - **d2, 21:36:09-21:45:46:** clean, exit 0, 0 monitor lines. The pair comparison, the nsys analysis of every call and after.sh's summary
    were all made on it.
  - After d2, the first call on P2 and the cache-entry counts were added. They are tested on the CPU only, as the coordinator agreed.

## Results

### Provenance and the window as it ran

- **The binary:** `e21_cross_library_cu`, built by `scripts-used/build.sh 145e6f0cab031f00f84c92edd48dbac40164176b` (record in
  `compile/`), sha256 `6d3172ac2ac692d432bbc1fa1e2be5d522024633f364c0b6bb940241a894fe48` (`binaries.sha256`).
  - It carries main 145e6f0, FKL aa5a538, cvGS 6d26c65 and FastNPP a1b5e24, with no -dirty commit.
  - Its kernels (`compile/resource-usage.txt`): BatchToTensor<150> 40 registers and a 1,232-byte stack, BatchToTensor<10> 38 and 112,
    TableToTensor 37 and 0, CropToTensor 40 and 0, handPreprocRoi<10>/<150> 32 and 0.
- **Provenance** (`analysis/provenance.txt`): the 108 CSV files of the window all name repository commit 145e6f0, with no -dirty. The C++ CSV
  files name FKL aa5a538. Every CSV's notes name the frame's sha256 `ccfcf631...`, and none is INCOMPLETE.
- **The versions** (CSV headers):
  - torch 2.14.1+cu130 (torch.version.cuda 13.0, cuDNN 9.24), triton 3.8.0;
  - jax, jaxlib and jax-cuda13-plugin/pjrt 0.12.1, with nvidia-cuda-runtime 13.5.37, nvidia-cublas 13.10.1.6, nvidia-cudnn-cu13 9.29.0.40;
  - apache-tvm 0.27.0.post1, apache-tvm-ffi 0.1.16, cuda-bindings 13.5.0, loading the toolkit's libcudart 13.4.92 and NVRTC;
  - the C++ program: nvcc 13.4.92, CUDA runtime 13.4, Thrust 3.4.3;
  - driver 610.43.02, cuDriverGetVersion 13.3;
  - the RTX 4090 at 00000000:09:00.0, power limit 450 W.
- **The window** (`window/window-console.txt`): started 21:58:37; GPU steps ended 22:27:02; nsys exports 22:27:02-22:27:17; exit 0.
  - The runs started at: check-pass 21:59:23, unused 22:02:36, quiet-run1 22:06:38, quiet-run2 22:10:00, quiet-run3 22:13:02, nsys-run1
    22:16:31, nsys-run2 22:20:40, nsys-run3 22:24:49 (wait_idle 45-147 s before each).
  - All 32 processes (8 runs x 4) exited 0, with their final line, complete CSV files, no nan, C++ checks ok, and **0 monitor lines**.
  - In every one, the root's process group and session are its PID (`session.txt`).
  - torch's `stderr.txt` holds only gcc's `_POSIX_C_SOURCE redefined` warning from compiling a C file during torch.compile; the other
    programs wrote nothing to stderr.
  - The nsys reports are kept outside the record, in `archive/e21-cross-library-window-nsys/` (per run: cpp 44 MiB, torch 8, jax 4,
    tvm 2). The check pass's outputs (about 2.1 GiB), the caches and the SQLite exports are in `scratch/e21/window/`.

### Checks and the pairs

- **The checks** (every run, N = 10 and 150, P0 and P1), largest |output - reference| over every run:
  - the six C++ rows: **5.35e-6** each, against the reference of their own sampling (192 of 192 check lines ok, tolerance 1e-4);
  - torch_slices and torch_gather: 5.35e-6; compile_slices, compile_gather and jax: 9.91e-6; tvm: **2.26e-2** (FLAGGED). All against the
    half-pixel reference.
- **The pairs** (the check pass, `analysis/pairs.csv`; problems: none), largest |diff| over P0 and P1:
  - hand_cuda, thrust_per_crop, thrust_batch and thrust_batch_table against fkl: **0, bitwise equal** at both N.
  - torch_slices, torch_gather, compile_slices, compile_gather and jax against fkl_half_pixel: **7.63e-6**, with 0 elements above 1e-4.
  - tvm against fkl_half_pixel, FLAGGED:
    - N = 10: 8.51e-3 (P0, 751,076 of 1,505,280 elements above 1e-4) and 1.51e-2 (P1, 308,822);
    - N = 150: 1.68e-2 (P0, 4,177,407 of 22,579,200) and 2.26e-2 (P1, 3,974,389).
- **tvm's two references** (the check pass, `window/check-pass/tvm/e21_tvm_checks.csv`), at N = 10 P0 / N = 10 P1 / N = 150 P0 / N = 150 P1:
  - against the half-pixel reference: 8.51e-3 / 1.51e-2 / 1.68e-2 / 2.26e-2;
  - against crop_and_resize's own double reference from the same float32 boxes (what the kernel adds: float32 arithmetic of the positions
    and of the interpolation, and fast math): 1.54e-2 / 9.46e-3 / 1.76e-2 / 1.79e-2;
  - between the two references (the box rounding alone): 1.29e-2 / 8.39e-3 / 1.59e-2 / 1.53e-2.
  - Those are the factors shown. Which part of the kernel's share comes from fast math is not separated.

### Timing, GPU work and counts

**N = 10** (whole_call: the median of the three quiet runs' means and their spread; kernel_only and span: the median of the three nsys runs; the counts per call, the same in every call of every nsys run unless a range is shown; "vs pair": the row's median over its pair's)

| row | pair | whole_call (us) | spread | kernel_only (us) | span (us) | kernels | memcpy | API launches (kernel + graph) | API memcpy | API waits | whole_call vs pair | kernel_only vs pair | max abs diff vs pair |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fkl | - | 8.33 | 0.80 % | 4.25 | 4.25 | 1 | 0 | 1 + 0 | 0 | 1 | - | - | - |
| fkl_half_pixel | - | 8.34 | 0.38 % | 4.26 | 4.26 | 1 | 0 | 1 + 0 | 0 | 1 | - | - | - |
| hand_cuda | fkl | 7.91 | 0.81 % | 4.18 | 4.18 | 1 | 0 | 1 + 0 | 0 | 1 | 0.9492 | 0.9819 | 0 (bitwise) |
| thrust_per_crop | fkl | 52.33 | 0.16 % | 14.48 | 69.44 | 10 | 0 | 10 + 0 | 0 | 11 | 6.2837 | 3.4029 | 0 (bitwise) |
| thrust_batch | fkl | 19.17 | 2.32 % | 14.96 | 14.96 | 1 | 0 | 1 + 0 | 0 | 2 | 2.3018 | 3.5157 | 0 (bitwise) |
| thrust_batch_table | fkl | 13.57 | 7.93 % | 4.69 | 11.85 | 1 | 1 | 1 + 0 | 1 | 3 | 1.6298 | 1.1034 | 0 (bitwise) |
| torch_slices | fkl_half_pixel | 110.39 | 0.92 % | 52.12 | 105.69 | 8 | 0 | 8 + 0 | 0 | 1 | 13.2420 | 12.2321 | 7.629e-06 |
| torch_gather | fkl_half_pixel | 153.69 | 1.85 % | 66.82 | 202.69 | 13 | 1 | 13 + 0 | 1 | 2 | 18.4352 | 15.6822 | 7.629e-06 |
| compile_slices | fkl_half_pixel | 68.79 | 1.60 % | 17.16 | 25.57 | 3 | 0 | 3 + 0 | 0 | 1 | 8.2518 | 4.0261 | 7.629e-06 |
| compile_gather | fkl_half_pixel | 95.23 | 0.73 % | 15.32 | 34.70 | 2 | 1 | 2 + 0 | 1 | 2 | 11.4234 | 3.5963 | 7.629e-06 |
| jax | fkl_half_pixel | 174.75 | 6.20 % | 82.37 | 123.71 | 8 | 1 | 3 + 1 | 1 | 0 | 20.9612 | 19.3311 | 7.629e-06 |
| tvm | fkl_half_pixel | 92.27 | 3.14 % | 24.63 | 38.79 | 2 | 1 | 2 + 0 | 1 | 2 | 11.0678 | 5.7794 | 1.513e-02 FLAG |

**N = 150** (whole_call: the median of the three quiet runs' means and their spread; kernel_only and span: the median of the three nsys runs; the counts per call, the same in every call of every nsys run unless a range is shown; "vs pair": the row's median over its pair's)

| row | pair | whole_call (us) | spread | kernel_only (us) | span (us) | kernels | memcpy | API launches (kernel + graph) | API memcpy | API waits | whole_call vs pair | kernel_only vs pair | max abs diff vs pair |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fkl | - | 130.94 | 0.37 % | 123.79 | 123.79 | 1 | 0 | 1 + 0 | 0 | 1 | - | - | - |
| fkl_half_pixel | - | 130.85 | 0.29 % | 124.37 | 124.37 | 1 | 0 | 1 + 0 | 0 | 1 | - | - | - |
| hand_cuda | fkl | 128.46 | 0.83 % | 122.77 | 122.77 | 1 | 0 | 1 + 0 | 0 | 1 | 0.9810 | 0.9918 | 0 (bitwise) |
| thrust_per_crop | fkl | 912.36 | 0.59 % | 349.06 | 1,255.91 | 150 | 0 | 150 + 0 | 0 | 151 | 6.9677 | 2.8199 | 0 (bitwise) |
| thrust_batch | fkl | 6,241.55 | 0.21 % | 6,227.78 | 6,227.78 | 1 | 0 | 1 + 0 | 0 | 2 | 47.6664 | 50.3100 | 0 (bitwise) |
| thrust_batch_table | fkl | 133.42 | 0.62 % | 123.86 | 131.59 | 1 | 1 | 1 + 0 | 1 | 3 | 1.0189 | 1.0006 | 0 (bitwise) |
| torch_slices | fkl_half_pixel | 1,879.51 | 0.16 % | 1,551.22 | 1,556.91 | 10 | 0 | 10 + 0 | 0 | 1 | 14.3643 | 12.4729 | 7.629e-06 |
| torch_gather | fkl_half_pixel | 2,009.80 | 1.09 % | 1,915.48 | 2,003.09 | 13 | 1 | 13 + 0 | 1 | 2 | 15.3600 | 15.4019 | 7.629e-06 |
| compile_slices | fkl_half_pixel | 872.02 | 0.24 % | 677.21 | 679.12 | 4 | 0 | 4 + 0 | 0 | 1 | 6.6645 | 5.4453 | 7.629e-06 |
| compile_gather | fkl_half_pixel | 916.17 | 0.53 % | 526.20 | 548.13 | 2 | 1 | 2 + 0 | 1 | 2 | 7.0019 | 4.2310 | 7.629e-06 |
| jax | fkl_half_pixel | 1,722.04 | 1.31 % | 1,586.00 | 1,630.31 | 8 | 1 | 3 + 1 | 1 | 0 | 13.1608 | 12.7526 | 7.629e-06 |
| tvm | fkl_half_pixel | 532.25 | 0.46 % | 439.15 | 453.99 | 2 | 1 | 2 + 0 | 1 | 2 | 4.0677 | 3.5310 | 2.258e-02 FLAG |


- **Compilation:**
  - In all three quiet runs, every compile_* row kept its counters across the timing: graphs 4 -> 4 (N = 10) and 8 -> 8 (N = 150), Dynamo
    cache entries 2 -> 2 and 4 -> 4. So recompiled_during_timing = no.
  - JAX's jit cache: 1 -> 1 and 2 -> 2.
  - TVM is compiled ahead of time.
  - No row is marked NOT COMPARABLE for a recompile.
- **Inductor's generated kernels per compile** (`generated_kernel_count`, quiet-run1, by the call that compiled), as P2 / P0 / P1:
  - compile_slices: 3 / 3 / 0 at N = 10 and 4 / 4 / 0 at N = 150;
  - compile_gather: 2 / 32 / 0 at N = 10 and **452 / 452 / 0** at N = 150, against **2 kernels per call** in nsys.
  - P1 compiled nothing at either N: the checked and timed calls run the dynamic graph that the change from P2 to P0 compiled.
- **JAX per call:** 3 kernel launches + 1 graph launch + 1 memcpy on the API side, **0 CUDA wait calls** (completion through
  `block_until_ready()`), and 8 kernels (graph nodes) + 1 memcpy on the GPU.
- **Thrust's waits** (API waits per call, the call's final synchronisation included):
  - thrust_per_crop: N + 1;
  - thrust_batch: 2;
  - thrust_batch_table: 3, with `thrust::copy`'s.
- **thrust_batch:** its kernel has the 1,232-byte stack at N = 150 (above). Its kernel_only is 6,227.8 us against 123.9 us for
  thrust_batch_table, the same arithmetic with the positions in a device table. No cause is claimed.
- **Intermediate memory per call** (quiet-run1):
  - torch_slices and compile_slices: 14,950,400 B (N = 10) and 215,913,984 B (N = 150);
  - torch_gather: 14,998,528 and 216,591,872 B;
  - compile_gather: 12,042,240 and 180,633,600 B;
  - jax (temp): 15,303,952 and 226,043,152 B;
  - the C++ rows: 0;
  - tvm: not measured.
- **The clock** (`analysis/summary.txt`, the readings of gpu_clocks.csv inside every process, which include its compile phases):
  - The median SM clock was 2,550 MHz inside every process except the C++ processes of the unused and quiet runs (2,685 MHz).
  - The window's highest reading was 2,700 MHz: 0-25 % of a quiet run's readings, 0-30 % of an nsys run's.
  - No cause is claimed. The clock is not fixed in this window, as in the E19 and E20 records.

No cause is claimed for any difference in time.
