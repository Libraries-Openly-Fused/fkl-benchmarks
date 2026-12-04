# E21 cross-library pre-processing (RTX 4090): FKL, a hand-written kernel, Thrust, PyTorch, torch.compile, JAX/XLA and TVM

**Status: the programs and the scripts only. The window has not run yet.** This folder becomes the record of the official RTX 4090 E21
window. The window runs from fkl-benchmarks main after these files merge, and only after the coordinator's GO.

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

(To be filled in after the window.)
