# E21-DIAG: why hand_cuda is faster than fkl in E21 (RTX 4090), a host split, a launch control and a padded hand kernel

**Status: the program and the scripts only. The window has not run yet.** This folder becomes the record of the e21-host-split window. The
window runs from fkl-benchmarks main after these files merge, on the coordinator's GO.

**This is a diagnostic. E21's record (`results/rtx4090/e21-cross-library/`) and its data package do not change.**

Why: in E21's record, hand_cuda is faster than fkl:

| | N = 10 | N = 150 |
|---|---:|---:|
| whole_call | 5.1 % | 1.9 % |
| kernel_only | 1.8 % | 0.8 % |

Most of the gap is outside the GPU time: about 0.35 us at N = 10 and 1.5 us at N = 150 (whole_call minus kernel_only, from different
runs). Oscar asked why FKL's CPU side is slower; nothing in E21 splits it. Task E21-DIAG (the coordinator, 2026-12-04, with Oscar's
"yes").

## The program (`cross-library/e21_host_split.cu`, target `e21_host_split_cu`)

E21's setting:
- the frame file (E4's seeded noise, sha256 `ccfcf631...`);
- N = 10 and 150 crops of 280 x 280 at P0 (E20's table) and P1 (P0 + (-7, -5)) alternating, with P2 (P0 + (-3, -2)) as the first call of
  every row at every N;
- E21's sequence (bilinear 280 -> 224 ASYMMETRIC, RGB to BGR, * 0.3, - {1, 4, 3.2}, / {3.2, 0.6, 11.8}, an N x 3 x 224 x 224 tensor);
- each library keeps its own copy of the frame and output, as in E21.

At every N: the P2 calls, the checks, then every row with E21's warm-up (untimed calls of itself, alternating P0 and P1, for at least 500 ms)
and **100 timed calls alternating P0 and P1** (P0 first), in this order:

**A. Host split.** `std::chrono::steady_clock` stamps between the steps of ONE call, with no synchronisation between them:
- **fkl_split**, E21's fkl call cut into steps:
  1. **views**: `std::array<fk::Ptr2D<uchar3>, N> crops; crops[i] = frame.crop2D(fk::Rect(...))`, as E21;
  2. **ops**: the batched read `.then(Resize<INTER_LINEAR>)`, `VectorReorder<2,1,0>`, `Mul`, `Sub`, `Div` and `TensorSplit`;
  3. **execute**: `fk::executeOperations<TransformDPP<GPU_NVIDIA, TF::DISABLED>>(stream, the six operations)` until it returns;
  4. **destroy**: the end of an explicit scope that holds the N views.

  Then **sync**: `cudaDeviceSynchronize`, stamped as its own step.
  - **A change of form:** fkl_split builds the six operations as **named const objects** and passes them by const reference to the same
    `executeOperations`, where E21 passes them as temporaries. The comparison stays valid because fkl_split's output is checked
    **bitwise equal** to fkl's, and C times E21's unchanged fkl in the same runs.
  - The operations are trivially copyable (checked at compile time), so they hold no view, and step 4 destroys only the N views.
- **hand_split**, E21's hand_cuda call cut into steps: (1) **rects**, the N `CropRect`; (2) **params**, `handRoiParameters`; (3) **launch**, the
  launch and `cudaGetLastError`; then **sync**.
- **Barriers:** after every step, an empty `asm volatile` with a `"memory"` clobber takes the address of what the step made (the DoNotOptimize
  idiom). That way the compiler cannot move a step's work across the stamp. It is measurement code; FKL's calls and arguments are E21's.
- **clock**: the cost of an empty pair of stamps, 100 pairs after 500 ms of pairs.
- The stamped total (last stamp minus first) is the sum of the steps. C's unstamped whole_call of the same calls, in the same runs, shows
  what the stamps add.

**B. Launch control.** An empty kernel (no code) whose only parameter is a byte array:
- `launch_fkl_size`: the size of FKL's kernel parameters, 7,296 B (N = 150) and 576 B (N = 10);
- `launch_hand_size`: hand_cuda's, 4,824 B and 344 B.
- So their `CONSTANT[0]` (`cuobjdump --dump-resource-usage`, sm_89) is FKL's 14,080 / 928 and hand_cuda's 11,608 / 696. The parameters start
  at 352 B in constant bank 0 for small blocks and at 6,784 B for large ones (calibrated with empty kernels; `build.sh` checks all four
  values).
- They are launched with the real kernels' geometry (grid 7 x 28 x N, block 32 x 8) on the program's stream.
- **Timed:** the host time of the launch alone, from before `<<<>>>` to its return. Then, untimed, `cudaGetLastError` and
  `cudaDeviceSynchronize`, so every launch finds an empty queue.

**C. GPU side.** E21's whole-call forms; every timed call is in an NVTX range `call:<row>:<N>:P<p>`, pushed before the clock and popped
after it:
- **fkl**: E21's, unchanged;
- **hand_cuda**: E21's, unchanged;
- **hand_padded**: E21's hand_roi kernel on a parameter block padded with an unused byte array after the per-crop parameters (E1c's method).
  - PAD is 2,472 B (N = 150) and 232 B (N = 10), so its `CONSTANT[0]` equals FKL's: 14,080 / 928, exactly in the development build;
    `build.sh` requires it within 48 B.
  - Its SASS is hand_cuda's: 280 instructions at each N. Only the constant-bank offsets of the three parameters after the pad differ
    (development build, compared with the offsets masked).
- **kernel_only:** E21's definition, from the nsys runs (`cross-library/e21_nsys_calls.py`, unchanged): per call, the sum of the durations of
  the call's GPU activities.

**Checks** (every run, every N, P0 and P1, before any timing):
- fkl, fkl_split, hand_cuda, hand_split and hand_padded against the double host reference (ASYMMETRIC, E21's), with a tolerance of 1e-4;
- fkl_split **bitwise equal** to fkl; hand_split and hand_padded **bitwise equal** to hand_cuda.
- A failed check stops the program before any timing.

**Output:**
- `e21_split_checks.csv`;
- `e21_split_steps.csv` (every call of A, its steps);
- `e21_split_clock.csv`;
- `e21_split_launch.csv` (every launch of B);
- `e21_split_timing.csv` and `e21_split_calls.csv` (C's whole_call).

## Code facts (FKL aa5a538, `include/fused_kernel/core/data/ptr_nd.h`), stated as facts only, not as a cause

E21's views, `std::array<fk::Ptr2D<uchar3>, N> crops; crops[i] = frame.crop2D(fk::Rect(...))`. From the source and C++17's rules, per crop:

**Default construction of the array**
- `Ptr() {}` (line 564) with `RefPtr* ref{ nullptr }` (line 353): no reference-count operation.

**`crop2D(rect)`** (line 1016) returns a `Ptr2D<T>` made from `Ptr<ND::_2D, T>::crop(rect)` (line 729).
- `crop(const Rect&)` calls `crop(const Point, const PtrDims&)` (line 715). That checks the rectangle with `PtrCrop<D, T>::check` (line 716)
  and returns a `Ptr` built by the constructor at line 623, which does **`ref->cnt.fetch_add(1)`** (line 626).
- The `Ptr` becomes a `Ptr2D<T>` through `Ptr2D(const Ptr<ND::_2D, T>& other) : Ptr<ND::_2D, T>(other)` (line 1010). That is `Ptr`'s COPY
  constructor (line 567), a **second `fetch_add`** (line 574). It takes a const reference, so the copy is not elided.
- The temporary `Ptr` is then destroyed: `~Ptr` (line 694) -> `freePtr` (line 460): **`cnt.load()`** (line 461) and **`cnt.fetch_sub(1)`**
  (line 464).

**`crops[i] = ...`** is `Ptr2D`'s implicit move assignment, which calls `Ptr`'s move assignment (line 779).
- `freePtr` on the default-constructed element has `ref == nullptr`, so no atomic runs. Then the transfer, and `other.ref = nullptr`.
- The moved-from `Ptr2D` is destroyed with `ref == nullptr`: no atomic.

**The end of the scope:** each element's `~Ptr` -> `freePtr`: **one `load` and one `fetch_sub`** (lines 461, 464).

**So, per crop:**
- 2 `fetch_add`, 2 `load` and 2 `fetch_sub`.
- In step (1) views: 2 `fetch_add`, 1 `load`, 1 `fetch_sub`.
- In step (4) destroy: 1 `load`, 1 `fetch_sub`.
- That is more than one `fetch_add` at creation and one `load` + `fetch_sub` at destruction, because of the conversion to `Ptr2D` through
  the copy constructor.
- This is read from the source; the program does not count atomics.

hand_cuda's CPU side is plain C++: N `CropRect`, then `handRoiParameters` (per crop a pointer, three sizes and two factors) into a block on
the stack, then one launch.

## The window (`window-script.sh`)

- **Runs**, one process each (`e21_host_split_cu`), in this order:
  - `unused`;
  - `quiet-run1..3`: A, B and C's whole_call;
  - `nsys-run1..3`: under nsys (`--trace=cuda,nvtx --cuda-graph-trace=node`), for C's kernel_only; their A and B times are not used.
- **Everything else is E21's window script:**
  - the frame written at the start and checked by its sha256;
  - fresh caches per run under `scratch/e21diag/window/` (never /tmp);
  - a clean environment (`env -i`) and `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`;
  - cores 0-3,16-19 and a 2,700 s timeout;
  - wait_idle before every run, the monitor by PID and by session (`setsid`, one `ps` snapshot per reading), still_quiet after;
  - the stops (exit code, final line, complete CSV files, no nan, checks);
  - the clock sampler;
  - the guards (manifest, commits, main's first-parent history, the script and `cross-library/` committed at HEAD, new folders, nothing
    else running).
- **Where things go:**
  - the nsys reports: `archive/e21-host-split-window-nsys/` (outside the record);
  - the SQLite exports: the scratch folder.
- **The checkout:** `worktrees/fkl-benchmarks-e21diag-main`, detached at the main commit. The E19 and E21 worktrees stay as they are until
  the tpds-r2 tag.
- **Modes:** `GUARD_ONLY=1`, `DEV=<name>` (a development run: quiet-run1 and nsys-run1 only, in `scratch/e21diag/dev-<name>/`),
  `MOCK=<name>` (no GPU: stub `nvidia-smi` and binary).
- **Expected length:** about 8-12 min (the development run will fix it).

## Build and analysis

- **`scripts-used/build.sh <main commit>`** (compile only): E21's build.sh for this target.
  - It checks the commits the binary carries and the options.
  - It records `compile/resource-usage.txt` and **stops unless** every size above holds: FKL 14,080 / 928, hand_cuda 11,608 / 696, the four
    empty kernels equal to those, and hand_padded within 48 B of FKL's.
  - Then the manifest `binaries.sha256`.
- **`scripts-used/after.sh <record folder>`** (CPU only), into `analysis/`:
  - the provenance;
  - the nsys analysis of every C call of the three nsys runs (`cross-library/e21_nsys_calls.py`);
  - `scripts-used/host_split_summary.py`. For every quantity it gives the mean of the 100 calls of each run, then **the median of the runs'
    means and their min-max**:
    - A's steps and their sum, and fkl_split minus hand_split per matched step;
    - the empty pair of stamps;
    - B's two launches and their difference;
    - C's whole_call, kernel_only, span and counts;
    - A's stamped total minus C's unstamped whole_call.

  Data only; no cause is claimed beyond what the numbers show.

## How it was tested (no GPU)

- **The build** (development build of the branch): every `CONSTANT[0]` above holds, and hand_padded's SASS equals hand_cuda's, as stated.
- **The CPU parts of the program:** the frame's write mode (sha256 `ccfcf631...`) and the frame and position checks before any GPU call.
- **A mock of the window script** (stub `nvidia-smi` and binary): quiet-run1 and nsys-run1 ran clean, and the nsys export ran.
- **after.sh and the summary on the mock's CSV files.** The mock's trace has no NVTX ranges, so the nsys step reports that, as it should.
- **Development run d1 on the RTX 4090** (the coordinator's GO; the branch's development build; `scratch/e21diag/dev-d1/`; not results):
  - 2026-12-04, 23:08:46-23:09:28: quiet-run1 (10 s) and nsys-run1 (27 s), exit 0, 0 monitor lines, then the nsys export (47 MiB report).
  - Every check passed: 5.35e-6 against the reference; fkl_split bitwise equal to fkl; hand_split and hand_padded bitwise equal to hand_cuda.
  - after.sh ran clean on it: the nsys analysis found 100 calls of every C row with no problem, and the summary had no problem.

## Results

(To be filled in after the window.)
