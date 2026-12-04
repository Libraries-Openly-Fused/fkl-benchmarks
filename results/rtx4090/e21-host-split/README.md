# E21-DIAG: why hand_cuda is faster than fkl in E21 (RTX 4090), a host split, a launch control and a padded hand kernel

**Status: the record of the e21-host-split window** of 2026-12-04, 23:12:22-23:18:24, run from fkl-benchmarks main 9f0a5fc (the merge of
#95, which added this program and these scripts) on the coordinator's GO. The results are at the end.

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

### Provenance and the window as it ran

- **The binary:** `e21_host_split_cu`, built by `scripts-used/build.sh 9f0a5fcdad19f6ab21a7df413c073953bf538acf` (`compile/`), sha256
  `277410a01ede27746458b3111ed92a21dd33da2ca9a6a6429eb10ab0cdeb73f5` (`binaries.sha256`).
  - It carries main 9f0a5fc and FKL aa5a538 (cvGS 6d26c65, FastNPP a1b5e24), with no -dirty commit.
  - Every CONSTANT[0] check passed: FKL 14,080 / 928, hand_cuda 11,608 / 696, hand_padded 14,080 / 928, and the empty kernels <7296> 14,080,
    <576> 928, <4824> 11,608, <344> 696.
- **Provenance** (`analysis/provenance.txt`): the 42 CSV files of the window all name repository commit 9f0a5fc and FKL aa5a538, with no
  -dirty. They all name the frame's sha256, and none is INCOMPLETE.
- **The window** (`window/window-console.txt`): started 23:12:22; GPU steps ended 23:18:24; nsys exports until 23:18:36; exit 0.
  - The runs started at: unused 23:12:47, quiet-run1 23:13:08, quiet-run2 23:13:28, quiet-run3 23:14:19, nsys-run1 23:14:44, nsys-run2
    23:16:12, nsys-run3 23:17:55.
  - Every run exited 0 (quiet processes 10-11 s, nsys processes 28 s), with complete CSV files, no nan, and 0 monitor lines; stderr was empty.
  - The nsys reports (48 MiB each) are kept outside the record, in `archive/e21-host-split-window-nsys/`.
- **The checks** (all 7 runs, N = 10 and 150, P0 and P1): 140 of 140 lines ok, every row 5.35e-6 from the reference. fkl_split is bitwise equal
  to fkl in all 28 lines; hand_split and hand_padded are bitwise equal to hand_cuda in all 28 lines each.

### The data (`analysis/summary.md`, `analysis/summary.csv`)

For every quantity: the mean of the 100 timed calls of each run, then the median of the three runs' means and their min-max. A and B come
from the quiet runs; C's whole_call from the quiet runs and its kernel_only from the nsys runs.

### N = 10

**A. The host split** (us; median of the quiet runs' means, min-max)

| row | step | median | min | max |
|---|---|---:|---:|---:|
| fkl_split | views | 0.175 | 0.171 | 0.175 |
| fkl_split | ops | 0.217 | 0.205 | 0.217 |
| fkl_split | execute | 1.718 | 1.703 | 1.739 |
| fkl_split | destroy | 0.041 | 0.039 | 0.042 |
| fkl_split | sync | 6.211 | 6.206 | 6.239 |
| fkl_split | total | 8.361 | 8.327 | 8.409 |
| fkl_split | sum of the step medians | 8.361 | | |
| hand_split | rects | 0.021 | 0.021 | 0.022 |
| hand_split | params | 0.034 | 0.033 | 0.035 |
| hand_split | launch | 1.651 | 1.637 | 1.657 |
| hand_split | sync | 6.214 | 6.196 | 6.230 |
| hand_split | total | 7.908 | 7.902 | 7.941 |
| hand_split | sum of the step medians | 7.920 | | |
| clock | empty pair of stamps | 0.0176 | 0.0173 | 0.0190 |

fkl_split minus hand_split, from the medians (us):

| fkl_split step | hand_split step | difference |
|---|---|---:|
| views | rects | +0.154 |
| ops | params | +0.182 |
| execute | launch | +0.067 |
| destroy | - | +0.041 |
| sync | sync | -0.003 |
| total | total | +0.453 |

**B. The launch control** (us, the host time of the launch alone; median of the quiet runs' means, min-max)

| empty kernel | median | min | max |
|---|---:|---:|---:|
| launch_fkl_size | 1.594 | 1.585 | 1.629 |
| launch_hand_size | 1.596 | 1.593 | 1.598 |
| difference | -0.002 | | |

**C. The GPU side** (us; whole_call from the quiet runs, kernel_only and span from the nsys runs; median, min-max; the counts per call)

| row | whole_call | kernel_only | span | kernels | API launches | API waits |
|---|---:|---:|---:|---:|---:|---:|
| fkl | 8.322 (8.313-8.326) | 4.256 (4.251-4.263) | 4.256 | 1 | 1 | 1 |
| hand_cuda | 7.880 (7.863-7.896) | 4.179 (4.179-4.185) | 4.179 | 1 | 1 | 1 |
| hand_padded | 7.894 (7.879-7.908) | 4.173 (4.168-4.174) | 4.173 | 1 | 1 | 1 |

A's stamped total minus C's unstamped whole_call of the same call (quiet runs, medians, us):

- fkl_split total 8.361 - fkl whole_call 8.322 = +0.039
- hand_split total 7.908 - hand_cuda whole_call 7.880 = +0.028

### N = 150

**A. The host split** (us; median of the quiet runs' means, min-max)

| row | step | median | min | max |
|---|---|---:|---:|---:|
| fkl_split | views | 1.398 | 1.352 | 1.410 |
| fkl_split | ops | 2.290 | 2.252 | 2.345 |
| fkl_split | execute | 2.199 | 2.185 | 2.264 |
| fkl_split | destroy | 0.408 | 0.403 | 0.409 |
| fkl_split | sync | 124.498 | 124.168 | 124.708 |
| fkl_split | total | 130.833 | 130.503 | 130.952 |
| fkl_split | sum of the step medians | 130.792 | | |
| hand_split | rects | 0.050 | 0.049 | 0.050 |
| hand_split | params | 0.289 | 0.288 | 0.289 |
| hand_split | launch | 1.877 | 1.868 | 1.902 |
| hand_split | sync | 125.726 | 125.125 | 125.823 |
| hand_split | total | 127.942 | 127.366 | 128.029 |
| hand_split | sum of the step medians | 127.941 | | |
| clock | empty pair of stamps | 0.0189 | 0.0179 | 0.0189 |

fkl_split minus hand_split, from the medians (us):

| fkl_split step | hand_split step | difference |
|---|---|---:|
| views | rects | +1.348 |
| ops | params | +2.001 |
| execute | launch | +0.322 |
| destroy | - | +0.408 |
| sync | sync | -1.228 |
| total | total | +2.892 |

**B. The launch control** (us, the host time of the launch alone; median of the quiet runs' means, min-max)

| empty kernel | median | min | max |
|---|---:|---:|---:|
| launch_fkl_size | 2.008 | 1.976 | 2.087 |
| launch_hand_size | 1.941 | 1.923 | 1.982 |
| difference | +0.067 | | |

**C. The GPU side** (us; whole_call from the quiet runs, kernel_only and span from the nsys runs; median, min-max; the counts per call)

| row | whole_call | kernel_only | span | kernels | API launches | API waits |
|---|---:|---:|---:|---:|---:|---:|
| fkl | 130.905 (130.309-131.235) | 124.173 (124.094-124.179) | 124.173 | 1 | 1 | 1 |
| hand_cuda | 127.931 (127.782-128.272) | 122.621 (122.389-122.809) | 122.621 | 1 | 1 | 1 |
| hand_padded | 128.732 (128.402-128.939) | 122.818 (122.546-122.969) | 122.818 | 1 | 1 | 1 |

A's stamped total minus C's unstamped whole_call of the same call (quiet runs, medians, us):

- fkl_split total 130.833 - fkl whole_call 130.905 = -0.072
- hand_split total 127.942 - hand_cuda whole_call 127.931 = +0.010

No cause is claimed beyond what these numbers show.
