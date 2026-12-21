# E21-OCV-NPP: E4's OpenCV-CUDA and NPP rows in E21 (RTX 4090)

**Status: the record of the official RTX 4090 window of 2026-12-21, 15:05:55-15:13:10 (+01:00), run from fkl-benchmarks main 9be801d
(the merge of #117).** The window ran E21's C++ program with its six rows and the two new rows. It also holds:
- the per-row SM clock;
- the comparison of the six existing rows with the E21 window of 2026-12-04;
- the Nsight Compute profiles and the code counts of the two new rows. These two come from #117's head cd26c2b (below).

**Decision:** Oscar's order of 2026-12-21, through the coordinator (E21-OCV-NPP, part B): put E4's two library rows, OpenCV-CUDA per crop
and NPP, into E21 at E21's sizes, and time them in one official window with the existing C++ rows. #117 (the program and the scripts) was
checked by the coordinator and merged; the window ran on the coordinator's GO, after the build and the profiles had ended.

## The commit behind every number

| what | commit | where |
|---|---|---|
| every time, count and check of the window (whole_call, kernel_only, spans, kernels per call, the pairs, the checks, intermediate_bytes) | main **9be801d554ea6222459c43ab83d7007439a790a5** (FKL ad1dbbb481e5964d91ae60105d815eaeec0a3db3, the submodule) | `window/`, `analysis/`, `compile/`, `binaries.sha256` |
| the old side of the comparison | main 145e6f0 (FKL aa5a538), the E21 window of 2026-12-04 | `results/rtx4090/e21-cross-library/analysis/summary.csv` |
| the ncu launch and occupancy values of opencv_percrop and npp, and the nsys K trace that fixed K | #117's head **cd26c2bd77261ff3d4a3314892b64a4dde9b49c2** (FKL ad1dbbb) | `ncu/` |
| the kernel shares in the ncu table | main 9be801d (this window's nsys-run1..3) | `ncu/nsys_kernel_shares.csv` |
| the code counts | #117's head cd26c2b | `code-counts/` |

**Profiles and code counts from the pre-merge head** (Oscar's exception, relayed by the coordinator: "use pre-merged results"). No time
comes from cd26c2b; every time is from the official window at 9be801d.

### Head cd26c2b against the merge 9be801d

- #117's merge has #116 (AMD's E21 RPP work, merged just before) as its first parent, so `cross-library/` is not the same tree at the
  two commits. `git diff cd26c2b 9be801d` (the whole repository) adds AMD's files only, 1,221 lines, no deletion:
  - in `cross-library/`, 4 new files: `e21_rocprof_calls.py`, `e21_rpp_build.sh`, `e21_rpp_summary.py`, `e21_rpp_window.sh`;
  - outside it, `rpp/CMakeLists.txt` (11 lines added) and the new `rpp/e21_rpp.h` (the RPP build, not part of the CUDA program).
- **The CUDA program's files are the same blobs** at both commits:
  - `e21_cross_library.cu`: dac7cb47;
  - `CMakeLists.txt`: d02d1576;
  - `e21_compare_outputs.py`: 11af140d.
- **SASS** (`sass/sass-identity.txt`, `scripts-used/e21_sass_compare.py`): the binaries of 9be801d (the window), cd26c2b (the profiles)
  and 721c9c9 (E21-NCU) have the same 13 kernels with identical SASS.
  - Two things are masked: the translation unit's id in the anonymous namespace, and the ELF's source-path line.
  - The 721c9c9 binary is E21-NCU's (record `results/rtx4090/e21-cross-library-ncu/`). The coordinator showed that its six rows'
    kernels are SASS-identical to the binary of the 2026-12-04 window.
  - The two new rows add no kernel of their own: their kernels are in the OpenCV and NPP libraries.

## The two rows

Both are E4's calls (`opencv-cuda/batched-preprocessing/e4_preprocessing.cu` at 721c9c9). Only E21's geometry changes: 280 x 280 crops
at run-time positions, resized to 224 x 224, and N x 3 output planes. Everything else about E21 is in the E21 record
(`results/rtx4090/e21-cross-library/README.md`): the frame, P0/P1/P2, the order of the calls, the checks, the timing and the nsys
attribution. The source is `cross-library/e21_cross_library.cu` at 9be801d.

| row | library (version) | the call (per timed call) | sampling | pair |
|---|---|---|---|---|
| opencv_percrop | OpenCV 4.14.0 (built with CUDA 13.4, arch 89; `deps/opencv-4.14-cuda13.4`) | per crop, E4's 7 calls on E4's intermediates (GpuMats allocated once before the timing), on a `cv::cuda::Stream` wrapping the program's stream: the crop's ROI of OpenCV's copy of the frame, `convertTo` (CV_32FC3), `cv::cuda::resize` (INTER_LINEAR), `multiply` (0.3), `cvtColor` (RGB to BGR), `subtract`, `divide`, `split` into the crop's three planes of one continuous output GpuMat (E4 lines 492-498) | ASYMMETRIC | fkl |
| npp | NPP 13.2.0 of CUDA 13.4.3 (headers 13.2.0.58, `nppGetLibVersion` 13.2.0) | per crop `nppiConvert_8u32f_C3R_Ctx` from the crop in NPP's copy of the frame into a crop stack; ONE `nppiResizeBatch_32f_C3R_Advanced_Ctx` (NPPI_INTER_LINEAR) for the batch; per crop `nppiSwapChannels`, `nppiMulC`, `nppiSubC`, `nppiDivC` (`_32f_C3R_Ctx`, ping-ponging between two stacks) and `nppiCopy_32f_C3P3R_Ctx` into the crop's three planes | HALF_PIXEL | fkl_half_pixel |

**What is made once, before the timing, as in E4:**
- **NPP's batched-resize descriptors** (source and destination image descriptors and ROIs, in device memory) are built and uploaded once
  (9be801d lines 615-638; E4 lines 542-568 at 721c9c9).
  - They point only at NPP's own crop stack and stack A, with full-image ROIs, so they do not depend on the crop positions.
  - The positions enter every call through the per-crop source pointer of `nppiConvert`, computed in the call from the host integers
    (9be801d line 645; E4 lines 575-580).
- **NPP's stream context** is filled field by field, as E4 does; CUDA 13 has no `nppGetStreamContext`.
- **OpenCV's output plane views** are set up once: they depend only on the output's layout.
- **OpenCV's stream wrapper** is made once.

**intermediate_bytes** (timing CSV; E4's tally of the intermediates each row allocates besides its frame and its output):
- opencv_percrop: 3,067,904 B at both N (the float crop and three resized images, step x rows each);
- npp: 23,798,560 B at N = 10 and 356,978,400 B at N = 150 (the crop stack and two stacks, pitch x rows each, and the descriptors);
- the six other rows: 0.

## The window

- **The script:** `window-script.sh`, E21's window script for the C++ program only. It was merged in #117 and ran from
  `worktrees/fkl-benchmarks-e21ocv-main`, detached at 9be801d.
  - Runs: check-pass, unused, quiet-run1..3 (whole_call), nsys-run1..3 (kernel_only and the counts).
  - Each process runs with `env -i`, fresh caches and cores 0-3,16-19, on the RTX 4090 (`CUDA_DEVICE_ORDER=PCI_BUS_ID
    CUDA_VISIBLE_DEVICES=1`).
  - The guards add checks that the binary loads OpenCV from `deps/opencv-4.14-cuda13.4/install/lib` and NPP from the CUDA 13.4.3 toolkit
    (`ldd`).
- **The build:** `scripts-used/build.sh 9be801d554ea6222459c43ab83d7007439a790a5`, compile only, 2026-12-21 15:03:02-15:03:18
  (`compile/`). It was configured with the reference build's FKLB_* options, OPENCV_DIR and nvcc.
  - The binary is `e21_cross_library_cu`, sha256 `6527e76eb5a05f7edae59b585b62d2314fcbbf052b3315fba071c8234441a0e0` (`binaries.sha256`).
  - It carries main 9be801d and FKL ad1dbbb, with no -dirty commit.
  - The build gives 25 warnings, FKL's vector_utils deprecations, as in the 721c9c9 build.
- **As it ran** (`window/window-console.txt`): started 15:05:55; GPU steps ended 15:12:43; nsys exports ended 15:13:10.
  - The runs started at: check-pass 15:06:57, unused 15:07:15, quiet-run1 15:07:58, quiet-run2 15:08:26, quiet-run3 15:08:54,
    nsys-run1 15:09:27, nsys-run2 15:10:58, nsys-run3 15:12:07 (wait_idle 10-61 s before each).
  - All 8 processes exited 0, with their final line and complete CSV files (no INCOMPLETE, no nan), and the checks ok.
  - The monitor wrote **0 lines** in every process.
- **The nsys reports** (92-93 MiB each) are kept outside the record, in `archive/e21-cross-library-ocv-npp-window-nsys/`. Their SQLite
  exports (274-277 MiB each) and the check pass's outputs are in `scratch/e21ocv/window/`.
- **After the window:** `scripts-used/after.sh`, 15:13:18-15:13:34 (`analysis/after-console.txt`), all steps exit 0:
  - the provenance;
  - the pairs with venv-plot's python, with the check that there are 24 comparisons;
  - the nsys analysis of every call of the three nsys runs;
  - `scripts-used/e21_summary.py`;
  - `scripts-used/e21_vs_e21_window.py` against the 2026-12-04 window.

## Results

### Provenance, checks and pairs

- **Provenance** (`analysis/provenance.txt`): all 25 CSV files of the window name repository commit 9be801d, with no -dirty, and FKL ad1dbbb.
  - Their notes name the frame's sha256 `ccfcf631...`, and none is INCOMPLETE.
  - Their notes name the library versions: OpenCV 4.14.0 (`cv::getBuildInformation`: NVIDIA CUDA 13.4, GPU arch 89, no PTX) and NPP
    headers 13.2.0.58, library 13.2.0.
  - The CSV headers also hold: nvcc 13.4.92; driver 610.43.02 (cuDriverGetVersion 13.3, runtime 13.4); the RTX 4090 at 0000:09:00.0,
    power limit 450 W.
- **The checks:** every run, N = 10 and 150, P0 and P1, every row against the double-precision reference of its own sampling. 256 of 256
  check lines are ok (tolerance 1e-4); the largest |difference| is **5.35e-6** for every row, the two new rows included.
- **The pairs** (the check pass, `analysis/pairs.txt`, 24 comparisons, problems: none):
  - hand_cuda, thrust_per_crop, thrust_batch and thrust_batch_table against fkl: 0, bitwise equal, at both N and both P;
  - **opencv_percrop against fkl** and **npp against fkl_half_pixel**: max |diff| **7.63e-6** output units, not bitwise equal, 0 elements
    above 1e-4 (of 1,505,280 at N = 10 and 22,579,200 at N = 150), at both N and both P.

### Timing, GPU work and counts

How to read the table:
- whole_call: the median of the three quiet runs' means, and their spread;
- kernel_only and span: the median of the three nsys runs;
- the counts are per call, the same in every call of every nsys run;
- "vs pair": the row's median over its pair's median.

From `analysis/summary.md`:

| N | row | pair | whole_call median (us) | spread % | kernel_only median (us) | span (us) | kernels | memcpy | API launches (kernel+graph) | API waits | whole vs pair | kernel vs pair | max abs diff vs pair | recompiled |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 10 | fkl | - | 8.367 | 1.12 | 4.255 | 4.255 | 1 | 0 | 1+0 | 1 |  |  |  | no |
| 10 | fkl_half_pixel | - | 8.337 | 0.49 | 4.263 | 4.263 | 1 | 0 | 1+0 | 1 |  |  |  | no |
| 10 | hand_cuda | fkl | 7.868 | 0.39 | 4.187 | 4.187 | 1 | 0 | 1+0 | 1 | 0.9404 | 0.9840 | 0.000e+00 | no |
| 10 | thrust_per_crop | fkl | 52.272 | 0.55 | 14.536 | 70.471 | 10 | 0 | 10+0 | 11 | 6.2476 | 3.4162 | 0.000e+00 | no |
| 10 | thrust_batch | fkl | 19.260 | 0.42 | 15.089 | 15.089 | 1 | 0 | 1+0 | 2 | 2.3020 | 3.5462 | 0.000e+00 | no |
| 10 | thrust_batch_table | fkl | 12.596 | 8.55 | 4.647 | 12.505 | 1 | 1 | 1+0 | 3 | 1.5055 | 1.0921 | 0.000e+00 | no |
| 10 | opencv_percrop | fkl | 130.180 | 0.22 | 87.749 | 234.396 | 70 | 0 | 70+0 | 1 | 15.5592 | 20.6226 | 7.629e-06 | no |
| 10 | npp | fkl_half_pixel | 153.270 | 0.25 | 113.376 | 244.589 | 81 | 0 | 81+0 | 1 | 18.3832 | 26.5954 | 7.629e-06 | no |
| 150 | fkl | - | 131.476 | 0.50 | 124.628 | 124.628 | 1 | 0 | 1+0 | 1 |  |  |  | no |
| 150 | fkl_half_pixel | - | 131.640 | 0.23 | 124.557 | 124.557 | 1 | 0 | 1+0 | 1 |  |  |  | no |
| 150 | hand_cuda | fkl | 130.194 | 0.14 | 123.085 | 123.085 | 1 | 0 | 1+0 | 1 | 0.9903 | 0.9876 | 0.000e+00 | no |
| 150 | thrust_per_crop | fkl | 910.740 | 0.05 | 347.156 | 1252.391 | 150 | 0 | 150+0 | 151 | 6.9271 | 2.7855 | 0.000e+00 | no |
| 150 | thrust_batch | fkl | 6228.216 | 0.52 | 6233.349 | 6233.349 | 1 | 0 | 1+0 | 2 | 47.3716 | 50.0156 | 0.000e+00 | no |
| 150 | thrust_batch_table | fkl | 133.425 | 0.40 | 124.236 | 132.051 | 1 | 1 | 1+0 | 3 | 1.0148 | 0.9969 | 0.000e+00 | no |
| 150 | opencv_percrop | fkl | 1950.051 | 0.07 | 1362.365 | 3496.116 | 1050 | 0 | 1050+0 | 1 | 14.8320 | 10.9315 | 7.629e-06 | no |
| 150 | npp | fkl_half_pixel | 2594.731 | 0.03 | 2018.058 | 3632.441 | 1201 | 0 | 1201+0 | 1 | 19.7108 | 16.2019 | 7.629e-06 | no |

- **Kernels per call:** opencv_percrop **7 N** (70 and 1,050) and npp **8 N + 1** (81 and 1,201). Both make 1 host wait per call (the
  call's final synchronisation) and no memory copy.
- **The ratios to the pair**, whole_call / kernel_only:
  - opencv_percrop / fkl: 15.56 / 20.62 at N = 10, 14.83 / 10.93 at N = 150;
  - npp / fkl_half_pixel: 18.38 / 26.60 at N = 10, 19.71 / 16.20 at N = 150.

### npp: the kernels of one call (8 N + 1)

From the nsys runs of this window and ncu's names. The positions are those of one call.

| kernels | from | ncu name | grid x block | share of the call's kernel time, N = 10 / 150 |
|---:|---|---|---|---:|
| N | `nppiConvert_8u32f_C3R_Ctx`, one per crop (positions 0..N-1) | ForEachPixelNaiveInLargeImage | (9, 35) x (32, 8) | 0.2039 / 0.1666 |
| 1 | `nppiResizeBatch_32f_C3R_Advanced_Ctx`, the batch (position N) | resizeNaiveBatchBy2Rows_Advanced | (2, 112, N) x (128) | 0.0765 / 0.1272 |
| N | `nppiSwapChannels_32f_C3R_Ctx` | ForEachPixelNaiveInLargeImage | (7, 28) x (32, 8) | 0.1016 / 0.1830 |
| N | `nppiMulC_32f_C3R_Ctx` | ForEachPixelNaiveInLargeImage | (7, 28) x (32, 8) | 0.1013 / 0.0860 |
| N | `nppiSubC_32f_C3R_Ctx` | ForEachPixelNaiveInLargeImage | (7, 28) x (32, 8) | 0.1012 / 0.0860 |
| N | `nppiDivC_32f_C3R_Ctx` | ForEachPixelNaiveInLargeImage | (7, 28) x (32, 8) | 0.1095 / 0.0924 |
| 3 N | `nppiCopy_32f_C3P3R_Ctx`: **3 kernels per call of it, one per plane** | largeCopyChannelKernel | (7, 28) x (32, 8) | 0.3061 / 0.2588 |

- After the batched resize, each crop's 7 kernels run in the order Swap, MulC, SubC, DivC, then the 3 copies (positions N + 1 + 7 i ...).
- The four ForEachPixel kernels after the resize are four different template instances (four mangled names).
- The single batched resize kernel takes 8.68 us at N = 10 and 256.6 us at N = 150 (nsys mean over the 150 P0 calls).
- At N = 150, SwapChannels has about twice the share of MulC, SubC or DivC (0.1830 against 0.0860-0.0924). Its per-crop mean times range
  2.0-3.1 us, against 1.1-1.4 us for those three; Convert's range 2.0-2.8 us. No cause is claimed.

**opencv_percrop: the kernels of one call (7 N).** Per crop, in order, with the share at N = 10 / 150:
- transformSmart, `convertTo`, grid (7, 35): 0.1455 / 0.1814;
- resize_linear, `resize`: 0.1602 / 0.1534;
- transformSimple, `multiply`: 0.1371 / 0.1308;
- transformSimple, `cvtColor`: 0.1369 / 0.1316;
- transformSimple, `subtract`: 0.1367 / 0.1309;
- transformSimple, `divide`: 0.1482 / 0.1420;
- split: 0.1354 / 0.1299.

The 224 x 224 kernels use grid (7, 28) and block (32, 8). Which OpenCV call launched which transformSimple is from the call order; ncu
gives four different template instances.

### The six existing rows against the E21 window of 2026-12-04

`analysis/vs-e21-window.txt` and `.csv` (`scripts-used/e21_vs_e21_window.py`). Old: the 2026-12-04 window (main 145e6f0, FKL aa5a538).
New: this window (main 9be801d, FKL ad1dbbb). Both are medians of three runs, with their spreads (max-min of the run means, over the
median).

The rule, per number:
- "bound" is GPU when the new kernel_only / whole_call is at least 0.5, otherwise host;
- the threshold is 3 % for GPU-bound numbers and for kernel_only, and 5 % for host-bound whole_call;
- "exceeds" is yes when |change| is above the threshold AND above both spreads.

| N | row | metric | old (us) | new (us) | change | spread old / new | kernel share | bound | threshold | exceeds |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|
| 10 | fkl | whole_call | 8.329 | 8.367 | +0.46 % | 0.80 / 1.12 % | 0.509 | GPU | 3 % | no |
| 10 | fkl | kernel_only | 4.254 | 4.255 | +0.02 % | 0.24 / 0.21 % | 0.509 | GPU | 3 % | no |
| 10 | fkl_half_pixel | whole_call | 8.337 | 8.337 | +0.00 % | 0.38 / 0.49 % | 0.511 | GPU | 3 % | no |
| 10 | fkl_half_pixel | kernel_only | 4.261 | 4.263 | +0.05 % | 0.12 / 0.12 % | 0.511 | GPU | 3 % | no |
| 10 | hand_cuda | whole_call | 7.906 | 7.868 | -0.48 % | 0.81 / 0.39 % | 0.532 | GPU | 3 % | no |
| 10 | hand_cuda | kernel_only | 4.177 | 4.187 | +0.24 % | 0.07 / 0.05 % | 0.532 | GPU | 3 % | no |
| 10 | thrust_per_crop | whole_call | 52.334 | 52.272 | -0.12 % | 0.16 / 0.55 % | 0.278 | host | 5 % | no |
| 10 | thrust_per_crop | kernel_only | 14.476 | 14.536 | +0.41 % | 0.26 / 0.13 % | 0.278 | host | 3 % | no |
| 10 | thrust_batch | whole_call | 19.171 | 19.260 | +0.46 % | 2.32 / 0.42 % | 0.783 | GPU | 3 % | no |
| 10 | thrust_batch | kernel_only | 14.956 | 15.089 | +0.89 % | 0.33 / 0.09 % | 0.783 | GPU | 3 % | no |
| 10 | thrust_batch_table | whole_call | 13.574 | 12.596 | -7.20 % | 7.93 / 8.55 % | 0.369 | host | 5 % | no |
| 10 | thrust_batch_table | kernel_only | 4.694 | 4.647 | -1.00 % | 0.32 / 0.28 % | 0.369 | host | 3 % | no |
| 150 | fkl | whole_call | 130.942 | 131.476 | +0.41 % | 0.37 / 0.50 % | 0.948 | GPU | 3 % | no |
| 150 | fkl | kernel_only | 123.788 | 124.628 | +0.68 % | 0.45 / 0.28 % | 0.948 | GPU | 3 % | no |
| 150 | fkl_half_pixel | whole_call | 130.846 | 131.640 | +0.61 % | 0.29 / 0.23 % | 0.946 | GPU | 3 % | no |
| 150 | fkl_half_pixel | kernel_only | 124.367 | 124.557 | +0.15 % | 0.11 / 0.08 % | 0.946 | GPU | 3 % | no |
| 150 | hand_cuda | whole_call | 128.455 | 130.194 | +1.35 % | 0.83 / 0.14 % | 0.945 | GPU | 3 % | no |
| 150 | hand_cuda | kernel_only | 122.772 | 123.085 | +0.25 % | 0.51 / 0.36 % | 0.945 | GPU | 3 % | no |
| 150 | thrust_per_crop | whole_call | 912.364 | 910.740 | -0.18 % | 0.59 / 0.05 % | 0.381 | host | 5 % | no |
| 150 | thrust_per_crop | kernel_only | 349.065 | 347.156 | -0.55 % | 0.03 / 0.06 % | 0.381 | host | 3 % | no |
| 150 | thrust_batch | whole_call | 6,241.549 | 6,228.216 | -0.21 % | 0.21 / 0.52 % | 1.001 | GPU | 3 % | no |
| 150 | thrust_batch | kernel_only | 6,227.780 | 6,233.349 | +0.09 % | 0.31 / 0.39 % | 1.001 | GPU | 3 % | no |
| 150 | thrust_batch_table | whole_call | 133.418 | 133.425 | +0.01 % | 0.62 / 0.40 % | 0.931 | GPU | 3 % | no |
| 150 | thrust_batch_table | kernel_only | 123.860 | 124.236 | +0.30 % | 0.54 / 0.12 % | 0.931 | GPU | 3 % | no |

- **No number exceeds.** Two of them are named:
  - **hand_cuda at N = 150, whole_call:** +1.35 %, beyond both spreads (0.83 / 0.14 %) but under the 3 % threshold, so not flagged. Its
    kernel_only changes by +0.25 %.
  - **thrust_batch_table at N = 10, whole_call:** −7.20 %, within its spreads (7.93 / 8.55 %). It is host-bound (kernel share 0.369;
    threshold 5 %). Its kernel_only changes by −1.00 %.
- **Candidate causes**, none shown:
  - FKL aa5a538 → ad1dbbb;
  - main 145e6f0 → 9be801d (the two new rows are compiled into the same binary and run after the six, at every N);
  - the processes now run 8 rows instead of 6.
  - The six rows' kernels have the same SASS as in 2026-12-04's binary (above).
- **The clock** was not fixed in either window (below).

### The SM clock per row

`analysis/row-clock.txt` and `.csv`, from `scripts-used/e21_row_clock.py` (CPU only, read-only on the window's files):

    scripts-used/e21_row_clock.py window /home/oscar/tfkl-bench/scratch/e21ocv/window/nsys-export --csv analysis/row-clock.csv --out analysis/row-clock.txt

**The readings:** `window/gpu_clocks.csv`, nvidia-smi every 100 ms. Its values change about every 0.5 s.

**The values per row:**
- the reading at the start of the row's timed calls: the last reading at or before the first timed call;
- the minimum, median and maximum over the row's timed span.

**When each row's timed calls ran:**
- **nsys-run1..3: exact.** The program's NVTX ranges `call:<row>:<N>:P<p>` (first start, last end), converted to wall time with the
  session's `utcEpochNs`.
- **unused and quiet-run1..3: reconstructed, about ±0.2 s.** The program writes no per-row timestamps. The reconstruction uses the run's
  own files:
  - The program flushes `e21_cpp_checks.csv` after every check row, and `e21_cpp_timing.csv` after every row's timing. Their final
    modification times are the end of the N = 150 checks and the end of the last row.
  - N = 150 goes forward from the first: each row takes its warm-up (warmup_ms), then its timed calls (the sum of its 100 whole_call
    times).
  - N = 10 goes backward from G = 2.528 s before the first. G is the median, over the nsys runs, of the time from the end of the N = 10
    timing to the end of the N = 150 checks.
  - **Validation:** each nsys run, reconstructed this way with G from the other two, lies within 0.021 s (N = 150) and 0.005 s (N = 10)
    of its exact times. Each quiet run's forward N = 150 end lies 0.017 s before the end of its last row.

**The flag rule (set by the coordinator):** a row is flagged when its reading at start, or its minimum over the span, is more than 5 %
below the median of all the window's timed-span readings. That median is 2,685 MHz over 206 readings, so the line is 2,550.8 MHz.

The table gives the reading at start in MHz, with the span's min-max when it differs. **flag** marks a flagged row.

| N | row | unused | quiet-run1 | quiet-run2 | quiet-run3 | nsys-run1 | nsys-run2 | nsys-run3 |
|---:|---|---|---|---|---|---|---|---|
| 10 | fkl | **2550 flag** | **2550 flag** | **2550 flag** | **2550 flag** | **2550 flag** | 2685 | **2550 flag** |
| 10 | fkl_half_pixel | 2685 | 2685 | 2685 | 2700 | 2700 | 2685 | 2685 |
| 10 | hand_cuda | 2685 | 2685 | 2685 | 2685 | 2700 | 2685 | 2685 |
| 10 | thrust_per_crop | 2685 | 2685 | 2685 | 2685 | 2700 | 2685 | 2685 |
| 10 | thrust_batch | 2685 | 2685 | 2685 | 2685 | 2700 | 2685 | 2685 |
| 10 | thrust_batch_table | 2685 | 2685 | 2685 | 2685 | 2700 | 2685 | 2685 |
| 10 | opencv_percrop | 2685 | 2685 | 2685 | 2685 | 2700 | 2685 | 2685 |
| 10 | npp | 2685 | 2685 | 2685 | 2685 | 2700 | 2685 | 2685 |
| 150 | fkl | 2685 | **2550 flag** | 2685 | 2685 | 2685 | 2685 | 2685 |
| 150 | fkl_half_pixel | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 |
| 150 | hand_cuda | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 |
| 150 | thrust_per_crop | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 |
| 150 | thrust_batch | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 |
| 150 | thrust_batch_table | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 |
| 150 | opencv_percrop | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 |
| 150 | npp | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 | 2685 |

- **By this rule only fkl, the first row, is flagged:**
  - at N = 10 in every run but nsys-run2;
  - at N = 150 in quiet-run1.
  - The reading is 2,550 MHz in each case. No reading anywhere is below 2,550 MHz.
  - Every other row reads 2,685 or 2,700 MHz at its start and over its span.
- **The coordinator accepted the flag as it is, with no re-run.** Its reasons:
  - 2,550 MHz is a normal boost state of this RTX 4090, not a low-clock interval in the sense of Oscar's rule (idle-level clocks after
    host-side checks). In the 2026-12-04 window the median clock inside most processes was 2,550 MHz.
  - 2,550 MHz is 5.03 % below the median of 2,685 MHz, so it crosses the 5 % line by 0.03 points.
  - The flagged N = 150 run is not an outlier. fkl's quiet-run means are 8.307, 8.367 and 8.401 us at N = 10, all three flagged. At
    N = 150 they are 131.497 (flagged), 131.476 and 130.835 us (spread 0.50 %).
  - The printed fkl numbers of 2026-12-04 had the same 2,550 MHz first-row start, by the same reconstruction (next point).
- **The 2026-12-04 window, the same method** (side file `analysis/row-clock-e21-window-2026-12-04.txt` and `.csv`):
  - read-only on that record's files and its nsys exports (`scratch/e21/window/nsys-export`), reconstructed for its quiet runs;
  - validated against its nsys runs: 0.022 s at N = 150 and 0.012 s at N = 10; median 2,685 MHz over 140 readings.
  - Flagged there, again only fkl at 2,550 MHz: N = 10 in quiet-run1/2/3 and nsys-run2/3, N = 150 in quiet-run2/3 and nsys-run2.

## Nsight Compute: opencv_percrop and npp (from cd26c2b)

`ncu/`: E21-NCU's method (record `results/rtx4090/e21-cross-library-ncu/`) for the two new rows. This is profiling only: ncu's durations
are not used anywhere.

- **The binary:** built from #117's head cd26c2b in `worktrees/fkl-benchmarks-e21ocv` with `ncu/scripts-used/dev-build.sh`,
  2026-12-21 15:01:17-15:01:31 (`ncu/compile-cd26c2b/`).
  - sha256 `be555ca20145619c44ac410d4ddd7cae2341dd0d85f49d46c9e4894ff69d1524`; it carries cd26c2b and FKL ad1dbbb, with no -dirty.
  - Its SASS is identical to the window's binary (above).
- **K, the kernels of one call:** from an nsys trace of that binary, `ncu/nsys-k-cd26c2b/` (`nsys_k.sh`, 15:01:57-15:02:24).
  - opencv_percrop 70 / 1,050 and npp 81 / 1,201, at N = 10 / 150, the same in every call (P0 and P1).
  - The coordinator was told before profiling that npp's K is 8 N + 1, not the 6 N + 1 first expected (nppiCopy_32f_C3P3R launches 3
    kernels), and gave its GO with these K.
- **The profiles:** `ncu/console/run_ncu.console.txt`, 2026-12-21 15:03:45-15:05:20, Nsight Compute 2026.3.1.0 (build 38829034).
  - One process per row and N (`E21_ONLY`, `E21_CROPS`) under `ncu --nvtx --nvtx-include "call:<row>:<N>:P0/" --launch-count <K>`, as in
    E21-NCU (`ncu/commands.txt`).
  - `ncu_one.sh` checked each profile: exit 0 with the program's final line; exactly K kernels; each under the NVTX stack `call:<row>:<N>:P0`.
  - 4 of 4 passed. The programs' checks pass in every profile (`e21_cpp_checks.csv`).
  - The console lists the desktop's terminal (`/usr/bin/ptyxis`) among the compute apps on the GPU at the start of each profile.
- **The table** `ncu/e21_ocv_npp_ncu.csv`: one line per (row, N, kernel), 2,402 lines, with E21-NCU's columns. `ncu/summary.txt` gives it
  per kernel name. Three changes from E21-NCU:
  - `cuobjdump_stack_bytes` and `cuobjdump_local_bytes` come from the sm_89 cubins of the libraries the kernels live in
    (`ncu/library-resource-usage/`, `cuobjdump -arch sm_89 --dump-resource-usage <library>`): OpenCV's core, cudaarithm, cudawarping and
    cudaimgproc, and NPP's nppial, nppidei, nppig and nppc (nppc's dump lists no function).
  - The shares come from **this window's** nsys-run1..3 (150 P0 calls per row and N), with E21-NCU's `e21_ncu_shares.py`.
  - The shares are written with 6 significant digits instead of 4 decimals, because one kernel's share at N = 150 is about 0.0008. The
    shares of every (row, N) sum to 1.
  - The script changes are marked in each script's header.
- **Data notes:**
  - All 2,402 kernels have nsys's name at the same position (`nsys_name_match` yes; these library kernels have no anonymous-namespace id).
  - `launch__stack_size` is 1,024 for every kernel.
  - cuobjdump STACK is 0 for every kernel except resizeNaiveBatchBy2Rows_Advanced (16 bytes); LOCAL is 0 for every kernel.
  - Theoretical occupancy is 100 % for every kernel.
  - Achieved occupancy: 18-34 % for the per-crop kernels; 73.0 % (N = 10) and 86.0 % (N = 150) for the batched resize.
  - The occupancy limiter is warps, or registers+warps for resize_linear (33 registers) and the batched resize (40).
- **Kept outside the record:**
  - The 4 reports (`.ncu-repz`), the `details.txt` of the two N = 150 profiles (19.7 and 22.5 MiB) and the nsys K report are in
    `/home/oscar/tfkl-bench/archive/e21-cross-library-ocv-npp-ncu-reports/`, with their sha256 in `ncu/reports-archive.sha256`. The
    N = 10 `details.txt` files are in the record.
  - The programs' timing and per-call CSVs written under the profiler are left out: they were timed with ncu attached, so they are not
    measurements. They are in `scratch/e21ocv/ncu/profiles/`.

## Code counts (from cd26c2b)

`code-counts/`, with E21's `count_statements.py` (`results/rtx4090/e21-cross-library-code-counts/`, the rule of #98) at cd26c2b:

    results/rtx4090/e21-cross-library-code-counts/count_statements.py cd26c2bd77261ff3d4a3314892b64a4dde9b49c2 --csv code-counts/counts.csv --alternatives code-counts/alternatives.csv

It exits 0, and every count equals the CSVs (`code-counts/output-cd26c2b.txt`).

| row | region (e21_cross_library.cu at cd26c2b) | statements | physical lines | GPU code | own compiler |
|---|---|---:|---:|---|---|
| opencv_percrop | the timed call body, 569-578 | **9** | 10 | no | no |
| npp | the timed call body, 644-660 | **14** | 17 | no | no |

The set-up done once outside the call is left out of the main count, by #98's principle that doubtful lines are left out of a baseline's
count. Its lines are in the alternatives (`code-counts/alternatives.csv`):
- **(e) opencv_percrop:**
  - + line 552 (the cv::cuda::Stream wrapper) = 10;
  - + lines 559-562 (the per-crop plane views) = 13;
  - + both = 14.
- **(f) npp:**
  - + lines 585-598 (the NPP stream context) = 28;
  - + lines 622-636 (the batched resize's descriptors, filled and uploaded) = 28;
  - + both = 42.
  - The descriptors' device allocation (617-619) is a buffer allocation and is not counted under the rule.

`code-counts/regions-cd26c2b.txt` lists the source lines of every region, with their numbers. The two files are the same blobs at
cd26c2b and 9be801d, so the lines are the same at the merge.

## Data from the development runs (not results)

On the coordinator's GO, the development build of e114156 (the rows' commit, before the scripts) ran:
- a check pass, 2026-12-21 14:54:25-14:54:31;
- a timing process, 14:54:59-14:55:07.

They showed the checks and pairs as above (7.63e-6) and times close to the window's. **None of their numbers is used here**; the window
replaces them. They are in `scratch/e21ocv/dev-run-e114156/` and `dev-timing-e114156/`. The comparison step of the first stopped,
because the system python has no numpy. That is why `after.sh` runs the pairs with venv-plot's python, as E21's does.

## Files

- `README.md`, `window-script.sh`, `binaries.sha256`, `manifest.sha256` (every file of this folder but itself)
- `compile/`: the window's build (9be801d)
- `window/`: the window, complete (console, environment, sampler, every run's files); the check pass's output dump stays in scratch
- `analysis/`: provenance, pairs, the nsys analysis, the summary, the comparison with 2026-12-04, the row clock and the 2026-12-04 side file
- `sass/`: the SASS identity of the 9be801d, cd26c2b and 721c9c9 binaries
- `ncu/`: the profiles of the two new rows (cd26c2b), the table, the shares, the K trace, the library resource usage, the build of cd26c2b, the scripts
- `code-counts/`: counts.csv, alternatives.csv, the output and the counted lines (cd26c2b)
- `scripts-used/`: build.sh, after.sh, e21_summary.py and e21_vs_e21_window.py (merged in #117); e21_row_clock.py and e21_sass_compare.py (new here)

No cause is claimed for any difference in time.
