# E21-NCU: Nsight Compute launch and occupancy values of every E21 row (RTX 4090)

**What this is.** One call per E21 row and N (N = 10 and 150, positions P0) was profiled with Nsight Compute: per kernel its grid and block,
registers per thread, shared memory, stack size, theoretical and achieved occupancy and the occupancy limiter. This is **profiling only**.
It replaces no printed time, and **ncu's durations are not used anywhere** (ncu locks the clocks and replays the kernels).
For rows with more than one kernel per call, each kernel's share of the call's kernel time comes from the **official windows' nsys data**,
not from ncu. Ordered by the coordinator on 2026-12-21 (Oscar's order).

- **Code:** fkl-benchmarks main `721c9c9c376af05078e8c3d4b0eb6234f8e9ed1b`, FKL `ad1dbbb481e5964d91ae60105d815eaeec0a3db3` (main's pin).
  The C++ binaries were built from a clean checkout of that commit (worktrees/fkl-benchmarks-e21ncu), and the Python programs ran from
  the same checkout.
  - `e21_cross_library_cu` sha256 `138f49ce2853c01ca1a879879ee200df9232ad5bc2443a3eb59a603a5ba24f99`
  - `e21_halide_cpp` sha256 `db173cd7d6235eee9cfe8b0d3d0a69e8f61ccdae00ac9a8cd12c104d4074e666`
  - Both carry 721c9c9 and FKL ad1dbbb, with no -dirty.
- **Build:** `compile/`, 2026-12-21 14:36:17-14:36:37 +01:00. The script is `scripts-used/build.sh`, which is
  `results/rtx4090/e21-cross-library-triton-halide/scripts-used/build.sh` with only its paths changed. The configuration equals the
  reference build's FKLB_* options, the same as the E21 records.
- **Environment** (`environment.txt`):
  - RTX 4090 (nvidia-smi index 1, driver 610.43.02); CUDA 13.4.3 toolkit; **Nsight Compute 2026.3.1.0 (build 38829034)** (`ncu-version.txt`).
  - torch 2.14.1+cu130 and triton 3.8.0 (venv-torch); jax 0.12.1 (venv-xlib-jax); apache-tvm 0.27.0.post1 (venv-xlib-tvm); halide 22.1.0.
- **Profiles:** 2026-12-21, 14:38:51-14:42:19 (`console/run_all.console.txt`, 26 profiles, stopped at tvm N = 10, see below) and
  14:43:14-14:43:27 (`console/run_tvm.console.txt`, the 2 TVM profiles). Nothing else used the RTX 4090.

## How one call is selected

Every E21 program pushes the NVTX range `call:<row>:<N>:P<p>` around each of its 100 timed calls, and only around those. The checks, the P2
call, the warm-up and the compilations are outside every such range. Each (row, N) ran as its own process with only that row and that N:
E21_ONLY where the program has rows, and E21_CROPS. The process ran under:

    ncu --target-processes all --nvtx --nvtx-include "call:<row>:<N>:P0/" --launch-count <K> --graph-profiling node
        --section LaunchStats --section Occupancy --metrics <the metrics below> --export <report>

- **K** is the number of kernels of one call: the `kernels` column of the official windows' nsys data (min = max over the 100 calls), from
  `results/rtx4090/e21-cross-library/analysis/nsys/nsys-run1-*-rows.csv` and, for halide and triton,
  `results/rtx4090/e21-cross-library-triton-halide/analysis/nsys/nsys-run1-*-rows.csv`. So ncu profiles exactly the first timed P0 call.
- `ncu_one.sh` checks every profile: the process exits 0 with the program's final line; the report holds exactly K kernels; and the details
  page shows each of them under the NVTX push/pop stack `call:<row>:<N>:P0`. All 28 profiles passed.
- **Kernel order:** ncu's ID, which is the launch order within the call.
- **JAX's graph:** its kernels are profiled as graph nodes (`--graph-profiling node`); there are 8 per call, as in nsys.
- **Process environment:** each process ran as in the E21 windows (window-script.sh, `proc()`):
  - a clean environment (`env -i`) with fresh caches per process;
  - the frame file with sha256 `ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82`;
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`, the program's own variables, cores 0-3,16-19.
  - Every program ran its checks as usual (each profile's `*_checks.csv`).
    - The C++ and Halide rows pass (ok = yes).
    - The Python rows write flags, not verdicts, as in the E21 record. Only tvm is flagged, as in the E21 record: max |diff| from its
      half-pixel reference is 0.0085 / 0.0151 at N = 10 and 0.0168 / 0.0226 at N = 150 (P0 / P1).
- The exact command lines are in `commands.txt` and in each profile's `command.txt`.

**TVM: one launcher difference, and one failed attempt (kept).**
- ncu puts its own folder in front of the target's `LD_LIBRARY_PATH`.
- `cross-library/e21_tvm.py` (line 59) refuses any value but the toolkit's lib64. The first TVM attempt therefore stopped with exit 1
  before any CUDA work. It is kept complete in `profiles-failed/tvm-tvm-10-ldpath/`.
- `ncu_one.sh` (version 2) starts the TVM process through `/usr/bin/env LD_LIBRARY_PATH=<toolkit lib64>`, a launcher only; the program
  is unchanged. The two TVM profiles were taken with it.
- The two script versions are both in `scripts-used/`:
  - `ncu_one.v1.sh` (sha256 `412bad73…`, the 26 other profiles and the failed attempt);
  - `ncu_one.sh` (sha256 `c25af497…`, the 2 TVM profiles).
  - They differ only in that line and its comment. The sha256 of each is in its console log.

## The table: `e21_ncu.csv`

There is one line per (row, N, kernel): 249 lines and 28 (row, N). Its columns:

| column | what it is |
|---|---|
| `commit`, `fkl` | the fkl-benchmarks commit and FKL commit of the code |
| `program`, `row`, `n`, `kernel` | the process, the row, N, and the kernel's position in the call (launch order) |
| `kernel_name`, `kernel_mangled` | ncu's demangled and mangled names |
| `grid`, `block` | ncu's Grid Size and Block Size |
| `launch__grid_size`, `launch__block_size` | blocks, threads per block |
| `launch__registers_per_thread` | registers per thread |
| `launch__shared_mem_per_block_static`, `launch__shared_mem_per_block_dynamic` | bytes per block (ncu prints Kbyte/block for two JAX reports; converted, decimal prefix) |
| `launch__stack_size` | ncu's launch stack size, bytes per thread (see below) |
| `sm__maximum_warps_per_active_cycle_pct` | theoretical occupancy, % |
| `sm__warps_active.avg.pct_of_peak_sustained_active` | achieved occupancy, % |
| `launch__occupancy_limit_registers` / `_shared_mem` / `_warps` / `_blocks` | blocks per SM allowed by each resource |
| `occupancy_limiter` | the resource(s) with the smallest of those four limits; ties joined by `+` |
| `cuobjdump_stack_bytes`, `cuobjdump_local_bytes` | STACK and LOCAL of the kernel in `e21_cross_library_cu` (`compile/resource-usage.txt`); C++ rows only |
| `nsys_kernel_mean_us`, `nsys_share_of_call_kernel_time`, `nsys_calls` | from the official windows, see below |
| `nsys_name_match` | whether nsys's kernel at the same position has ncu's mangled name |
| `profile` | the profile folder |

`summary.txt` is the table in readable form, produced by `scripts-used/e21_ncu_summary.py`. For thrust_per_crop, its N kernels of one
name are on one line, with the range of the values that differ.

**Data notes:**
- **Stack size:** `launch__stack_size` is 1,024 for every kernel except thrust_batch at N = 150, where it is 1,232. That equals the
  STACK of that kernel in cuobjdump. thrust_batch at N = 10 has a STACK of 112 and a launch__stack_size of 1,024. Every other C++
  kernel has a STACK of 0.
- **Local memory:** ncu has no per-kernel local-memory launch value. LOCAL is 0 for every C++ kernel (cuobjdump). The Halide, Triton,
  torch, JAX and TVM kernels are generated at run time, and their LOCAL is not in this record.
- **Name match:** all 249 kernels have nsys's name at the same position. 166 of them match only once the translation unit's id in the
  anonymous namespace (`_GLOBAL__N__<8 hex>_`) is masked. The C++ binary of the official 2026-12-04 window was built from 145e6f0, this
  one from 721c9c9. The match is `yes_except_anonymous_namespace_id` for hand_cuda and the three Thrust rows, and `yes` for the rest.

## The kernel shares: `nsys_kernel_shares.csv`

Produced by `scripts-used/e21_ncu_shares.py`, from the SQLite exports of the official windows' nsys runs (read-only):
- **E21 window, 2026-12-04** (record `results/rtx4090/e21-cross-library/`): `scratch/e21/window/nsys-export/nsys-run{1,2,3}/{cpp,torch,jax,tvm}.sqlite`.
- **#105's window, 2026-12-06** (record `results/rtx4090/e21-cross-library-triton-halide/`): `scratch/e21th/window/nsys-export/nsys-run{1,2,3}/{halide,triton}.sqlite`.
  #105's control rows fkl and fkl_half_pixel are not used; they come from the E21 window.

How the shares are computed:
- The calls and their kernels are attributed exactly as `cross-library/e21_nsys_calls.py` does.
- Only the P0 calls are used: 50 per run, so 150 per (row, N).
- The kernels of a call are ordered by GPU start time, and every call has the same kernel names at every position (checked).
- `kernel_mean_us` is the mean duration of the kernel at that position.
- `share` is that kernel's summed duration over the calls divided by the summed duration of all the calls' kernels. Memory copies and
  sets are not in the denominator.
- Single-kernel rows have a share of 1.

## What is left out of this record (kept outside)

- **The ncu reports** (`.ncu-repz`, 7.5 MiB) are in `/home/oscar/tfkl-bench/archive/e21-cross-library-ncu-reports/`, with their sha256 in
  `reports-archive.sha256`. `raw.csv`, `raw-mangled.csv` and `details.txt` of each profile are complete exports of them.
- **The programs' timing and per-call CSVs** (`e21_*_timing.csv`, `e21_*_calls.csv`) written during the profiles are left out. They were
  timed with the profiler attached (clocks locked, kernels replayed), so they are not measurements. The same holds for the timing lines in
  each profile's `stdout.txt`, which is kept complete because it carries the program's check lines and ncu's `==PROF==` lines. **Neither is
  used.**
- The processes' caches are left out.
- Everything stays in `/home/oscar/tfkl-bench/scratch/e21ncu/`.

## Files

- `e21_ncu.csv`, `summary.txt`, `nsys_kernel_shares.csv`
- `commands.txt`, `environment.txt`, `ncu-version.txt`, `reports-archive.sha256`
- `profiles/<program>-<row>-<N>/`: `command.txt`, `stdout.txt`, `stderr.txt`, `raw.csv`, `raw-mangled.csv`, `details.txt`, the
  program's checks CSV, and for torch, triton and halide its compiles CSV
- `profiles-failed/tvm-tvm-10-ldpath/`: the failed first TVM attempt (command, stdout, stderr)
- `console/`: the two profile runs and the build
- `compile/`: the build record
- `scripts-used/`: build.sh, ncu_one.v1.sh, ncu_one.sh, run_all.sh, run_tvm.sh, e21_ncu_shares.py, e21_ncu_table.py, e21_ncu_summary.py
- `manifest.sha256`: every file of this folder
