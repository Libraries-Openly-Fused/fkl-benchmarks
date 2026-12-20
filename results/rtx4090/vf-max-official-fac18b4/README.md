# VF-MAX on the RTX 4090: the official window at main fac18b4 (FKL ad1dbbb), 2026-12-20

**What.** This is the official measurement of `vf_max_speedup_cu` (`fkl-self/vfmax/vf_max_speedup.h`, merged with #111 as main
`fac18b4a7932ad17dc713f4f6b3de1de3069a0de`), the vertical-fusion maximum-speedup program for the GPU-size figure (Section VI-H).

**The submodules:**
- FKL `ad1dbbb481e5964d91ae60105d815eaeec0a3db3`;
- cvGPUSpeedup `6d26c65f5a5631cfcdc37c9ccde33d10d8d7c80c`;
- FastNPP `a1b5e245d7dd70fba23dcb51a0aea80495dbc61d`.

**The data.** Two float buffers of 3840x2160x8 (66,355,200 values). Every input element is 30. The chain is Mul(v), Add(v) in turn, with v = 0.54. These are the 2025 program's numbers.

**The 11 points:** N = 2, 102, 502, 1002, 2002, 3002, 5002, 7002, 9002, 12002 and 15002 operations.

**The three sides:**
- `fused`: one executeOperations call with a StaticLoop of the pairs;
- `unfused`: N executeOperations calls of one operation each;
- `opencv_unfused`: N calls of `cv::cuda::multiply` / `cv::cuda::add` by the scalar v.

**Decision.** The window ran on the coordinator's GO of 2026-12-20, which passes on Oscar's order verbatim: "yes, run the GPU-size experiment".
- The paper agent held its compiles.
- fkl-reduce was told and was offline.
- The window was prepared and verified before the order (VF-MAX-OFFICIAL READY).

This record says which side or order backs the paper: neither. That is not decided here.

**State.** The window ran from 2026-12-20 16:46:31 to 17:03:04 (+01:00), per `window/window-console.txt`; window.sh exited 0. The
analysis below was done afterwards, on the CPU only. No cause is named for any number.

## The build and the code checks (`code-check/`)

**The build.** `scripts-used/build_check.sh` built from a clean detached worktree at fac18b4, with the options of the official E16 build. The one exception: `FKLB_VFMAX_POINTS` is at its default, the 11 points.
- Build settings: nvcc 13.4.92, sm_89, Release; nice 19 with 8 jobs. It took 23.82 s.
- The binary's sha256 is `01541c41dd19c26b2eea8547160752405f86900da21509871dc3cb540a1468ad`; `cache-diff.txt` is empty.

**The checks (`check/`):**
- **Commits** (`commits.txt`): the binary carries fac18b4, FKL ad1dbbb, cvGPUSpeedup 6d26c65 and FastNPP a1b5e24, with no -dirty commit.
- **Libraries** (`ldd.txt`): it loads libcudart and NPP from cuda-13.4.3 and OpenCV 4.14 from deps/opencv-4.14-cuda13.4.
- **FFMA per fused kernel:** N/2 at all 11 points (`ffma-table.csv`, from `scripts-used/ffma_table.py`). `res-usage.txt` has the registers.
- **SASS** (`sass-diff-vs-phase2.txt`, empty): the `cuobjdump -sass` output equals that of the VF-MAX phase-2 build of d046f2c, after the build folder in the `identifier = <path>` lines is replaced in both.
  - **Left out of this record:** the three SASS dumps, about 5.9 MiB each. Their sha256 and sizes are in `sass-files-not-committed.txt`; they stay in the scratch folder.
- **The guards** (`guard-only.txt`): a GUARD_ONLY run of the real window.sh passed at 15:41:03, before the order.

## The window (`window/`)

**The script.** `scripts-used/window.sh` (sha256 5fb96e9b…) is also `window/window-script.sh`, an identical copy the window made. Its manifest (`scripts-used/window-files.sha256`, sha256 b5c62d83…) names the binary, run_check.py and the two OpenCV libraries.

**The protocol.** There are two runs of the whole program. Each sets VFMAX_TIME=1, VFMAX_REPS=5 and VFMAX_ONLY_OPS=0, and each side has 1 warm-up and 5 timed repetitions:

| Run | Setting | Order per point |
|---|---|---|
| `fused-first` | VFMAX_UNFUSED_FIRST=0 | fused, unfused, opencv_unfused |
| `unfused-first` | VFMAX_UNFUSED_FIRST=1 | unfused, opencv_unfused, fused |

**The guards during the window:**
- Each run waits until the machine is idle (1-minute load < 0.5, at most 300 s).
- Each run is pinned to cores 0-3,16-19.
- A monitor (`monitor.txt`) tags this window's own processes and records any build, compile job, measurement or other program on the RTX 4090.
- nvidia-smi samples the clocks every 100 ms (`gpu_clocks.csv`; `gpu_clocks.err` is empty), and a load logger writes `load.log`.

**The script test.** `mock-test/` holds the mock rounds of the window script, made before the order.
- **Round r1: 9 pass, 4 fail.** The stubs copied /usr/bin/sleep, which is a multi-call coreutils binary, so the copies exited at once.
- **Round r2: 13 pass, 0 fail.** It used a compiled sleeper; window.sh was unchanged.

**The runs:**

| Run | Start | Exit | Exit code | Duration | Idle wait before it |
|---|---|---|---|---|---|
| fused-first | 16:46:31 | 16:54:01 | 0 | 450 s | 0 s, load 0.06 |
| unfused-first | 16:55:32 | 17:03:01 | 0 | 449 s | 91 s, load 0.49 |

- **The run checks** (`run_check.py`, after each run and again afterwards): both runs give checks 33 pass + 22 data, 0 fail; timing 33 rows in the order's positions; speedup 22 rows; reps 165.
- **The other run files:** `stderr.txt` is 0 B and `monitor.txt` has 0 lines in both runs, so no run is affected.
- **Correctness** (`stdout.txt` and the checks CSV), in both runs:
  - every side is bitwise equal to its host reference at all 11 points.
  - fused and both unfused sides differ only at N = 2: all 66,355,200 values, max 1.90735e-06, which is 1 ulp. That is the fmaf of the fused pair against the rounded Mul then Add. They are equal at every N ≥ 102.
- **The environment:**
  - before the window (`window/environment-before.txt`): nothing else was running; only the terminal held a context on the RTX 4090;
  - GPU (`window/gpu-info.csv`): driver 610.43.02, max SM clock 3,105 MHz, power limit 450 W, PCIe x16;
  - system (`window/load.log`): Linux 7.0.0-48-generic.

## The numbers (`analysis/`)

- `summary.md` / `summary.csv` (from `scripts-used/summarize.py`) give, per N and order:
  - the median of 5 for fused, unfused and opencv_unfused, each with its spread;
  - both speedups with their ranges;
  - the largest speedup per side and order;
  - the one-operation bandwidth and the clocks.
- `order-compare.md` / `order-compare.csv` (from `scripts-used/order_compare.py`) put the two orders side by side.
  - change = unfused-first / fused-first - 1;
  - FLAG means |change| > 3 % (the coordinator's flag).

Nothing is averaged across the orders.

**The one-operation calls.** gbps_median = calls x 8 B x 66,355,200 / median time.

| Side | N = 102 to 15002 | Share of 1,010 GB/s | N = 2 |
|---|---|---|---|
| unfused (FKL) | 919.6 to 920.3 GB/s | 91.05 % to 91.12 % | 918.3 and 922.5 GB/s |
| opencv_unfused | 920.1 to 920.3 GB/s | 91.10 % to 91.11 % | 919.1 and 922.4 GB/s |

**The speedups**, unfused median / fused median, with the CSV's range:
- **Around N = 2:** 2.00 to 2.01.
- **N = 102 and 502:** they equal N (102.2 to 102.5 and 502.3 to 502.5). Over these points the fused time stays at 0.574 to 0.577 ms, the time of one bandwidth-bound pass (920.8 to 924.1 GB/s).
- **From N = 1002:** the fused kernel's time grows with N, from 0.872 ms at N = 1002 to 11.5-11.8 ms at N = 15002.
- **The largest median speedup:**

  | Order | Against unfused | Against opencv_unfused |
  |---|---|---|
  | fused-first | 750.125 [746.732-750.265] at N = 15002 | 749.847 at N = 15002 |
  | unfused-first | 745.736 [709.706-745.752] at N = 9002 | 745.444 at N = 9002 |

**The two orders:**
- **Flags:** 2 of the 55 rows are flagged, both at N = 12002: the speedup changes by +3.02 % against unfused and by +3.01 % against opencv_unfused.
  - The unfused times change by 0.00 % there.
  - The fused median changes by -2.93 % (9.731 to 9.446 ms).
- **Unflagged changes of 1 % or more:** there are four.
  - At N = 12002, the fused median changes by -2.93 %.
  - At N = 15002, the fused median changes by +2.46 % and both speedups by -2.40 %.
  - Every other row changes by less than 1 %.
- **The unfused and opencv_unfused medians:** they change by at most 0.46 % (at N = 2) and by at most 0.07 % from N = 102.

**The fused repetitions with a spread above 2 %** (from `vf_max_speedup_reps_GPU_NVIDIA.csv`, ms, in repetition order). In each of them the first repetitions are the fastest. No cause is claimed.

| Order | N | Repetitions (ms) | Spread |
|---|---|---|---|
| fused-first | 7002 | 5.426, 5.427, 5.427, 5.489, 5.605 | 3.28 % |
| fused-first | 12002 | 9.254, 9.254, 9.731, 9.899, 10.141 | 9.11 % |
| unfused-first | 9002 | 6.966, 6.966, 6.966, 7.295, 7.320 | 5.07 % |
| unfused-first | 12002 | 9.254, 9.255, 9.446, 9.849, 9.979 | 7.67 % |
| unfused-first | 15002 | 11.560, 11.795, 11.828, 11.827, 11.825 | 2.27 % |

**The clocks** (`summary.md`, last table). In both runs every sample with a utilisation of 50 % or more is at P2 with the memory at 10,251 MHz.

| Run | Samples | Utilisation ≥ 50 % | SM median | SM 2,670 MHz | SM 2,685 MHz | SM low | Temperature | Power median (range) |
|---|---|---|---|---|---|---|---|---|
| fused-first | 4,500 | 4,397 | 2,670 MHz | 3,218 | 1,174 | 2,550 MHz (5) | 43-61 °C | 238.7 W (76.6-254.8) |
| unfused-first | 4,493 | 4,435 | 2,670 MHz | 2,909 | 1,523 | 2,595 MHz (3) | 41-65 °C | 238.5 W (138.6-254.1) |

The CSVs' sclk/mclk columns are -1 on this GPU: they are the AMD clocks. A fused repetition lasts 0.6 to 12 ms and nvidia-smi repeats a value over several 100 ms samples, so no clock is joined to a repetition.

## Files

| Path | Contents |
|---|---|
| `window/` | The whole window output folder, as the window wrote it |
| `analysis/` | summary and order comparison, made after the window from `window/` |
| `code-check/` | The build logs, the binary's sha256, the guard check and `check/` (the SASS dumps are left out, see above) |
| `scripts-used/` | window.sh, its manifest, run_check.py, build_check.sh, ffma_table.py, order_compare.py and summarize.py |
| `mock-test/` | The two mock rounds of the window script and their runner |
| `manifest.sha256` | The sha256 of every file of this record |

The window also appended its start and end lines to `results/rtx4090/e0-run.log` in the reference checkout. That file stays uncommitted, as always; the same lines are in `window/window-console.txt`.
