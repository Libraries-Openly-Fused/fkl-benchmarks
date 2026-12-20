# VF-MAX on the RX 9060: the official window at main fac18b4 (FKL ad1dbbb), 2026-12-20

**What.** The official measurement of `vf_max_speedup_hip` on the RX 9060 (gfx1200). It is the vertical-fusion maximum-speedup program for the GPU-size figure (Section VI-H), `fkl-self/vfmax/vf_max_speedup.h`, merged with #111 as main `fac18b4a7932ad17dc713f4f6b3de1de3069a0de`, with FKL `ad1dbbb481e5964d91ae60105d815eaeec0a3db3`. The RTX 4090 record of the same program is `../../rtx4090/vf-max-official-fac18b4/`.

**The data.** Two float buffers of 3840x2160x8, i.e. 66,355,200 values. Every input element is 30. The chain is Mul(v) and Add(v) in turn, with v = 0.54. These are the 2025 program's numbers.

**The points.** N = 2, 102, 502, 1002, 2002, 3002, 5002, 7002, 9002, 12002 and 15002 operations.

**The sides.** The HIP build has no OpenCV side:
- `fused`: one executeOperations call, with the 2025 nested StaticLoop of the pairs;
- `unfused`: N executeOperations calls of one operation each, ping-pong between the buffers.

**Decision.** The window ran on the coordinator's GO of 2026-12-20, which passes on Oscar's order verbatim: "yes, run the GPU-size experiment". The package had been prepared and checked before the order, and the coordinator acknowledged it as READY. This record does not say which order backs the paper.

**State.**
- The window ran from 2026-12-20 16:46:13 to 17:12:31 (+01:00), per `window/window-console.txt`. launch.sh and window.sh exited 0.
- The analysis below was made afterwards, on the CPU only.
- No cause is claimed for any number.

## The build and the code checks (`code-check/`)

**The build.**
- Made by `scripts-used/prepare-vfmax.sh` from a clean detached worktree at fac18b4. `source-state.txt` shows 0 dirty lines and FKL ad1dbbb with dirty=0.
- Toolchain: ROCm 10.1.0, AMD clang 24.0.0git (d6f6cb69), Release, gfx1200, with the default 11 points.
- Build options: `build-options.txt`. Logs: `configure.log`, `build.log`, `submodules.log`. Package description: `package.txt`.
- The binary's sha256 is `26c864957c864b37f040a5bc4e44d9fceb3ba5c178dafc622e4fbbc2fbc21425` (`binary.sha256`). `package-manifest.sha256` is the window's manifest: the binary and window.sh.

**Device code** (`fma-table.csv`, from `scripts-used/fma_table.sh`):
- Each fused kernel has exactly N/2 `v_fma_f32` / `v_fmac_f32` at all 11 points.
- Every fused kernel uses 5 VGPRs and 13 to 15 SGPRs.
- Before the window, the device code was compared with the build of #111's head d046f2c: 12 of 12 bundles are the same (ISA and registers). That comparison was reported to the coordinator; its files stay in the scratch folder.

**The guards.** A GUARD_ONLY run of the real launch.sh passed at 15:31:49 (+01:00), before the order (`guard-only.txt`).

## The window (`window/`)

**The scripts.**
- `scripts-used/launch.sh` (sha256 5a3abf76…) calls `scripts-used/window.sh` (sha256 41c874e7…) with the binary's sha256, the two commits and IDLE_MAX=600.
- `window/window.sh` is the copy the window made of itself.

**The protocol.** There are two runs of the whole program. Each sets VFMAX_TIME=1 and VFMAX_REPS=5, and each side has 1 warm-up and 5 timed repetitions:

| run | setting | order per point |
|---|---|---|
| run1 | VFMAX_UNFUSED_FIRST=0 | fused, unfused |
| run2 | VFMAX_UNFUSED_FIRST=1 | unfused, fused |

**The guards during the window:**
- Each run waits until the machine is idle: no Runner.Worker, and load below 0.8.
- A hwmon sampler (`gpu_clocks.csv`) records the graphics and memory clocks, power and temperatures, plus any Runner.Worker or other GPU process (amdkfd).
- `environment-before.txt` / `environment-after.txt` list the processes and the GPU state.
- One edit in this copy: the command line of a browser process in those two lists is replaced by a note. The process line itself is kept.

**The runs:**

| run | start | exit | code | duration | idle wait before it |
|---|---|---|---|---|---|
| run1 | 16:46:13 | 16:58:45 | 0 | 751 s | 0 s (load 0.00) |
| run2 | 17:00:00 | 17:12:31 | 0 | 751 s | 75 s (load 0.71 when idle) |

**The run checks** (window.sh, after each run), in both runs:
- 4 CSVs, 0 INCOMPLETE, 0 -nan, checks passed;
- 0 samples with a Runner.Worker or another GPU process;
- `stderr.txt` is 0 B.

**Correctness** (the checks CSV), in both runs:
- Every side is bitwise equal to its host reference at all 11 N:
  - fused against the host fmaf per pair;
  - unfused against the host rounded Mul then Add.
- Fused and unfused differ only at N = 2: all values, max 1.90735e-06, i.e. 1 ulp (16.7399998 against 16.7400017). They are equal at every N ≥ 102, where both reach 1.17391324.

**The mock tests** (`mock-test/`), before the order:
- the d046f2c window with a passing stub binary (`mock-ok-window-console.txt`);
- the same window with a failing stub binary, where the window stops after run1 (`mock-fail-window-console.txt`);
- the fac18b4 launch.sh with a stub binary (`mock-fac18b4-launch-out.txt`, exit 0).

## The numbers (`analysis/`)

**The files.** `summary.md` / `summary.csv` and `order-compare.csv` come from `scripts-used/summarize.py`, run on `window/`.
- The order change is unfused-first / fused-first - 1.
- FLAG means |change| > 3 %, the coordinator's flag.
- Nothing is averaged across the runs.

**The one-operation calls (unfused side).** gbps_median = calls x 8 B x 66,355,200 / median time.
- From N = 102 on: 273.73 to 273.91 GB/s, i.e. **95.05 % to 95.11 % of 288 GB/s**, in both runs.
- At N = 1002 (the point of the design check): 273.730 GB/s in run1 and 273.765 GB/s in run2 (95.05 % / 95.06 %).
- At N = 2: 267.5 and 272.3 GB/s.

**The speedup** (unfused median / fused median):
- **N = 2:** 1.99 and 2.00.
- **From N = 3002 to 15002:** it stays between 179.3 and 180.1 in both runs. Over these points the fused median grows linearly with N, from 32.4 ms to 161.9 ms, about 10.8 µs per operation. The unfused time is 1.94 ms per operation.
- **The largest median speedup:**

| run | largest median speedup [range] | N |
|---|---|---|
| run1 (fused first) | **179.849** [179.568-180.070] | 9002 |
| run2 (unfused first) | **180.083** [179.675-180.111] | 9002 |

**The two orders.** 6 of the 33 rows are flagged, at N = 102, 502 and 1002 (fused medians and speedups):

| N | fused run1 ms | fused run2 ms | fused change | speedup run1 | speedup run2 | speedup change |
|---|---|---|---|---|---|---|
| 102 | 2.785 | 1.994 | -28.43 % | 71.00 | 99.16 | +39.67 % |
| 502 | 8.050 (spread 25.6 %) | 5.683 | -29.40 % | 120.93 | 171.28 | +41.63 % |
| 1002 | 11.404 (spread 41.7 %) | 11.001 | -3.53 % | 170.40 | 176.62 | +3.65 % |

- **What the data show at those rows** (no cause is claimed):
  - In run1 the fused side is timed first at each point.
  - The graphics clock that the program read at the start of the fused side's timed repetitions was 952, 1176 and 2093 MHz at N = 102, 502 and 1002. In run2, after the unfused side, it was 3310 to 3439 MHz.
  - In run1 at N = 502 and 1002, the later fused repetitions are faster: 8.16, 8.15, 8.05, 6.40, 6.10 ms and 15.82, 11.94, 11.40, 11.27, 11.06 ms. Run2's are 5.64 to 5.71 ms and 10.97 to 11.13 ms.
  - This matches the clock ramp described in `../README.md` ("The graphics clock of the GPU decides the result of a short run"). The fused side has 1 warm-up repetition.
- **The other rows:**
  - The unfused medians change by at most 0.03 % from N = 102 on, and by 1.75 % at N = 2.
  - From N = 2002 on, every row changes by less than 1 %.
  - In run1 the fused spread is 7.4 % at N = 2002 and 3.7 % at N = 3002; its first repetition is the slowest at both points.

**The clocks of each run** (`window/gpu_clocks.csv`, sampled through each run):

| run | samples | sclk median (p5-p95) | mclk median (share of samples at 1124 MHz) | junction | power median (max) |
|---|---|---|---|---|---|
| run1 | 5,173 | 3,448 MHz (3,445-3,450) | 1,124 MHz (99.4 %) | 37-72 °C | 117 W (119) |
| run2 | 5,169 | 3,451 MHz (3,445-3,453) | 1,124 MHz (99.3 %) | 49-73 °C | 118 W (120) |

- **What the program read during the fused side, from N = 2002 on:** the memory clock fell to 875, 772 and 456 MHz (`summary.md`, per-N clock table).
- **The sampler's resolution:** it is about 7 Hz, so its median clocks are those of the long unfused sides. A fused side of 2 to 162 ms has few samples or none.

## Files

| path | contents |
|---|---|
| `window/` | the window output folder as the window wrote it (one browser command line removed, see above) |
| `analysis/` | `summary.md`, `summary.csv`, `order-compare.csv`, made from `window/` after the window |
| `code-check/` | the build logs and options, source state, package description, the guard check, the binary's sha256, the window manifest, the FMA table |
| `scripts-used/` | launch.sh, window.sh, prepare-vfmax.sh, summarize.py, fma_table.sh |
| `mock-test/` | the consoles of the mock windows |
| `manifest.sha256` | the sha256 of every file of this record |

The scratch copies (`tmp/windows/fac18b4`, the device-code dumps in `tmp/vfmax/dc-pkg`) stay on the machine.
