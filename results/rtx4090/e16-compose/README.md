# E16-COMPOSE: E16's epilogue and fp8 work composed from cuDNN, CUTLASS and PyTorch, against FKL's fused variants (RTX 4090)

**What.** E16 times two fused variants of FKL's FlashAttention:
- `mma_epilogue_fused`: the epilogue o * a + b;
- `mma_fp8kv_fused`: the fp8 e4m3 K, V dequantisation as a prologue.

This record times the same work composed from other libraries, at E16's 20 configurations:
- D in {64, 128};
- S in {512, 1024, 2048, 4096, 8192}, with BH = max(4, 262144/S);
- causal 0/1.

The compositions:
- **cuDNN 9.29.0** through cudnn-frontend 1.35.1 (`attention-libraries/e16_cudnn.cu`): `cudnn_sdpa`, `cudnn_epilogue`, `cudnn_fp8dequant`.
- **CUTLASS** example 41 (`attention-libraries/e16_cutlass.cu`): `cutlass_fmha`, `cutlass_epilogue`, `cutlass_fp8dequant`.
- **PyTorch and flash-attn 2.8.3** (`pytorch-attention/e16_baselines.py --backends ...`): `epilogue_flashattn`, `fp8dequant_flash`,
  `fp8dequant_compiled_flash`, `fp8dequant_flashattn`, `fp8dequant_compiled_flashattn`. The existing `epilogue_flash` row of E16's
  baselines belongs to the same kind.

The program PR is #119, merged as `d4e5f624edbf3a1caa9ffd3a59002dbe54d67e16`; its FKL pin is `ad1dbbb481e5964d91ae60105d815eaeec0a3db3`.
Every number of the two windows comes from that merge commit's build (`binaries.sha256`, `manifest.sha256`).

**Decision.** E16-COMPOSE was Oscar's order of 2026-12-21, relayed by the coordinator. Its rules: program PR, coordinator check, merge,
official window from main, record PR. Tables 1 and 2 below are required in the record.

**Two windows, combined (the coordinator's decision, 2026-12-21).** Each kind of number comes from one window:

| | window | what it gives |
|---|---|---|
| `window/` | `e16-compose-official`, `window.sh` sha256 4e7b240d…, 2026-12-21 17:50:31-18:32:59 (+01:00), exit 1 | the 15 timed runs (3 rounds of the 5 programs): whole-call times, old/new, the clock of every timed row |
| `window2/` | `e16-compose-official-2`, `window2.sh` sha256 94a1d09f…, 2026-12-21 18:44:56-19:02:06, ended normally | the 5 nsys runs and the ncu run: kernel-only times, kernels per call, table 2, the kernel-only columns of table 1, ncu, the clock of every nsys row |

- Both windows ran the same binaries and manifest (`0ef2ba01…`). Each has its own console (`window-console.txt`), its own clock log
  (`gpu_clocks.csv`, nvidia-smi every 100 ms) and its own TMPDIR.
- **Why there are two:** window 1 stopped after its first nsys run, as described below. Its `nsys/e16-attention` trace is kept but not used
  (archive, `left-out.txt`).

**State.** The analysis was done afterwards, on the CPU only (`scripts-used/after.sh`; rerunning it into a new folder reproduced the 26 result files compared, byte for byte).
No cause is named for any change.

## Window 1's stop and its cause

- **The 15 timed runs:** all exited 0, with the expected rows and probes, no INCOMPLETE, no nan, and 0 PID-monitor lines.
- **The first nsys run** (`nsys/e16-attention`, 18:30:54-18:32:55) exited 0 with 152 of 152 rows, but its PID monitor wrote 57 lines. The
  script stopped the window: "STOPPED after nsys/e16-attention (another job appeared during it)".
- **What the 57 lines show** (`window/nsys/e16-attention/monitor.txt`, `run-pids.txt`): all 57 name one process, PID 420194 with parent
  2837. It was `nsys --start-agent --session-name profile-420158`, the agent that this run's own nsys (PID 420158, in `run-pids.txt`)
  started. The agent runs outside the run's process tree; its parent is the user's systemd.
- **The cause** was an error in `window.sh`. The rule of E20's window script (fkl-benchmarks #90) counts as the run's own an nsys agent
  whose session name holds the PID of the run's nsys. That rule was not copied into `window.sh`, and the mock nsys started no agent, so the
  mock tests did not show it.
- **The coordinator's decision:** the 15 timed runs are valid (monitor lines 0), and the nsys trace of window 1 is not used.

**The fix** is `window2.sh`:
- **Its changes from `window.sh`:** the name, the folders `window2/` and `window2-tmp`, no timed rounds, and `own_pids` copied verbatim
  from #90's script (the same function as in `results/rtx4090/e20-reductions/window-script.sh`), with AGENT_DIR = cuda-13.4.3's
  `nsight-systems-2026.3.2/target-linux-x64`.
- **The mock nsys** now starts a detached agent (`setsid -f`, `--session-name profile-<its PID>`). Like the real one, the agent is
  reparented to the user's systemd.
- **The mock suite of window 2** (`mock/out/w2r1-summary.txt`): 71 of 71 passed, 18:36:54-18:44:25. It includes:
  - window 1's unchanged `window.sh` against this stub, which stops after `nsys/e16-attention` as the real window did;
  - each of the 5 nsys runs recording "nsys agent of <its nsys PID>";
  - an agent with a foreign session id stopping the window, at the FKL, cuDNN (env -i) and Python nsys runs.
- **Window 2's nsys runs:** each recorded its own agent in `run-pids.txt`, with 0 monitor lines.
- **The mock suite of window 1** (`mock/out/r1-summary.txt`, 65 of 65, 17:46:11-17:49:26) ran with `official.r1.def`,
  `stub_common.r1.py` and `bin/nsys.r1`, and with `verify_order.py` before its `profiles-only` option was added (only that option was added).

## Result

**The runs:**
- **window 1:** every timed run exited 0 with its rows; the run times are in `window/window-console.txt`.

  | program | rows, timed | run times |
  |---|---|---|
  | FKL `e16_attention_cu` | 152, 152 | 115, 114, 115 s |
  | `e16_cudnn_cu` | 60, 60 | 66 s each |
  | `e16_cutlass_cu` | 60, 60 | 58 s each |
  | Python, existing rows | 180, 176 (7 probes ok) | 207, 205, 205 s |
  | Python, E16-COMPOSE rows | 100, 100 (1 probe ok) | 74, 71, 72 s |

- **window 2:** every run exited 0 with 0 monitor lines.
  - nsys: FKL 152/152 in 120 s; cuDNN 60/60 in 71 s; CUTLASS 60/60 in 61 s; Python 180 rows, 176 timed, in 219 s; COMPOSE 100/100 in 81 s.
  - ncu: 61 s.
- The Python stderr holds the torch profiler's lines: 31,504 B (existing rows) and 17,900 B (COMPOSE rows) in window 1, and 31,986 and
  18,382 B under nsys.

### Table 1: each composition against FKL's fused variant of the same kind

Composition / FKL fused; above 1 means FKL's fused variant is faster.
- **Whole-call:** the median over the three timed runs of each run's `time_ms_median` (window 1).
- **Kernel-only:** the median over the calls of E16's timed blocks of the call's summed kernel durations, from window 2's nsys runs. Every
  row passed the count check: 280 of 280, with calls = blocks × calls_per_block.

Per configuration: `analysis/tables/table1_ratios.csv`, and the four tables of `analysis/readme-numbers.md`. Ranges over the 20
configurations ("< 1" = configurations where the composition is faster):

| kind | composition | / FKL fused, whole call | / FKL fused, kernel only | / FKL separate, whole call | / FKL separate, kernel only |
|---|---|---|---|---|---|
| epilogue | `cudnn_epilogue` | 1.026-1.534 (< 1: 0) | 1.023-1.544 (0) | 0.995-1.221 | 0.992-1.208 |
| epilogue | `cutlass_epilogue` | 1.278-1.575 (0) | 1.293-1.574 (0) | 1.073-1.371 | 1.058-1.367 |
| epilogue | `epilogue_flash` | 1.018-1.417 (0) | 1.014-1.432 (0) | 0.979-1.128 | 0.974-1.120 |
| epilogue | `epilogue_flashattn` | 1.012-1.465 (0) | 1.006-1.473 (0) | 0.963-1.167 | 0.958-1.153 |
| epilogue | FKL `mma_epilogue_separate` | 1.013-1.388 (0) | 1.014-1.397 (0) | | |
| fp8 | `cudnn_fp8dequant` | 0.818-1.486 (11) | 0.818-1.497 (10) | 0.969-1.161 | 0.947-1.161 |
| fp8 | `cutlass_fp8dequant` | 1.081-1.447 (0) | 1.084-1.445 (0) | 0.965-1.357 | 0.947-1.367 |
| fp8 | `fp8dequant_flash` | 0.848-2.145 (7) | 0.847-2.153 (6) | 1.042-1.533 | 1.039-1.519 |
| fp8 | `fp8dequant_compiled_flash` | 0.809-1.298 (14) | 0.806-1.291 (14) | 0.879-1.028 | 0.864-1.024 |
| fp8 | `fp8dequant_flashattn` | 0.842-2.119 (7) | 0.842-2.149 (6) | 1.035-1.515 | 1.033-1.516 |
| fp8 | `fp8dequant_compiled_flashattn` | 0.803-1.297 (14) | 0.801-1.289 (15) | 0.891-1.051 | 0.869-1.037 |
| fp8 | FKL `mma_fp8kv_unfused` | 0.814-1.399 (13) | 0.815-1.417 (13) | | |

- **Epilogue:** FKL's fused epilogue is faster than every composition in all 20 configurations, in both measures.
- **fp8:**
  - The configurations where a composition is faster all have S ≥ 1024, and there are more of them at larger S (per configuration
    below), whole call:
    - the compiled PyTorch rows from S = 1024 (non-causal) or 2048 (causal);
    - the eager PyTorch rows only at S ≥ 2048;
    - `cudnn_fp8dequant` from S = 1024 (D=128 non-causal), 2048 (D=64 non-causal, D=128 causal) or 8192 (D=64 causal).
  - FKL's own separate form is faster than its fused form in 13 of 20 configurations, as in the earlier E16 records.
  - `cutlass_fp8dequant` is slower than FKL's fused variant in all 20.
- **Table 1 compares each program at its own clock** (see "The SM clock per row" below). The CUTLASS program's rows ran at a median of
  2,445-2,452 MHz, while FKL's ran at 2,625-2,655 MHz, 7.1-8.6 % higher. So the CUTLASS ratios include CUTLASS's lower clock. The closest fp8
  points are within or near that clock difference: `cutlass_fp8dequant` at 1.081 (whole call, D=64 causal S=4096) and 1.084 (kernel only,
  D=64 non-causal S=8192), with the next ones at 1.09-1.10.

**Whole-call, per configuration** (`analysis/readme-numbers.md` also has the kernel-only tables):

| D | causal | S | FKL epi. fused | cudnn_epilogue | cutlass_epilogue | epilogue_flash | epilogue_flashattn | FKL fp8 fused | cudnn_fp8dequant | cutlass_fp8dequant | fp8dequant_flash | fp8dequant_compiled_flash | fp8dequant_flashattn | fp8dequant_compiled_flashattn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 0 | 512 | 0.2498 ms | 1.172 | 1.322 | 1.181 | 1.212 | 0.3127 ms | 1.171 | 1.214 | 1.458 | 1.037 | 1.491 | 1.064 |
| 64 | 0 | 1024 | 0.4576 ms | 1.112 | 1.331 | 1.118 | 1.133 | 0.5663 ms | 1.029 | 1.166 | 1.188 | 0.937 | 1.211 | 0.962 |
| 64 | 0 | 2048 | 0.8666 ms | 1.092 | 1.359 | 1.099 | 1.117 | 1.074 ms | 0.951 | 1.128 | 1.034 | 0.895 | 1.041 | 0.915 |
| 64 | 0 | 4096 | 1.694 ms | 1.077 | 1.375 | 1.071 | 1.088 | 2.092 ms | 0.907 | 1.137 | 0.938 | 0.870 | 0.960 | 0.892 |
| 64 | 0 | 8192 | 3.348 ms | 1.071 | 1.342 | 1.059 | 1.080 | 4.13 ms | 0.886 | 1.099 | 0.896 | 0.858 | 0.912 | 0.883 |
| 64 | 1 | 512 | 0.1661 ms | 1.534 | 1.347 | 1.417 | 1.465 | 0.2199 ms | 1.486 | 1.241 | 1.791 | 1.226 | 1.796 | 1.274 |
| 64 | 1 | 1024 | 0.2901 ms | 1.322 | 1.285 | 1.187 | 1.204 | 0.3628 ms | 1.254 | 1.152 | 1.395 | 1.029 | 1.384 | 1.048 |
| 64 | 1 | 2048 | 0.5205 ms | 1.245 | 1.278 | 1.121 | 1.131 | 0.6506 ms | 1.104 | 1.092 | 1.137 | 0.943 | 1.138 | 0.950 |
| 64 | 1 | 4096 | 0.9721 ms | 1.212 | 1.295 | 1.100 | 1.099 | 1.213 ms | 1.029 | 1.081 | 1.008 | 0.904 | 1.005 | 0.905 |
| 64 | 1 | 8192 | 1.889 ms | 1.186 | 1.317 | 1.078 | 1.076 | 2.31 ms | 0.999 | 1.093 | 0.948 | 0.893 | 0.944 | 0.891 |
| 128 | 0 | 512 | 0.5033 ms | 1.235 | 1.492 | 1.208 | 1.186 | 0.6544 ms | 1.089 | 1.273 | 1.568 | 1.012 | 1.546 | 1.003 |
| 128 | 0 | 1024 | 0.9337 ms | 1.124 | 1.439 | 1.107 | 1.089 | 1.201 ms | 0.951 | 1.203 | 1.206 | 0.903 | 1.197 | 0.897 |
| 128 | 0 | 2048 | 1.818 ms | 1.054 | 1.415 | 1.036 | 1.029 | 2.305 ms | 0.872 | 1.157 | 0.999 | 0.844 | 0.990 | 0.838 |
| 128 | 0 | 4096 | 3.549 ms | 1.029 | 1.405 | 1.018 | 1.012 | 4.492 ms | 0.832 | 1.117 | 0.897 | 0.818 | 0.890 | 0.812 |
| 128 | 0 | 8192 | 6.925 ms | 1.026 | 1.395 | 1.021 | 1.015 | 8.823 ms | 0.818 | 1.105 | 0.848 | 0.809 | 0.842 | 0.803 |
| 128 | 1 | 512 | 0.3244 ms | 1.440 | 1.575 | 1.407 | 1.409 | 0.4099 ms | 1.364 | 1.447 | 2.145 | 1.298 | 2.119 | 1.297 |
| 128 | 1 | 1024 | 0.546 ms | 1.277 | 1.492 | 1.209 | 1.186 | 0.698 ms | 1.130 | 1.279 | 1.537 | 1.009 | 1.524 | 1.002 |
| 128 | 1 | 2048 | 0.999 ms | 1.165 | 1.435 | 1.118 | 1.105 | 1.261 ms | 0.996 | 1.199 | 1.208 | 0.925 | 1.200 | 0.916 |
| 128 | 1 | 4096 | 1.911 ms | 1.098 | 1.410 | 1.073 | 1.048 | 2.367 ms | 0.925 | 1.174 | 1.030 | 0.878 | 1.020 | 0.867 |
| 128 | 1 | 8192 | 3.669 ms | 1.081 | 1.392 | 1.043 | 1.039 | 4.555 ms | 0.891 | 1.147 | 0.933 | 0.858 | 0.930 | 0.848 |

### Table 2: the separate step in the composed calls

`analysis/tables/table2_steps.csv` gives, per configuration and separate form:
- the step kernels' time per call, the attention kernels' time in the same calls, and the call's kernel-only time (all window 2 nsys);
- the step's share of the kernel-only call and of the whole call (window 1).

The step kernels are found by name (`e16_compose_tables.py`, STEPS). Ranges over the 20 configurations (per configuration:
`analysis/readme-numbers.md`):

| row | step kernels per call | step time per call, us | share of the kernel-only call | share of the whole call |
|---|---|---|---|---|
| FKL `mma_epilogue_separate` | 1 (`affineBf16`) | 44.9-133.1 | 0.013-0.293 | 0.013-0.295 |
| `cudnn_epilogue` | 1 (`graph_<random>`, cuDNN's TensorIR kernel) | 35.0-124.3 | 0.010-0.264 | 0.010-0.265 |
| `cutlass_epilogue` | 1 (`affineBf16x8`) | 32.6-104.4 | 0.007-0.203 | 0.007-0.203 |
| `epilogue_flash` | 1 (`addcmul`) | 53.6-134.1 | 0.015-0.294 | 0.015-0.294 |
| `epilogue_flashattn` | 1 (`addcmul`) | 58.2-133.3 | 0.016-0.292 | 0.016-0.291 |
| FKL `mma_fp8kv_unfused` | 1 (`dequantKV`) | 126.1-263.4 | 0.036-0.447 | 0.036-0.453 |
| `cudnn_fp8dequant` | 1 (`cudnn_generated_pointwise_...`) | 108.0-215.7 | 0.030-0.386 | 0.030-0.385 |
| `cutlass_fp8dequant` | 1 (`dequantKVe4m3x16`) | 83.5-197.9 | 0.019-0.332 | 0.019-0.332 |
| `fp8dequant_flash` | 4 (copies and multiplies) | 213.3-561.1 | 0.059-0.636 | 0.059-0.638 |
| `fp8dequant_compiled_flash` | 2 (`triton_poi_fused...`) | 85.3-191.2 | 0.024-0.360 | 0.025-0.358 |
| `fp8dequant_flashattn` | 4 (copies and multiplies) | 214.1-560.4 | 0.059-0.636 | 0.059-0.645 |
| `fp8dequant_compiled_flashattn` | 2 (`triton_poi_fused...`) | 87.2-191.1 | 0.025-0.360 | 0.024-0.358 |

**Kernels per call** (`analysis/readme-numbers.md`): the nsys count (step + attention kernels) equals the programs' own kernels column of
the timed runs in every configuration. The C++ programs count with CUPTI, the Python script with the PyTorch profiler.
- 2 kernels per call: every epilogue composition, `mma_epilogue_separate`, `mma_fp8kv_unfused`, `cudnn_fp8dequant` and `cutlass_fp8dequant`;
- 5: `fp8dequant_flash*`;
- 3: `fp8dequant_compiled_flash*`;
- 1: FKL's fused rows.

In every call of every row with a separate step, the attention part was one kernel, so no FKL separate row used the split-KV path;
FKL's fused rows ran 1 kernel per call.

**The error columns** (`max_abs_err` against E16's fp32 reference, the programs' own check, first and last head; equal in the three timed
runs in every configuration):
- **Epilogue:** every separate form (FKL's and all four compositions) has a max error of 0.00317-0.0134, larger than FKL's fused
  epilogue in all 20 configurations; the fused epilogue's is 0.00207-0.00892. The separate forms round to bf16 twice, the fused one once,
  as the programs' notes say.
- **fp8:** `cudnn_fp8dequant`, `cutlass_fp8dequant` and FKL's unfused row equal FKL's fused row's error in 19 of 20 configurations. In
  the 20th, D=64 S=4096 non-causal, all three are 0.00126964 against 0.00130317 for the fused row, so the separate forms are slightly
  lower there. The four PyTorch fp8 rows are above the fused row in 9 of 20.

### Nsight Compute: cuDNN's TensorIR kernel (window 2, `analysis/ncu-tensorir.csv` and `.txt`)

- **The run:** `e16_cudnn_cu` with E16_PROFILE=1 (one call per row, rows not timed) and E16_ROTATE=0, under `env -i`. The ncu options
  were `--set full --kernel-name regex:^graph_ --cache-control all --clock-control base`.
- **What was profiled:** 20 kernels, 45 passes each. The full raw metrics are in `analysis/ncu-raw-base.csv`; the report is in the
  archive, not in the repository.
- **Which graph they belong to:** all 20 are the affine graph o * a + b of `cudnn_epilogue`, one per configuration.
  - The nsys run of the same binary (window 2) shows `graph_*` kernels only inside `cudnn_epilogue`'s timed calls: none in `cudnn_sdpa`'s,
    which run only `cudnn_generated_fort_native_sdpa_*`, and none in `cudnn_fp8dequant`'s.
  - The K+V dequantisation graph of `cudnn_fp8dequant` runs as `cudnn_generated_pointwise_pointwise_cutlass_sm80_knob_*` kernels. The
    plan named only cuDNN's TensorIR `graph_<random>` kernel, so the dequant graph's kernel was not profiled, and that was not planned.
- **How kernels are mapped to configurations:** by the run's order, not by the grid.
  - The run's CSV lists its 60 rows in the order they ran, and the ncu IDs number the profiled kernels in the order they ran.
  - The i-th profiled kernel belongs to the i-th `cudnn_epilogue` row (20 kernels, 20 rows).
  - The grid is then a check: 8,192 blocks in the 10 D=64 rows and 16,384 in the 10 D=128 rows.
  - The `graph_<random>` names are not the same in the ncu run and the nsys run, so names cannot carry the mapping.
- **The launch:**
  - every kernel has block 128 × 1 × 1 and 24 registers per thread, with 100 % theoretical occupancy;
  - achieved occupancy 73.23-85.54 %, memory throughput 89.33-93.67 % of peak;
  - durations at base clock with the caches flushed: 40.90-46.34 µs at D=64 and 105.86-113.92 µs at D=128;
  - DRAM read 32.00-33.12 MiB at D=64 and 64.01-67.13 MiB at D=128; DRAM write 2.20-7.98 MiB at D=64 and 28.25-29.54 MiB at D=128;
  - SM clock 2.159-2.213 GHz.
  
  The CUDA-graph node of this kernel reports a block of 1 × 1 × 1; the launch is 128 threads.

### The existing rows against the printed record (old/new)

**old** is side B of `../e16-retime-ad1dbbb/` (main c255433, FKL ad1dbbb, the pin main still has). **new** is window 1 (`analysis/oldnew-report.md`;
every row in `analysis/oldnew-numbers.csv`). Its e16-summary was made by the repository's `scripts/e16_join_clock.py` and `scripts/e16_summary.py`
(`analysis/e16-summary/`), unchanged since f27c6051.

| | new against old | exceed the larger spread | apart | flags (above 3 %; every E16 row is GPU-bound) |
|---|---|---|---|---|
| FKL program, 152 rows | -0.98 % to +1.95 % | 22 | 32 | none |
| existing Python rows, 176 timed rows | -1.16 % to +2.68 % | 51 | 85 | none |

- **Spreads and clocks:** per row in `analysis/oldnew-report.md`. No cause is named. The 4 `math` rows at S = 8,192 are untimed on both
  sides, as before.
- **The paper's fraction FKL `mma_raw` / best library** (`e16_summary_core.csv`):
  - It moves by at most 0.0192, at D=64 causal S=512 (0.9954 → 0.9762).
  - Points above the best library: 6 of 20 old, 7 of 20 new.
  - The point that changes side of 1.0 is D=128 causal S=8192: 0.9977 → 1.0030, with new runs spanning 0.9945-1.0168.
  - The ratios separate / fused (`e16_q2_compact.csv`) are in the report.
- **Checks, new against old:**
  - The FKL error columns are equal in 456 of 456 rows. The Python error columns are equal in 533 of 540; every row that differs is a
    triton row, as in the earlier E16 records.
  - The FKL columns schedule, block_q, block_kv, num_warps, split_kv and kernels are equal in 456 of 456 rows.
  - The position of every variant in every round is the same for both programs: the new rows' second invocation left the existing
    rows' order unchanged.

### The SM clock per row (`analysis/row-clock-*.txt` and `.csv`)

**The rule:** the common flag rule, set by the coordinator as in E21. A row is flagged when its reading at start, or the minimum reading over
its timed span, is more than 5 % below the median of all the window's timed-span readings:
- the reading at start is the last reading at or before `t_start_ms`;
- the timed span is [`t_start_ms`, `t_end_ms`], taken from each row's own CSV;
- each window gets its own median. Window 2's nsys rows are judged against window 2's median.

| window | median of the timed-span readings | line | flagged rows |
|---|---|---|---|
| window 1, 15 timed runs | 2,655 MHz (5,064 readings) | 2,522.2 MHz | 301 of 1,644 |
| window 2, 5 nsys runs | 2,655 MHz (1,689 readings) | 2,522.2 MHz | 103 of 548 |
| for comparison: the window of `../e16-retime-ad1dbbb/` (sides A and B) | 2,655 MHz (6,052 readings) | 2,522.2 MHz | 216 of 1,968 |

Per program (window 1, three runs; window 2, the nsys run):

| program | flagged, window 1 | flagged, window 2 | median of the rows' span medians, MHz | power, median of the rows' medians, W |
|---|---|---|---|---|
| FKL | 64 of 456 | 20 of 152 | 2,625-2,655 | 435.8-437.2 |
| cuDNN | 0 of 180 | 0 of 60 | 2,670 | 339.5-359.9 |
| CUTLASS | 166 of 180 | 59 of 60 | 2,445-2,452 | 433.9-442.8 |
| Python, existing rows | 71 of 528 | 24 of 176 | 2,655 | 420.4-428.3 |
| Python, E16-COMPOSE rows | 0 of 300 | 0 of 100 | 2,655 | 435.6-439.9 |

- **The flagged readings:** window 1's span readings range 2,235-2,685 MHz and window 2's 2,250-2,685 MHz. The temperature peaked at
  70-75 °C.
- **The old record, by the same rule:** FKL 107 of 912 rows (11.7 %) and Python 109 of 1,056 (10.3 %). Here, window 1: FKL 64 of 456
  (14.0 %) and Python 71 of 528 (13.4 %).
- **One idle reading:** one row of window 1 has an idle reading at its start: FKL run 2, D=64 S=512 non-causal `mma_int8kv_unfused`,
  210 MHz at start, 2,685 MHz over its span.
- **CUTLASS:** almost all its rows are flagged, in both windows. Its rows ran at a median of 2,445-2,452 MHz.
  - The board's power limit is 450 W (`window/gpu-info.csv`).
  - The rows of FKL, CUTLASS and the Python E16-COMPOSE rows ran at about the same median power, 434-443 W. cuDNN's lighter rows
    (340-360 W) ran at 2,670 MHz.
  - So CUTLASS's lower clock is consistent with the power limit: its kernels draw that power at a lower clock. It is CUTLASS's steady clock
    on this GPU, not an interval in which the clock had not yet risen, and a re-run would reproduce it.
  - This is an inference: no throttle reasons were logged.
- **The coordinator's decision (2026-12-21):** the flags are accepted as they are, with no re-run.
  - FKL and Python are flagged at about the rate of the printed record under the same rule (14.0 % and 13.4 %, against 11.7 % and
    10.3 %), and no old/new row exceeds 3 %.
  - CUTLASS's flags reflect its steady clock under the power limit, as above.
  - Table 1 compares each program at its own clock; see the note under Table 1.

## The build and the checks (`official-build/`)

- **The build:** `official-build/build_official.sh`, CPU only, from a fresh worktree of d4e5f624 (FKL ad1dbbb, clean). Attempt 3 passed every check
  (17:34:35-17:36:18). The build took 96.2 s wall, with a largest resident set of 3,925,264 KiB, and gave 2 warnings (#2810-D).
- **The earlier attempts:** attempt 1 stopped at the cache check: FKLB_VFMAX_POINTS is an option that VF-MAX added after build-B. Attempt 2
  stopped at my own check: it read the SASS tool's wrong line. Their logs are kept as `*.attempt1.*` and `*.attempt2.*`.
- **The configuration** is ATTN-OFFICIAL build-B's FKLB options, plus the five attention-libraries lines (FKLB_BUILD_ATTENTION_LIBRARIES
  and the four paths) and FKLB_VFMAX_POINTS at its default (`official-build/cache-diff.txt`).
- **The checks:**
  - All three binaries carry d4e5f624, and `e16_attention_cu` also carries FKL ad1dbbb.
  - The SASS of `e16_attention_cu` is identical to the printed build 089338f3: 43 of 43 kernels, with 9 renamed pairs
    (`official-build/check/sass-printed-vs-new.txt`). Its res-usage differs in 0 lines (masked).
  - The SASS of `e16_cudnn_cu` (3 functions) and of `e16_cutlass_cu` (8 functions) equals the program PR's dev build after masking the
    source path and its anonymous-namespace id.
- **The libraries:**
  - `e16_attention_cu` uses cuda-13.4.3's libcudart.
  - `e16_cudnn_cu` uses the cuDNN 9.29.0 and libnvrtc.so.13 of `venv-xlib-jax`, with a static cudart. cuDNN compiles its run-time
    kernels with the NVRTC built into libcudnn_graph.so.9 (probe below).
  - `e16_cutlass_cu` uses cuda-13.4.3's libcudart.
  - The two library programs ran under `env -i`.
  - Each cuDNN run's `e16_cudnn_libraries.txt` lists the loaded cuDNN, NVRTC and cuBLAS files with their SHA-256. The window's guard
    checked them against `scratch/e16-compose/dev/cudnn929-libraries.sha256`.
- **The guards:** `guard-only.txt` holds each window script's GUARD_ONLY line:
  - 17:49:40 for `window.sh`, load 1.29 0.89 0.63;
  - 18:44:40 for `window2.sh`, load 0.56 0.70 0.74.
  
  Both checked the 5 files of the manifest, the commits of the binaries, the cuDNN/NVRTC files and the Python environment (Python 3.12.13,
  torch 2.14.1+cu130, triton 3.8.0, flash-attn 2.8.3.post2), and found nothing else running.
- **The environment:** driver 610.43.02, Linux 7.0.0-48-generic, nvcc 13.4.92 (`window*/environment-*.txt`, `gpu-info.csv`).

## The probe (`probe/`)

Before #119, probes asked cuDNN 9.29, cuDNN 9.24 and CUTLASS whether they can fuse the epilogue or the fp8 prologue into their attention on
sm_89. The answer, summarised in the comment of `attention-libraries/e16_cudnn.cu`, was no, so the programs use each library's separate
operations. `probe/README.md` describes the six slots (2026-12-21, 15:44-17:17) and the record rules applied to them:
- the NVRTC options only by length and SHA-256;
- of the NVRTC logs, only the error lines and the "errors detected" lines;
- no generated source;
- frontend and backend logs only after a grep showed no source text in them.

The NVRTC-shim logs and the sources the shim saved stay in scratch, local only.

## Files

- `window/`, `window2/`: each window's console, script (`window-script.sh`), clock log, load log, environment and GPU info, and every
  run's folder: CSV, stdout, stderr, monitor, run PIDs, exit code, load, GPU state at the end, `e16_cudnn_libraries.txt` and, in window
  2, the nsys export logs.
- `analysis/`:
  - `tables/` (tables 1 and 2, `notes.txt`) and `tables-run.log`;
  - `readme-numbers.md`, the per-configuration tables;
  - `e16-summary/` and `oldnew-report.md`, `oldnew-numbers.csv`, `oldnew-run.log`;
  - `row-clock-*`;
  - `ncu-tensorir.*` and `ncu-raw-base.csv`.
- `official-build/`: the build script, configuration, cache diff, logs of all three attempts, binaries' SHA-256, and the SASS and
  res-usage checks. It is `scratch/e16-compose/official/`'s files; the folder is not named build*, because the repository's `.gitignore`
  ignores those.
- `mock/`: the stubs, the two test runners and both rounds' summaries.
- `probe/`: see `probe/README.md`.
- `scripts-used/`:
  - `after.sh`, the analysis;
  - `assemble.sh`, which built this folder from scratch (the two READMEs, `guard-only.txt` and `analysis/readme-numbers.md` were
    added after it);
  - `e16_compose_tables.py`, `e16_compose_oldnew.py`, `e16_compose_clock.py`, `e16_compose_ncu.py`, `probe_shim_extract.py`;
  - `e16_compose_readme_numbers.py`, run on this folder as `e16_compose_readme_numbers.py <this folder> --out analysis/readme-numbers.md`.
- `manifest.sha256` (the window's 5 files), `binaries.sha256`, `guard-only.txt`.
- **`left-out.txt`:** every file of `scratch/e16-compose` that is not here, 199 in all, with its SHA-256, size, place and reason.
  - **In the archive** (`/home/oscar/tfkl-bench/archive/e16-compose-official/`, 125.8 MiB): the 6 nsys reports (window 1's unused one
    included), the ncu report, and probe D1's 15.5 MiB backend log.
  - **In scratch only:** the CUDA and cuDNN caches of the env -i runs and the probe runs; the SQLite exports; the SASS dumps; the probe
    binaries; the two NVRTC-shim logs and the 10 sources and headers the shim saved.
  - The ncu report and the caches hold code that cuDNN generated, which is why they are not in the repository.
