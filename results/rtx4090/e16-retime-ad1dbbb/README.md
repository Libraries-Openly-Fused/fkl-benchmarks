# E16 timed again at main after the merge of FKL #448, FKL ad1dbbb, against FKL 94fd215 (RTX 4090, ATTN-OFFICIAL)

**What.** E16 was timed again after FKL #448, the FlashAttention DPPs with their data operations as IOps. It covers
`fkl-self/attention/e16_attention.cu` and the PyTorch baselines `pytorch-attention/e16_baselines.py`.
- #448 was merged into LTS-C++17 as `ad1dbbb481e5964d91ae60105d815eaeec0a3db3` (Oscar, 2026-12-14). Its tree equals that of #448's head f4c91be.
- The pin move and the E16 port are fkl-benchmarks #107, merged as `c2554338d52d702ac9f3dbf63e377d0d024e8cfd`.

**"old"** is side B of RT-2, `../e16-retime-304492a/B/e16-summary/` (FKL 304492a). Its dated note of 2026-11-27 makes it the data behind
the paper's E16 numbers. The window runs two fresh builds of the FKL program (`manifest.sha256`):
- **A:** main 1eba1bd with FKL 94fd215, the pin before #107.
- **B:** main c255433 with FKL ad1dbbb, the pin after it.

The protocol is RT-2's. The window script is ATTN-PRETIME's `window.sh` with only the sides, the commits, the manifest and the folder changed.
ATTN-PRETIME (2026-12-07, scratch only, no record) ran the same protocol on #107's head before the merge.

**Decision:** the coordinator's tasks ATTN-PIN and ATTN-OFFICIAL of 2026-12-14. The window ran on the coordinator's GO of 2026-12-15.
- That GO says Oscar agreed to start without fkl-reduce's QUIET; fkl-reduce has not run on this machine since its reboot of 2026-12-14.
- The paper agent was told to hold its compiles.

This record does not say which side backs the paper; that is not decided here.

**State.** The window ran from 2026-12-15 19:59:13 to 20:40:40 (+01:00; 18:59:13Z to 19:40:40Z, `window/window-console.txt`). The analysis
below was done afterwards, on the CPU only. No cause is named for any change.

## Result

**The window** (`window/`):
- **Runs:** 12 of 12 exited 0, in RT-2's order.
  - The FKL runs took 114-115 s each, with 152 data rows a run (all timed), no INCOMPLETE, no nan and an empty stderr.
  - The Python runs took 205-210 s each, with 180 rows a run (176 timed), no INCOMPLETE and no nan.
  - Each Python stderr holds 30,800 B: 352 lines, the torch profiler's "profiler_start/stop" lines. ATTN-PRETIME's held the same lines
    in 31,504 B; with the time stamps and PIDs masked they are equal (the PIDs have 5 digits here and 6 there).
- **Guards:** the PID monitor wrote 0 lines in all 12 runs, and there is no STOPPED line. So no run is affected and none is redone.
  The idle wait waited 0 to 60 s before a run, and the 1-minute load at the start of a run was 0.16 to 0.49.
- **Clocks** (`gpu_clocks.csv`, `gpu_clocks.err` empty):
  - 18,229 of the 24,778 readings have a utilisation of 50 % or more, all at P2. Their SM clock was 2,655 MHz in 8,480 of them,
    2,670 MHz in 3,771 and 2,610 MHz in 849; the range is 2,280 to 2,685 MHz.
  - The temperature was 41 to 75 °C.
  - The median of the rows' SM clocks (`sm_mhz_median`) is 2,655 MHz for A's and B's FKL rows, and 2,640 MHz for old's.
- **The environment:**
  - Python 3.12.13, torch 2.14.1+cu130 (CUDA 13.0, cuDNN 92400), triton 3.8.0 and flash-attn 2.8.3.post2 (`code-check/guard-only.txt`,
    `window/environment-before.txt`).
  - Driver 610.43.02, max SM clock 3,105 MHz, power limit 450 W and PCIe x16 (`window/gpu-info.csv`), as in RT-2.
  - The kernel is Linux 7.0.0-48-generic; RT-2 and ATTN-PRETIME ran on 7.0.0-43-generic.

**The numbers** (`analysis/retime-report.md`, every row in `analysis/retime-numbers.csv`; the report of 2026-12-15 is `analysis/report.md`):
- **What they are:** every row is GPU-bound (RT-2's rule), so the flag is a change above 3 %.
- **How to read them:** "exceeds" means larger than the larger spread of the two sides, and "apart" means the two min-max ranges do not
  overlap.
- **Cause:** not shown for any change.

| | B against A | A against old | B against old |
|---|---|---|---|
| FKL program, 152 rows | -6.57 % to +3.62 %; 83 exceed, 87 apart; **10 flags** | -1.49 % to +0.50 %; 23 exceed, 30 apart; no flag | -6.40 % to +3.60 %; 84 exceed, 92 apart; **11 flags** |
| Python baselines, 176 timed rows | -0.56 % to +0.69 %; 5 exceed, 11 apart; no flag | -2.17 % to +0.65 %; 35 exceed, 50 apart; no flag | -2.27 % to +0.66 %; 29 exceed, 50 apart; no flag |

- **The flags against old (B against old):**
  - 10 are `mma_fp8kv_fused` rows, B faster by 3.04 % to 6.40 %:
    - D=64: S=2048, 4096 and 8192 non-causal; S=4096 and 8192 causal.
    - D=128: S=4096 and 8192 non-causal; S=2048, 4096 and 8192 causal.
  - 1 is `mma_int8kv_fused` at D=128 S=8192 non-causal, B slower by 3.60 % (9.0572 → 9.3829 ms; spreads 0.10 % and 0.07 %).
  - All 11 exceed the larger spread and are apart. Their SM clocks are in `analysis/report.md`.
- **B against A:** the same rows are flagged, except `mma_fp8kv_fused` D=128 S=2048 causal (-3.04 % against old; B against A it is
  below 3 %). The int8 row is +3.62 %.
- **By precision** (B against old): the bf16 FKL variants (`mma_raw`, `simt_raw`, `mma_epilogue_fused`, `mma_epilogue_separate`)
  change by -1.63 % to +1.45 % and `mma_fp8kv_unfused` by -0.73 % to +0.67 %, with no flag. The int8 rows (`mma_int8kv_*`,
  `dequant_flash`, `dequant_compiled_flash`) are in the data and are counted in the report's tables; the report lists the bf16 and fp8 rows
  one by one.
- **The 4 rows the scripts skip** (`math` at S = 8,192, scores of 4.0 GiB) are untimed on every side, as in RT-2.

**The paper's numbers** (each side's `e16-summary/`, by `scripts/e16_summary.py`; `analysis/paper-numbers.md` by
`scripts-used/official_numbers.py`):
- **The fraction FKL bf16 (`mma_raw`) / best library**, at the 20 points (`e16_summary_core.csv`; the best of flash, cudnn, efficient,
  flash_attn and triton):

| | old | A | B |
|---|---|---|---|
| fraction over all 20 points | 0.939 to 1.037 | 0.935 to 1.038 | 0.935 to 1.045 |
| points above the best library (median of the runs) | 5 of 20 | 5 of 20 | 6 of 20 |
| D=64 non-causal | 0.97 to 1.01 | 0.97 to 1.01 | 0.97 to 1.02 |
| D=64 causal | 0.99 to 1.04 | 1.00 to 1.04 | 1.00 to 1.04 |
| D=128 non-causal | 0.94 to 0.99 | 0.94 to 0.99 | 0.94 to 0.98 |
| D=128 causal | 0.94 to 0.99 | 0.94 to 1.00 | 0.94 to 1.00 |

  - It moves by at most 0.0147 between B and A, at D=64 causal S=2048. Between A and old the largest move is 0.0065, at D=128
    non-causal S=4096. Between B and old it is 0.0140, at D=64 causal S=1024.
  - **The point that changes side of 1.0:** D=64 causal S=1024, at 0.9946 (old), 0.9972 (A) and 1.0086 (B). Its runs span 0.98-1.02 on
    every side.
- **The ratio separate / fused** (`e16_summary_fusion.csv`, the median of the runs; > 1: the fused form is faster; the range over D and
  causal):

| | old | A | B |
|---|---|---|---|
| epilogue o*a+b, FKL separate / FKL fused, S = 512 | 1.1789 to 1.3966 | 1.1745 to 1.3935 | 1.1744 to 1.3938 |
| epilogue o*a+b, FKL separate / FKL fused, S = 8192 | 1.0114 to 1.0295 | 1.0111 to 1.0323 | 1.0124 to 1.0266 |
| epilogue o*a+b, PyTorch composition / FKL fused, S = 512 | 1.1791 to 1.4418 | 1.1744 to 1.4541 | 1.1849 to 1.4271 |
| epilogue o*a+b, PyTorch composition / FKL fused, S = 8192 | 1.0252 to 1.0728 | 1.0270 to 1.0706 | 1.0256 to 1.0795 |
| fp8 e4m3 K,V prologue, FKL separate / FKL fused, S = 512 | 1.1133 to 1.3907 | 1.1121 to 1.3998 | 1.1237 to 1.4099 |
| fp8 e4m3 K,V prologue, FKL separate / FKL fused, S = 2048 | 0.8676 to 0.9458 | 0.8647 to 0.9490 | 0.8924 to 0.9735 |
| fp8 e4m3 K,V prologue, FKL separate / FKL fused, S = 4096 | 0.8087 to 0.8790 | 0.8052 to 0.8785 | 0.8365 to 0.9028 |
| fp8 e4m3 K,V prologue, FKL separate / FKL fused, S = 8192 | 0.7792 to 0.8311 | 0.7780 to 0.8319 | 0.8106 to 0.8699 |

  - The first S at which the fused form is slower is the same on every side: none up to 8192 for the epilogue. For the fp8 prologue it
    is 2048 at D=64 (both) and at D=128 causal, and 1024 at D=128 non-causal.
  - Every S, D and causal, with min-max, is in `analysis/paper-numbers.md`; the int8 prologue is there too.
- **The text numbers:** `e16_text_numbers.txt` of each side; the diffs are `analysis/text-numbers-*.diff`.

**Checks:**
- **The error columns:** the FKL error columns (max_abs_err, mean_abs_err) are equal in 456 of 456 rows (three rounds), B against A and A
  against old. The Python error columns are equal in 533 of 540 rows B against A and 537 of 540 A against old; every row that differs is
  a triton row.
- **The FKL columns:** schedule, block_q, block_kv, num_warps, split_kv and kernels are equal in 456 of 456 rows, B against A and A against
  old.
- **The kernel facts the program prints**, with the kernel names masked:
  - A against old: equal in 456 of 456 rows.
  - B against A: they differ only in the registers (`analysis/report.md`, §5).
- **The order:** the position of every variant in every round is RT-2's on both sides.
- **The rows:** every run has 152 FKL and 180 Python rows, and old's keys.

## The files the window runs (`manifest.sha256`)

- **A** = `scratch/attn-official/build-A/bin/e16_attention_cu`, sha256 `7a5ee759...`.
  - A fresh clean build of main 1eba1bd (FKL 94fd215, cvGPUSpeedup 6d26c65, FastNPP a1b5e24); the commit strings carry no `-dirty`.
  - Release, nvcc 13.4.3, sm_89, with the FKLB options of ATTN-PRETIME's builds (`code-check/A-configure.log`, `A-cache-diff.txt` empty).
- **B** = `scratch/attn-official/build-B/bin/e16_attention_cu`, sha256 `089338f3...`.
  - The same for main c255433 (FKL ad1dbbb).
- **The scripts:** `pytorch-attention/e16_baselines.py` and `scripts/triton_env.sh` of main 1eba1bd.
  - They equal f27c605's, which RT-2 ran, and B's equal A's.
  - `scripts/e16_summary.py` and `scripts/e16_join_clock.py` are f27c605's too.
- **The inputs:** the 10 files of `e16-work/inputs`. The window checks them against window D's `inputs-sha256.txt` (sha256 5158c8f8...)
  before it starts.

## The code (`code-check/`, CPU only)

`scripts-used/build_check.sh` built both sides and compared them before the window (`code-check/console.txt`). It used the tools of RT-2's
and ATTN-PRETIME's checks:
- `sass_identity_norename.py` through `pr435_sass_identity.py` for the device code;
- `host_compare435.py --no-rename --intervals` for the host code.

1. **A against ATTN-PRETIME's A** (2efafb4f..., afe635b with FKL 94fd215):
   - SASS 43 of 43 kernels identical;
   - host 346 of 346 functions identical;
   - 76 of 76 timed intervals identical.
2. **B against ATTN-PRETIME's B** (09357f90..., #107's 146bdf9 with FKL f4c91be):
   - SASS 43 of 43 identical;
   - host 352 of 352 identical;
   - 78 of 78 timed intervals identical.
3. **A against old** (RT-2's B, 531fa7ce...; `--path-delta -4`):
   - SASS 43 of 43 identical.
   - Host: 332 of 346 functions identical. 13 differ only by the build path's length. 1 differs otherwise, `fklb::writeSystemInfoHeader`,
     the CSV header's build information, which no timed call reaches.
   - All 76 timed intervals are identical.
   - So A runs old's timed code.
4. `cuobjdump -res-usage` of old, ATTN-PRETIME's A and B, A and B: 0 lines differ, A against ATTN-PRETIME's A and B against ATTN-PRETIME's B,
   once the kernel identifiers and nvcc's per-file module id are masked.

ATTN-PIN checked B's pin move before the merge, in scratch: it found the same kernels, host functions and intervals as #107's head.

## B against A: the kernels (`resources/`)

- `sass-A-vs-B.txt`, `.csv` pair the kernels by name: 13 of 43 are identical, and 30 are only in A and 30 only in B, under new names.
- `e16-pairs-A-vs-B.txt` (ATTN-CODE's `e16_pairs.py`) pairs them by role instead: the schedule, D, tiles, warps, data type and epilogue
  of each attention DPP.
  - All 43 pair. 13 have identical SASS. 30 differ: 14 unsplit MMA, 14 split-KV MMA and 2 SIMT.
  - Each line gives the instruction counts, the opcode-count differences and `-res-usage`.
  - The file is byte-identical to ATTN-CODE's pairing of #448's head f4c91be against 94fd215.
- `res-usage-A.txt` and `res-usage-B.txt`: `cuobjdump -res-usage` of both.

No cause of a time difference is claimed from this.

## The window (`window-script.sh`)

**The protocol is RT-2's** (`../e16-retime-304492a/README.md`). Three rounds r = 0, 1, 2 run with `E16_ROTATE=r` (the FKL program) and
`--rotate r` (the Python baselines):
- round 0: FKL A, FKL B, Python A, Python B;
- round 1, the reverse: Python B, Python A, FKL B, FKL A;
- round 2: as round 0.

Both Python sides run the same script, from A's worktree. The folders are `window/{A,B}/e16-attention/run1..3` and
`window/{A,B}/e16-baselines/run1..3`.

**Around every run** (ATTN-PRETIME's version of RT-2's script):
- **before it:** the script waits for an idle machine, with a 1-minute load below 0.5 (up to 300 s);
- **during it:** a monitor records any other process on the GPU or any compile job by PID, counting a child of a compile only by its
  parent (`monitor.txt`, `run-pids.txt`);
- **after it:** the run must exit 0 and write its CSV with all its rows, no `# INCOMPLETE` and no nan, and its monitor must be empty.
  The window stops at the first failure.

**The runs:**
- each is pinned to cores 0-3,16-19. The sampler (nvidia-smi every 100 ms) runs on core 14, and the logger on core 12;
- TMPDIR is on disk for every run.

**The guards before the start** (`GUARD_ONLY=1` runs only these, `code-check/guard-only.txt`):
- **The script:** it runs from its own place, at nice 0, with the CUDA 13.4 environment, and holds the GPU-window lock.
- **The files:**
  - no blocked program;
  - the manifest is the prepared one, and its 4 files match it;
  - A carries main 1eba1bd and FKL 94fd215, and B main c255433 and FKL ad1dbbb, with no `-dirty` or unknown commit;
  - both worktrees are clean at those commits;
  - the Python script, `triton_env.sh` and the summary scripts are f27c605's;
  - both binaries load libcudart from CUDA 13.4.3.
- **The inputs:** the 10 input files match window D's record, and the folder holds nothing else.
- **The environment:** the Python environment's versions are the expected ones, and TMPDIR is empty.
- **The machine:** no measurement, build or compile job is running, and no other program uses the RTX 4090.
- **The output:** a new output folder.

The script was tested on stubs first (35 of 35 tests, in scratch).

`window-call.txt` is the output of the call that ran the window: the console, the end line and the exit code (0).

## After the window (`scripts-used/after.sh`, CPU only)

ATTN-PRETIME's after-window scripts, with only the names, the labels and the folders changed (they are RT-2's with the report's name
changed):
1. **`official_summaries.sh`** writes each side's `{A,B}/e16-summary/` in the paper's layout:
   - `run1..3/` with copies of the run CSVs, checked byte for byte;
   - their `_clock.csv` from `scripts/e16_join_clock.py`;
   - `scripts/e16_summary.py`'s files.

   It runs in a scratch layout, `summary-work/<side>/`, which holds the same files plus a link to `window/gpu_clocks.csv`. That layout is
   not committed.
2. **`official_report.py`** writes `analysis/retime-report.md` and `retime-numbers.csv`: every timed row, old, A and B, with the changes,
   the spreads, the overlap and the flags. It also writes the diffs of the text numbers.
3. **`official_numbers.py`** writes `analysis/paper-numbers.md` and its CSVs:
   - the core fraction;
   - the ratios separate / fused at every S;
   - the error columns;
   - the host preparation;
   - the clocks.
4. **`official_make_report.py`** writes `analysis/report.md`, the report sent to the coordinator on 2026-12-15 (sha256 60643aae...).
   - It names its paths as they were in scratch: `analysis-out/` is this record's `A/`, `B/` and `analysis/`, and `check/` is
     `code-check/` and `resources/`.

`analysis/scripts-sha256.txt` holds the sha256 of the scripts `after.sh` ran, and `analysis/after.log` holds its output.

## Files

| path | content |
|---|---|
| `manifest.sha256` | A, B and the two scripts the window runs (sha256 89c70273...) |
| `window-script.sh` | the window's script (sha256 51812afd...) |
| `window-call.txt` | the output of the call that ran it |
| `window/` | the window, complete (see below) |
| `A/e16-summary/`, `B/e16-summary/` | each side in the paper's layout (see below) |
| `analysis/` | `report.md`, `retime-report.md`, `retime-numbers.csv`, `paper-numbers.md` and its CSVs, the diffs of the text numbers, `scripts-sha256.txt`, `after.log` |
| `code-check/` | the builds and their checks (see below) |
| `resources/` | B against A: the SASS comparison by name and by role, `cuobjdump -res-usage` of both |
| `scripts-used/` | `build_check.sh`, `after.sh`, `official_summaries.sh`, `official_report.py`, `official_numbers.py`, `official_make_report.py`, `sass_identity_norename.py`, `pr435_sass_identity.py`, `host_compare435.py`, `e16_pairs.py`, `sass_pairs.py` |

- **`window/`:** the console, the environment before and after, `gpu-info.csv`, `gpu_clocks.csv` (and `.err`), `load.log` and the copy
  of the script it ran. Also `{A,B}/e16-attention/run1..3` and `{A,B}/e16-baselines/run1..3`. Each run folder holds its CSV, stdout,
  stderr, exit code, load, monitor, PIDs and the GPU state at its end.
- **`A/e16-summary/`, `B/e16-summary/`:** `run1..3` (the CSVs and their `_clock.csv`), `e16_summary_core.csv`, `e16_summary_fusion.csv`,
  `e16_summary_kernels.csv`, `e16_q2_compact.csv`, `e16_text_numbers.txt`, `join.log` and `summary.log`.
- **`code-check/`:**
  - the console and the call of `build_check.sh`;
  - both builds' configure and build logs, times and cache diffs;
  - `binaries.sha256` and `guard-only.txt`;
  - the device- and host-code comparisons: A against ATTN-PRETIME's A, B against ATTN-PRETIME's B, and A against old, with the timed
    intervals and the diffs;
  - `cuobjdump -res-usage` of all five binaries.

The binaries are not committed. Their sha256 are in `manifest.sha256` and `code-check/binaries.sha256`.

**Known defect (note of 2026-12-25).** In `resources/sass-A-vs-B.csv`, every row of a kernel that exists in one build only (30 rows "only in A" and 30 "only in B") has 24 fields where the header has 23, because `pr435_sass_identity.py` writes the missing side as ten empty fields instead of nine. In the "only in B" rows this moves B's values one column to the right; all other values are in their own columns, and no conclusion changes.
