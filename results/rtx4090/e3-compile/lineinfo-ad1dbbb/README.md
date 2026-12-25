# E3 with and without `-lineinfo`: binary size, code and compile time, FKL ad1dbbb (2026-12-20)

**Dated note, 2026-12-25.** Which record is behind which printed number: `results/paper-facing-provenance.md`. It replaces what this README says about the paper.

Task E3-LINEINFO (the coordinator, 2026-12-20; Oscar's questions, relayed: does the line information affect the compile time, and the binary size?). The paper prints E3's binary size from `../repeat-pr423-9e20bd4e/e3_table_chains.csv` (variant A, `cubin_bytes`: 13,266,080 B at N = 1,000 and 197,023,392 B at N = 4,000), and every E3 compile uses `-lineinfo`. Here the same translation units are compiled with (L) and without (N) `-lineinfo`. Compile only: no program was run, and no GPU work was done.

## Conditions
- **Repository and library:** fkl-benchmarks main `aa788652fe43bd5b8ce6649707b99ce59a035506`, a new clean worktree `scratch/e3-lineinfo/fkl-bench-aa78865`. The library is its pin, `external/fkl` at `ad1dbbb481e5964d91ae60105d815eaeec0a3db3`, clean. `external/cvGPUSpeedup` (6d26c65) and `external/FastNPP` (a1b5e24) were checked out without recursion, only because the CSV header names their commits; in an empty submodule folder git returns the worktree's own commit. The record compiled against FKL 9e20bd4e (`../repeat-pr423-9e20bd4e/`).
- **Translation units:** variant A (`fkl-self/compiletime/gen_chain.py A <N>`, as `scripts/e3_sweep.py` generates it). At N = 1,000 and 4,000 their sha256 equal the record's `tu-sha256.txt` (4966bfde… and f11c24fb…). This holds for the files generated before the first compile (`tu-precheck-sha256.txt`) and for every file the sweep generated (`run1/tu-sha256.txt`, `run2/tu-sha256.txt`).
- **The sweep and its modules:** `scripts/e3_sweep.py`, `e1_table.py`, `sass_tools.py`, `gen_chain.py` and `common/fklb_csv.py` are the files the record ran. The record's commit 1cd5914 had the FKLB_FKL_TREE lines of `fklb_csv.py` uncommitted; they were committed in b3c21539 and are unchanged since. sha256 in `scripts-used/repository-scripts-sha256.txt`.
- **L** = `scripts/e3_sweep.py`, unchanged. **N** = `scripts-used/e3_sweep_nolineinfo.py`, a copy with only the token `-lineinfo` removed from the nvcc command and from the notes text of the CSV header (`scripts-used/diff-e3_sweep-nolineinfo.txt`). The copy lay untracked in the worktree's `scripts/`, so that its imports resolve as the original's.
- **The nvcc command of every compile.** Paths: `<W>` = the worktree, `<work>` = the work folder of the compile, `<N>` = 1000 or 4000. The sweep runs it as `taskset -c 8 /usr/bin/time -f "%e %U %S %M" -o <temporary file> <command>`:
  - L: `/home/oscar/tfkl-bench/toolchains/cuda-13.4.3/bin/nvcc -std=c++17 -O3 -DNDEBUG --generate-code=arch=compute_89,code=[compute_89,sm_89] --threads 1 -ftemplate-depth=1000 -lineinfo --resource-usage --time <work>/ad1dbbb_A_<N>.time.csv -I <W>/external/fkl/include <work>/ad1dbbb_A_<N>.cu -o <work>/ad1dbbb_A_<N>`
  - N: the same without `-lineinfo`.
- **The sweep call** (`scripts-used/run.sh`, `run2.sh`): `taskset -c 4-7,20-23 nice -n 19 /home/oscar/tfkl-bench/venv-torch/bin/python scripts/e3_sweep.py|e3_sweep_nolineinfo.py --variants A --core 8 --tree ad1dbbb --include <W>/external/fkl/include --out <out> --work <work> --keep-time-files --ns <N> --reps 1 --csv <name>`. One compile at a time; nvcc on core 8 (second CCD), the sweep's python and cuobjdump on cores 4-7,20-23, the load logger on core 5.
- **Toolchain and machine:**
  - CUDA 13.4.3 (nvcc 13.4.92), g++ 15.2.0, Python 3.12.13.
  - Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic. The record ran on 7.0.0-38.
  - Ryzen 9 5950X; core 8 governor `performance`, boost on.
  - `CUDA_VISIBLE_DEVICES=1`, as in every E3 record (`toolchains/env-cuda13.4.sh`). The CSV header of the sweep reads the device properties through torch and a few nvidia-smi values.
- **What differs from the record's window script, as data:**
  - **nice 19** for the sweep, and so for nvcc and its phases (the record: nice 0).
  - **TMPDIR on disk:** `scratch/e3-lineinfo/tmp`, ext4, for nvcc's temporaries and the sweep's temporary files. The record set none, so these went to /tmp, the RAM disk.
  - **The work folders** are under `scratch/` (the record: `build/e3-repeat-pr423/` in the repository checkout).
  - **The desktop file indexer.** localsearch indexes `$HOME` recursively (gsettings `index-recursive-directories ['$HOME']`) and skips folders that contain `.trackerignore`, `.git`, `.hg` or `.nomedia`; `scratch/` contains none of them.
    - In these runs, the load logger lists localsearch-3 (it lists a process at 3 % of a core or more) in 13 of 63 samples (run 1) and 15 of 65 (run 2), at most 98 % and 111 %.
    - Those samples fall at the starts and ends of compiles, and 6:52 to 7:03 min into each N = 4,000 compile, in L and in N.
    - The other cores of the compile's CCD were at most 1 % busy in every sample, and the other CCD at most 16 % (`run*/load.log`).
    - The record's README gives the indexer at most 4 %.
- **Memory:** before each N = 4,000 compile, `free -m` "free" and "available" were both at least 16,384 MiB (all four checks passed, the lowest values 94,427 MiB free and 118,740 MiB available; `run*/console.txt`). Start of run 1: 95,985 MiB free, 119,189 MiB available, load 0.14.
- **The watcher.** Every 5 s it checked for a build or compile job that was not the sweep's, or a program on the RTX 4090, and wrote it to `watcher.log`; it did not stop the compile.
  - Run 1: nothing.
  - Run 2: one sample at 13:13:55, during 1000-p3-N, listed a `ptxas` (pid 169939); 5 s later it was gone.
    - That compile's nvcc was pid 169870 and the next compile's nvcc pid 170118: the tmpxft names in their `--time` files are the nvcc pid in hex.
    - That compile's ptxas phase began about 14 s after its start at 13:13:40.
    - The watcher compares two `ps` snapshots: the sweep's process tree first, then the list of compile jobs. A phase that starts between the two is listed as foreign.
    - Whether this ptxas was the sweep's own is not determined.

## The compiles
Run 1 (`run1/`, `scripts-used/run.sh`), 12:44:39 to 13:05:20: 1000-L, 1000-N, 4000-L, 4000-N. Run 2 (`run2/`, `run2.sh`), 13:12:25 to 13:33:47, three more pairs in reversed order: 1000 (N, L), 1000 (L, N), 4000 (N, L). Ten compiles, all exit 0, status ok. Every compile in order, with every phase: `compiles.csv`, `nvcc-time-rows.csv`, `pairs.md`.

| N | pair (order) | L wall s | N wall s | L - N s | L - N % | record spread % |
|---:|---|---:|---:|---:|---:|---:|
| 1,000 | p1 (L, N) | 22.744 | 22.658 | +0.086 | +0.38 | 0.30 |
| 1,000 | p2 (N, L) | 22.779 | 22.719 | +0.060 | +0.26 | 0.30 |
| 1,000 | p3 (L, N) | 22.871 | 22.745 | +0.126 | +0.55 | 0.30 |
| 4,000 | p1 (L, N) | 586.743 | 589.282 | -2.539 | -0.43 | 0.32 |
| 4,000 | p2 (N, L) | 587.914 | 588.097 | -0.183 | -0.03 | 0.32 |

The record spread is `../repeat-pr423-9e20bd4e/e3_repeat_summary.csv`, `nvcc_s_spread_pct`: (max - min) / median of its three compiles at that N. This repeat's own spread, (max - min) / median per N and flag: N = 1,000 L 0.56 %, N 0.38 % (three compiles each); N = 4,000 L 0.20 %, N 0.20 % (two each).

- **Wall time:**
  - N = 1,000: L is longer in all three pairs, +0.060 to +0.126 s (+0.26 to +0.55 %). Two of the three are above the record's spread of 0.30 %, and all three are within this repeat's own L spread of 0.56 %.
  - N = 4,000: L is shorter in both pairs, -2.539 s (-0.43 %) and -0.183 s (-0.03 %).
- **Phases, L - N in every pair** (`pairs.csv`):
  - ptxas: +0.032 to +0.039 s at N = 1,000, +0.333 / +0.339 s at 4,000.
  - fatbinary: +0.024 / +0.025 s, and +0.302 / +0.306 s.
  - The host compiler on the translation unit (`gcc (compiling)`): -0.015 to +0.017 s, and +0.600 / +0.640 s.
  - cicc: -0.014 to +0.060 s, and -3.783 / -1.471 s.
  - cudafe++: -0.005 to +0.007 s in every pair.
- **Peak memory:** L - N is -1 to +2 MiB in every pair (1,475 to 1,478 MiB at N = 1,000; 13,476 to 13,477 MiB at 4,000).
- **Against the record, as data:** the median wall at N = 1,000 is 22.779 s (L) and 22.719 s (N), against the record's 22.364 s. At N = 4,000 it is 587.329 s (L) and 588.689 s (N), against 579.593 s. That is +1.3 to +1.9 %, in L and in N alike.
  - Besides the flag, these conditions differ from the record: the library tree (ad1dbbb against 9e20bd4e), nice, TMPDIR, the kernel version, and the indexer's activity.
  - This set does not separate them, and no cause is claimed.
  - Peak memory: 1,477 / 1,478 MiB against 1,470 MiB at N = 1,000, and 13,476 / 13,477 MiB against 13,465 MiB at 4,000.

## Sizes and code (run 1; `e3_lineinfo.csv`, `compare.md`, `sections/`, `listings/`)
The cubin is the one the sweep reports (`cubin_bytes`): cuobjdump `-arch sm_89 -xelf all`, the cubin with the kernel. Every repeated compile of the same N and flag gave the same cubin size (`compiles.csv`). MiB = bytes / 1,048,576.

| | 1000-L | 1000-N | 4000-L | 4000-N |
|---|---:|---:|---:|---:|
| cubin (B) | 13,315,232 | 152,480 | 197,217,568 | 584,864 |
| cubin (MiB) | 12.698 | 0.145 | 188.081 | 0.558 |
| cubin sections | 22 | 16 | 22 | 16 |
| output file of the sweep, the linked program (B) | 1,399,248 | 1,493,456 | 2,260,232 | 2,645,256 |
| its `.nv_fatbin` section (B) | 85,320 | 179,480 | 318,080 | 704,712 |
| PTX extracted by `cuobjdump -xptx all` (B) | 13,511,216 | 13,023,551 | 197,968,120 | 196,101,255 |
| `.loc` / `.file` lines in that PTX | 5,041 / 11 | 0 / 0 | 20,041 / 11 | 0 / 0 |
| cubin section `.nv_debug_ptx_txt` (B) | 13,033,861 | absent | 196,138,990 | absent |
| registers / spill stores / spill loads / stack | 17 / 0 / 0 / 0 | 17 / 0 / 0 / 0 | 17 / 0 / 0 / 0 | 17 / 0 / 0 / 0 |
| cmem[0] (B) | 4,408 | 4,408 | 22,840 | 22,840 |
| SASS instructions / kernel .text (B) | 3,640 / 58,240 | 3,640 / 58,240 | 14,144 / 226,304 | 14,144 / 226,304 |

- **The code is the same with and without `-lineinfo`:**
  - The kernel's `.text` section is byte-identical, by sha256 (1,000: `edf813ea…`; 4,000: `e1146445…`).
  - The SASS normalised as the sweep does is identical, and so are registers, spills, stack and cmem[0].
  - The complete `cuobjdump -sass` text, after removing the 3 lines that name the input file (L only), differs in 3 lines, all of them headers: `ptxasOptions =  --generate-line-info` (L) against `ptxasOptions =` (N), and a `compressed` line on the kernel's ELF entry (L only).
- **Sections that exist only with `-lineinfo`:**

  | section | N = 1,000 (B) | N = 4,000 (B) |
  |---|---:|---:|
  | `.nv_debug_ptx_txt` | 13,033,861 | 196,138,990 |
  | `.debug_line` | 73,666 | 294,863 |
  | `.debug_str` | 45,584 | 162,584 |
  | `.nv_debug_line_sass` | 8,940 | 35,440 |
  | `.rel.debug_line`, `.rel.nv_debug_line_sass` | 16 + 16 | 16 + 16 |
  | sum | 13,162,083 (98.85 % of the L cubin) | 196,631,909 (99.70 %) |

  - The sections present in both differ by +344 B in L: `.shstrtab` +118, `.strtab` +118, `.symtab` +96, `.note.nv.tkinfo` +12. No section exists only in N.
  - `.nv_debug_ptx_txt` begins with `.version 9.4`, `.target sm_89`, `.address_size 64`, with NUL bytes between the lines. Its NUL bytes number exactly the extracted PTX's line ends: 10,500 / 40,925.
  - It is not byte-equal to the extracted PTX, nor to the PTX with NUL line ends and the `.loc`/`.file` lines left empty. It equals the latter for its first 6,481,876 B (1,000) and 97,924,876 B (4,000); after that, whitespace differs: a tab in the section where the extracted PTX has a space (`compare.md`).
- **The fat binary** (`listings/fatbin-entries-*.txt`, from `cuobjdump -elf`; `listings/cuobjdump-lelf-lptx-*.txt`):
  - Every program file, the record's two included, holds three entries: an ELF with 7 sections (810 B of section contents, no kernel), the PTX (marked compressed), and the ELF with the kernel.
  - That last ELF is marked `compressed` in L and in the record's programs, and not in N. N's output file and `.nv_fatbin` are therefore larger than L's (table above).
  - nvcc's `--time` file lists an `nvlink` step writing `<name>_dlink.sm_89.cubin`, with its own fatbinary step, besides the translation unit's own fatbinary step (`nvcc-time-rows.csv`).
  - In L (and in the record) both ELF entries carry the same identifier, so `-xelf all` leaves one `.cubin` file: the kernel's. In N they are extracted as `.1` (1,504 B, no `.text` section) and `.2` (the kernel's).
  - The sweep takes the first `.cubin` name that `os.listdir` returns. In both N compiles of run 1, and in the three N compiles of run 2, it took the kernel's: its `text_bytes` is filled, and its `cubin_bytes` equals the `.2` file (`e3_lineinfo.csv`, column `sweep_took_kernel_cubin`; `compiles.csv`).

## L against the record, as data (`compare.md`, `record-binaries.csv`)
- **Cubin:** 13,315,232 B against 13,266,080 B (+49,152 B, +0.37 %) at N = 1,000, and 197,217,568 B against 197,023,392 B (+194,176 B, +0.10 %) at 4,000.
- **The record's own programs** were read too: `build/e3-repeat-pr423/9e20bd4e_A_1000` and `_4000`, the last of its three compiles, kept on this machine. Their extracted cubins have exactly the record's sizes.
- **Code:** their kernel `.text` is byte-identical to L's, and so is their normalised SASS. Registers, spills, stack, cmem[0], SASS instructions and .text bytes equal the record's row at both N.
- **The sections that differ** are, at N = 1,000 / 4,000:
  - `.nv_debug_ptx_txt` +48,174 / +192,174 B
  - `.debug_line` +536 / +1,545 B
  - `.debug_str` +213 / +213 B
  - `.strtab` +143 / +143 B
  - `.shstrtab` +120 / +120 B

  17 sections are of equal size.
- **What also differs between the two:**
  - The kernel's name: `fk::launchTransformDPP_Kernel<…>` at FKL 9e20bd4e, `fk::launchDPP_Kernel<…>` at ad1dbbb. Its mangled name is 24 characters longer at ad1dbbb.
  - The library's headers.
  - The paths of the translation unit and the include folder.

## Files
- `e3_lineinfo.csv`: one row per build of run 1 (sizes, sections, code, times), `analyse.py`.
- `record-binaries.csv`: the same for the record's two programs.
- `compare.md`: L against N, the fat binary entries, and L against the record.
- `nvcc-time-phases.csv`: every `--time` row of run 1.
- `sections/`:
  - `cubin-sections-*.csv`: every section of the kernel's cubin, own ELF parse; the long names in full.
  - `cubin-sections-*-1-no-kernel.csv`: the other cubin of N.
  - `readelf-S-W-cubin-*.txt`: readelf truncates the kernel's long section names.
  - `host-sections-*.csv`: the sections of the program file.
- `listings/`: `cuobjdump -lelf -lptx`, and the entries of every fat binary from `cuobjdump -elf`.
- `compiles.csv`, `pairs.csv`, `pairs.md`, `nvcc-time-rows.csv`: all ten compiles and the pairs, `pairs.py`.
- `run1/`, `run2/`, each with:
  - the sweep's CSVs and `--time` files (`L/`, `N/`, `<N>-p<pair>-<flag>/`);
  - `console.txt` and `run-call.txt` (the call's output);
  - `environment-before.txt` and `environment-after.txt`;
  - `machine-state.log` (load and memory before and after each compile);
  - `load.log`;
  - `run-script.sh` (the script as it ran);
  - `tu-sha256.txt`;
  - run 2 also has `watcher.log`.
- `scripts-used/`: `run.sh`, `run2.sh`, `analyse.py`, `pairs.py`, `e3_sweep_nolineinfo.py`, `diff-e3_sweep-nolineinfo.txt`, and `repository-scripts-sha256.txt`.
- `manifest.sha256`.

Every file is the complete output of the program named. Not committed:
- the program files, cubins, PTX, SASS and `cuobjdump -elf` dumps. They are on this machine in `scratch/e3-lineinfo/`: `work-L`, `work-N` and `wrk2-*`, `wrk3-*` hold the last compile of each N and flag; `analysis-work/` holds the extracted files.
- the outputs of the mock tests of the scripts.
