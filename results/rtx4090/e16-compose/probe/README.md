# E16-COMPOSE probe: can cuDNN 9.29 or CUTLASS fuse E16's epilogue or fp8 prologue on sm_89? (RTX 4090, 2026-12-21)

**What.** Before the program PR (#119), small probe programs asked cuDNN (through cudnn-frontend 1.35.1) and CUTLASS whether they can build
E16's work as one fused operation:
- the SDPA with the epilogue o * a + b;
- the SDPA with the fp8 e4m3 K, V dequantisation as a prologue.

cuDNN 9.29.0 is the one of `venv-xlib-jax`, and cuDNN 9.24 the one of `venv-torch`. The probes ran on this RTX 4090 in short slots that the
coordinator granted. Their findings are summarised in the comment of `attention-libraries/e16_cudnn.cu` (lines 29-39 at d4e5f624) and in the
notes of `e16_cudnn.csv`. This folder holds the evidence.

**The record rules** (set by the coordinator, 2026-12-21) and how they are applied here:
1. **Options:** each option's length and SHA-256 only, never the bytes, and nothing is decoded. The option strings cuDNN passed to NVRTC
   appear only in the NVRTC-shim logs. Those logs are not here. `shim-run/S*/S*.shim-hashes.txt` gives, for every compile call:
   - each option's length and SHA-256;
   - the length and SHA-256 of the source, of each header and of each header's include name.
2. **NVRTC logs:** only the error lines verbatim (file, line, message) and the "N errors detected" line. The quoted source lines and the
   caret lines are dropped. `shim-run/S2-shim-runtimelinking/S2-shim-runtimelinking.shim-error-lines.txt` holds the 96 error lines and
   16 "errors detected" lines of the 18 compile calls; 192 other non-empty log lines were dropped. The full logs and the sources that the
   shim saved stay in scratch, local only, never pushed.
3. **Frontend and backend logs:** they are here only because none of them holds decoded source text. This was checked with grep over
   every file of the runs:
   - no NVRTC error line, no caret line, no "errors detected" line and no shim option line;
   - no `__global__`, `__device__`, `#include`, `extern "C"`, `template <`, `#define` or `#pragma`, and no option-like string;
   - no run of 200 base64 characters or 256 hex digits.
   
   Their long lines are the graphs' JSON descriptions. A second check searched every file of this record for each logged option string
   of 8 bytes or more (23 distinct), for each dropped NVRTC log line of 12 bytes or more (9 distinct), and for 362 pieces of 64 bytes from
   the 10 saved sources and headers. None was found.

## The slots (each `console.txt` gives the times, the binaries' SHA-256 prefixes and the script's SHA-256)

| folder | time (+01:00) | script | binaries (build folder) | what ran |
|---|---|---|---|---|
| `run1/` | 15:44:01-15:44:16 | `run_probe.sh` | `out-build/` (`build.run1.sh`, source `probe_cudnn.run1.cu`) | `probe_cutlass`, then `probe_cudnn924` and `probe_cudnn929`, all 20 configurations |
| `run2/` | 15:51:13-15:52:30 | `run_probe2.sh` | `out-build3/` (`build.sh`, source `probe_cudnn.run2-3.cu`) | cuDNN 9.24 and 9.29: PROBE_GRAPHS=affine_cl,affine_tok,dequant_cl,dequant_tok,info2 |
| `run3/` | 16:54:50-16:55:13 | `run_probe3.sh` | `out-build3/` | cuDNN 9.29: PROBE_GRAPHS=info,info2, PROBE_INFO for all 20 configurations |
| `run4/` | 17:00:38-17:00:44 | `run_probe4.sh` | `out-build4/` (`build.sh`, source `probe_cudnn.cu`) | cuDNN 9.29: PROBE_GRAPHS=composite (the composite SDPA implementation), all 20 configurations |
| `diag/` D1-D4 | 17:04:19-17:04:25 | `run_probe_diag.sh` | `out-build4/` | composite, 2 configurations (PROBE_ONLY=64:1024:0,128:4096:1); D1 CUDNN_LOGLEVEL_DBG=3; D2 LD_LIBRARY_PATH = the NVRTC 13.0 of `venv-torch` (`diag/nvrtc130-links.txt`) with cuDNN 9.29; D3 cuDNN 9.24 (venv-torch, its own NVRTC 13.0); D4 CUDA_HOME and CPATH = cuda-13.4.3 |
| `shim-run/` S0-S2 | 17:16:57-17:17:01 | `run_probe_shim.sh` | `out-build4/` cuDNN 9.29 + the NVRTC shim | composite, the same 2 configurations; S0 the shim first on LD_LIBRARY_PATH; S1 CUDNN_NVRTC_RUNTIME_LINKING=1 with the real NVRTC; S2 both |

- **Folder names:** the run folders are scratch's `probe/run`, `run2`, `run3`, `run4`, `run-diag` and `run-shim`, named here `run1/` to
  `run4/`, `diag/` and `shim-run/`. The logs inside give the scratch paths.
- **Sources and builds:** the probe builds did not record their sources' SHA-256. The link from each source file to its run is the file's
  name: the source was copied under that name when it was edited.
  - The build folders are scratch's `probe/build*/`, here `out-build*/`: the repository's `.gitignore` ignores folders named build*.
    The scripts name them by their scratch names.
  - `out-build/` was built by `build.run1.sh` (script sha256 aa526f20…), and `out-build2/` to `out-build4/` by `build.sh` (db260670…).
  - `out-build-attempt1/` stopped at its compiles (script e17a12b8…, not kept).
  - `out-build2/` was built but never run: its binaries' SHA-256 appear in no console. Its source is not kept separately.
  - The compile logs hold nvcc's warnings on the probe's own source and on cudnn-frontend's public headers.
- **`summary.txt`** is written by `summarize_fused.py` from the run's CSV. In D1-D4 and S0-S2 only 2 configurations ran, so its
  "MISSING heuristics-A rows" lines list the 18 that were not run, and its RESULT line reads "MISSING rows".
- **`refusals-verbatim.txt`:** every distinct cuDNN refusal of the run, verbatim, per (cuDNN, graph, heuristics, step), with its
  configurations. They come from the CSVs' message column, which holds the frontend's error_t.
- **`ld-debug.*`** (D1-D4, S0-S2): the loader's LD_DEBUG output, which shows which libnvrtc.so.13 was loaded and when.

**What the shim run shows** (`shim-run/console.txt` and the two extracts):
- **S0:** the shim was loaded, but cuDNN compiled nothing through it. The shim logged no compile call; its only call was nvrtcVersion,
  once, made by the program's own check.
- **S2:** with CUDNN_NVRTC_RUNTIME_LINKING=1, 18 compiles went through the shim. 2 succeeded and 16 failed with NVRTC_ERROR_COMPILATION,
  6 errors each, all of them "identifier ... is undefined".
- **S1** gave the same refusals as S2, without the shim: the two `refusals-verbatim.txt` files are equal below their 2-line headers.
- So cuDNN compiles with the NVRTC built into libcudnn_graph.so.9 and loads libnvrtc.so.13 only when CUDNN_NVRTC_RUNTIME_LINKING is set.
  #119's commit 101dff8c corrected the program's comments to say so.

## Left out of this folder (each with its SHA-256 and size in `../left-out.txt`)

**Scratch only, local:**
- the two NVRTC-shim logs (record rules 1 and 2);
- the 10 sources and headers that the shim saved;
- the CUDA and cuDNN caches of the runs;
- the probe binaries;
- the SASS dumps of the CUTLASS probe builds, which are derived; their res-usage files are here.

**Archive** (`/home/oscar/tfkl-bench/archive/e16-compose-official/`, local): D1's `cudnn-backend.log`, 15.5 MiB, which is over this
record's 5 MiB limit per file. It passed the same greps.

**The NVRTC shim** (`nvrtc-shim/`): `gen.py` generates the forwarding library from the real libnvrtc.so.13's symbol table, and `shim.c`
wraps four functions. `out-build/command.txt` is the build line; `out-build/console.txt`, `out-build/exports.diff` (the shim's exports against the
real library's; empty, so they are the same) and `out-build/libnvrtc.so.13.sha256` are here too. The shim's self-test stays in scratch.
