#!/usr/bin/env python3
# Copyright 2026 Oscar Amoros Huguet
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""E16: FlashInfer 0.7.8 in the three cases of the attention section. The environment, the commands and the facts about the library are in e16_flashinfer.md.

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python pytorch-attention/e16_flashinfer.py --compile-only [--dims 64,128] [--rows ...]     (before the timed runs)
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python pytorch-attention/e16_flashinfer.py --out e16_flashinfer.csv --input-dir DIR
      [--dims 64,128] [--seqs 512,1024,2048,4096,8192] [--tokens 262144] [--bh 0] [--causal 0,1] [--rows flashinfer,flashinfer_epilogue_fused,flashinfer_fp8kv] [--rotate 0] [--profile]
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python pytorch-attention/e16_flashinfer.py --probe-fp8 --compile-only, and then --probe-fp8 --out e16_flashinfer_fp8_probe.csv

The same configurations, input files, reference, error check, timing and columns as pytorch-attention/e16_baselines.py, whose functions this program imports (measure, reference, errors). FKL's rows
come from fkl-self/attention/e16_attention.cu in the same session. Rows:
  flashinfer                  bf16 Q, K, V -> bf16 O
  flashinfer_epilogue_fused   the same with O * a + b inside the kernel: a variant of the user (the C++ struct AFFINE_VARIANT below) that replaces the library's output step. a and b are arguments of the call
  flashinfer_fp8kv            K and V in e4m3 with one fp32 scale per token (the argument kv_cache_sf), bf16 Q, bf16 O
Three more rows, that run only if --rows names them:
  flashinfer_fp16             fp16 Q, K, V -> fp16 O. The inputs are the bf16 values of the file rounded to fp16, made once before the timing
  flashinfer_fmha_v2          compute capability 12.x only: the case of the first row with use_fp16_qk_reduction=True, with which backend="auto" takes the library's other kernel, fmha_v2. Its run() first copies K and V
                              into one tensor, inside the timed call
  flashinfer_fmha_v2_direct   compute capability 12.x only: the same kernel through the library's function trtllm_fmha_v2_prefill, with K and V interleaved per token, copied once before the timing

--probe-fp8 is a run of its own, without times and input files: it asks for the attention with Q, K and V in e4m3 (both products on the FP8 tensor cores) in every configuration, from the ragged and the
paged wrapper, and writes one line per try: the kernel that ran, or the library's message in the column note.

THE MAPPING. Q, K, V of the FKL program are (BH, S, D), contiguous: BH independent sequences. BatchPrefillWithRaggedKVCacheWrapper with one head takes them as they are: a ragged batch of BH requests of
S tokens each is (BH x S, 1, D), a view of the same memory, and its output has our layout too. Only the row flashinfer_fmha_v2 copies something inside the timed call, and it is the library that does it.

PREPARED ONCE, OUTSIDE THE TIMED CALL (as the graph building of cuDNN): the workspace (128 MiB, the size that the library's documentation recommends), the wrapper object, plan() (it cuts the batch into
blocks on the host and copies the lists to the GPU; its time is in the column schedule), and the compilation of the kernels with nvcc (the library does it at the first plan() of a type and D, and
for the variant of the user in the constructor of the wrapper, and keeps the result in $FLASHINFER_WORKSPACE_BASE/.cache/flashinfer).

A TIMED RUN NEVER COMPILES. --compile-only compiles the modules of the selected rows and D, one per row and D, and ends. Every other run first asks for all of its modules: if one is not in the cache as
the library would compile it now (options, compilers, sources), the program names it and stops before the CSV is opened. The CSV names every module with its checksums and the compilers that made it.

THE LIBRARY'S OPTIONS, and what this program uses (read in the sources of tag v0.7.8):
  backend                 left at its default "auto": the library chooses, and the column schedule says what it chose. In these rows it is fa2, on compute capability 8.9 and on 12.0. A variant of the user must
                          name the backend (fa2), and kv_cache_sf with token scales only exists in fa2. fa3 is for 9.0; cute-dsl*, cutile and cutlass are for Blackwell or later and never chosen here
  use_fp16_qk_reduction   left at False: Q K^T accumulates in fp32. With a bf16 query no kernel used here accumulates in fp16, whatever this option says; but on 12.x "auto" takes fmha_v2 only if it is
                          True (its own row, flashinfer_fmha_v2). With an fp16 query it does change the arithmetic
  q_data_type             bf16, given explicitly: plan() assumes fp16 otherwise
  tiles                   no option: the library takes 128 queries for S > 64 and D < 256, and the keys from the shared memory. The columns block_q and block_kv have the tile of the kernel that ran
  fixed_split_size, disable_split_kv   left at their defaults: the library splits the keys of a request into chunks only when all the blocks then fit into two per SM. With 262,144 tokens on 128 SMs
                          (2,048 blocks) and with 65,536 tokens on 20 SMs (512 blocks) they do not, so one kernel runs per call. With fewer tokens (--tokens) it can split, and a second kernel merges
                          the chunks: see the columns split_kv and kernels
  return_lse              left at False
"""
import argparse
import csv
import datetime
import hashlib
import importlib.metadata
import linecache
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import tempfile
import time
import traceback

import flashinfer
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from e16_baselines import COLUMNS, GATE_LINE, Repetitions, clean, errors, file_sha256, first_line, flops, measure, os_kernel_lines, reference

ROWS = ["flashinfer", "flashinfer_epilogue_fused", "flashinfer_fp8kv"]   # the official rows: the default of --rows
MORE_ROWS = ["flashinfer_fp16", "flashinfer_fmha_v2", "flashinfer_fmha_v2_direct"]   # only if --rows names them
PAGE = 16   # --probe-fp8: tokens per page of the paged wrapper's K and V
REQUIREMENTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "e16_flashinfer_requirements.txt")

# The attention variant that the user writes for the fused o * a + b (GPU code). The library's own softmax attention (DefaultAttention in flashinfer/attention/variants.cuh) without its options, and
# with one more step in the output hook, which gets the fp32 output before it is rounded to bf16.
AFFINE_VARIANT = r"""
struct AffineAttention : AttentionVariantBase {
  static constexpr bool use_softmax = true;
  uint32_t qo_len, kv_len, window_left;
  float sm_scale_log2, alpha, beta;

  template <typename Params>
  __device__ __host__ AffineAttention(const Params& params, uint32_t batch_idx, uint8_t* smem_ptr) {
    qo_len = params.get_qo_len(batch_idx);
    kv_len = params.get_kv_len(batch_idx);
    window_left = kv_len;
    sm_scale_log2 = params.sm_scale * math::log2e;
    alpha = params.alpha;
    beta = params.beta;
  }

  REGISTER_OUTPUT_TRANSFORM(params, output, batch_idx, qo_idx, qo_head_idx, m, d, scale, {
    float d_rcp = (m != -math::inf) ? math::ptx_rcp(d) : 0.f;
    return output * d_rcp * alpha + beta;
  })
};
"""


def kernels_of(fn):
    """The full names of the kernels of one call, from CUPTI through torch.profiler (e16_baselines.py cuts them to 70 characters; here the template arguments say which tile and types ran)."""
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA and not e.name.startswith(("Memcpy", "Memset"))]


def tile_of(names):
    """(queries, keys, warps) of the attention kernel. fa2: KernelTraits<mask, CTA_TILE_Q, NUM_MMA_Q, NUM_MMA_KV, NUM_MMA_D_QK, NUM_MMA_D_VO, NUM_WARPS_Q, NUM_WARPS_KV, ...>, one MMA being 16 queries or keys, NUM_MMA_KV per warp of keys."""
    for name in names:
        found = re.search(r"KernelTraits<\s*\(?[^,]*,((?:\s*\(?(?:unsigned int\)?)?\s*\d+u?l*\s*,){7})", name)
        if found:
            tile_q, _, mma_kv, _, _, warps_q, warps_kv = (int(x) for x in re.findall(r"\d+", found.group(1)))
            return tile_q, 16 * mma_kv * warps_kv, warps_q * warps_kv
        found = re.search(r"fmha_v2_flash_attention_\w+?_(\d+)_(\d+)_S_", name)   # the kernels of fmha_v2 have the tile in their names; blocks of 4 warps
        if found:
            return int(found.group(1)), int(found.group(2)), 4
    return "", "", ""


def nvcc_options():
    """The nvcc options with which the library compiles its kernels now, from its own functions. It stops the program if they make a debug build, whose times and instruction counts mean nothing:
    FLASHINFER_JIT_VERBOSE=1 turns that on too, unless FLASHINFER_JIT_DEBUG=0 is set (gen_jit_spec in flashinfer/jit/core.py)."""
    from flashinfer.jit import core, cpp_ext
    options = [x for x in cpp_ext.build_cuda_cflags([], core.gen_jit_spec("e16_options_only", []).extra_cuda_cflags) if not x.startswith("$")]
    debug = [x for x in options if x in ("-g", "--debug", "-G", "--device-debug", "-O0")]
    if debug:
        raise SystemExit(f"FlashInfer would compile a debug build ({' '.join(debug)}), which must not be timed: unset FLASHINFER_JIT_DEBUG and FLASHINFER_JIT_VERBOSE, or set FLASHINFER_JIT_DEBUG=0, "
                         "which leaves only the printing of FLASHINFER_JIT_VERBOSE=1. FLASHINFER_EXTRA_CUDAFLAGS can hold such options too")
    return options


def needed_modules(selected, dims, dev, tries):
    """(row, D) -> the library's description (JitSpec) of the module of kernels that the row needs; nothing is compiled or loaded. The library names the module itself: while FLASHINFER_DISABLE_JIT is set,
    the call that would compile it raises MissingJITCacheError with the description. The calls are those of main(), for one request, or those of --probe-fp8 (tries)."""
    from flashinfer.jit import MissingJITCacheError
    if shutil.which("ninja") is None:
        raise SystemExit("ninja is not in PATH, and the library compiles with it: add the bin folder of the environment with FlashInfer")
    if "FLASHINFER_DISABLE_JIT" in os.environ:
        raise SystemExit("unset FLASHINFER_DISABLE_JIT: with it the library refuses the modules of its own cache too")
    workspace, offsets, modules = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev), torch.tensor([0, 512], dtype=torch.int32, device=dev), {}

    def ask(name, d):
        if name == "flashinfer_epilogue_fused":
            flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD", backend="fa2", jit_args=(
                f"e16_affine_bf16_d{d}", torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.int32, d, d, [], [], ["sm_scale", "alpha", "beta"], ["double", "double", "double"],
                "AffineAttention", AFFINE_VARIANT))
            return
        fp8, q_type, other = name == "flashinfer_fp8kv", torch.float16 if name == "flashinfer_fp16" else torch.bfloat16, name.startswith("flashinfer_fmha_v2")
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD")
        wrapper.plan(offsets, offsets, 1, 1, d, q_data_type=q_type, kv_data_type=torch.float8_e4m3fn if fp8 else q_type, use_token_head_sf=fp8, use_fp16_qk_reduction=other)
        if other and wrapper._backend == "fmha_v2":   # its plan() needs no module: the call makes it
            flashinfer.prefill.get_trtllm_fmha_v2_module("CONTIGUOUS_Q_KV", torch.bfloat16, None)

    wanted = [((name, d), lambda name=name, d=d: ask(name, d)) for d in dims for name in selected]
    wanted += {(t["name"], t["d"]): ((t["name"], t["d"]), lambda t=t: fp8_try(workspace, dev, **dict(t, seq=512, bh=1))) for t in tries}.values()
    os.environ["FLASHINFER_DISABLE_JIT"] = "1"
    for (name, d), call in wanted:
        try:
            call()
        except MissingJITCacheError as e:
            modules[name, d] = e.spec
        else:
            raise SystemExit(f"{name}, D={d}: the library has this module already compiled (package flashinfer-jit-cache?). The kernels of this program must come from its own compilation: remove that package")
    del os.environ["FLASHINFER_DISABLE_JIT"]
    return modules


def fp8_tries(configurations):
    """What --probe-fp8 asks for: every configuration from both wrappers, and two controls that show that the probe can see a kernel: D = 256 with 8 queries per request, a shape for which the library has the
    kernel with both products in FP8 (its paged wrapper lets it run on compute capability 12.0 only), and the same paged call with a bf16 query, which runs everywhere."""
    e4m3 = torch.float8_e4m3fn
    tries = [dict(name=f"flashinfer_fp8q_{wrapper}", paged=wrapper == "paged", d=d, seq=seq, bh=bh, queries=0, causal=causal, q_type=e4m3)
             for wrapper in ("ragged", "paged") for d, seq, bh, causal in configurations]
    seq, bh = min((seq, bh) for _, seq, bh, _ in configurations)
    tries.append(dict(name="flashinfer_fp8q_control_d256_q8", paged=True, d=256, seq=seq, bh=bh, queries=8, causal=False, q_type=e4m3))
    tries.append(dict(name="flashinfer_fp8q_control_bf16q", paged=True, d=configurations[0][0], seq=seq, bh=bh, queries=0, causal=False, q_type=torch.bfloat16))
    return tries


def fp8_try(workspace, dev, name, paged, d, seq, bh, queries, causal, q_type):
    """One attention with K and V in e4m3, Q in q_type and a bf16 output, as a user asks the wrapper for it: plan(), and the call as a function. queries: per request, 0 = as many as keys. All scales are 1."""
    queries = queries or seq
    q, k, v = (torch.randn(bh * n, 1, d, device=dev).to(t) for n, t in ((queries, q_type), (seq, torch.float8_e4m3fn), (seq, torch.float8_e4m3fn)))
    o = torch.empty(bh * queries, 1, d, dtype=torch.bfloat16, device=dev)
    q_offsets, kv_offsets = (torch.arange(0, bh + 1, dtype=torch.int32, device=dev) * n for n in (queries, seq))
    types = dict(causal=causal, q_data_type=q_type, kv_data_type=torch.float8_e4m3fn, o_data_type=torch.bfloat16)
    if paged:   # K and V are contiguous, so their pages are views: page i is the i-th block of PAGE tokens
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD")
        wrapper.plan(q_offsets, kv_offsets // PAGE, torch.arange(bh * seq // PAGE, dtype=torch.int32, device=dev), torch.full((bh,), PAGE, dtype=torch.int32, device=dev), 1, 1, d, PAGE, **types)
        call = lambda: wrapper.run(q, (k.view(-1, PAGE, 1, d), v.view(-1, PAGE, 1, d)), out=o)   # noqa: E731
    else:
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD")
        wrapper.plan(q_offsets, kv_offsets, 1, 1, d, **types)
        call = lambda: wrapper.run(q, k, v, out=o)   # noqa: E731
    return wrapper, call, (q.view(1, bh, queries, d), k.view(1, bh, seq, d), v.view(1, bh, seq, d)), o


def message_of(e):
    """The library's own message in one line, with the place that raised it; for an assertion without a message, its condition. Paths begin inside site-packages."""
    place = traceback.extract_tb(e.__traceback__)[-1]
    text = " ".join(str(e).split()) or " ".join(" ".join(linecache.getline(place.filename, n) for n in range(place.lineno, (place.end_lineno or place.lineno) + 1)).split())
    return re.sub(r"/[^ ]*site-packages/", "", f"{type(e).__name__} ({place.filename}:{place.lineno}): {text}")[:700]


def probe_fp8(tries, w, f, gpu, dev):
    """--probe-fp8: one line per try. No time is measured. If a kernel runs, its names and the error against the fp32 attention of its inputs are in the line."""
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    for t in tries:
        row = {"gpu": gpu, "variant": t["name"], "d": t["d"], "seq": t["seq"], "bh": t["bh"], "causal": int(t["causal"]), "blocks": 0, "kernels": 0}
        asked = f"FlashInfer {flashinfer.__version__}; Q {str(t['q_type'])[6:]}; {t['queries'] or t['seq']} queries per request"
        try:
            torch.manual_seed(0)
            wrapper, call, (q, k, v), o = fp8_try(workspace, dev, **t)
            asked += f"; backend {wrapper._backend}"
            names = kernels_of(call)
            heads = [0, t["bh"] - 1] if t["bh"] > 1 else [0]
            mx, mean = errors(o.reshape(q.shape), reference(q, k, v, t["causal"], heads), heads)
            tile_q, tile_kv, warps = tile_of(names)
            row.update(kernels=len(names), kernel_facts=clean(" ; ".join(names)), max_abs_err=f"{mx:.6g}", mean_abs_err=f"{mean:.6g}", block_q=tile_q, block_kv=tile_kv, num_warps=warps, note="ran; not timed")
        except Exception as e:  # noqa: BLE001
            row["note"] = clean("REFUSED: " + message_of(e))
        row["schedule"] = clean(asked)
        w.writerow([row.get(c, "") for c in COLUMNS])
        f.flush()
        print(" ".join(str(row.get(c, "")) for c in ("variant", "d", "seq", "bh", "causal", "kernels", "mean_abs_err", "note")), flush=True)
        torch.cuda.empty_cache()


def why_compile(spec):
    """Why the library would compile this module now, or None if the cache has it. Ninja answers, as in the library: a module is up to date if the command lines (options, paths of the compilers), the sources
    and all headers are those of its compilation. -n: nothing is compiled here."""
    if not spec.is_compiled:
        return "it is not in the cache"
    spec.write_ninja()
    r = subprocess.run(["ninja", "-C", str(spec.build_dir), "-f", str(spec.ninja_path), "-n", "-d", "explain"], capture_output=True, text=True)
    if r.returncode == 0 and "no work to do" in r.stdout:
        return None
    reasons = [x for x in (r.stderr + r.stdout).splitlines() if "explain" in x or "error" in x]
    return "the one in the cache was compiled in another way: " + (reasons[0].replace(f"{spec.build_dir}{os.sep}", "") if reasons else "ninja would compile it again")


def module_facts(spec):
    """Checksums of a compiled module, and the compilers that made it, read from the module itself: nvcc's version from the GPU code (cuobjdump of the same toolkit extracts it), the host compiler's from
    the comment that it writes into its object files. The checksum of the instructions covers the executable sections of the GPU code, one per kernel or function: it stays the same if the module is compiled
    again in the same way. The one of the library does not, because nvcc writes names into the string tables that are new in every compilation."""
    from flashinfer.jit import cpp_ext
    cuobjdump = shutil.which("cuobjdump", path=os.path.join(cpp_ext.get_cuda_path(), "bin") + os.pathsep + os.environ.get("PATH", ""))
    if cuobjdump is None:
        raise SystemExit("cuobjdump is neither in the bin folder of CUDA_HOME nor in PATH: it is needed for the checksum of the GPU code")
    library = spec.jit_library_path
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([cuobjdump, "--extract-elf", "all", str(library)], cwd=folder, check=True, capture_output=True)
        codes = [open(os.path.join(folder, x), "rb").read() for x in os.listdir(folder)]
    nvcc = {x.decode() for code in codes for x in re.findall(rb"Cuda compilation tools, release [^\0]+|Build cuda_[^\0]+", code)}
    host = {x.decode() for path in spec.get_object_paths() for x in re.findall(rb"(?:GCC: \(|clang version )[^\0]+", path.read_bytes())}
    instructions = []
    for code in codes:   # 64-bit ELF: the table of the section headers; per section: name, type, flags (4: executable), address, offset, size
        table, (size, count) = struct.unpack_from("<Q", code, 0x28)[0], struct.unpack_from("<HH", code, 0x3A)
        for _, _, flags, _, at, length in (struct.unpack_from("<IIQQQQ", code, table + i * size) for i in range(count)):
            if flags & 4:
                instructions.append(hashlib.sha256(code[at:at + length]).hexdigest())
    checksum = hashlib.sha256("".join(sorted(instructions)).encode()).hexdigest()
    return (f"{spec.name}; library {library.stat().st_size} bytes sha256 {file_sha256(library)}; instructions of {len(instructions)} GPU functions, sha256 {checksum}; "
            f"compiled by nvcc: {', '.join(sorted(nvcc, reverse=True)) or 'unknown'}; host compiler: {', '.join(sorted(host)) or 'unknown'}")


def cached_libraries():
    """Every compiled library in the library's cache with its time stamp: the same before and after a run in which nothing was compiled."""
    from flashinfer.jit import env
    return {str(path): path.stat().st_mtime_ns for path in env.FLASHINFER_JIT_DIR.glob("*/*.so")}


def header_lines(inputs, options, facts, probe):
    from flashinfer import _build_meta
    from flashinfer.jit import cpp_ext, env
    props = torch.cuda.get_device_properties(0)
    lines = ["# experiment: E16 forward attention, FlashInfer", f"# date: {datetime.datetime.now().isoformat(timespec='seconds')}"]
    lines += os_kernel_lines()
    lines.append(f"# gpu: {props.name}, cc {props.major}.{props.minor}, {props.multi_processor_count} SMs, {props.total_memory // 2**20} MiB")
    lines.append(f"# library: FlashInfer, tag v{_build_meta.__version__}, commit {_build_meta.__git_commit__}")
    lines.append(f"# torch: {torch.__version__}, commit {torch.version.git_version}, cuda {torch.version.cuda}; python {platform.python_version()}")
    installed = {re.sub(r"[-_.]+", "-", x.metadata["Name"]).lower(): x.version for x in importlib.metadata.distributions()}
    with open(REQUIREMENTS) as f:
        pinned = dict(line.strip().split("==") for line in f if "==" in line and not line.startswith("#"))
    lines.append("# packages: " + "; ".join(f"{name} {version}" for name, version in sorted(installed.items())))
    lines.append(f"# packages against {os.path.basename(REQUIREMENTS)} (sha256 {file_sha256(REQUIREMENTS)}): " + ("; ".join(
        f"{name} {installed.get(name, 'not installed')} instead of {pinned.get(name, 'none')}" for name in sorted(installed.keys() | pinned.keys())
        if installed.get(name) != pinned.get(name)) or "no difference"))
    host = os.environ.get("CC", "g++")
    lines.append(f"# compilers set now: nvcc {cpp_ext.get_cuda_version()} in {cpp_ext.get_cuda_path()}; host compiler {host}: "
                 + clean(subprocess.run([host, "--version"], capture_output=True, text=True).stdout.partition("\n")[0]))
    lines.append("# nvcc options of the library's kernels: " + " ".join(options))
    lines.append("# environment: " + "; ".join(f"{name}={value}" for name, value in sorted(os.environ.items()) if name.startswith("FLASHINFER_")))
    lines.append(f"# modules: compiled before this run (--compile-only), in {env.FLASHINFER_JIT_DIR}; ninja finds them up to date with the options, compilers and sources of now")
    lines += [f"# module {name} D={d}: {text}" for (name, d), text in facts.items()]
    try:
        smi = subprocess.run(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0], "--query-gpu=driver_version,clocks.sm,clocks.max.sm,power.limit", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        lines.append(f"# nvidia-smi (driver, sm clock now, max sm clock, power limit): {smi}")
    except Exception:  # noqa: BLE001
        pass
    if probe:
        lines.append("# --probe-fp8: Q, K and V in e4m3 (both products on the FP8 tensor cores), bf16 output, normally distributed values, scales of 1. One call per line, NOT TIMED. kernels = 0 and a note that "
                     f"begins with REFUSED: the library's own message. The paged wrapper gets the same contiguous K and V as pages of {PAGE} tokens")
        lines.append("# controls: flashinfer_fp8q_control_d256_q8 is a shape for which the library has a kernel with both products in FP8 (its paged wrapper lets it run on compute capability 12.0 only); "
                     "flashinfer_fp8q_control_bf16q is the paged call with a bf16 query, which must run everywhere")
        return lines
    lines.append("# input: the files e16_input_d<D>_s<S>_bh<BH>.bin of the FKL program (bf16 Q, K, V; e4m3 K and V with fp32 per-token scales); every row reads views of (BH, S, D) contiguous tensors, no copy "
                 "unless a line below says so; time = per call from blocks of back-to-back calls between two CUDA events, single = one synchronised call; warm-up before; fp32 accumulation inside the kernels")
    lines.append(GATE_LINE)
    lines.append("# preparation: outside the timed call and not in prep_us_per_call: workspace, wrapper, plan() (its time is in the column schedule, 'plan() <ms> ms') and the compilation of the kernels; the output "
                 "buffer exists before timing")
    names = {name for name, _ in facts}
    if "flashinfer_fp16" in names:
        lines.append("# flashinfer_fp16: Q, K and V are the file's bf16 values rounded to fp16, made once before the timing; fp16 output; its error is against the fp32 attention of these fp16 values")
    if "flashinfer_fmha_v2" in names:
        lines.append("# flashinfer_fmha_v2: the library copies K and V into one tensor in every call, inside the time (torch.stack in its run()); use_fp16_qk_reduction=True only lets it choose this kernel, which "
                     "accumulates in fp32 for bf16")
    if "flashinfer_fmha_v2_direct" in names:
        lines.append("# flashinfer_fmha_v2_direct: K and V are interleaved per token, (tokens, 2, heads, D), copied once before the timing; the time of that copy is in the column schedule")
    lines.append(f"# ORDER: the selected rows, in the order {', '.join(ROWS + MORE_ROWS)}, are rotated by (configuration index + --rotate) mod the number of rows")
    for path, size, digest in inputs:
        lines.append(f"# input file: {path} {size} bytes sha256 {digest}")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="the CSV")
    ap.add_argument("--compile-only", action="store_true", help="compile the modules of the selected --rows and --dims into the library's cache and end; no timing, no CSV, no input files")
    ap.add_argument("--dims", default="64,128")
    ap.add_argument("--seqs", default="512,1024,2048,4096,8192")
    ap.add_argument("--tokens", type=int, default=262144, help="BH x S of every configuration")
    ap.add_argument("--bh", type=int, default=0, help="fixed number of heads for every S (0: tokens / S)")
    ap.add_argument("--min-bh", type=int, default=4)
    ap.add_argument("--causal", default="0,1")
    ap.add_argument("--rows", default=",".join(ROWS), help=f"the default is the first three rows; {', '.join(MORE_ROWS)} run only if they are named here")
    ap.add_argument("--probe-fp8", action="store_true", help="no timing, no input files: ask for the attention with Q, K and V in e4m3 in every configuration, one line per try (with --compile-only: its modules)")
    ap.add_argument("--iters", type=int, default=15, help="blocks, and single calls")
    ap.add_argument("--block-ms", type=float, default=20.0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--warmup-ms", type=float, default=300.0, help="the warm-up lasts at least this much GPU time")
    ap.add_argument("--rotate", type=int, default=0, help="offset of the order of the rows")
    ap.add_argument("--profile", action="store_true", help="no timing, one call per row in an NVTX range 'E16 <variant> D=<d> S=<seq> causal=<0|1>', for Nsight Compute (ncu --nvtx --nvtx-include 'regex:E16.*/')")
    ap.add_argument("--epi-a", type=float, default=1.25)
    ap.add_argument("--epi-b", type=float, default=0.5)
    ap.add_argument("--input-dir", help="the folder of the input files e16_input_d<D>_s<S>_bh<BH>.bin of the FKL program")
    a = ap.parse_args()
    if not a.compile_only and not (a.out and (a.input_dir or a.probe_fp8)):
        ap.error("--out and --input-dir are required (--compile-only goes without them, --probe-fp8 without --input-dir)")
    selected = a.rows.split(",")
    if not set(selected) <= set(ROWS + MORE_ROWS):
        raise SystemExit(f"--rows: {', '.join(sorted(set(selected) - set(ROWS + MORE_ROWS)))} is not one of {', '.join(ROWS + MORE_ROWS)}")
    options = nvcc_options()
    dims, seqs = [int(x) for x in a.dims.split(",")], [int(x) for x in a.seqs.split(",")]
    dev = torch.device("cuda", 0)
    gpu = torch.cuda.get_device_name(0)
    if any(name.startswith("flashinfer_fmha_v2") for name in selected) and torch.cuda.get_device_properties(0).major != 12:
        raise SystemExit("the rows flashinfer_fmha_v2 and flashinfer_fmha_v2_direct need compute capability 12.x: the library has no fmha_v2 kernels for the others that this program is for")
    tries = fp8_tries([(d, seq, a.bh if a.bh > 0 else max(a.min_bh, a.tokens // seq), bool(int(x))) for d in dims for seq in seqs for x in a.causal.split(",")]) if a.probe_fp8 else []
    if a.probe_fp8:
        selected = []

    # ---- the modules of kernels: --compile-only compiles them; every other run only goes on if the cache has all of them
    modules = needed_modules(selected, dims, dev, tries)
    missing = {key: why for key, why in ((key, why_compile(spec)) for key, spec in modules.items()) if why}
    if a.compile_only:
        for (name, d), spec in modules.items():
            why = why_compile(spec)   # asked again, because two rows can need the same module
            t = time.perf_counter()
            spec.build_and_load()   # the library's own function, which plan() calls: nothing to compile if the module is up to date
            done = f"compiled in {time.perf_counter() - t:.0f} s ({why})" if why else "was in the cache"
            print(f"{name} D={d}: {done}; {module_facts(spec)}", flush=True)
        return
    if missing:
        raise SystemExit("A timed run must not compile. Run the same command with --compile-only first; the library would compile now:\n"
                         + "\n".join(f"  {name} D={d}: module {modules[name, d].name}: {why}" for (name, d), why in missing.items()))
    facts = {key: module_facts(spec) for key, spec in modules.items()}
    before = cached_libraries()
    if a.probe_fp8:
        with open(a.out, "w", newline="") as f:
            for line in header_lines([], options, facts, True):
                f.write(line + "\n")
            w = csv.writer(f)
            w.writerow(COLUMNS)
            probe_fp8(tries, w, f, gpu, dev)
        if cached_libraries() != before:
            raise SystemExit(f"{a.out}: a module was compiled during this run")
        return

    # every configuration's input file is checked and hashed before the CSV is opened: a missing file must not leave a partial CSV
    inputs = []
    for d in dims:
        for seq in seqs:
            bh = a.bh if a.bh > 0 else max(a.min_bh, a.tokens // seq)
            path = os.path.join(a.input_dir, f"e16_input_d{d}_s{seq}_bh{bh}.bin")
            size = 10 * bh * seq * d + 16 * bh * seq
            if not os.path.isfile(path) or os.path.getsize(path) != size:
                raise SystemExit(f"{path}: missing or not {size} bytes (run an FKL E16 program with E16_INPUT_DIR={a.input_dir} first)")
            inputs.append((path, size, file_sha256(path)))

    with open(a.out, "w", newline="") as f, Repetitions(a.out) as repetitions:
        for line in header_lines(inputs, options, facts, False):
            f.write(line + "\n")
        w = csv.writer(f)
        w.writerow(COLUMNS)
        config_index = 0
        wrappers = []   # every wrapper lives until the end of the program (the libraries of compiled kernels stay loaded)
        for d in dims:
            # ---- what the user makes once: the workspace and one wrapper per case. The third one loads the variant (one module per D, because D is a template argument)
            workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
            plain = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD")
            fp8kv = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD")
            affine, fp16, fmha, failed = None, None, None, {}
            if "flashinfer_fp16" in selected:
                fp16 = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD")
            if "flashinfer_fmha_v2" in selected:
                fmha = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD")
            if "flashinfer_epilogue_fused" in selected:
                try:
                    # name of the module, types of Q, K and V, O and the index arrays, D of Q and K, D of V, the extra tensors (none) and their types, the extra scalars and their types, name and text of the variant
                    jit_args = (f"e16_affine_bf16_d{d}", torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.int32, d, d, [], [], ["sm_scale", "alpha", "beta"], ["double", "double", "double"],
                                "AffineAttention", AFFINE_VARIANT)
                    affine = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, kv_layout="NHD", backend="fa2", jit_args=jit_args)
                except Exception as e:  # noqa: BLE001
                    failed["flashinfer_epilogue_fused"] = e
                    print(f"flashinfer_epilogue_fused, D={d}: {e}", flush=True)
            wrappers += [plain, fp8kv, affine, fp16, fmha]
            for seq in seqs:
                bh = a.bh if a.bh > 0 else max(a.min_bh, a.tokens // seq)
                # the inputs of the FKL program, read from its file (the layout is in the docstring of e16_baselines.py; the int8 K and V are not used here)
                n, tokens = bh * seq * d, bh * seq
                raw = torch.from_file(os.path.join(a.input_dir, f"e16_input_d{d}_s{seq}_bh{bh}.bin"), shared=False, size=10 * n + 16 * tokens, dtype=torch.uint8)
                part, at = {}, 0
                for name, size in (("q", 2 * n), ("k", 2 * n), ("v", 2 * n), ("k8", n), ("ks", 4 * tokens), ("v8", n), ("vs", 4 * tokens), ("kf8", n), ("kf8s", 4 * tokens), ("vf8", n), ("vf8s", 4 * tokens)):
                    part[name] = raw[at:at + size]
                    at += size
                q4, k4, v4 = (part[name].view(torch.bfloat16).reshape(1, bh, seq, d).to(dev) for name in ("q", "k", "v"))
                kf4, vf4 = (part[name].view(torch.float8_e4m3fn).reshape(1, bh, seq, d).to(dev) for name in ("kf8", "vf8"))
                ks4, vs4 = (part[name].view(torch.float32).reshape(1, bh, seq).to(dev) for name in ("kf8s", "vf8s"))
                del raw, part
                # the same memory as FlashInfer's ragged batch of BH requests with one head: (tokens, heads, D), and (tokens, heads) for the scales
                q, k, v, kf8, vf8 = (x.view(tokens, 1, d) for x in (q4, k4, v4, kf4, vf4))
                ks, vs = ks4.view(tokens, 1), vs4.view(tokens, 1)
                o = torch.empty(tokens, 1, d, dtype=torch.bfloat16, device=dev)
                qh, kh, vh = (x.to(torch.float16) if fp16 else None for x in (q, k, v))
                oh = torch.empty(tokens, 1, d, dtype=torch.float16, device=dev) if fp16 else None
                kv = torch.empty(tokens, 2, 1, d, dtype=torch.bfloat16, device=dev) if "flashinfer_fmha_v2_direct" in selected else None
                for causal in [bool(int(x)) for x in a.causal.split(",")]:
                    heads = [0, bh - 1] if bh > 1 else [0]   # the first and the last head, as the FKL program
                    ref = reference(q4, k4, v4, causal, heads)
                    ref_epi = ref * a.epi_a + a.epi_b
                    with sdpa_kernel(SDPBackend.MATH):
                        ref_fp8 = F.scaled_dot_product_attention(q4[:, heads].float(), kf4[:, heads].float() * ks4[:, heads, :, None], vf4[:, heads].float() * vs4[:, heads, :, None], is_causal=causal)
                    ref_fp16 = reference(*(x.view(1, bh, seq, d) for x in (qh, kh, vh)), causal, heads) if fp16 else None

                    def emit(name, position, **values):
                        row = {"gpu": gpu, "variant": name, "d": d, "seq": seq, "bh": bh, "causal": int(causal), "position": position}
                        row.update(values)
                        w.writerow([row.get(c, "") for c in COLUMNS])
                        f.flush()
                        print(" ".join(str(row.get(c, "")) for c in COLUMNS[:19] + ["note"]), flush=True)

                    def run(name, wrapper, plan, fn, ref_for, position):
                        try:
                            if name in failed:
                                raise failed[name]
                            plan()    # the first one of a type and D loads the module; the second one is timed for the column schedule
                            torch.cuda.synchronize()
                            t = time.perf_counter()
                            plan()
                            torch.cuda.synchronize()
                            plan_ms = (time.perf_counter() - t) * 1e3
                            info, split = getattr(wrapper, "_plan_info", None), ""   # fa2: PrefillPlanInfo::ToVector of scheduler.cuh: [0] blocks, [3] queries per block, [14] the keys are split
                            if wrapper is None:
                                schedule = f"FlashInfer {flashinfer.__version__} trtllm_fmha_v2_prefill; no plan; K and V interleaved in {plan_ms:.3f} ms, once and outside the timed call"
                            elif info is None:
                                schedule = f"FlashInfer {flashinfer.__version__} backend {wrapper._backend}; plan() {plan_ms:.3f} ms, once and outside the timed call"
                            else:
                                split = int(info[14])
                                schedule = f"FlashInfer {flashinfer.__version__} backend {wrapper._backend}; {info[0]} blocks of {info[3]} queries; plan() {plan_ms:.3f} ms, once and outside the timed call"
                            out = fn()
                            if a.profile:
                                torch.cuda.synchronize()
                                with torch.cuda.nvtx.range(f"E16 {name} D={d} S={seq} causal={int(causal)}"):
                                    fn()
                                    torch.cuda.synchronize()
                                emit(name, position, blocks=0, schedule=clean(schedule), split_kv=split, note="profile run: one call in an NVTX range, not timed")
                                return
                            ms, lo, hi, single, reps, t0, t1, per_call, gate = measure(fn, a.warmup, a.iters, a.block_ms, a.warmup_ms)
                            gate["note"] = clean(gate["note"])
                            mx, mean = errors(out.reshape(1, bh, seq, d), ref_for, heads)
                            try:
                                names = kernels_of(fn)
                                kernels, facts = len(names), " ; ".join(names)
                            except Exception as e:  # noqa: BLE001
                                names, kernels, facts = [], -1, f"profiler failed: {type(e).__name__}"
                            block_q, block_kv, warps = tile_of(names)
                            emit(name, position, blocks=a.iters, calls_per_block=reps, t_start_ms=t0, t_end_ms=t1, time_ms_median=f"{ms:.5f}", time_ms_min=f"{lo:.5f}", time_ms_max=f"{hi:.5f}",
                                 single_ms_median=f"{single:.5f}", tflops_median=f"{flops(bh, seq, d, causal) / (ms * 1e-3) / 1e12:.3f}", max_abs_err=f"{mx:.6g}", mean_abs_err=f"{mean:.6g}", kernels=kernels,
                                 kernel_facts=clean(facts), schedule=clean(schedule), block_q=block_q, block_kv=block_kv, num_warps=warps, split_kv=split, prep_us_per_call="none", **gate)
                            repetitions.write(name, d, seq, causal, per_call, reps)
                        except Exception as e:  # noqa: BLE001
                            emit(name, position, blocks=0, note=clean(first_line(e)))
                            torch.cuda.empty_cache()

                    # ---- the library's calls, written out: per case the plan (once per configuration, outside the timing) and the timed call
                    offsets = torch.arange(0, tokens + 1, seq, dtype=torch.int32, device=dev)   # where every request starts: BH requests of S tokens, the same for Q and for K and V
                    sm_scale = 1.0 / math.sqrt(d)   # the library's own default; a variant of the user takes it as one of its scalars, and the function trtllm_fmha_v2_prefill as an argument
                    lengths = torch.full((bh,), seq, dtype=torch.int32, device=dev)   # keys per request, for trtllm_fmha_v2_prefill

                    def plan_plain():
                        plain.plan(offsets, offsets, 1, 1, d, causal=causal, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)

                    def call_plain():
                        return plain.run(q, k, v, out=o)

                    def plan_affine():
                        affine.plan(offsets, offsets, 1, 1, d, causal=causal, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)

                    def call_affine():
                        return affine.run(q, k, v, sm_scale, a.epi_a, a.epi_b, out=o)

                    def plan_fp8kv():
                        fp8kv.plan(offsets, offsets, 1, 1, d, causal=causal, q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn, use_token_head_sf=True)

                    def call_fp8kv():
                        return fp8kv.run(q, kf8, vf8, kv_cache_sf=(ks, vs), out=o)

                    def plan_fp16():
                        fp16.plan(offsets, offsets, 1, 1, d, causal=causal, q_data_type=torch.float16, kv_data_type=torch.float16)

                    def call_fp16():
                        return fp16.run(qh, kh, vh, out=oh)

                    def plan_fmha():
                        fmha.plan(offsets, offsets, 1, 1, d, causal=causal, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, use_fp16_qk_reduction=True)

                    def call_fmha():
                        return fmha.run(q, k, v, out=o)

                    def interleave():   # the direct function has no plan, but it needs K and V in one tensor
                        torch.stack((k, v), dim=1, out=kv)

                    def call_fmha_direct():
                        return flashinfer.trtllm_fmha_v2_prefill((q, kv), "CONTIGUOUS_Q_KV", workspace, lengths, seq, seq, sm_scale, 1.0, bh, offsets, offsets, out=o,
                                                                 mask_mode="causal" if causal else "padding")

                    rows = [("flashinfer", plain, plan_plain, call_plain, ref), ("flashinfer_epilogue_fused", affine, plan_affine, call_affine, ref_epi), ("flashinfer_fp8kv", fp8kv, plan_fp8kv, call_fp8kv, ref_fp8),
                            ("flashinfer_fp16", fp16, plan_fp16, call_fp16, ref_fp16), ("flashinfer_fmha_v2", fmha, plan_fmha, call_fmha, ref),
                            ("flashinfer_fmha_v2_direct", None, interleave, call_fmha_direct, ref)]
                    rows = [row for row in rows if row[0] in selected]
                    shift = (config_index + a.rotate) % len(rows)
                    for position, (name, wrapper, plan, fn, ref_for) in enumerate(rows[shift:] + rows[:shift], 1):
                        run(name, wrapper, plan, fn, ref_for, position)
                    config_index += 1
                del q, k, v, qh, kh, vh, oh, kv, kf8, vf8, ks, vs, o, q4, k4, v4, kf4, vf4, ks4, vs4
                torch.cuda.empty_cache()
    if cached_libraries() != before:
        raise SystemExit(f"{a.out}: a module was compiled during this run, so its times do not count")


if __name__ == "__main__":
    main()
