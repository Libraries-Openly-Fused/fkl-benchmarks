"""mock: the 46 runs of a complete RTX 5050 window in order (6 of the checks, 24 timed, 8 nsys, 8 ncu), each with its command. verify_order.py <window-console.txt> <window folder> <test>"""
import re, sys
con, out, test = sys.argv[1:4]; M = "/home/oscar/tfkl-bench/scratch/blackwell/official-4090/run5050-cd1780de/mock"; P = [('fkl', 'e16-attention', 'e16_attention_cu'), ('cudnn', 'e16-cudnn', 'e16_cudnn_cu'), ('cutlass', 'e16-cutlass', 'e16_cutlass_cu'), ('fp8', 'e16-fp8', 'e16_fp8_cu'), ('fp8cutlass', 'e16-fp8-cutlass', 'e16_fp8_cutlass_cu'), ('fp8py', 'e16-fp8-baselines', ''), ('pyplain', 'e16-baselines', ''), ('fi', 'e16-flashinfer', '')]; D = {p: d for p, d, _ in P}; B = {p: b for p, _, b in P}; ALL = [p for p, _, _ in P]; K = " --tokens 65536 --input-dir " + M; PY = M + "/bin/venv/python " + M + "/pytorch-attention/"
NS = M + "/bin/nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=false -o "
NC = M + "/bin/ncu --section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --cache-control all --clock-control base --target-processes "
NAMES = "--kernel-name-base demangled --kernel-name regex:launchDPP_Kernel|affineBf16|dequantKVe4m3x16|dequantQKVe4m3x16|attention_kernel_batched_impl "
def cmd(p, r, tool="", ncu=False):
    if B[p]: return ("env" if p in ("fkl", "fp8") else "/usr/bin/env") + f" E16_ROTATE={r} E16_TOKENS=65536 E16_INPUT_DIR={M}/inputs " + (f"E16_FP8_INPUT_DIR={M}/fp8-inputs " if p.startswith("fp8") else "") + ("E16_DIMS=64 E16_SEQS=512 E16_CAUSAL=0 E16_PROFILE=1 " if ncu else "") + tool + f"{M}/bin/ok/{B[p]}"
    c = {"fp8py": f"{PY}e16_fp8_baselines.py --out e16_fp8_baselines.csv --rows cudnn_fp8_python,flashattn4_fp8in,flashattn4_fp8in_compiled --rotate {r} --plan-choices {out}/plan-choices-fp8.tsv{K}/fp8-inputs",
         "pyplain": f"{PY}e16_baselines.py --out e16_baselines.csv --rotate {r} --backends cudnn_python,flash_attn4 --plan-choices {out}/plan-choices.tsv{K}/inputs",
         "fi": f"{M}/bin/venv-fi/python -W ignore {M}/fi-src/e16_flashinfer.py --out e16_flashinfer.csv --rotate {r}{K}/inputs"}[p]
    return tool + c + (" --dims 64 --seqs 512 --causal 0 --profile" if ncu else "")
exp = [(f"check/check-pass{r + 1}", f"{PY}e16_baselines.py --out e16_baselines_check.csv --rotate {r} --backends flash_attn4,cudnn_python --plans all --iters 7 --warmup-ms 100{K}/inputs") for r in (0, 1, 2)]
exp += [(f"check/check8-pass{r + 1}", f"{PY}e16_fp8_baselines.py --out e16_fp8_check.csv --rows cudnn_fp8_python,flashattn4_fp8in --rotate {r} --plans all --iters 7 --warmup-ms 100{K}/fp8-inputs") for r in (0, 1, 2)]
exp += [(f"timed/{D[p]}/run{r + 1}", cmd(p, r)) for r in (0, 1, 2) for p in (ALL[::-1] if r == 1 else ALL)]
exp += [(f"nsys/{D[p]}", cmd(p, 0, f"{NS}{out}/nsys/{D[p]}/{D[p]} ")) for p in ALL]
exp += [(f"ncu/{D[p]}", cmd(p, 0, NC + ("application-only " if p == "fi" else "all ") + (NAMES if p in ("fkl", "cutlass", "fp8", "fp8cutlass") else "--nvtx --nvtx-include regex:E16.*/ ") + f"--export {out}/ncu/{D[p]}/{D[p]} ", True)) for p in ALL]
got = [(m.group(1), m.group(2)) for l in open(con) if (m := re.match(r"^# \S+ ((?:check|timed|nsys|ncu)/\S+) ((?:env|/).*?) \(idle after", l))]
if got != exp:
    print(f"order WRONG: {len(got)} runs, {len(exp)} expected; first differences: {[(e, g) for e, g in zip(exp, got) if e != g][:2]}"); sys.exit(1)
print(f"order ok: {len(got)} runs (6 of the checks, 24 timed, 8 nsys, 8 ncu), each with its command and rotation")
