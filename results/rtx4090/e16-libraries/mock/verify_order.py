"""mock: the 31 runs of a complete window in order (18 timed, 6 nsys, 7 ncu), each with its command. verify_order.py <window-console.txt> <window folder> <test>"""
import re, sys
con, out, test = sys.argv[1:4]; M = "/home/oscar/tfkl-bench/scratch/blackwell/official-4090/test-gen5/mock"; b = M + "/bin/ok/"; inp = M + "/inputs"; P = [('fkl', 'e16-attention'), ('cudnn', 'e16-cudnn'), ('cutlass', 'e16-cutlass'), ('fp8', 'e16-fp8'), ('fi', 'e16-flashinfer'), ('py', 'e16-baselines')]; D = dict(P)
NS = f"{M}/bin/nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=false -o "
NC = f"{M}/bin/ncu --section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --cache-control all --clock-control base --target-processes all "
NF = f"{M}/bin/ncu --section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --cache-control all --clock-control base --target-processes application-only "
NAMES = "--kernel-name-base demangled --kernel-name regex:launchDPP_Kernel|affineBf16|dequantKVe4m3x16|attention_kernel_batched_impl "
BIN = {"fkl": "e16_attention_cu", "cudnn": "e16_cudnn_cu", "cutlass": "e16_cutlass_cu", "fp8": "e16_fp8_cu"}
def cmd(p, r, tool="", ncu=False):
    if p in BIN:
        e = "env" if p in ("fkl", "fp8") else "/usr/bin/env"
        return f"{e} E16_ROTATE={r} E16_TOKENS=262144 E16_INPUT_DIR={inp} " + (f"E16_FP8_INPUT_DIR={M}/fp8-inputs " if p == "fp8" else "") + ("E16_DIMS=64 E16_SEQS=512 E16_CAUSAL=0 E16_PROFILE=1 " if ncu else "") + tool + b + BIN[p]
    head = f"{M}/bin/venv-fi/python -W ignore {M}/fi-src/e16_flashinfer.py --out e16_flashinfer.csv --rows flashinfer,flashinfer_epilogue_fused,flashinfer_fp8kv,flashinfer_fp16 --rotate {r} " if p == "fi" else f"{M}/bin/venv/python {M}/pytorch-attention/e16_baselines.py --out e16_baselines.csv --rotate {r} --backends flash,cudnn,flash_attn,triton "
    return tool + head + f"--tokens 262144 --input-dir {inp}" + (" --dims 64 --seqs 512 --causal 0 --profile" if ncu else "")
ALL = [p for p, _ in P]
exp = [(f"timed/{D[p]}/run{r + 1}", cmd(p, r)) for r in (0, 1, 2) for p in (ALL[::-1] if r == 1 else ALL)]
exp += [(f"nsys/{D[p]}", cmd(p, 0, f"{NS}{out}/nsys/{D[p]}/{D[p]} ")) for p in ALL]
exp += [(f"ncu/{D[p]}", cmd(p, 0, f"{NF if p == 'fi' else NC}{NAMES if p in ('fkl', 'cutlass', 'fp8') else '--nvtx --nvtx-include regex:E16.*/ '}--export {out}/ncu/{D[p]}/{D[p]} ", True)) for p in ALL]
exp += [("ncu/e16-attention-bytes", f"env E16_ROTATE=0 E16_TOKENS=262144 E16_INPUT_DIR={inp} E16_DIMS=128 E16_SEQS=2048 E16_CAUSAL=0 E16_PROFILE=1 {M}/bin/ncu --section LaunchStats --metrics dram__bytes_read.sum,dram__bytes_write.sum,launch__registers_per_thread --cache-control all --clock-control base --target-processes all {NAMES}--export {out}/ncu/e16-attention-bytes/e16-attention-bytes {b}e16_attention_cu")]
got = [(m.group(1), m.group(2)) for l in open(con) if (m := re.match(r"^# \S+ ((?:timed|nsys|ncu)/\S+) ((?:env|/).*?) \(idle after", l))]
if got != exp:
    print(f"order WRONG: {len(got)} runs, {len(exp)} expected; first differences: {[(e, g) for e, g in zip(exp, got) if e != g][:2]}"); sys.exit(1)
print(f"order ok: {len(got)} runs (18 timed, 6 nsys, 7 ncu), each with its command and rotation")
