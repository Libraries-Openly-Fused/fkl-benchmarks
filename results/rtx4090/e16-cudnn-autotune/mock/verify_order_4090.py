"""BW-1a mock: the 8 runs of the optional window on the RTX 4090 (6 timed, 2 nsys), each with its command, from window-console.txt.
   verify_order.py <window-console.txt> <bin folder> <python> <script> <inputs> <nsys> <ncu> <window folder>"""
import re, sys
con, b, py, scr, inp, nsys, ncu, out = sys.argv[1:9]
ALL = ["fkl", "cudnn", "cutlass", "py", "compose", "rows4"]
DIRN = {"fkl": "e16-attention", "cudnn": "e16-cudnn", "cutlass": "e16-cutlass", "py": "e16-baselines", "compose": "e16-baselines-compose", "rows4": "e16-baselines-rows4"}
COMPOSE = "epilogue_flashattn,fp8dequant_flash,fp8dequant_compiled_flash,fp8dequant_flashattn,fp8dequant_compiled_flashattn"
CPP = {"fkl": ("env", "e16_attention_cu"), "cudnn": ("/usr/bin/env", "e16_cudnn_cu"), "cutlass": ("/usr/bin/env", "e16_cutlass_cu")}
PYX = {"py": ("e16_baselines.csv", "--max-math-gb 0.75 "), "compose": ("e16_baselines_compose.csv", f"--backends {COMPOSE} "), "rows4": ("e16_baselines_rows4.csv", "--backends rows4 --plan-choices " + out + "/plan-choices.tsv ")}
NS = f"{nsys} profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=false -o "
NC = f"{ncu} --section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --cache-control all --clock-control base --target-processes all "
NAMES = "--kernel-name-base demangled --kernel-name regex:launchDPP_Kernel|dequantKV|affineBf16|attention_kernel_batched_impl "
def cmd(p, r, tool="", profile=False):
    if p in CPP: return f"{CPP[p][0]} {'E16_PROFILE=1 ' if profile else ''}E16_ROTATE={r} E16_TOKENS=262144 E16_INPUT_DIR={inp} {tool}{b}/{CPP[p][1]}"
    return f"{tool}{py} {scr} --out {PYX[p][0]} --rotate {r} {PYX[p][1]}--tokens 262144 --input-dir {inp}{' --profile' if profile else ''}"
exp = [(f"timed/{DIRN[p]}/run{r + 1}", cmd(p, r)) for r in (0, 1, 2) for p in (["cudnn", "fkl"] if r == 1 else ["fkl", "cudnn"])]
exp += [(f"nsys/{DIRN[p]}", cmd(p, 0, f"{NS}{out}/nsys/{DIRN[p]}/{DIRN[p]} ")) for p in ("fkl", "cudnn")]
got = [(m.group(1), m.group(2)) for l in open(con) if (m := re.match(r"^# \S+ ((?:check|timed|nsys|ncu)/\S+) ((?:env|/).*?) \(idle after", l))]
if got != exp:
    print(f"order WRONG: {len(got)} runs, {len(exp)} expected; first differences: {[(e, g) for e, g in zip(exp, got) if e != g][:2]}"); sys.exit(1)
print(f"order ok: {len(got)} runs (6 timed, 2 nsys), each with its command and rotation")
