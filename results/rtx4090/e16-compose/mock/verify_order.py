#!/usr/bin/env python3
"""E16-COMPOSE official mock: the 21 runs of a complete window in order (15 timed in RT-2's alternation, 5 nsys, 1 ncu), each with its command, from
   window-console.txt.  verify_order.py <window-console.txt> <bin folder> <python> <script> <inputs> <nsys> <ncu> <window folder>"""
import re, sys
con, b, py, scr, inp, nsys, ncu, out = sys.argv[1:9]
DIRN = {"fkl": "e16-attention", "cudnn": "e16-cudnn", "cutlass": "e16-cutlass", "py": "e16-baselines", "compose": "e16-baselines-compose"}
COMPOSE = "epilogue_flashattn,fp8dequant_flash,fp8dequant_compiled_flash,fp8dequant_flashattn,fp8dequant_compiled_flashattn"
def cmd(p, r):
    return {"fkl": f"env E16_ROTATE={r} E16_INPUT_DIR={inp} {b}/e16_attention_cu", "cudnn": f"/usr/bin/env E16_ROTATE={r} E16_INPUT_DIR={inp} {b}/e16_cudnn_cu",
            "cutlass": f"/usr/bin/env E16_ROTATE={r} E16_INPUT_DIR={inp} {b}/e16_cutlass_cu",
            "py": f"{py} {scr} --out e16_baselines.csv --rotate {r} --input-dir {inp}",
            "compose": f"{py} {scr} --out e16_baselines_compose.csv --rotate {r} --backends {COMPOSE} --input-dir {inp}"}[p]
NS = "profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=false"
exp = []
for r in (0, 1, 2):
    for p in (["compose", "py", "cutlass", "cudnn", "fkl"] if r == 1 else ["fkl", "cudnn", "cutlass", "py", "compose"]):
        exp.append((f"timed/{DIRN[p]}/run{r + 1}", cmd(p, r)))
for p in ["fkl", "cudnn", "cutlass", "py", "compose"]:
    c = cmd(p, 0).split(" "); d = f"nsys/{DIRN[p]}"; o = f"{nsys} {NS} -o {out}/{d}/{DIRN[p]}"
    exp.append((d, " ".join(c[:3]) + " " + o + " " + " ".join(c[3:]) if p in ("fkl", "cudnn", "cutlass") else o + " " + " ".join(c)))
exp.append(("ncu/cudnn-tensorir", f"/usr/bin/env E16_PROFILE=1 E16_ROTATE=0 E16_INPUT_DIR={inp} {ncu} --set full --kernel-name-base demangled --kernel-name regex:^graph_ "
            f"--cache-control all --clock-control base --target-processes all --export {out}/ncu/cudnn-tensorir/cudnn_tensorir {b}/e16_cudnn_cu"))
if len(sys.argv) > 9 and sys.argv[9] == "profiles-only":   # window2.sh: the 5 nsys runs and the ncu run only
    exp = exp[15:]
got = [(m.group(1), m.group(2)) for l in open(con) if (m := re.match(r"^# \S+ ((?:timed|nsys|ncu)/\S+) ((?:env|/).*?) \(idle after", l))]
if got != exp:
    print(f"order WRONG: {len(got)} runs; first differences: {[(e, g) for e, g in zip(exp, got) if e != g][:3]}"); sys.exit(1)
print(f"order ok: {len(got)} runs" + (" (5 nsys, 1 ncu)" if len(got) == 6 else " (15 timed in RT-2's alternation, 5 nsys, 1 ncu)") + ", each with its command and rotation")
