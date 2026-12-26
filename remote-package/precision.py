#!/usr/bin/env python3
"""In which precision does a program compute its matrix products? The answer from its machine code (CPU only, nothing runs).

  python3 precision.py <cuobjdump> <program> <kind>=<instruction> ...

Every attention kernel of the program is of the type of its operands (e4m3, fp16 or bf16, from the kernel's name). All its matrix instructions must be the given one, for example
fp8=UTCQMMA bf16=UTCHMMA for tensor memory. The kinds bf16 and fp16 are the kernels with these operands, any other name stands for the kernels with e4m3 operands:
fp8_in_fp16=HMMA.16816.F32 says that they compute in half precision, dequantised=HMMA.16816.F32.BF16 that they convert them to bf16 first (the names of their rows must say so).
Exit 1 if a kernel has another matrix instruction or none, if a type that was named has no kernel, or if there are kernels of a type that was not named."""
import collections
import re
import subprocess
import sys

tool, program, want = sys.argv[1], sys.argv[2], dict(x.split("=", 1) for x in sys.argv[3:])
kernels, name = collections.OrderedDict(), None
for line in subprocess.run([tool, "-sass", program], capture_output=True, text=True, check=True).stdout.splitlines():
    if m := re.match(r"\s*Function : (\S+)", line):
        name = m[1]
        kernels.setdefault(name, collections.Counter())
    elif name:
        kernels[name].update(re.findall(r"\b((?:UTC|T|W)?[A-Z]MMA[A-Z0-9_.]*)", line))
found, bad = collections.defaultdict(list), 0
for name, ops in kernels.items():
    if re.search(r"FlashAttention(Mma|Tmem)|device_kernel", name):   # the attention kernels that use the tensor cores
        found["e4m3" if re.search(r"nv_fp8_e4m3|float_e4m3_t|float8|Fp8|E4m3", name) else "fp16" if re.search(r"__half|MmaM16N8K16F16", name) else "bf16"].append((name, ops))
for label, op in want.items():
    group = found.pop(label if label in ("bf16", "fp16") else "e4m3", [])
    others = sorted({o for _, ops in group for o in ops if not (o == op or o.startswith(op + ".") and not (op.endswith("F32") and "BF16" in o))} | ({"none"} if any(not ops for _, ops in group) else set()))
    total = sum((ops for _, ops in group), collections.Counter())
    ok = bool(group) and not others
    bad += not ok
    print(f"  {'ok   ' if ok else 'WRONG'} {label}: {len(group)} kernels, " + (", ".join(f"{n} {o}" for o, n in sorted(total.items())) or "no matrix instruction") + (f"; not {op}: {', '.join(others)}" if others else ""))
for kind, group in found.items():
    bad += 1
    print(f"  WRONG {len(group)} kernels with {kind} operands, for which nothing was expected")
sys.exit(1 if bad else 0)
