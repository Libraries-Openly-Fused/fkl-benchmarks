#!/usr/bin/env python3
"""In which precision does a program compute its matrix products? The answer from its machine code (CPU only, nothing runs).

  python3 precision.py <cuobjdump> <program or library> <kind>=<instruction> ...

Every attention kernel of the program is of the type of its operands (e4m3, fp16 or bf16, from the kernel's name). All its matrix instructions must be the given one, where * stands for any
text: bf16=HMMA.16816.F32.BF16 for mma, bf16=HGMMA.*.F32.BF16 and fp8=QGMMA.*.F32.E4M3.E4M3 for wgmma, whose instructions name their size too. The kinds bf16 and fp16 are the kernels with
these operands, any other name stands for the kernels with e4m3 operands: dequantised=HMMA.16816.F32.BF16 says that they convert them to bf16 first (the names of their rows must say so).
If a program is asked for both fp8 and dequantised, the kernels with a dequantisation stage in their name are dequantised, and the other ones with e4m3 operands compute in fp8.
Exit 1 if a kernel has another matrix instruction or none, if a type that was named has no kernel, or if there are kernels of a type that was not named."""
import collections
import fnmatch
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
        kernels[name].update(re.findall(r"\b([A-Z]G?MMA\.[A-Za-z0-9_.]*[A-Za-z0-9])", line))
found, bad = collections.defaultdict(list), 0
both = "fp8" in want and "dequantised" in want
for name, ops in kernels.items():
    if re.search(r"FlashAttention(Mma|Wgmma)|attention_kernel_batched_impl|device_kernel", name):   # the attention kernels that use the tensor cores: FKL's, and those of CUTLASS's examples
        found[("dequantised" if both and "DequantStage" in name else "e4m3") if re.search(r"nv_fp8_e4m3|float_e4m3_t|float8|Fp8|E4m3", name) else "fp16" if re.search(r"__half|MmaM16N8K16F16", name) else "bf16"].append((name, ops))
for label, op in want.items():
    group = found.pop(label if label in ("bf16", "fp16") or (both and label == "dequantised") else "e4m3", [])
    others = sorted({o for _, ops in group for o in ops if not fnmatch.fnmatchcase(o, op)} | ({"none"} if any(not ops for _, ops in group) else set()))
    total = sum((ops for _, ops in group), collections.Counter())
    ok = bool(group) and not others
    bad += not ok
    print(f"  {'ok   ' if ok else 'WRONG'} {label}: {len(group)} kernels, " + (", ".join(f"{n} {o}" for o, n in sorted(total.items())) or "no matrix instruction") + (f"; not {op}: {', '.join(others)}" if others else ""))
for kind, group in found.items():
    bad += 1
    print(f"  WRONG {len(group)} kernels with {kind} operands, for which nothing was expected")
sys.exit(1 if bad else 0)
