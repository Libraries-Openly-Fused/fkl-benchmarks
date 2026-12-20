#!/usr/bin/env python3
"""VF-MAX: the per-kernel table of a vf_max_speedup_cu binary, from `cuobjdump -sass` and `cuobjdump -res-usage` (CPU only; nothing runs).

usage: ffma_table.py <sass file> <res-usage file>   (both written by cuobjdump of the same binary)

Prints CSV: kind, num_ops_from_name, static_loops, ffma, fmul, fadd, sass_instructions, registers, stack, local, ffma_eq_n_over_2.
num_ops_from_name comes from the fk::StaticLoop counts in the demangled kernel name (fkl-self/vfmax/vfmax_fused.h): below 100 operations one
loop of N/2 pairs; from 100 on N/100 iterations of a loop of 50 pairs plus a loop of 1 pair, so N = 2 (50 outer + 1). It is not derived from
the FFMA count. Exit 1 if a fused kernel's FFMA count is not N/2, or if the points are not the 11 of FKLB_VFMAX_POINTS.
"""
import re
import subprocess
import sys

POINTS = [2, 102, 502, 1002, 2002, 3002, 5002, 7002, 9002, 12002, 15002]


def loops(dem):
    out = []
    i = 0
    while (j := dem.find("StaticLoop<", i)) >= 0:
        k = start = j + len("StaticLoop<")
        depth = 1
        while depth:
            depth += {"<": 1, ">": -1}.get(dem[k], 0)
            k += 1
        body = dem[start:k - 1]
        d = 0
        last = 0
        for p, ch in enumerate(body):
            d += {"<": 1, ">": -1}.get(ch, 0)
            if ch == "," and d == 0:
                last = p + 1
        out.append(("loop" if body.startswith("fk::StaticLoop<") else "pair", int(body[last:].strip().rstrip("ul"))))
        i = j + 1
    return sorted(set(out))


def main():
    text = open(sys.argv[1]).read()
    res = open(sys.argv[2]).read()
    regs = {m.group(1): m.groups()[1:] for m in
            re.finditer(r"Function ([^\s:]+):\s*\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", res)}
    rows = []
    for f in re.split(r"\n\s*Function : ", text)[1:]:
        name = f.split("\n", 1)[0].strip()
        ins = [i.split(".")[0] for i in re.findall(r"/\*[0-9a-f]{4,}\*/\s+([A-Z0-9_.]+)", f)]
        c = {k: ins.count(k) for k in ("FFMA", "FMUL", "FADD")}
        r = regs[name]
        if "StaticLoop" in name:
            dem = subprocess.run(["c++filt"], input=name, capture_output=True, text=True, check=True).stdout.strip()
            ls = loops(dem)
            outer = [n for kind, n in ls if kind == "loop"]
            pairs = sorted(n for kind, n in ls if kind == "pair")
            if outer:
                if len(outer) != 1 or pairs != [1, 50]:
                    sys.exit(f"unexpected StaticLoop nesting {ls} in {name[:120]}")
                n = 2 * (outer[0] * 50 + 1)
            else:
                if len(pairs) != 1:
                    sys.exit(f"unexpected StaticLoop nesting {ls} in {name[:120]}")
                n = 2 * pairs[0]
            rows.append(("fused", n, " ".join(f"{k}x{v}" for k, v in ls), c, len(ins), r, "yes" if c["FFMA"] * 2 == n else "NO"))
        else:
            kind = "unfused Mul" if c["FMUL"] == 1 else "unfused Add" if c["FADD"] == 1 else "setTo (NaN fill)"
            rows.append((kind, 1 if kind.startswith("unfused") else 0, "-", c, len(ins), r, "-"))
    print("kind,num_ops_from_name,static_loops,ffma,fmul,fadd,sass_instructions,registers,stack,local,ffma_eq_n_over_2")
    for kind, n, ls, c, nins, r, ok in sorted(rows, key=lambda x: (x[0] == "fused", x[1])):
        print(f"{kind},{n},{ls},{c['FFMA']},{c['FMUL']},{c['FADD']},{nins},{r[0]},{r[1]},{r[3]},{ok}")
    fused = sorted(x[1] for x in rows if x[0] == "fused")
    bad = [x for x in rows if x[6] == "NO"]
    if fused != POINTS or bad:
        sys.exit(f"fused points {fused} (expected {POINTS}); FFMA != N/2 at {[x[1] for x in bad]}")


if __name__ == "__main__":
    main()
