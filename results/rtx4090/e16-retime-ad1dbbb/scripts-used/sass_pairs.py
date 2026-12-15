#!/usr/bin/env python3
"""Pair the attention kernels of two objects (old API, new API) by role and compare their SASS.
Role: (dpp, D, BQ, BKV, NW, schedule, epilogue). Prints per pair: identical raw / identical masked (c[0x0][...] masked) /
instruction counts / first differing lines, and the -res-usage of both."""
import re, subprocess, sys, collections

def functions(obj):
    out = subprocess.run(["cuobjdump", "-sass", obj], capture_output=True, text=True, check=True).stdout
    funcs = {}
    cur = None
    for line in out.splitlines():
        m = re.match(r"\s+Function : (\S+)", line)
        if m:
            cur = m.group(1); funcs[cur] = []; continue
        if cur is None: continue
        m = re.match(r"\s+/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;?\s*(/\*.*\*/)?\s*$", line)
        if m and m.group(1).strip():
            funcs[cur].append(m.group(1).strip().rstrip(";").strip())
    return funcs

def resusage(obj):
    out = subprocess.run(["cuobjdump", "-res-usage", obj], capture_output=True, text=True, check=True).stdout
    res, cur = {}, None
    for line in out.splitlines():
        m = re.match(r"\s*Function (\S+):", line)
        if m: cur = m.group(1); continue
        if cur and "REG:" in line:
            res[cur] = " ".join(re.findall(r"(REG:\d+|STACK:\d+|SHARED:\d+|LOCAL:\d+|CONSTANT\[0\]:\d+)", line)); cur = None
    return res

def demangle(names):
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.splitlines()
    return dict(zip(names, out))

def role(dem):
    if "FlashAttentionSplitCombineDPP" in dem: return None
    if "FlashAttentionMmaSplitKVDPP" in dem: return None
    m = re.search(r"FlashAttentionMmaDPP<fk::ParArch\)1, (?:__nv_bfloat16, )?(\d+), (.*), (\d+), (\d+), (\d+)(?:, fk::NoScoreMod)?>", dem)
    if "FlashAttentionMmaDPP<" in dem:
        d = re.search(r"FlashAttentionMmaDPP<[^,]+, (?:__nv_bfloat16, )?(\d+),", dem).group(1)
        tiles = re.findall(r", (\d+), (\d+), (\d+)(?:, fk::NoScoreMod)?>, (?:fk::FlashAttentionMmaDetails|fk::FlashAttentionMmaDPP<[^>]*>::Params)", dem)
        t = re.search(r"(\d+), (\d+), (\d+)(?:, fk::NoScoreMod)?>(?:, fk::FlashAttentionMmaDetails|, fk::FlashAttentionMmaDPP)", dem)
        bq, bkv, nw = t.groups() if t else ("?", "?", "?")
        if "Int8TokenDequantRead" in dem or "TokenDequantStage<signed char>" in dem: sched = "int8"
        elif "Fp8TokenDequantRead" in dem or "TokenDequantStage<__nv_fp8_e4m3>" in dem: sched = "fp8"
        else: sched = "raw"
        epi = "epi" if ("Mul<float, float, float, fk::BinaryType>" in dem) else "id"
        return ("mma", d, bq, bkv, nw, sched, epi)
    if "FlashAttentionDPP<" in dem:
        d = re.search(r"FlashAttentionDPP<[^,]+, (?:__nv_bfloat16, )?(\d+),", dem).group(1)
        return ("simt", d, "-", "-", "-", "raw", "id")
    return None

def main(old, new):
    fo, fn = functions(old), functions(new)
    ro, rn = resusage(old), resusage(new)
    do, dn = demangle(list(fo)), demangle(list(fn))
    po = {role(do[k]): k for k in fo if role(do[k])}
    pn = {role(dn[k]): k for k in fn if role(dn[k])}
    mask = lambda ins: [re.sub(r"c\[0x0\]\[0x[0-9a-f]+\]", "c[0x0][P]", i) for i in ins]
    print(f"old kernels paired {len(po)}, new {len(pn)}; roles only old {sorted(set(po)-set(pn))}, only new {sorted(set(pn)-set(po))}")
    for r in sorted(set(po) & set(pn)):
        a, b = fo[po[r]], fn[pn[r]]
        raw, masked = a == b, mask(a) == mask(b)
        ca, cb = collections.Counter(i.split()[0] for i in a), collections.Counter(i.split()[0] for i in b)
        diff = {k: cb[k] - ca[k] for k in set(ca) | set(cb) if cb[k] != ca[k]}
        print(f"{'/'.join(r):38s} raw={'SAME' if raw else 'diff'} masked={'SAME' if masked else 'diff'} n={len(a)}->{len(b)} | old {ro.get(po[r])} | new {rn.get(pn[r])}")
        if not masked:
            print(f"    opcode count changes: {dict(sorted(diff.items()))}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
