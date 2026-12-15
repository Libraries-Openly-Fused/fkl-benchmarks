#!/usr/bin/env python3
"""Pair the kernels of two E16 objects/binaries (old API, new API) by role and compare them.
Role: identical demangled name (the other kernels and the untouched combine), or (dpp, D, BQ, BKV, NW, schedule, epilogue) for
FlashAttentionMmaDPP / FlashAttentionMmaSplitKVDPP and (simt, D) for FlashAttentionDPP. Prints one line per pair: raw SASS
identical, identical with the c[0x0][...] operands masked, instruction counts, the opcode-count differences, and -res-usage."""
import re, sys, collections
sys.path.insert(0, "/home/oscar/tfkl-bench/scratch/attn-code/tools")
import sass_pairs as sp

def role(dem):
    for dpp, tag in (("FlashAttentionMmaSplitKVDPP", "split"), ("FlashAttentionMmaDPP", "mma")):
        m = re.search(r"fk::" + dpp + r"<\(fk::ParArch\)1, (?:__nv_bfloat16, )?(\d+), ", dem)
        if m and "launchDPP_Kernel<fk::" + dpp in dem:
            d = m.group(1)
            t = re.search(r", (\d+), (\d+), (\d+)(?:, fk::NoScoreMod)?>, (?:fk::FlashAttentionMmaDetails|fk::FlashAttentionMmaDPP)", dem)
            bq, bkv, nw = t.groups()
            sched = ("int8" if ("Int8TokenDequantRead" in dem or "TokenDequantStage<signed char>" in dem) else
                     "fp8" if ("Fp8TokenDequantRead" in dem or "TokenDequantStage<__nv_fp8_e4m3>" in dem) else "raw")
            epi = "epi" if "Add<float, float, float, fk::BinaryType>" in dem else "id"
            return (tag, d, bq, bkv, nw, sched, epi)
    if "launchDPP_Kernel<fk::FlashAttentionDPP" in dem:
        return ("simt", re.search(r"fk::FlashAttentionDPP<\(fk::ParArch\)1, (?:__nv_bfloat16, )?(\d+),", dem).group(1), "", "", "", "", "")
    return ("name", dem)

def ops(ins): return [i.split()[1] if i.startswith("@") else i.split()[0] for i in ins]
mask = lambda ins: [re.sub(r"c\[0x0\]\[0x[0-9a-f]+\]", "c[0x0][P]", i) for i in ins]

def main(old, new):
    fo, fn = sp.functions(old), sp.functions(new)
    do, dn = sp.demangle(list(fo)), sp.demangle(list(fn))
    ro, rn = sp.resusage(old), sp.resusage(new)
    po, pn = collections.defaultdict(list), collections.defaultdict(list)
    for k in fo: po[role(do[k])].append(k)
    for k in fn: pn[role(dn[k])].append(k)
    dup = [r for r in list(po) + list(pn) if len(po.get(r, [])) > 1 or len(pn.get(r, [])) > 1]
    print(f"old {len(fo)} kernels, new {len(fn)}; roles old {len(po)} new {len(pn)}; ambiguous roles {sorted(set(map(str, dup)))}")
    print("only old:", [r for r in po if r not in pn]); print("only new:", [r for r in pn if r not in po])
    same_raw = same_masked = 0
    for r in sorted(set(po) & set(pn), key=str):
        a, b = fo[po[r][0]], fn[pn[r][0]]
        raw, masked = a == b, mask(a) == mask(b)
        same_raw += raw; same_masked += masked
        ca, cb = collections.Counter(ops(a)), collections.Counter(ops(b))
        d = {k: cb[k] - ca[k] for k in set(ca) | set(cb) if ca[k] != cb[k]}
        label = "/".join(r) if r[0] != "name" else "same name: " + re.sub(r"\(.*", "", r[1])[:70]
        print(f"{label:60s} raw={'SAME' if raw else 'diff'} masked={'SAME' if masked else 'diff'} n={len(a)}->{len(b)} | {ro.get(po[r][0],'?')} -> {rn.get(pn[r][0],'?')}")
        if not masked: print(f"      opcode counts new-old: {dict(sorted(d.items()))}")
    print(f"paired {len(set(po) & set(pn))}: raw identical {same_raw}, masked identical {same_masked}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
