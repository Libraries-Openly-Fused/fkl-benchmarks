#!/usr/bin/env python3
# usage: e16_kernels.py <sass.csv> <e16_attention.csv...>: the kernels of the E16 comparison (A = a printed build, B = the port).
# 1. Every kernel only in A is a split-KV producer or a split combine; they are listed. 2. Every (variant, D, tiles, warps) of the printed rows
# has its FlashAttentionMmaDPP or FlashAttentionDPP kernel in both, identical. 3. The kernels no printed row launches are listed.
import csv, re, sys
rows = list(csv.DictReader(open(sys.argv[1])))
def args(name, key):
    i = name.find(key + "<")
    if i < 0: return None
    out, cur, depth = [], "", 1
    for c in name[i + len(key) + 1:]:
        depth += (c == "<") - (c == ">")
        if depth == 0: break
        if c == "," and depth == 1: out.append(cur.strip()); cur = ""; continue
        cur += c
    return out + [cur.strip()]
def key(name):
    a = args(name, "fk::FlashAttentionMmaDPP")
    if a:
        kv = "raw" if a[3].endswith(")0") else ("fp8" if "__nv_fp8_e4m3" in a[7] else "int8")
        final = args(a[9], "fk::Tuple")[-1] if args(a[9], "fk::Tuple") else a[9]
        return ("mma", int(a[1]), kv, "epilogue" if "fk::Add<" in final else "plain", int(a[11]), int(a[12]), int(a[13]))
    a = args(name, "fk::FlashAttentionDPP")
    return ("simt", int(a[1])) if a else None
bad = 0
only_a = [r["A_demangled"] for r in rows if r["status"] not in ("identical", "different") and r["A_demangled"]]
only_b = [r["B_demangled"] for r in rows if r["status"] not in ("identical", "different") and not r["A_demangled"]]
split = [n for n in only_a if "FlashAttentionMmaSplitKVDPP<" in n]
comb = [n for n in only_a if "FlashAttentionSplitCombineDPP<" in n]
print(f"only in A: {len(only_a)} = {len(split)} split-KV producers + {len(comb)} split combines + {len(only_a) - len(split) - len(comb)} others; only in B: {len(only_b)}")
bad += len(only_a) != len(split) + len(comb) or bool(only_b)
for n in split:
    a = args(n, "fk::FlashAttentionMmaSplitKVDPP")
    print(f"  gone: split-KV D{a[1]} {'raw' if a[4].endswith(')0') else ('fp8' if '__nv_fp8_e4m3' in a[8] else 'int8')} tiles {a[-3]}x{a[-2]} warps {a[-1]}")
for n in comb:
    a = args(n, "fk::FlashAttentionSplitCombineDPP")
    print(f"  gone: combine D{a[2]} {'with the epilogue' if 'fk::Add<' in a[4] else 'identity epilogue'}")
have = {}
for r in rows:
    if r["status"] in ("identical", "different"):
        have.setdefault(key(r["A_demangled"]), []).append(r)
        assert key(r["A_demangled"]) == key(r["B_demangled"])
need, nrows = {}, 0
VAR = {"mma_raw": ("raw", "plain"), "mma_int8kv_fused": ("int8", "plain"), "mma_int8kv_unfused": ("raw", "plain"), "mma_fp8kv_fused": ("fp8", "plain"),
       "mma_fp8kv_unfused": ("raw", "plain"), "mma_epilogue_fused": ("raw", "epilogue"), "mma_epilogue_separate": ("raw", "plain")}
for f in sys.argv[2:]:
    for r in csv.DictReader(l for l in open(f) if not l.startswith("#")):
        nrows += 1
        k = ("simt", int(r["d"])) if r["variant"] == "simt_raw" else ("mma", int(r["d"]), *VAR[r["variant"]], int(r["block_q"]), int(r["block_kv"]), int(r["num_warps"]))
        need.setdefault(k, set()).add(r["variant"])
        bad += r["split_kv"] != "false"
print(f"printed rows read: {nrows} in {len(sys.argv) - 2} files; {len(need)} distinct attention kernels")
for k in sorted(need, key=str):
    st = [r["status"] for r in have.get(k, [])]
    ok = st == ["identical"]
    bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {k}: {st}; variants {', '.join(sorted(need[k]))}")
rest = [(k, r) for k, v in have.items() for r in v if k not in need]
print(f"other kernels in both: {len(rest)}, identical {sum(r['status'] == 'identical' for _, r in rest)}")
for k, r in rest:
    bad += r["status"] != "identical"
    print(f"  {r['status']}: {k if k else r['A_demangled'][:110]}")
print("E16 KERNELS " + ("AS EXPECTED" if not bad else "NOT AS EXPECTED"))
sys.exit(1 if bad else 0)
