#!/usr/bin/env python3
"""PART E item 2 (CPU only): per kernel of the three programs at main, from the SASS-gate build (scratch/part-e/gate/build, fkl-benchmarks
f0551c4d with FKL ad1dbbb; its sources equal main b29361cb's, which adds only results/): cuobjdump -res-usage (REG, STACK, SHARED, LOCAL,
CONSTANT[0..]) and, from cuobjdump -elf, the size of the ELF section .text.<mangled name> (the kernel's SASS) and of .nv.shared.<name> and
.nv.constant0.<name> when present. Nothing runs.
  kernel_resources.py <out folder, new>
Writes kernels.csv (every kernel of the three binaries, sm_89) and the12.csv (the 12 kernels of Part E's TUs, identified by their template
arguments), and prints the12.csv as a table.
"""
import csv, hashlib, os, re, subprocess, sys

B = "/home/oscar/tfkl-bench/scratch/part-e/gate/build/bin"
SHA = {"e16_attention_cu": "", "e19_crop_sweep_cu": "", "e20_reductions_cu": ""}
for line in open("/home/oscar/tfkl-bench/scratch/part-e/gate/binaries.sha256"):
    h, p = line.split()
    SHA[os.path.basename(p)] = h
OUT = sys.argv[1]
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists")
os.makedirs(OUT)
LLVM = "/usr/lib/llvm-21/bin/llvm-cxxfilt"


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{cmd} failed: {r.stderr[:300]}")
    return r.stdout


def demangle(names):
    d = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.splitlines()
    assert len(d) == len(names)
    out = {}
    for n, x in zip(names, d):
        if x == n and n.startswith("_Z"):
            x = subprocess.run([LLVM], input=n, capture_output=True, text=True).stdout.strip()
            assert x and x != n, n[:200]
        out[n] = x
    return out


def top_args(s):
    """The top-level template arguments of the first '<...>' of s."""
    i = s.index("<"); depth, cur, args = 0, "", []
    for c in s[i:]:
        if c == "<":
            depth += 1
            if depth == 1:
                continue
        elif c == ">":
            depth -= 1
            if depth == 0:
                args.append(cur.strip()); break
        elif c == "," and depth == 1:
            args.append(cur.strip()); cur = ""; continue
        cur += c
    return args


rows = []
for prog in ("e19_crop_sweep_cu", "e20_reductions_cu", "e16_attention_cu"):
    path = os.path.join(B, prog)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if h != SHA[prog]:
        sys.exit(f"{path} is not the gate build's binary ({h} != {SHA[prog]})")
    res, cur = {}, None
    for line in run(["cuobjdump", "-arch", "sm_89", "-res-usage", path]).splitlines():
        m = re.match(r"\s*Function (\S+):\s*$", line)
        if m:
            cur = m.group(1); continue
        if cur and "REG:" in line:
            res[cur] = dict(re.findall(r"([A-Z]+(?:\[\d+\])?):(\d+)", line)); cur = None
    sec = {}
    for line in run(["cuobjdump", "-arch", "sm_89", "-elf", path]).splitlines():
        m = re.match(r"\s*[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)\s.*\s(\.(?:text|nv\.shared|nv\.constant0)\.(\S+))\s*$", line)
        if m:
            kind = m.group(2).split(".")[1] if m.group(2).startswith(".text") else m.group(2)[1:].rsplit("." + m.group(3), 1)[0]
            sec[(kind, m.group(3))] = int(m.group(1), 16)
    dem = demangle(list(res))
    for mangled, r in res.items():
        d = dem[mangled]
        rows.append(dict(program=prog, demangled=d, mangled=mangled, reg=int(r["REG"]), stack=int(r["STACK"]), shared=int(r["SHARED"]),
                         local=int(r["LOCAL"]), constant0=int(r.get("CONSTANT[0]", 0)), constant2=int(r.get("CONSTANT[2]", 0)),
                         text_bytes=sec.get(("text", mangled), -1), nv_shared_bytes=sec.get(("nv.shared", mangled), 0),
                         nv_constant0_bytes=sec.get(("nv.constant0", mangled), -1), fkl=d.startswith("void fk::")))
for r in rows:
    if r["text_bytes"] < 0:
        sys.exit(f"no .text section for {r['mangled'][:120]}")

# the 12 kernels of the TUs
def key(r):
    d = r["demangled"]
    if r["program"] == "e19_crop_sweep_cu" and "StencilWeights)0" in d:
        n = re.search(r"BatchRead<\(fk::PlanePolicy\)0, (\d+)ul,", d)
        return f"e19_fkl_batch_n{n.group(1)}" if n else "e19_unparsed"
    if r["program"] == "e20_reductions_cu" and "fk::ReduceDPP<" in d:
        n = re.search(r"BatchRead<\(fk::PlanePolicy\)0, (\d+)ul,", d)
        s = re.search(r"\(fk::ResizeSampling\)(\d)>", d)   # fk::ResizeComplete's last argument: 0 ASYMMETRIC, 1 HALF_PIXEL
        if n and s:
            return f"e20_{'fkl' if s.group(1) == '0' else 'fkl_half_pixel'}_n{n.group(1)}"
        return "e20_unparsed"
    if r["program"] == "e16_attention_cu" and d.startswith("void fk::launchDPP_Kernel<fk::FlashAttentionMmaDPP<"):
        dpp = top_args(d[len("void fk::launchDPP_Kernel"):])[0]
        a = top_args(dpp)
        D, kvs, bq, bkv, w = a[1], a[3], a[-3], a[-2], a[-1]
        softmax_last = "BinaryInstantiableOperation<fk::FusedOperation_<void, fk::UnaryInstantiableOperation<fk::Mul<float, float, float, fk::UnaryType> >, fk::BinaryInstantiableOperation<fk::Mul<float, float, float, fk::BinaryType> >, fk::BinaryInstantiableOperation<fk::Add<float, float, float, fk::BinaryType> > >"
        if "TokenDequantStage<__nv_fp8_e4m3>" in dpp:
            v = "mma_fp8kv_fused"
        elif "TokenDequantStage<signed char>" in dpp:
            v = "mma_int8kv_fused"
        elif softmax_last in dpp:
            v = "mma_epilogue_fused"
        else:
            v = "mma_raw"
        return f"e16_{v}_d{D}_q{bq}_kv{bkv}_w{w}"
    return None


for r in rows:
    r["key"] = key(r) or ""
cols = ["program", "key", "reg", "stack", "shared", "local", "constant0", "constant2", "text_bytes", "nv_shared_bytes", "nv_constant0_bytes", "fkl", "demangled", "mangled"]
with open(os.path.join(OUT, "kernels.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for r in rows: w.writerow({c: r[c] for c in cols})
TWELVE = ["e19_fkl_batch_n10", "e19_fkl_batch_n150", "e20_fkl_n10", "e20_fkl_n150",
          "e16_mma_raw_d64_q128_kv64_w4", "e16_mma_raw_d64_q64_kv64_w4", "e16_mma_raw_d128_q64_kv64_w4",
          "e16_mma_epilogue_fused_d64_q128_kv64_w4", "e16_mma_epilogue_fused_d64_q64_kv64_w4", "e16_mma_epilogue_fused_d128_q64_kv64_w4",
          "e16_mma_fp8kv_fused_d64_q128_kv32_w4", "e16_mma_fp8kv_fused_d128_q64_kv32_w4"]
by = {}
for r in rows:
    if r["key"]:
        by.setdefault(r["key"], []).append(r)
with open(os.path.join(OUT, "the12.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for k in TWELVE:
        if len(by.get(k, [])) != 1:
            sys.exit(f"{k}: {len(by.get(k, []))} kernels")
        w.writerow({c: by[k][0][c] for c in cols})
print(f"{len(rows)} kernels; FKL kernels {sum(r['fkl'] for r in rows)}; keys: {sorted(by)}")
print("tu,reg,stack,shared,local,constant0,text_bytes,instructions(text/16)")
for k in TWELVE:
    r = by[k][0]
    print(f"{k},{r['reg']},{r['stack']},{r['shared']},{r['local']},{r['constant0']},{r['text_bytes']},{r['text_bytes'] // 16}")
