#!/usr/bin/env python3
# usage: patch_e16_short.py <fkl-benchmarks tree>: fkl-self/attention/e16_attention.cu ported to the short FlashAttentionMmaDPP type.
# The tile switch of each of the 7 tensor-core variants (the choice, the named types, the split-KV branch) becomes one call. The 8th value of
# mma_epilogue_fused's set, the epilogue of the split's combine, has no use any more and goes too. Every other line stays.
import re, sys
p = sys.argv[1] + "/fkl-self/attention/e16_attention.cu"
s = open(p).read()
region = re.compile(r"^ {16}// the library's automatic choice \(FKL #435.*?^ {16}\} else \{\n.*?^ {16}\}\n", re.S | re.M)
stagings = []
def call(m):
    text = m.group(0)
    kvs = re.findall(r"constexpr fk::AttentionStaging KVS = (fk::AttentionStaging::\w+);", text)
    assert len(kvs) == 1 and text.count("using MmaDPP") == 6 and text.count('throw std::logic_error("flashAttentionMmaTiles') == 3, (kvs, text[:200])
    stagings.append(kvs[0])
    extra = "" if kvs[0].endswith("::COPY") else ", fk::AttentionStaging::COPY, " + kvs[0]
    i = " " * 16
    return (i + "// the short FlashAttentionMmaDPP: its executor chooses the tiles (fk::flashAttentionMmaTiles) and launches one kernel\n" +
            i + "fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, D" + extra + ">>(\n" +
            i + "    stream, fk::FlashAttentionMmaDetails{pt.bh, pt.seq, pt.seq, pt.causal}, qr, kr, vr, stages, products, softmax, output);\n")
s, n = region.subn(call, s)
assert n == 7, n
assert sorted(stagings) == ["fk::AttentionStaging::COPY"] * 5 + ["fk::AttentionStaging::COPY_THEN_STAGE"] * 2, stagings
for a, b in ((""", 1, D * sizeof(__nv_bfloat16))})),
                                         fk::Mul<float>::build(epiA).then(fk::Add<float>::build(epiB))); },""", """, 1, D * sizeof(__nv_bfloat16))}))); },"""),
             ("const auto& [qr, kr, vr, stages, products, softmax, output, epilogue] = set;", "const auto& [qr, kr, vr, stages, products, softmax, output] = set;")):
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)
assert "SplitKVDPP" not in s[s.index("std::vector<V> variants;"):] and "CombineDPP" not in s[s.index("std::vector<V> variants;"):]
open(p, "w").write(s)
print(f"e16_attention.cu: {n} variants use the short type ({stagings.count('fk::AttentionStaging::COPY')} COPY, 2 COPY_THEN_STAGE)")
