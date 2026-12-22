#!/usr/bin/env python3
# usage: patch_units.py <fkl-benchmarks tree>: #123's 8 attention units (explicit tiles) replaced by 6 units with the short FlashAttentionMmaDPP call,
# one per variant and head size; the comments of the units' CMakeLists.txt, of fkl-self/CMakeLists.txt and of e16_attention.cu follow.
import os, re, sys
root = sys.argv[1]; d = root + "/fkl-self/kernel-tus/"
OLD = {"e16_mma_raw_d64": ["d64_q128_kv64_w4", "d64_q64_kv64_w4"], "e16_mma_raw_d128": ["d128_q64_kv64_w4"],
       "e16_mma_epilogue_fused_d64": ["d64_q128_kv64_w4", "d64_q64_kv64_w4"], "e16_mma_epilogue_fused_d128": ["d128_q64_kv64_w4"],
       "e16_mma_fp8kv_fused_d64": ["d64_q128_kv32_w4"], "e16_mma_fp8kv_fused_d128": ["d128_q64_kv32_w4"]}
# the kernels of a unit, and those that a row of E16's record launches (results/rtx4090/e16-retime-ad1dbbb, S = 512 to 8,192)
KERNELS = {("COPY", 64): (3, "the tiles 128 x 64, 64 x 128 and 64 x 64, 4 warps", "E16's rows launch the three"),
           ("COPY", 128): (2, "the tiles 128 x 128 with 8 warps and 64 x 64 with 4", "E16's rows launch the 64 x 64 one only"),
           ("STAGE", 64): (1, "the tile 128 x 32, 4 warps", "E16's rows launch it"),
           ("STAGE", 128): (1, "the tile 64 x 32, 4 warps", "E16's rows launch it")}
WORD = {1: "one kernel", 2: "two kernels", 3: "three kernels"}
for new, olds in OLD.items():
    variant, dim = re.fullmatch(r"e16_(\w+)_d(\d+)", new).groups()
    files = [d + "e16_" + variant + "_" + o + ".cu" for o in olds]
    s = open(files[0]).read()
    staged = "KVS = fk::AttentionStaging::COPY_THEN_STAGE;" in s
    n, tiles, rows = KERNELS["STAGE" if staged else "COPY", int(dim)]
    a = s.index("// Part E (the compile cost"); b = s.index("#include <fused_kernel/fused_kernel.h>")
    s = s[:a] + f"""// Part E (the compile cost): E16's {variant} call at D = {dim}, alone in its translation unit, with the short fk::FlashAttentionMmaDPP, whose
// executor chooses the tiles at run time. So the unit compiles {WORD[n]}: {tiles}
// ({rows}). The code is the program's (fkl-self/attention/e16_attention.cu): its includes of FKL, its Point, the variant's
// argument set (its prepare) and its launch. It is compiled to an object (no main); the SASS of its kernels is identical to the program's.
""" + s[b:]
    old = "e16_" + variant + "_" + olds[0]
    assert s.count("void " + old + "(") == 1
    s = s.replace("void " + old + "(", "void " + new + "(")
    a = s.index("    using QIOp = std::decay_t<decltype(qr)>;"); b = s.index("}\n", s.index("fk::executeOperations<MmaDPP>"))
    extra = ", fk::AttentionStaging::COPY, fk::AttentionStaging::COPY_THEN_STAGE" if staged else ""
    s = s[:a] + f"""    fk::executeOperations<fk::FlashAttentionMmaDPP<fk::ParArch::GPU_NVIDIA, D{extra}>>(
        stream, fk::FlashAttentionMmaDetails{{pt.bh, pt.seq, pt.seq, pt.causal}}, qr, kr, vr, stages, products, softmax, output);
""" + s[b:]
    if "epilogue" in variant:   # the 8th value of the set was for the split's combine only
        s, k = re.subn(r"(D \* sizeof\(__nv_bfloat16\)\)\}\))\),\n\s*fk::Mul<float>::build\(epiA\)\.then\(fk::Add<float>::build\(epiB\)\)\);", r"\1));", s)
        assert k == 1, (new, k)
        assert s.count("softmax, output, epilogue] = set;") == 1
        s = s.replace("softmax, output, epilogue] = set;", "softmax, output] = set;")
    assert "#include <type_traits>\n" in s and "std::decay_t" not in s
    s = s.replace("#include <type_traits>\n", "")
    for f in files: os.remove(f)
    open(d + new + ".cu", "w").write(s)
def edit(path, reps):
    s = open(path).read()
    for a, b in reps:
        assert s.count(a) == 1, (path, s.count(a), a[:100])
        s = s.replace(a, b)
    open(path, "w").write(s)
c = open(d + "CMakeLists.txt").read(); i = c.index("if(FKLB_HAVE_cu)")
open(d + "CMakeLists.txt", "w").write("""# Part E (the compile cost of the programs' FKL calls): ten translation units, each with ONE call of the programs E19 (e19_crop_sweep_cu), E20
# (e20_reductions_cu) and E16 (e16_attention_cu), with the programs' code and flags (fklb_setup_cuda_target). The E19 and E20 units compile one
# kernel each. The E16 units use the short fk::FlashAttentionMmaDPP, which chooses its tiles at run time, so each compiles the kernels of all the
# tiles of its head size: mma_raw and mma_epilogue_fused 3 at D = 64 and 2 at D = 128, mma_fp8kv_fused 1. Each unit is an OBJECT library (no main,
# nothing links or runs), kernel_tu_<file name>, outside `all`; the target kernel_tus builds the ten. Part E's record
# (results/rtx4090/part-e-kernels/) times their compiles as E3 does, and checks that every kernel's SASS is the program's.
set(FKLB_KERNEL_TUS
    e19_fkl_batch_n10 e19_fkl_batch_n150
    e20_fkl_n10 e20_fkl_n150
    e16_mma_raw_d64 e16_mma_raw_d128
    e16_mma_epilogue_fused_d64 e16_mma_epilogue_fused_d128
    e16_mma_fp8kv_fused_d64 e16_mma_fp8kv_fused_d128)
""" + c[i:])
edit(root + "/fkl-self/CMakeLists.txt", [("""# Part E (fkl-self/kernel-tus/): twelve one-kernel translation units of E19, E20 and E16, for the compile cost of one kernel (outside `all`;
# target kernel_tus)
""", """# Part E (fkl-self/kernel-tus/): ten translation units, each with one FKL call of E19, E20 or E16, for its compile cost (outside `all`; target
# kernel_tus)
""")])
edit(root + "/fkl-self/attention/e16_attention.cu", [
    ("""// same with its own 9 softmax IOps and FloatToBf16 then PerThreadWrite<ND::_3D, ushort>.
""", """// same with its own 9 softmax IOps and FloatToBf16 then PerThreadWrite<ND::_3D, ushort>.
// FKL #449: the tensor-core calls use the short fk::FlashAttentionMmaDPP, whose executor chooses the tiles at run time (fk::flashAttentionMmaTiles) and launches one
// kernel. Before, this program chose them, with the split of the KV range, which no recorded row used.
"""),
    ("the library chooses the tiles (no tuning: fk::flashAttentionMmaTiles and fk::flashAttentionMmaSplits, the choice of executeFlashAttentionMma<D, 0, 0, 4> before FKL #435, and FlashAttentionDPP's default <32, 4>)",
     "the library chooses the tiles (no tuning: the short fk::FlashAttentionMmaDPP takes fk::flashAttentionMmaTiles' choice, no split of the KV range, and FlashAttentionDPP's default <32, 4>)")])
print("kernel-tus: 6 attention units with the short call replace 8; 10 units in all")
