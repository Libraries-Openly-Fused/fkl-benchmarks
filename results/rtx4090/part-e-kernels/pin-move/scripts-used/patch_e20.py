#!/usr/bin/env python3
"""Part E op move, scratch only: removes E20's own operations (namespace e20 { IsNonZero, Square }) from the NVIDIA program and the two
E20 TUs and uses FKL's in their place. Every change is checked: the block must be found once, as the expected lines, and each use once.
  patch_e20.py <fkl-benchmarks worktree>
Comments are not changed (a scratch build for the SASS check; the fkl-benchmarks PR after the merge words them).
"""
import sys
W = sys.argv[1]
FILES = ["opencv-cuda/reductions/e20_reductions.cu", "fkl-self/kernel-tus/e20_fkl_n10.cu", "fkl-self/kernel-tus/e20_fkl_n150.cu"]
USES = (("fk::make_tuple(e20::IsNonZero::build(), AddCount::build(), fk::Cast<uint3, double3>::build())",
         "fk::make_tuple(fk::IsNonZero<float3, uint3>::build(), AddCount::build(), fk::Cast<uint3, double3>::build())"),
        ("fk::make_tuple(e20::Square::build(), AddSum::build(), fk::Cast<double3, double3>::build())",
         "fk::make_tuple(fk::Square<float3, double3>::build(), AddSum::build(), fk::Cast<double3, double3>::build())"))
for f in FILES:
    p = f"{W}/{f}"
    lines = open(p).read().split("\n")
    starts = [i for i, l in enumerate(lines) if l == "namespace e20 {"]
    ends = [i for i, l in enumerate(lines) if l == "} // namespace e20"]
    assert len(starts) == 1 and len(ends) == 1 and ends[0] > starts[0], f"{f}: namespace e20 not found once"
    s, e = starts[0], ends[0]
    block = lines[s:e + 1]
    assert sum(l.startswith("struct IsNonZero {") for l in block) == 1 and sum(l.startswith("struct Square {") for l in block) == 1, f"{f}: block"
    assert sum(l.startswith("struct ") for l in block) == 2, f"{f}: other structs in namespace e20"
    # the comment line just above the block, which names it, and the blank line after it go with it
    first = s - 1 if lines[s - 1].startswith("// ---- The user's operations of the fkl rows") else s
    last = e + 1 if lines[e + 1] == "" else e
    removed = lines[first:last + 1]
    lines = lines[:first] + lines[last + 1:]
    text = "\n".join(lines)
    for old, new in USES:
        assert text.count(old) == 1, f"{f}: use not found once: {old}"
        text = text.replace(old, new)
    assert "e20::" not in text, f"{f}: e20:: is still used"
    open(p, "w").write(text)
    print(f"{f}: removed lines {first + 1}-{last + 1} ({len(removed)} lines: namespace e20 with IsNonZero and Square), 2 uses replaced")
