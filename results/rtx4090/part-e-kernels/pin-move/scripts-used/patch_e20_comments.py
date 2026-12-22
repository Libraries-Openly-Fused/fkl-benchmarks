#!/usr/bin/env python3
# usage: patch_e20_comments.py <fkl-benchmarks tree>, after patch_e20.py: the comments that said that IsNonZero and Square are the program's own.
import sys
def edit(path, reps):
    s = open(path).read()
    for a, b in reps:
        assert s.count(a) == 1, (path, s.count(a), a[:100])
        s = s.replace(a, b)
    open(path, "w").write(s)
root = sys.argv[1]
edit(root + "/opencv-cuda/reductions/e20_reductions.cu", [
    ("IsNonZero (1u or 0u; below),     Add<uint3>,", "IsNonZero (1u or 0u),            Add<uint3>,"),
    ("Square (as double3; below),      Add<double3>,", "Square (as double3),             Add<double3>,"),
    ("""IsNonZero and Square are operations of this program (a user's operations): FKL's basic operations
//                have neither. The write is""", """fk::IsNonZero<float3, uint3> and fk::Square<float3, double3> are basic operations of FKL
//                (since FKL #449; before, this program defined both, with the same machine code).
//                The write is"""),
    ("""fk::Cast<double3, double3>::build()));
}


// ----""", """fk::Cast<double3, double3>::build()));
}

// ----""")])
for n in ("n10", "n150"):
    edit(root + f"/fkl-self/kernel-tus/e20_fkl_{n}.cu", [("its includes of FKL, the user's operations (namespace e20), its constants and types,", "its includes of FKL, its constants and types,"),
        ("(addFklRow's callFkl, from line 686)", "(addFklRow's callFkl)")])
print("E20 comments: IsNonZero and Square are FKL's")
