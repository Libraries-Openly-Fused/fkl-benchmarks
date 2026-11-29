#!/usr/bin/env python3
"""PIN-PRE-CUDA: pr435_sass_identity.py with the name rule of PR #81 (pin-reduce-rgb) in place of FKL #435's, for the kernels whose names the
PR changes: the read chain gains the operations the PR adds (CPU only: cuobjdump, nothing is run).

  sass_identity_newops.py <pr435_sass_identity.py> <its arguments...>

A's key (the demangled name, whitespace removed) is rewritten, and nothing else changes:
  E19 (e19_crop_sweep, e19_batched_box): after UnaryInstantiableOperation<RGB2Gray<uchar3, float, 0>> come
      UnaryInstantiableOperation<SaturateCast<float, unsigned char>> and UnaryInstantiableOperation<Cast<unsigned char, float>>;
  thread fusion: UnaryInstantiableOperation<RGB2Gray<uchar4, unsigned char, 0>> becomes UnaryInstantiableOperation<RGB2Gray<uchar4, float, 0>>,
      UnaryInstantiableOperation<SaturateCast<float, unsigned char>>.
A kernel whose name the rule does not change keeps its key (rule ""). Everything else, the comparison and the report, is the script's own.
"""
import sys

path = sys.argv[1]
src = open(path).read()
marker = "def rewrite(key):"
assert src.count(marker) == 1, "pr435_sass_identity.py has no single rewrite(key)"
NEW = '''def rewrite(key):
    g3 = "fk::UnaryInstantiableOperation<fk::RGB2Gray<uchar3,float,(fk::GrayFormula)0>>"
    g4 = "fk::UnaryInstantiableOperation<fk::RGB2Gray<uchar4,unsignedchar,(fk::GrayFormula)0>>"
    sc = "fk::UnaryInstantiableOperation<fk::SaturateCast<float,unsignedchar>>"
    ca = "fk::UnaryInstantiableOperation<fk::Cast<unsignedchar,float>>"
    k = key.replace(g3, g3 + "," + sc + "," + ca)
    k = k.replace(g4, "fk::UnaryInstantiableOperation<fk::RGB2Gray<uchar4,float,(fk::GrayFormula)0>>," + sc)
    return k, ("PR #81 read chain" if k != key else "")


def _rewrite_of_435(key):'''
src = src.replace(marker, NEW)
sys.argv = [path] + sys.argv[2:]
exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path})
