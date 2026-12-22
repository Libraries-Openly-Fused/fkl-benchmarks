#!/usr/bin/env python3
"""Part E op move: pr435_sass_identity.py with ONE rename rule, the op move, in place of #435's rule.

  sass_identity_opmove.py <pr435_sass_identity.py> <its arguments...>

A (the side built with E20's own operations) has the kernel names with e20::IsNonZero and e20::Square; B (built against the FKL PR
head, the local definitions removed) has fk::IsNonZero<float3, uint3> and fk::Square<float3, double3> in their place. A's key (the
demangled name, whitespace removed) is rewritten with exactly these two replacements and nothing else:
  e20::IsNonZero -> fk::IsNonZero<float3,uint3>
  e20::Square    -> fk::Square<float3,double3>
The rule is reported as "op move" for every key it changes. Everything else, the pairing, the comparison and the report, is the
script's own (as sass_identity_norename.py does for the no-rename case).
"""
import sys

MOVE = (("e20::IsNonZero", "fk::IsNonZero<float3,uint3>"), ("e20::Square", "fk::Square<float3,double3>"))

path = sys.argv[1]
src = open(path).read()
marker = "def rewrite(key):"
assert src.count(marker) == 1, "pr435_sass_identity.py has no single rewrite(key)"
src = src.replace(marker, "def rewrite(key):\n    s = key\n    for old, new in OP_MOVE:\n        s = s.replace(old, new)\n"
                          "    return s, (\"op move\" if s != key else \"\")  # sass_identity_opmove.py\n\n\ndef _rewrite_with_the_rule(key):")
sys.argv = [path] + sys.argv[2:]
exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path, "OP_MOVE": MOVE})
