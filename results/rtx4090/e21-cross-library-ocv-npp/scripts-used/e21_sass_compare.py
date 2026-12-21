#!/usr/bin/env python3
"""E21-OCV-NPP: compare the SASS of e21_cross_library_cu between builds, function by function (CPU only).
  e21_sass_compare.py <label>=<cuobjdump -sass dump> <label>=<dump> [...]      (the first dump is the base; prints to stdout, exit 1 on a difference)
Two lines are masked before the comparison, and nothing else:
  - the translation unit's id in the anonymous namespace, _GLOBAL__N__<8 hex>_ -> _GLOBAL__N__X_ (it differs between builds of the same source);
  - the ELF's "identifier = <source path>" lines (the checkout's path).
A function's SASS is every line from its "Function : <name>" line up to the next one (or the end of the dump)."""
import hashlib
import re
import sys

MASK = re.compile(r"_GLOBAL__N__[0-9a-f]{8}_")


def functions(path):
    out, cur, body = {}, None, []
    for line in open(path):
        if line.strip().startswith("identifier = "):
            continue
        line = MASK.sub("_GLOBAL__N__X_", line)
        m = re.match(r"^\s*Function : (\S+)", line)
        if m:
            if cur:
                out[cur] = "".join(body)
            cur, body = m.group(1), []
            continue
        if cur:
            body.append(line)
    if cur:
        out[cur] = "".join(body)
    return out


dumps = [a.split("=", 1) for a in sys.argv[1:]]
base_label, base_path = dumps[0]
base = functions(base_path)
bad = 0
print(f"base: {base_label} ({base_path}, sha256 {hashlib.sha256(open(base_path, 'rb').read()).hexdigest()}): {len(base)} functions")
for label, path in dumps[1:]:
    other = functions(path)
    same = [f for f in base if f in other and base[f] == other[f]]
    diff = [f for f in base if f in other and base[f] != other[f]]
    only_base = [f for f in base if f not in other]
    only_other = [f for f in other if f not in base]
    bad += len(diff) + len(only_base) + len(only_other)
    print(f"{label} ({path}, sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}): {len(other)} functions; identical {len(same)}/{len(base)}, "
          f"different {len(diff)}, only in {base_label} {len(only_base)}, only in {label} {len(only_other)}")
    for f in diff + only_base + only_other:
        print(f"  {f}")
for f in base:
    print(f"function {f}: {len(base[f].splitlines())} SASS lines")
print("problems: " + ("none" if bad == 0 else f"{bad} function(s) differ or are missing"))
sys.exit(1 if bad else 0)
