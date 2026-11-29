#!/usr/bin/env python3
"""WIN-4090: e19_crop_sweep_cu of main 697e578 against the one of main 61f8978 (595270b2...): the sha256 of each, the bytes that differ,
where the main commit string (40 hex) sits in each, and the comparison with that string masked (40 bytes of 'X' in both). CPU only, reads files.
  compare.py <old binary> <old commit> <new binary> <new commit>"""
import hashlib, sys
old, oc, new, nc = sys.argv[1:5]
a, b = open(old, "rb").read(), open(new, "rb").read()
print(f"old {old}: {len(a)} bytes, sha256 {hashlib.sha256(a).hexdigest()}")
print(f"new {new}: {len(b)} bytes, sha256 {hashlib.sha256(b).hexdigest()}")
if len(a) != len(b):
    print("the sizes differ: no byte comparison"); sys.exit(1)
diff = [i for i in range(len(a)) if a[i] != b[i]]
def spans(ix):
    out = []
    for i in ix:
        if out and i == out[-1][1] + 1: out[-1][1] = i
        else: out.append([i, i])
    return out
print(f"bytes that differ: {len(diff)}, in {len(spans(diff))} spans: {[(s, e - s + 1) for s, e in spans(diff)][:20]}")
def where(buf, s):
    k, out = 0, []
    while (k := buf.find(s.encode(), k)) >= 0: out.append(k); k += 1
    return out
po, pn = where(a, oc), where(b, nc)
print(f"the old commit {oc} at offsets {po} of the old binary; the new commit {nc} at offsets {pn} of the new one")
print(f"the old commit in the new binary: {where(b, oc)}; the new commit in the old binary: {where(a, nc)}")
inside = all(any(p <= i < p + 40 for p in po) for i in diff) and po == pn
print(f"every differing byte is inside the commit string, at the same offsets in both: {inside}")
ma, mb = bytearray(a), bytearray(b)
for p in po: ma[p:p + 40] = b"X" * 40
for p in pn: mb[p:p + 40] = b"X" * 40
same = bytes(ma) == bytes(mb)
print(f"with the commit string masked: {'identical' if same else 'NOT identical'} (sha256 {hashlib.sha256(bytes(ma)).hexdigest()} / {hashlib.sha256(bytes(mb)).hexdigest()})")
sys.exit(0 if same and inside else 1)
