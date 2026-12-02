#!/usr/bin/env python3
"""WIN-4090: the two e19_crop_sweep_cu binaries (main 61f8978 and 697e578) with three fields masked in both: the main commit string (40 hex,
.rodata), the GNU build ID (the 20-byte descriptor of .note.gnu.build-id) and the 8 hex digits of nvcc's temporary file name
"tmpxft_<8 hex>_" (a string of .strtab). Reports whether every differing byte is in one of them and whether the masked files are identical.
  compare2.py <old binary> <old commit> <new binary> <new commit>"""
import hashlib, re, subprocess, sys
old, oc, new, nc = sys.argv[1:5]
def fields(path, commit):
    b = open(path, "rb").read(); out = []
    k = b.find(commit.encode()); assert k >= 0 and b.find(commit.encode(), k + 1) < 0; out.append(("commit string", k, 40))
    note = [l.split() for l in subprocess.run(["readelf", "-S", "-W", path], capture_output=True, text=True).stdout.replace("[ ", "[").splitlines()
            if ".note.gnu.build-id" in l][0]
    off = int(note[4], 16); assert b[off + 12:off + 16] == b"GNU\0"; out.append(("build ID", off + 16, 20))
    for m in re.finditer(rb"tmpxft_([0-9a-f]{8})_", b): out.append(("tmpxft hex", m.start(1), 8))
    return b, out
a, fa = fields(old, oc); b, fb = fields(new, nc)
print("old fields:", fa); print("new fields:", fb)
assert [(x[0], x[1], x[2]) for x in fa] == [(x[0], x[1], x[2]) for x in fb] and len(a) == len(b), "the fields are not at the same offsets"
diff = [i for i in range(len(a)) if a[i] != b[i]]
outside = [i for i in diff if not any(o <= i < o + l for _, o, l in fa)]
print(f"bytes that differ: {len(diff)}; outside the three fields: {len(outside)}")
ma, mb = bytearray(a), bytearray(b)
for _, o, l in fa: ma[o:o + l] = b"X" * l; mb[o:o + l] = b"X" * l
same = ma == mb
print(f"masked: {'identical' if same else 'NOT identical'}; sha256 {hashlib.sha256(bytes(ma)).hexdigest()} / {hashlib.sha256(bytes(mb)).hexdigest()}")
sys.exit(0 if same and not outside else 1)
