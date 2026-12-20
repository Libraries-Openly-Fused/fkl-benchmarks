#!/usr/bin/env python3
"""limit_ptx_params.py <program> <work dir> <out file>

The kernel parameter declarations of the PTX embedded in <program> (cuobjdump -xptx all, into a new folder under <work dir>, removed afterwards: the
PTX of variant B at N = 3,847 is about 147 MiB). Writes to <out file>: the number of .param declarations of the .entry, the first three and the last
two (alignment, type, element count), and the end of their layout in bytes (each parameter placed at the next multiple of its alignment), which is what
ptxas checks against 0x7ffc. scripts/e3_table.py:param_space computes the same layout from the generator's operation sizes.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

program, work, out = sys.argv[1:4]
os.makedirs(work, exist_ok=True)
tmp = tempfile.mkdtemp(prefix="ptx", dir=work)
try:
    subprocess.run(["cuobjdump", "-xptx", "all", program], cwd=tmp, capture_output=True, check=True)
    ptx = sorted(f for f in os.listdir(tmp) if f.endswith(".ptx"))
    txt = open(os.path.join(tmp, ptx[0])).read()
    size_ptx = os.path.getsize(os.path.join(tmp, ptx[0]))
finally:
    shutil.rmtree(tmp)
i = txt.index(".entry")
decl = txt[i:txt.index(")", i) + 1]
params = re.findall(r"\.param\s+(?:\.align\s+(\d+)\s+)?\.(b8|u8|b16|u16|b32|u32|s32|f32|b64|u64|f64)\s+\S+?(?:\[(\d+)\])?\s*[,)\n]", decl)
size = {"b8": 1, "u8": 1, "b16": 2, "u16": 2, "b32": 4, "u32": 4, "s32": 4, "f32": 4, "b64": 8, "u64": 8, "f64": 8}
off = 0
for al, ty, cnt in params:
    a = int(al) if al else size[ty]
    off = (off + a - 1) // a * a + size[ty] * (int(cnt) if cnt else 1)
with open(out, "w") as f:
    f.write(f"# {os.path.basename(program)}: the PTX {ptx} ({size_ptx} bytes), the parameters of its .entry (limit_ptx_params.py)\n")
    f.write(f"parameters: {len(params)}\n")
    f.write(f"first three (align, type, count): {params[:3]}\n")
    f.write(f"last two (align, type, count): {params[-2:]}\n")
    f.write(f"layout end: {off} bytes ({hex(off)}); ptxas' maximum: 0x7ffc = 32764 bytes\n")
print(open(out).read(), end="")
