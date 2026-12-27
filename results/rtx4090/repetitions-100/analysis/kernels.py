#!/usr/bin/env python3
"""[ARCH=sm_120] kernels.py <A binary> <B binary> [--list]: the kernels of two programs (sm_89 without ARCH), compared by their machine code (normalised SASS with the register numbers) and by registers and
resources (cuobjdump -res-usage). By name where the names agree, and as multisets of code, because a newer library can rename the types in a kernel's name."""
import os
import subprocess, sys, re, hashlib, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'scripts'))
import sass_tools as st
ARCH = os.environ.get('ARCH', 'sm_89')
def load(p):
    r = subprocess.run(['cuobjdump', '-arch', ARCH, '-sass', p], capture_output=True, text=True)
    if r.returncode: sys.exit(f'cuobjdump failed on {p}: {r.stderr[:300]}')
    f = st.split_functions(r.stdout)
    if not f: sys.exit(f'no kernels in {p}')
    u = subprocess.run(['cuobjdump', '-arch', ARCH, '-res-usage', p], capture_output=True, text=True)
    res = {}; name = None
    for l in (u.stdout + u.stderr).split('\n'):
        m = re.search(r'Function (\S+?):?$', l.strip())
        if m: name = m.group(1); continue
        m = re.search(r'REG:(\d+)', l)
        if m and name: res[name] = ' '.join(l.split('info :')[-1].split() if 'info' in l else l.split()); name = None
    out = {}
    for n, b in f.items():
        body = [x.replace(n, '<self>') for x in st.normalise_sass(b, rename=False)]
        out[n] = (hashlib.sha256('\n'.join(body).encode()).hexdigest(), len(body), res.get(n, '?'))
    return out
key = lambda n: re.sub(r'_GLOBAL__N__[0-9a-f_]+[A-Za-z0-9_]*?_cu_[0-9a-f]+(_\d+)?', '<anon>', re.sub(r'\s+', '', subprocess.run(['c++filt', n], capture_output=True, text=True).stdout.strip()))
a, b = load(sys.argv[1]), load(sys.argv[2])
code = lambda k: collections.Counter((h, r) for h, l, r in k.values())
ca, cb = code(a), code(b)
common = sum((ca & cb).values())
print(f'A {len(a)} kernels, B {len(b)}; same code and resources (as multisets) {common}; only in A {sum((ca-cb).values())}, only in B {sum((cb-ca).values())}; same mangled name {len(set(a)&set(b))}; without a resource line A {sum(v[2]=="?" for v in a.values())} B {sum(v[2]=="?" for v in b.values())}')
for tag, k, only in (('A', a, ca - cb), ('B', b, cb - ca)):
    for n, (h, l, r) in k.items():
        if (h, r) in only: print(f'  only in {tag}: {l} lines, {r}, {key(n)[:230]}')
if '--list' in sys.argv:
    for n, (h, l, r) in b.items(): print('  B', l, r, key(n)[:200])
