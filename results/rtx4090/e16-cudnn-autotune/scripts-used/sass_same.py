# every kernel of two binaries, instruction text and encoding (cuobjdump -sass), by name; the hash of anonymous namespaces and of the file is taken out of the names. sass_same.py <A> <B> <arch>
import collections, re, subprocess, sys
OBJ = '/home/oscar/tfkl-bench/toolchains/cuda-13.4.3/bin/cuobjdump'
def kernels(f, arch):
    out = subprocess.run([OBJ, '-sass', '-arch', arch, f], capture_output=True, text=True, check=True).stdout; r = collections.defaultdict(list); name = None
    for l in out.splitlines():
        m = re.match(r'\s*Function : (\S+)', l)
        if m: name = re.sub(r'[0-9a-f]{8}_\d+_[A-Za-z0-9_]*?_cu_[0-9a-f]{8}(_\d+)?', 'HASH', re.sub(r'_GLOBAL__N__[0-9a-f]+', 'ANON', m[1])); r[name].append([]); continue
        if name and re.match(r'\s*/\*[0-9a-f]{4,}\*/|\s+/\* 0x', l): r[name][-1].append(re.sub(r'\s+', ' ', l).strip())
    return r
a, b = kernels(sys.argv[1], sys.argv[3]), kernels(sys.argv[2], sys.argv[3]); na, nb = sum(map(len, a.values())), sum(map(len, b.values())); same = sum(sorted(map(tuple, a[k])) == sorted(map(tuple, b[k])) and len(a[k]) or 0 for k in a if k in b)
lines = sum(len(x) for v in a.values() for x in v)
print(f'{sys.argv[1].split("/")[-1]}: A {na}, B {nb}, identical {same}, lines {lines}, only in A {len(set(a) - set(b))}, only in B {len(set(b) - set(a))}: {"IDENTICAL" if na and na == nb == same else "NOT PROVEN"}'); sys.exit(0 if na and na == nb == same else 1)
