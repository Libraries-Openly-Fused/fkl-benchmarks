#!/usr/bin/env python3
"""The kernels that an older program has too: their machine code, registers and memory in both programs. Nothing is run.

  old_kernels.py <older program> <newer program> [--llvm <folder of LLVM's tools>]

A program has one code object per source file. The code objects of the newer program whose kernels have the affine step as their epilogue (e16::CkAffineEpilogue) are left out and named; the others are paired with those of
the older program by their position, as scripts/devcode_compare.py does it, and every function is compared, once without and once with the numbers of the branch targets. The registers and the memory are those of the
code objects' notes. Exit 0: everything is the same."""
import argparse, os, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'scripts'))
import devcode_compare

ap = argparse.ArgumentParser(); ap.add_argument('old'); ap.add_argument('new'); ap.add_argument('--llvm', default='/opt/rocm/core-10.1/lib/llvm/bin'); a = ap.parse_args()
run = lambda *c, **k: subprocess.run(c, capture_output=True, text=True, check=True, **k).stdout

def notes(co):
    """{kernel: every value of its notes except the arguments}"""
    out = {}
    for entry in re.split(r'\n\s+- \.args:', run(a.llvm + '/llvm-readelf', '--notes', co)):
        name = re.search(r'\n\s+\.name:\s+(\S+)', entry)
        if name: out[name.group(1)] = sorted(re.findall(r'\n\s+\.(\w+_count|\w+_size|uses_dynamic_stack):\s+(\S+)', entry))
    if not all(len(v) >= 10 for v in out.values()): sys.exit(f'{co}: a kernel without its registers and memory in the notes')
    return out

ok = True
with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
    objects = []
    for side, program in (('a', a.old), ('b', a.new)):
        os.mkdir(f'{tmp}/{side}'); objects.append(devcode_compare.code_objects(a.llvm, 'gfx1200', program, f'{tmp}/{side}'))
        commits = sorted({c.decode() for c in re.findall(rb'(?<=\0)([0-9a-f]{40}(?:-dirty)?)(?=\0)', open(program, 'rb').read())})
        print(f'{"older" if side == "a" else "newer"} program: {run("sha256sum", program).split()[0]}, built from the commits {" and ".join(commits)} (one of fkl-benchmarks, one of FKL), {len(objects[-1])} code objects')
    old, new = objects; added = [o for o in new if any('CkAffineEpilogue' in k for k in notes(o[1]))]; kept = [o for o in new if o not in added]
    print(f'left out of the newer program: {len(added)} code objects with {sum(len(notes(o[1])) for o in added)} kernels')
    for o in added: print('  ' + ' '.join(re.sub(r'.*TileFmhaShape<ck_tile::sequence<([^>]*)>.*?SimplifiedGenericAttentionMask<(\w+)>.*', r'tile \1, causal \2, with CkAffineEpilogue', k) for k in run(a.llvm + '/llvm-cxxfilt', input='\n'.join(notes(o[1]))).strip().split('\n') if 'CkAffineEpilogue' in k))
    for labels in (False, True):
        x, y, mode = devcode_compare.compared(a.llvm, old, kept, labels); same = sum(k in y and x[k] == y[k] for k in x); ok &= same == len(x) == len(y) and mode == 'paired by position'
        print(f'machine code{", with the numbers of the branch targets" if labels else ""}: {len(x)} functions in the older program, {len(y)} in the newer one, the same {same} ({mode})')
    x, y = [notes(o[1]) for o in old], [notes(o[1]) for o in kept]; same = sum(len(p) for p, q in zip(x, y) if p == q); total = sum(map(len, x)); ok &= x == y
    print(f'registers and memory: {total} kernels in the code objects of the older program (a kernel that several code objects have counts every time), {sum(map(len, y))} in those of the newer one, the same {same}; compared: {", ".join(k for k, _ in next(v for p in x for v in p.values()))}')
print('THE OLD KERNELS ARE THE SAME' if ok else 'DIFFERENCES'); sys.exit(0 if ok else 1)
