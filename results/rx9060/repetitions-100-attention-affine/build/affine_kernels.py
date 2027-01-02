#!/usr/bin/env python3
"""The kernels with the affine step as their epilogue (row ck_epilogue_fused) against the same kernels without the step, both read from one program. Nothing is run.

  affine_kernels.py <program> --objects <folder> [<folder> ...] [--llvm <folder of LLVM's tools>]

The name of a kernel of CK holds all its template parameters. So the kernel without the step is the one whose name is the same after e16::CkAffineEpilogue is replaced by CK's own epilogue,
ck_tile::Default2DEpilogue (its second parameter is void by default). The program can have it twice: from CK's own library and from a line of ck_tiles.txt; both are compared. --objects: the folders with the object files of CK's library and of the
tiles. They only give the files their names: a code object of the program is that of an object file if all its bytes are the same.
Compared: the number of every operation in the whole kernel and between the first and the last matrix instruction (v_dual_* counts as its two operations), the registers and the memory.
Exit 0: every kernel has a partner, only v_fma_f32 and s_delay_alu differ, nothing differs between the matrix instructions, and registers and memory are the same."""
import argparse, collections, glob, hashlib, os, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', 'scripts'))
import devcode_compare

ap = argparse.ArgumentParser(); ap.add_argument('program'); ap.add_argument('--objects', nargs='+', required=True); ap.add_argument('--llvm', default='/opt/rocm/core-10.1/lib/llvm/bin'); a = ap.parse_args()
KEYS = ('sgpr_count', 'vgpr_count', 'group_segment_fixed_size', 'private_segment_fixed_size', 'kernarg_segment_size', 'sgpr_spill_count', 'vgpr_spill_count')
run = lambda *c, **k: subprocess.run(c, capture_output=True, text=True, check=True, **k).stdout
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()

def kernels(co):
    """{demangled name: (instructions, resources)} of a code object"""
    code, name = {}, None
    for line in run(a.llvm + '/llvm-objdump', '-d', '--no-show-raw-insn', co).split('\n'):
        m = re.match(r'[0-9a-f]+ <(.+)>:$', line)
        if m: name = m.group(1); code[name] = []; continue
        line = line.split('//')[0].strip()
        if name and line and line != '...': code[name].append(line)
    res = {}
    for entry in re.split(r'\n\s+- \.args:', run(a.llvm + '/llvm-readelf', '--notes', co)):
        m = re.search(r'\n\s+\.name:\s+(\S+)', entry)
        if m: res[m.group(1)] = tuple(int((re.search(rf'\n\s+\.{k}:\s+(\d+)', entry) or [0, 0])[1]) for k in KEYS)
    names = [n for n in code if n in res]
    for n in names:
        while code[n] and code[n][-1].split()[0] in ('s_code_end', 's_nop'): code[n].pop()
    return {d: (code[n], res[n]) for n, d in zip(names, run(a.llvm + '/llvm-cxxfilt', input='\n'.join(names)).split('\n'))}

def operations(code):
    return collections.Counter(re.sub(r'_e(32|64)(_dpp)?$', '', part.split()[0]).replace('v_dual_', 'v_') for line in code for part in line.split(' :: '))

def middle(code):
    w = [i for i, line in enumerate(code) if line.startswith('v_wmma')]
    return operations(code[w[0]:w[-1] + 1])

ok = True
with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
    for d in ('o', 'p'): os.mkdir(f'{tmp}/{d}')
    files = {}
    for folder in a.objects:
        for f in sorted(glob.glob(folder + '/*.o')):
            for _, co in devcode_compare.code_objects(a.llvm, 'gfx1200', f, tmp + '/o') or []: files[sha(co)] = ("CK's library: " if 'nsink' in f else 'ck_tiles.txt: ') + re.sub(r'(_gfx12)?(\.hip)?\.o$', '', os.path.basename(f))
    affine, plain = {}, collections.defaultdict(list)
    for _, co in devcode_compare.code_objects(a.llvm, 'gfx1200', a.program, tmp + '/p'):
        source = files.get(sha(co), 'the program itself')
        for name, k in kernels(co).items():
            if 'e16::CkAffineEpilogue<' in name: affine[name] = (source, k)
            elif 'ck_tile::FmhaFwdKernel<' in name: plain[name].append((source, k))
    print(f'program {sha(a.program)}\n{len(affine)} kernels with the affine step; registers and memory: {", ".join(KEYS)}')
    for name, (source, (code, res)) in sorted(affine.items(), key=lambda x: x[1][0]):
        partners = plain.get(re.sub(r'e16::CkAffineEpilogue<(ck_tile::Default2DEpilogueProblem<[^<>]*>)>', r'ck_tile::Default2DEpilogue<\1, void>', name), [])
        print(f'\n{source.split(": ")[1]}: {len(code)} instructions; {" ".join(map(str, res))}'); ok &= bool(partners)
        for psource, (pcode, pres) in sorted(partners):
            x, y = operations(pcode), operations(code); differ = {k: f'{x[k]} -> {y[k]}' for k in sorted(set(x) | set(y)) if x[k] != y[k]}
            m, n = middle(pcode), middle(code); good = set(differ) == {'v_fma_f32', 's_delay_alu'} and m == n and pres == res; ok &= good
            print(f'  against {psource}\n    {len(pcode)} instructions; operations that differ: {", ".join(f"{k} {v}" for k, v in differ.items())}; '
                  f'between the first and the last matrix instruction {sum(m.values())} and {sum(n.values())} operations, {"the same" if m == n else "DIFFERENT"}; registers and memory {"the same" if pres == res else "DIFFERENT " + " ".join(map(str, pres))}')
        if not partners: print('  NO KERNEL WITHOUT THE STEP IN THE PROGRAM')
print('\n' + ('only the affine step differs in every kernel' if ok else 'DIFFERENCES')); sys.exit(0 if ok else 1)
