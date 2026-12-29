#!/usr/bin/env python3
"""make_record.py <4090|5050> <run folder> <record folder, new>: copies a finished window into a record without the lists of running processes, the logs of the load and the caches; what is left out goes into left-out.txt"""
import hashlib, os, re, shutil, sys
card, run, rec = sys.argv[1:4]; w = f'{run}/window'; os.makedirs(rec)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
shutil.copytree(w, f'{rec}/window', ignore=lambda d, n: [x for x in n if d == w and x in ('caches', 'load.log')])
NOTE = '[the list of running processes is left out of this record, see left-out.txt]\n'
o = [f'# Left out of this record; the whole files are kept in scratch/rep100-gpu/{os.path.basename(run)}.', '# 1. Lists of the processes that ran on this desktop:']
for name in ('environment-before.txt', 'environment-after.txt'):
    L = open(f'{w}/{name}').readlines(); i = next(i for i, l in enumerate(L) if re.match(r'\s*PID\s+%CPU', l)); n = i + 1
    while n < len(L) and re.match(r'\s*\d+\s+\d+\.\d+\s+\d+\s', L[n]): n += 1
    gpu = n < len(L) and L[n].startswith('compute contexts on both GPUs:'); m = n + gpu
    open(f'{rec}/window/{name}', 'w').writelines(L[:i] + [NOTE] + L[m:])
    o.append(f'{sha(f"{w}/{name}")}  window/{name}: {n - i} lines (the {n - i - 1} processes with the most CPU time, and their header){" and the line with the processes that hold a GPU context" if gpu else ""} replaced by a note; the sha256 is that of the whole file')
o.append(f'{sha(f"{w}/load.log")}  window/load.log: the load every 5 s with the busiest processes, left out as a whole ({os.path.getsize(f"{w}/load.log")} bytes)')
o += ['# 2. window-tmp/, the shared TMPDIR of the window.', '# 3. window/caches/: what the programs cached, a new folder for every run. Files, bytes, folder:']
C = f'{w}/caches'
for d in sorted(x for x, _, _ in os.walk(C) if re.search(r'/caches/(timed/[^/]+/run\d+|heat-up/[^/]+)$', x)):
    s = [os.path.getsize(f'{a}/{x}') for a, _, f in os.walk(d) for x in f]; o.append(f'{len(s)} {sum(s)} window/{d[len(w) + 1:]}')
open(f'{rec}/left-out.txt', 'w').write('\n'.join(o) + '\n')
for f in ('inputs-sha256.txt', 'inputs-fp8-sha256.txt', 'flashinfer-modules.sha256'):
    if os.path.exists(f'{run}/{f}'): shutil.copy(f'{run}/{f}', rec)
