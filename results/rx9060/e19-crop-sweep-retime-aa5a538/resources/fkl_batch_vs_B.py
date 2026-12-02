# fkl_batch_vs_B.py: the fkl_batch kernels (launchDPP_Kernel<MorphologyDPP, BatchRead<N>>, 16 N) and fkl_loop's kernel of this window's
# e19_crop_sweep_hip (481a133, FKL aa5a538) against B: a code object of pinrgb-base-hip (fkl-benchmarks 522c5d4, FKL 304492a), whose
# fkl_batch listings equal the 304492a re-time's B at 16 of 16 N (e19_resources.py's digest). Per kernel: the instruction counts and the
# lines that differ (difflib, the '...' zero-byte lines left out), as text and with the register numbers normalised. Compile products only.
import re, sys, tempfile, difflib
sys.path.insert(0, '/home/cudeiro/rocm-fkl-benchmarks/tmp/wt-windows-481a133/scripts')
import devcode_compare as dc
import isa_pipeline_kernels as ipk
LLVM = '/opt/rocm/core-10.1/lib/llvm/bin'; NS = '/home/cudeiro/rocm-fkl-benchmarks/tmp'
ART = {'B': NS + '/e19why/co/B-bin.co', 'window': NS + '/windows/481a133/bins/e19_crop_sweep_hip'}
BATCH = re.compile(r'BatchReadILNS_11PlanePolicyE0ELm(\d+)E')
K = {}
for L, p in ART.items():
    with tempfile.TemporaryDirectory(dir=NS + '/sys') as tmp:
        co = p if p.endswith('.co') else dc.code_object(LLVM, 'gfx1200', p, tmp)
        meta = ipk.metadata(LLVM, co); ins = ipk.instruction_lines(LLVM, co)
    d = {}
    for n in meta:
        if n.startswith('_ZN2fk16launchDPP_KernelINS_13MorphologyDPPI') and BATCH.search(n):
            d[int(BATCH.search(n).group(1))] = [x for x in ins[n] if x != '...']
        elif n.startswith('_ZN2fk16launchDPP_KernelINS_15LinearFilterDPPI'):
            d['fkl_loop'] = [x for x in ins[n] if x != '...']
    K[L] = d
norm = lambda ls: [re.sub(r'\b[vs]\[?\d+(:\d+)?\]?', 'R', x) for x in ls]
dif = lambda a, b: [l for l in difflib.unified_diff(a, b, lineterm='', n=0) if l[:1] in '+-' and l[:3] not in ('+++', '---')]
keys = sorted(k for k in K['window'] if k != 'fkl_loop') + ['fkl_loop']
print('kernel\tinstructions_B\tinstructions_window\tdiffering_lines\tdiffering_lines_registers_normalised\tthe differing lines (normalised)')
for k in keys:
    a, b = K['B'][k], K['window'][k]
    nr = dif(norm(a), norm(b))
    print(f"{'N=' + str(k) if k != 'fkl_loop' else k}\t{len(a)}\t{len(b)}\t{len(dif(a, b))}\t{len(nr)}\t{' ; '.join(nr)}")
