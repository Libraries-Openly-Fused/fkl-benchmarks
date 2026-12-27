#!/usr/bin/env python3
"""make_window.py <4090|5050> <official|rehearsal> <S> <main commit> <FKL commit> [--warmup-ms 500]: writes S/window.sh or S/window-rehearsal.sh and, the first time, S/window-files.sha256 (the manifest). S holds main/ (the
worktree), build-att/, build-cv/ (RTX 4090), the lists of the inputs and of FlashInfer's modules, check_run.py, functions.sh and e19_sweep.sh. Nothing is overwritten."""
import argparse, glob, hashlib, os, sys
ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ('card', 'kind', 'S', 'main', 'fkl')]; ap.add_argument('--warmup-ms', default='500'); a = ap.parse_args()
assert a.card in ('4090', '5050') and a.kind in ('official', 'rehearsal') and os.path.isabs(a.S)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
big, S = a.card == '4090', a.S
files = sorted(glob.glob(S + '/build-att/bin/*') + glob.glob(S + '/build-cv/bin/*'))
files += [f'{S}/main/{x}' for x in ['scripts/triton_env.sh', 'scripts/quiet_check.sh', 'scripts/os_kernel_lines.sh', 'scripts/load_logger.py', 'pytorch-attention/e16_baselines.py']
          + (['pytorch-attention/e16_flashinfer.py'] + [f'cross-library/e21_{x}.py' for x in ('harness', 'torch', 'jax', 'tvm', 'triton')] if big else ['pytorch-attention/e16_fp8_baselines.py', 'pytorch-attention/e16_flashinfer_prims.py'])]
files += [f'{S}/{x}' for x in ['check_run.py', 'functions.sh', 'e19_sweep.sh', 'inputs-sha256.txt', 'inputs-fp8-sha256.txt', 'flashinfer-modules.sha256'] + (['frame/frame.bin'] if big else ['plan-choices-fp8.tsv'])]
want = ['e16_attention_cu', 'e16_cudnn_cu', 'e16_cutlass_cu', 'e16_fp8_cu', 'e4_preprocessing_cu', 'benchmark_npp_batchresize_x_split3D_cu', 'e19_crop_sweep_cu', 'e20_reductions_cu', 'e9_cross_library_cu', 'e21_cross_library_cu', 'e21_halide_cpp'] if big \
    else ['e16_fp8_cu', 'e16_fp8_cutlass_cu']
have = [os.path.basename(f) for f in files if '/bin/' in f]
assert sorted(have) == sorted(want), (sorted(have), sorted(want))
m = f'{S}/window-files.sha256'; text = ''.join(f'{sha(f)}  {f}\n' for f in files)
if os.path.exists(m): assert open(m).read() == text, 'the manifest exists and differs'
else: open(m, 'x').write(text)
groups = '''declare -A GROUP=([a]="fkl cudnn cutlass fp8 fi py" [t]="cpp torch jax tvm triton halide" [p]="e4 npp e19 e20 e9"); GROUPORDER=("a t p" "p t a" "t p a" "a p t" "p a t")''' if big else \
         '''declare -A GROUP=([a]="fp8 fp8cutlass fp8py prims"); GROUPORDER=(a a a a a)'''
off = a.kind == 'official'; name = f'rep100-rtx{a.card}' + ('' if off else '-rehearsal'); self = 'window.sh' if off else 'window-rehearsal.sh'
v = {'NAME': name, 'GPUNAME': f'RTX {a.card}', 'GPU': '1' if big else '0', 'CARD': a.card, 'S': S, 'MAIN': a.main, 'FKL': a.fkl, 'STARTS': '0 1 2 3 4' if off else '0', 'BOTH': '' if off or not big else 'e4 e19 e20', 'SELF': self,
     'FIWORK': 'workspace' if big else 'workspace-prims-official', 'TOKENS': '262144' if big else '65536', 'INPUTS': 'inputs' if big else 'inputs-t65536', 'INPUTS8': 'inputs-fp8-t262144' if big else 'inputs-fp8-t65536',
     'OUT': 'window' if off else 'window-rehearsal', 'MANIFEST_SHA256': sha(m), 'MANIFEST_LINES': str(len(files)), 'WARMUP_MS': a.warmup_ms, 'GROUPS': groups}
# the heat-up, only in the official script of the RTX 5050 (this card is cold when its window starts): one run whose values are not used
heat = off and not big
v['HEATLINE'] = 'HEAT="prims"   # heat-up/<program>: one run before start 1, so that start 1 does not begin on a cold card; its values are not used\n' if heat else ''
v['HEATLOOP'] = 'for p in $HEAT; do echo "# $(date -Iseconds) heat-up, its values are not used: $p"; one_run heat-up/${DIRN[$p]} $p 0 pairs; done\n' if heat else ''
t = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'window.in.sh')).read()
for k, x in v.items(): t = t.replace(f'@{k}@', x)
import re
left = re.findall(r'@[A-Z_0-9]+@', t); assert not left, left
p = f'{S}/{self}'; open(p, 'x').write(t); os.chmod(p, 0o755); print(p, sha(p), 'manifest', sha(m), len(files), 'files')
