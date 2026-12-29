#!/usr/bin/env python3
"""make_window.py <4090|5050> <S> <main commit> <FKL commit>: writes S/window.sh and S/window-files.sha256 (the manifest) for the GPU-time window of a card. S holds main/ (the clone), build-att/, the lists of the inputs and of
FlashInfer's modules, check_run.py and functions.sh. Nothing is overwritten."""
import argparse, glob, hashlib, os, sys
ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ('card', 'S', 'main', 'fkl')]; a = ap.parse_args()
assert a.card in ('4090', '5050') and os.path.isabs(a.S)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
big, S = a.card == '4090', a.S
files = sorted(glob.glob(S + '/build-att/bin/*'))
files += [f'{S}/main/{x}' for x in ['scripts/triton_env.sh', 'scripts/quiet_check.sh', 'scripts/os_kernel_lines.sh', 'scripts/load_logger.py', 'pytorch-attention/e16_gpu_time.py', 'pytorch-attention/e16_baselines.py']
          + ['pytorch-attention/e16_flashinfer.py'] + (['triton/e16_fused_attention_fwd.py'] if big else ['pytorch-attention/e16_fp8_baselines.py', 'pytorch-attention/e16_flashinfer_prims.py'])]
files += [f'{S}/{x}' for x in ['check_run.py', 'functions.sh', 'inputs-sha256.txt', 'inputs-fp8-sha256.txt', 'flashinfer-modules.sha256'] + ([] if big else ['plan-choices-fp8.tsv'])]
files += [os.path.realpath('/home/oscar/tfkl-bench/toolchains/cuda-13.4.3/extras/CUPTI/lib64/libcupti.so.13')]
want = ['e16_attention_cu', 'e16_cudnn_cu', 'e16_cutlass_cu', 'e16_fp8_cu', 'libe16_gpu_time.so'] if big else ['e16_fp8_cu', 'e16_fp8_cutlass_cu', 'libe16_gpu_time.so']
have = [os.path.basename(f) for f in files if '/bin/' in f]
assert sorted(have) == sorted(want), (sorted(have), sorted(want))
m = f'{S}/window-files.sha256'; text = ''.join(f'{sha(f)}  {f}\n' for f in files)
if os.path.exists(m): assert open(m).read() == text, 'the manifest exists and differs'
else: open(m, 'x').write(text)
groups = f'''declare -A GROUP=([a]="{'fkl cudnn cutlass fp8 fi py' if big else 'fp8 fp8cutlass fp8py prims'}"); GROUPORDER=(a a a a a)'''   # the order inside the group is the official one
name = f'rep100-gpu-time-rtx{a.card}'; self = 'window.sh'
v = {'NAME': name, 'GPUNAME': f'RTX {a.card}', 'GPU': '1' if big else '0', 'CARD': a.card, 'S': S, 'MAIN': a.main, 'FKL': a.fkl, 'STARTS': '0 1 2 3 4', 'SELF': self,
     'FIWORK': 'workspace' if big else 'workspace-prims-official', 'TOKENS': '262144' if big else '65536', 'INPUTS': 'inputs' if big else 'inputs-t65536', 'INPUTS8': 'inputs-fp8-t262144' if big else 'inputs-fp8-t65536',
     'OUT': 'window', 'MANIFEST_SHA256': sha(m), 'MANIFEST_LINES': str(len(files)), 'WARMUP_MS': '500', 'GROUPS': groups}
# the heat-up, only on the RTX 5050, as in the official window (this card is cold when its window starts): one run whose values are not used
heat = not big
v['HEATLINE'] = 'HEAT="prims"   # heat-up/<program>: one run before start 1, so that start 1 does not begin on a cold card; its values are not used\n' if heat else ''
v['HEATLOOP'] = 'for p in $HEAT; do echo "# $(date -Iseconds) heat-up, its values are not used: $p"; one_run heat-up/${DIRN[$p]} $p 0; done\n' if heat else ''
t = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'window.in.sh')).read()
for k, x in v.items(): t = t.replace(f'@{k}@', x)
import re
left = re.findall(r'@[A-Z_0-9]+@', t); assert not left, left
p = f'{S}/{self}'; open(p, 'x').write(t); os.chmod(p, 0o755); print(p, sha(p), 'manifest', sha(m), len(files), 'files')
