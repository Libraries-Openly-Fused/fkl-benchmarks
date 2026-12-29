#!/usr/bin/env python3
"""derive.py: writes the files of the GPU-time windows from those of the official windows of 2026-12-27 (scratch/rep100/window, the scripts-used of results/rtx4090/repetitions-100). Every change is written out here; a place
that does not match stops it."""
import os, re
K, G = '/home/oscar/tfkl-bench/scratch/rep100/window/', '/home/oscar/tfkl-bench/scratch/rep100-gpu/window/'
def change(name, pairs, to=None):
    s = open(K + name).read()
    for old, new in pairs:
        assert s.count(old) == 1, (name, s.count(old), old[:150]); s = s.replace(old, new)
    p = G + (to or name); open(p, 'w').write(s); os.chmod(p, 0o755); return s
def cut(s, a, b):   # from the start of a up to the start of b
    i = s.index(a); return s[i:s.index(b, i)]
t = open(K + 'window.in.sh').read()
change('window.in.sh', [
 (cut(t, '# GPU window', 'readonly T='), '''# GPU window "@NAME@": the GPU time of the attention rows as the mean of 100 repetitions, on the @GPUNAME@ (nvidia-smi index @GPU@). Written by rep100-gpu/window/make_window.py from the official window script of
# 2026-12-27 (whole calls): the same programs, rows, settings, order, rotation, heat-up and guards. New is only E16_GPU_TIME, the check of the files that such a start writes, and that the other programs are left out.
# 100 repetitions = five starts of each program, 20 repetitions each, every one in <program>_gpu_repetitions.csv. No nsys, no ncu.
'''),
 ('A=$S/build-att/bin; C=$S/build-cv/bin   # the attention programs; the programs with OpenCV, NPP and Halide (RTX 4090 only)\n', 'A=$S/build-att/bin; LIB=$A/libe16_gpu_time.so   # the attention programs; the library that takes the GPU time from CUPTI\n'),
 ('VT=$T/venv-torch/bin/python; VJ=$T/venv-xlib-jax/bin/python; VV=$T/venv-xlib-tvm/bin/python; VH=$T/venv-xlib-halide/bin/python\n', ''),
 ('PA=$W/pytorch-attention; X=$W/cross-library;', 'PA=$W/pytorch-attention;'),
 (cut(t, 'FRAME=$S/frame', 'CUDNN_LIBS='), ''),
 ('CHECK=$S/check_run.py; SWEEP=$S/e19_sweep.sh\n', 'CHECK=$S/check_run.py\n'),
 ('GENV="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU"; MOCK_MODE=""\n', 'GENV="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU E16_GPU_TIME=$LIB"; MOCK_MODE=""   # E16_GPU_TIME_MODE is not set: the default way of the library, concurrent\n'),
 (cut(t, '\n  [e4]=e4-preprocessing', '# shell: this'), ')\n'),
 (' flashinfer and e21: env -i with the variables of their official windows\n', ' flashinfer: env -i with the variables of its official window. All of them get E16_GPU_TIME\n'),
 (' [e4]=shell [npp]=shell [e19]=shell [e20]=shell [e9]=shell\n  [cpp]=e21 [torch]=e21 [jax]=e21 [tvm]=e21 [triton]=e21 [halide]=e21)', ')'),
 ('[fp8py]=3600 [e19]=1200)', '[fp8py]=3600)'),
 ('for p in "$A" "$C" "$PY" "$PYFI" "$VT" "$VJ" "$VV" "$VH" "$NVSMI" "$SS" "$OUT" "$LOG" "$MANIFEST" "$FRAME" "$FIWORK" "$FIMODULES"; do', 'for p in "$A" "$LIB" "$PY" "$PYFI" "$NVSMI" "$SS" "$OUT" "$LOG" "$MANIFEST" "$FIWORK" "$FIMODULES"; do'),
 ('GENV="CUDA_VISIBLE_DEVICES="; export', 'GENV="CUDA_VISIBLE_DEVICES= E16_GPU_TIME=$LIB"; export'),
 ('refuse_blocked_binaries $A/* $([ $CARD = 4090 ] && echo $C/*) || exit 1', 'refuse_blocked_binaries $A/* || exit 1'),
 ('  for b in $A/* $([ $CARD = 4090 ] && echo $C/*); do\n', '  for b in $A/*_cu; do\n'),
 ('$(find $S/build-att $S/build-cv -name', '$(find $S/build-att -name'),
 (cut(t, '  if [ $CARD = 4090 ]; then\n    [ "$(ver $VT', '  for b in $A/e16_fp8_cu'), ''),
 ('  for b in $A/e16_fp8_cu $([ $CARD = 4090 ] && echo $C/e19_crop_sweep_cu $C/e21_cross_library_cu); do ldd $b | grep -q "libcudart.so.* => $CUDALIB/" || die "$b does not load libcudart from $CUDALIB"; done\n',
  '  ldd $A/e16_fp8_cu | grep -q "libcudart.so.* => $CUDALIB/" || die "e16_fp8_cu does not load libcudart from $CUDALIB"\n'
  '  env -i ldd $LIB | grep -q "libcupti.so.13 => $TK/extras/CUPTI/lib64/" || die "$LIB does not load the CUPTI of $TK"\n'),
 ('cp $S/functions.sh $CHECK $SWEEP $MANIFEST $OUT/', 'cp $S/functions.sh $CHECK $MANIFEST $OUT/'),
 ('; starts: $STARTS; both ways: ${BOTH:-none}"', '; starts: $STARTS; E16_GPU_TIME=$LIB"'),
 ('for r in $W $W/external/fkl $W/external/cvGPUSpeedup $W/external/FastNPP; do', 'for r in $W $W/external/fkl; do'),
 ('# cmd <program> <start r = 0..4> <pairs|both>: the command,', '# cmd <program> <start r = 0..4>: the command,'),
 ('  local r=$2 only=1 dir=up att crops=10,20,30,40,50,60,70,80,90,100,110,120,130,140,150; [ $3 = both ] && only=0; [ $(( r % 2 )) = 1 ] && dir=down\n', '  local r=$2\n'),
 (cut(t, '    e4) printf', '  esac\n}\n# run <run folder>'), ''),
 (cut(t, '      e21) v=(E21_FRAME', '      *) exec env -u CUDA_LAUNCH_BLOCKING'), ''),
 ('$CHECK $prog $dir $CARD $WAYS $MAIN $FKL', '$CHECK $prog $dir $CARD $MAIN $FKL'),
 ('# one_run <run folder> <program> <start r> <pairs|both>: the helpers', '# one_run <run folder> <program> <start r>: the helpers'),
 ('  local name=$1 prog=$2 c; WAYS=$4; mapfile -t c < <(cmd $2 $3 $4)\n', '  local name=$1 prog=$2 c; mapfile -t c < <(cmd $2 $3)\n'),
 ('$(( r + 1 )) $p $r pairs; done\ndone\n', '$(( r + 1 )) $p $r; done\ndone\n'),
 (cut(t, '[ -z "$BOTH" ] ||', 'helpers_alive || { finish "STOPPED after the last run'), ''),
 (' BOTH="@BOTH@";', ''),
])
m = open(K + 'make_window.py').read()
change('make_window.py', [
 (cut(m, '"""make_window.py', 'import argparse'), '''"""make_window.py <4090|5050> <S> <main commit> <FKL commit>: writes S/window.sh and S/window-files.sha256 (the manifest) for the GPU-time window of a card. S holds main/ (the clone), build-att/, the lists of the inputs and of
FlashInfer's modules, check_run.py and functions.sh. Nothing is overwritten."""
'''),
 ("[ap.add_argument(x) for x in ('card', 'kind', 'S', 'main', 'fkl')]; ap.add_argument('--warmup-ms', default='500'); a = ap.parse_args()\nassert a.card in ('4090', '5050') and a.kind in ('official', 'rehearsal') and os.path.isabs(a.S)",
  "[ap.add_argument(x) for x in ('card', 'S', 'main', 'fkl')]; a = ap.parse_args()\nassert a.card in ('4090', '5050') and os.path.isabs(a.S)"),
 ("files = sorted(glob.glob(S + '/build-att/bin/*') + glob.glob(S + '/build-cv/bin/*'))\n", "files = sorted(glob.glob(S + '/build-att/bin/*'))\n"),
 ("'scripts/load_logger.py', 'pytorch-attention/e16_baselines.py']", "'scripts/load_logger.py', 'pytorch-attention/e16_gpu_time.py', 'pytorch-attention/e16_baselines.py']"),
 ("(['pytorch-attention/e16_flashinfer.py'] + [f'cross-library/e21_{x}.py' for x in ('harness', 'torch', 'jax', 'tvm', 'triton')] if big else ['pytorch-attention/e16_fp8_baselines.py', 'pytorch-attention/e16_flashinfer_prims.py'])]",
  "['pytorch-attention/e16_flashinfer.py'] + (['triton/e16_fused_attention_fwd.py'] if big else ['pytorch-attention/e16_fp8_baselines.py', 'pytorch-attention/e16_flashinfer_prims.py'])]"),
 ("['check_run.py', 'functions.sh', 'e19_sweep.sh', 'inputs-sha256.txt', 'inputs-fp8-sha256.txt', 'flashinfer-modules.sha256'] + (['frame/frame.bin'] if big else ['plan-choices-fp8.tsv'])]",
  "['check_run.py', 'functions.sh', 'inputs-sha256.txt', 'inputs-fp8-sha256.txt', 'flashinfer-modules.sha256'] + ([] if big else ['plan-choices-fp8.tsv'])]\nfiles += [os.path.realpath('/home/oscar/tfkl-bench/toolchains/cuda-13.4.3/extras/CUPTI/lib64/libcupti.so.13')]"),
 (cut(m, "want = ['e16_attention_cu'", "have = "), "want = ['e16_attention_cu', 'e16_cudnn_cu', 'e16_cutlass_cu', 'e16_fp8_cu', 'libe16_gpu_time.so'] if big else ['e16_fp8_cu', 'e16_fp8_cutlass_cu', 'libe16_gpu_time.so']\n"),
 (cut(m, "groups = '''declare", "off = a.kind"), "groups = f'''declare -A GROUP=([a]=\"{'fkl cudnn cutlass fp8 fi py' if big else 'fp8 fp8cutlass fp8py prims'}\"); GROUPORDER=(a a a a a)'''   # the order inside the group is the official one\n"),
 ("off = a.kind == 'official'; name = f'rep100-rtx{a.card}' + ('' if off else '-rehearsal'); self = 'window.sh' if off else 'window-rehearsal.sh'\n", "name = f'rep100-gpu-time-rtx{a.card}'; self = 'window.sh'\n"),
 ("'STARTS': '0 1 2 3 4' if off else '0', 'BOTH': '' if off or not big else 'e4 e19 e20', 'SELF': self,", "'STARTS': '0 1 2 3 4', 'SELF': self,"),
 ("'OUT': 'window' if off else 'window-rehearsal',", "'OUT': 'window',"),
 ("'WARMUP_MS': a.warmup_ms,", "'WARMUP_MS': '500',"),
 ("# the heat-up, only in the official script of the RTX 5050", "# the heat-up, only on the RTX 5050, as in the official window"),
 ("heat = off and not big\n", "heat = not big\n"),
 ("one_run heat-up/${DIRN[$p]} $p 0 pairs; done", "one_run heat-up/${DIRN[$p]} $p 0; done"),
])
