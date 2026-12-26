"""The window script of the official RTX 4090 run of the attention section, from this morning's window-4090.sh (scratch/blackwell/bw1a/official-b358fa0), by the replacements below.
   make_window.py <S> <fkl-benchmarks commit> <FKL commit> <sha256 of the manifest> <sha256 of FlashInfer's module list> <FlashInfer's script> <name> [iters]
   iters: a rehearsal with that many blocks per row (a name of its own, folder window-rehearsal)"""
import sys
S, MAIN, FKL, MSHA, FISHA, FISCRIPT, NAME = sys.argv[1:8]; ITERS = sys.argv[8] if len(sys.argv) > 8 else ''
O = '/home/oscar/tfkl-bench/scratch/blackwell/official-4090'
s = open('/home/oscar/tfkl-bench/scratch/blackwell/bw1a/official-b358fa0/window-4090.sh').read()
def r(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:150]); s = s.replace(a, b)
def cut(a, z, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:120]); i = s.index(a); j = s.index(z, i); s = s[:i] + b + s[j:]
cut('# GPU window "e16-cudnn-autotune-rtx4090"', 'readonly T=', f'''# GPU window "{NAME}" on the RTX 4090 (sm_89, nvidia-smi index 1): the attention section, every program in one session, all 20 configurations of E16 with 262144 tokens and the
# inputs of the printed record. Written by official-4090/make_window.py from the window of 2026-12-26 (e16-cudnn-autotune): same guards, isolation, warm-up and stop rules.
# 1. TIMED: three rounds r = 0, 1, 2 (E16_ROTATE = r, --rotate r) of six runs; round 1 in the reverse order.
#      fkl      e16_attention_cu                          e16_attention.csv            152 rows, all timed
#      cudnn    e16_cudnn_cu (cuDNN 9.29.0), env -i        e16_cudnn.csv                120 rows, all timed: 60 with cuDNN's own choice of plan, 60 after its autotune()
#      cutlass  e16_cutlass_cu, env -i                     e16_cutlass.csv              60 rows, all timed
#      fp8      e16_fp8_cu                                 e16_fp8.csv                  61 rows, 60 timed: FP8, bf16 and fp16 products; the 61st is the check input
#      fi       FlashInfer 0.7.8, env -i                   e16_flashinfer.csv           80 rows, all timed: bf16, the affine step, the FP8 cache, fp16. Its kernels are compiled before; the ninja of these runs refuses to build
#      py       e16_baselines.py                           e16_baselines.csv            80 rows, all timed: flash, cudnn, flash_attn, triton (the four implementations of the paper)
# 2. NSYS: the same six at rotate 0 under nsys profile --trace=cuda (kernel-only times and kernels per call).
# 3. NCU: the same six with D = 64, not causal, S = 512, one untimed call per row: registers, theoretical and achieved occupancy, opcodes. Then e16_attention_cu
#    with D = 128, not causal, S = 2048: the bytes that its kernels read from and write to the GPU memory (as results/rtx4090/e16-attention/ncu: reads of the fused cache kernel minus Q).
''')
r('MROOT=/home/oscar/tfkl-bench/scratch/blackwell/bw1a/official-b358fa0/mock', f'MROOT={S}/mock'); r('NAME=e16-cudnn-autotune-rtx4090\n', f'NAME={NAME}\n'); r('S=$T/scratch/blackwell/bw1a/official-b358fa0\n', f'S={S}\n')
r('BCUTLASS=$S/build-89/bin/e16_cutlass_cu\n', '''BCUTLASS=$S/build-89/bin/e16_cutlass_cu; BFP8=$S/build-89/bin/e16_fp8_cu
O=$T/scratch/blackwell/official-4090; PYFI=$O/venv-flashinfer/bin/python; FISCRIPT=''' + FISCRIPT + f'''; FIWORK=$O/fi/workspace; FITOOLS=$O/tools
FILIST=$O/fi/installed.txt; FIMODULES=$S/flashinfer-modules.sha256; FIMODULES_SHA256={FISHA}   # the eight compiled modules, their sources and build files
FIROWS=flashinfer,flashinfer_epilogue_fused,flashinfer_fp8kv,flashinfer_fp16
FI_WANT="flashinfer-python 0.7.8 torch 2.14.1+cu130; 56 packages as pinned"
FP8INPUTS=$T/e16-work/inputs-fp8-t262144; FP8INPUTS_SHA=$S/inputs-fp8-262144-sha256.txt
''')
r('PYC=f27c6051c6d2a94e9f7f6e32307abcc1b3c43ec1', 'PYC=68991391af3a14204d89ac4d44b6c607b60d3565   # the reviewed head of #134'); r("differs from f27c605's", "differs from that of 68991391")
cut('MAIN=b358fa00635614f08ed8a83ca32a870b723c28a5', '\n', f'MAIN={MAIN}; FKL={FKL}')
cut('OUT=$S/window-4090; MANIFEST=', '\n', f'OUT=$S/window{"-rehearsal" if ITERS else ""}; MANIFEST=$S/window-files.sha256; MANIFEST_SHA256={MSHA}')
r('window-4090.sh', 'window.sh', 4); r('$S/window-4090-tmp', '$S/window-tmp')
r('regex:launchDPP_Kernel|dequantKV|affineBf16|attention_kernel_batched_impl', 'regex:launchDPP_Kernel|affineBf16|dequantKVe4m3x16|attention_kernel_batched_impl')
r('[cutlass]=e16-cutlass [py]=', '[cutlass]=e16-cutlass [fp8]=e16-fp8 [fi]=e16-flashinfer [py]='); r('[cutlass]=e16_cutlass.csv [py]=', '[cutlass]=e16_cutlass.csv [fp8]=e16_fp8.csv [fi]=e16_flashinfer.csv [py]=')
r('[cutlass]="60 60" [py]=', '[cutlass]="60 60" [fp8]="61 60" [fi]="80 80" [py]=')
r('declare -A KIND=', 'declare -A NCUROWS=([fkl]="8 0" [cudnn]="6 0" [cutlass]="3 0" [fp8]="4 0" [fi]="4 0" [py]="4 0")   # D 64, not causal, S 512\ndeclare -A KIND=')
r('[cutlass]=envi [py]=python', '[cutlass]=envi [fp8]=shell [fi]=flashinfer [py]=python'); r('[cutlass]=900 [py]=3600', '[cutlass]=900 [fp8]=1800 [fi]=1200 [py]=3600')
r(' [compose]=e16-baselines-compose [rows4]=e16-baselines-rows4', ''); r(' [compose]=e16_baselines_compose.csv [rows4]=e16_baselines_rows4.csv', ''); r('[py]="180 176" [compose]="100 100" [rows4]="160 160") PROBES=([py]=7 [compose]=1 [rows4]=2)', '[py]="80 80") PROBES=([py]=4)'); r('[py]=python [compose]=python [rows4]=python', '[py]=python'); r('[py]=3600 [compose]=3600 [rows4]=3600', '[py]=3600')
cut('COMPOSE=epilogue_flashattn', 'TOKENS=262144', '')
r('"$BCUDNN" "$BCUTLASS" "$MANIFEST" "$OUT"', '"$BCUDNN" "$BCUTLASS" "$BFP8" "$PYFI" "$FISCRIPT" "$FIWORK" "$FITOOLS" "$FIMODULES" "$FP8INPUTS" "$MANIFEST" "$OUT"')
r('"$BFKL" "$BCUDNN" "$BCUTLASS" "$NSYS" "$NCU"; do', '"$BFKL" "$BCUDNN" "$BCUTLASS" "$BFP8" "$PYFI" "$NSYS" "$NCU"; do')
r('|CUTE_|FROST_)', '|CUTE_|FROST_|FLASHINFER)'); r('refuse_blocked_binaries $BFKL $BCUDNN $BCUTLASS ||', 'refuse_blocked_binaries $BFKL $BCUDNN $BCUTLASS $BFP8 ||')
r('names exactly the five files', 'names exactly the seven files'); r('[ "$(grep -c . $MANIFEST)" = 5 ] || { echo "the manifest does not name 5 files', '[ "$(grep -c . $MANIFEST)" = 7 ] || { echo "the manifest does not name 7 files')
r('for f in $BFKL $BCUDNN $BCUTLASS $PY16 $TRITON_ENV; do', 'for f in $BFKL $BCUDNN $BCUTLASS $BFP8 $PY16 $TRITON_ENV $FISCRIPT; do')
r('for b in $BFKL $BCUDNN $BCUTLASS; do\n  strings', 'for b in $BFKL $BCUDNN $BCUTLASS $BFP8; do\n  strings')
r('strings $BFKL | grep -q -x $FKL || { echo "$BFKL does not carry FKL $FKL: not starting"; exit 1; }\n', '''for b in $BFKL $BFP8; do strings $b | grep -q -x $FKL || { echo "$b does not carry FKL $FKL: not starting"; exit 1; }; done
# FlashInfer's kernels: compiled before, a release build, and exactly the prepared files; the ninja of the measured runs agrees that nothing is left to build
fi_modules_ok() { echo "$FIMODULES_SHA256  $FIMODULES" | sha256sum -c --quiet > /dev/null 2>&1 && ( cd $FIWORK && sha256sum -c --quiet $FIMODULES ) > /dev/null 2>&1 \\
  && [ "$(find $FIWORK -type f | grep -c -E '/build[.]ninja$|[.]so$|[.]o$')" = "$(grep -c -E '/build[.]ninja$|[.]so$|[.]o$' $FIMODULES)" ]; }   # new source files are allowed: the library writes those of a variant that it does not compile
fi_modules_ok || { echo "FlashInfer's modules in $FIWORK are not the prepared ones ($FIMODULES): not starting"; exit 1; }
[ "$(find $FIWORK -name build.ninja | wc -l)" = 8 ] && ! find $FIWORK -name build.ninja -exec grep -l -e '--device-debug' -e ' -O0' {} + | grep -q . || { echo "FlashInfer does not have eight modules, or one is a debug build: not starting"; exit 1; }
''')
r('ncu_cmd', 'ncu_cmd', 0)
r('  git -C $W diff --quiet $PYC HEAD -- scripts/triton_env.sh', '''  # the library that was compiled is the pinned one: every header of FKL in the compiler's dependency lists is in the worktree's external/fkl
  for d in fkl-self/CMakeFiles/e16_attention_cu.dir/attention/e16_attention.cu.o.d fkl-self/CMakeFiles/e16_fp8_cu.dir/attention/e16_fp8.cu.o.d; do
    h=$(tr ' ' '\\n' < $S/build-89/$d | grep '/fused_kernel/'); [ -n "$h" ] && ! echo "$h" | grep -q -v "^$W/external/fkl/include/" || { echo "$S/build-89/$d: a header of FKL is not from $W/external/fkl: not starting"; exit 1; }
  done
  ldd $BFP8 | grep -q "libcudart.so.* => $CUDALIB/" || { echo "$BFP8 does not load libcudart from $CUDALIB: not starting"; exit 1; }
  ( cd $FP8INPUTS && sha256sum -c --quiet $FP8INPUTS_SHA ) || { echo "an FP8 input file differs from $FP8INPUTS_SHA: not starting"; exit 1; }
  gotfi=$(CUDA_VISIBLE_DEVICES= env -i PATH=/usr/bin:/bin HOME=$O/fi/home TMPDIR=$O/fi/tmp PYTHONNOUSERSITE=1 $PYFI -I -B - $FILIST 2>&1 <<'FIPY'
import importlib.metadata as m, re, sys
n = lambda x: re.sub(r"[-_.]+", "-", x.lower()); want = {n(l.split("==")[0]): l.strip().split("==")[1] for l in open(sys.argv[1]) if "==" in l}; got = {n(d.metadata["Name"]): d.version for d in m.distributions()}
print(f"flashinfer-python {got.get('flashinfer-python')} torch {got.get('torch')}; {len(got)} packages {'as pinned' if got == want else 'NOT AS PINNED'}")
FIPY
)
  [ "$gotfi" = "$FI_WANT" ] || { echo "FlashInfer's environment is '$gotfi', not '$FI_WANT': not starting"; exit 1; }
  git -C $W diff --quiet $PYC HEAD -- scripts/triton_env.sh''')
r('5 files match the manifest $MANIFEST_SHA256; the binaries carry $MAIN (e16_attention_cu FKL $FKL)', '7 files match the manifest $MANIFEST_SHA256; the binaries carry $MAIN (e16_attention_cu and e16_fp8_cu FKL $FKL); FlashInfer has its eight modules, nothing to compile')
r('${got:-mock}; nothing', '${got:-mock}; ${gotfi:-mock}; nothing'); r('for b in $BFKL $BCUDNN $BCUTLASS; do echo "$b: commits', 'for b in $BFKL $BCUDNN $BCUTLASS $BFP8; do echo "$b: commits')
r('    echo "python: $got"\n', '    echo "python: $got"; echo "FlashInfer: $gotfi; modules $FIMODULES_SHA256"; echo "FP8 inputs ($FP8INPUTS):"; ( cd $FP8INPUTS && sha256sum -c $FP8INPUTS_SHA )\n')
r('''    exec env -u CUDA_LAUNCH_BLOCKING -u LD_PRELOAD $GENV TMPDIR=$TMPDIR''', '''    if [ ${KIND[$prog]} = flashinfer ]; then   # an environment of its own; CUDA_HOME, because the library asks for its nvcc; the ninja that refuses to build comes first
      mkdir -p $c/tmp $c/cuda $c/xdg $c/home || exit 1
      exec env -i HOME=$c/home PATH=$FITOOLS:$T/toolchains/cuda-13.4.3/bin:/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$c/tmp CUDA_CACHE_PATH=$c/cuda XDG_CACHE_HOME=$c/xdg CUDA_HOME=$T/toolchains/cuda-13.4.3 \\
        FLASHINFER_WORKSPACE_BASE=$FIWORK FLASHINFER_JIT_DEBUG=0 MAX_JOBS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 $GENV timeout $LIMIT taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&-
    fi
    exec env -u CUDA_LAUNCH_BLOCKING -u LD_PRELOAD $GENV TMPDIR=$TMPDIR''')
r('  [ $mode = ncu ] && want="${want% *} 0"   # the profile run: every row, none timed\n', '  [ $mode = ncu ] && want=${NCUROWS[$prog]}   # the profile run: one configuration, none timed\n  [ $prog = fi ] && { fi_modules_ok || { echo "FlashInfer\'s modules changed during $name"; ok=0; }; }\n' + '''  case ${KIND[$prog]} in shell|envi) grep -q -x "# repo: fkl-benchmarks $MAIN" $f && grep -q -x "# fkl: $FKL" $f || { echo "$f does not name fkl-benchmarks $MAIN and FKL $FKL in its header"; ok=0; };; esac
''')
cut('# cmd <program> <rotate>: the program', 'timed() {', '''# cmd <program> <rotate>: the program's command (printed one word per line; no word holds a space). one: with D 64, not causal, S 512 only (the profile runs)
cmd() {
  local b=() y=()
  [ "${3:-}" = one ] && { b=(E16_DIMS=64 E16_SEQS=512 E16_CAUSAL=0); y=(--dims 64 --seqs 512 --causal 0); }
  [ -n "$ITERS" ] && { b+=(E16_ITERS=$ITERS E16_WARMUP_MS=20 E16_BLOCK_MS=2); y+=(--iters $ITERS --warmup-ms 20 --block-ms 2); }
  case $1 in
    fkl) printf '%s\\n' env E16_ROTATE=$2 E16_TOKENS=$TOKENS E16_INPUT_DIR=$INPUTS "${b[@]}" $BFKL;;
    fp8) printf '%s\\n' env E16_ROTATE=$2 E16_TOKENS=$TOKENS E16_INPUT_DIR=$INPUTS E16_FP8_INPUT_DIR=$FP8INPUTS "${b[@]}" $BFP8;;
    cudnn) printf '%s\\n' /usr/bin/env E16_ROTATE=$2 E16_TOKENS=$TOKENS E16_INPUT_DIR=$INPUTS "${b[@]}" $BCUDNN;;
    cutlass) printf '%s\\n' /usr/bin/env E16_ROTATE=$2 E16_TOKENS=$TOKENS E16_INPUT_DIR=$INPUTS "${b[@]}" $BCUTLASS;;
    fi) printf '%s\\n' $PYFI -W ignore $FISCRIPT --out e16_flashinfer.csv --rows $FIROWS --rotate $2 --tokens $TOKENS --input-dir $INPUTS "${y[@]}";;
    py) printf '%s\\n' $PY $PY16 --out e16_baselines.csv --rotate $2 --backends flash,cudnn,flash_attn,triton --tokens $TOKENS --input-dir $INPUTS "${y[@]}";;
  esac
}
''')
r('NVSMI=/usr/bin/nvidia-smi; SS=', f'NCUFI=(--section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --cache-control all --clock-control base --target-processes application-only)   # FlashInfer: its program starts ninja and cuobjdump, and ncu hung in 5 of 14 calls that followed the child processes, in 0 of 22 without them (2026-12-26)\nITERS={ITERS}   # a number: a rehearsal with that many short blocks per row; empty: the program\'s own\nNVSMI=/usr/bin/nvidia-smi; SS=')
cut('traced() {', 'PROGRAMS="fkl cudnn"\n', '''bytes_run() {   # the bytes that FKL's kernels read from and write to the GPU memory, D 128, not causal, S 2048, one untimed call per row
  one_run ncu/e16-attention-bytes fkl ncu e16-attention-bytes env E16_ROTATE=0 E16_TOKENS=$TOKENS E16_INPUT_DIR=$INPUTS E16_DIMS=128 E16_SEQS=2048 E16_CAUSAL=0 E16_PROFILE=1 \\
    $NCU --section LaunchStats --metrics dram__bytes_read.sum,dram__bytes_write.sum,launch__registers_per_thread --cache-control all --clock-control base --target-processes all "${NCUCPP[@]}" --export $OUT/ncu/e16-attention-bytes/e16-attention-bytes $BFKL
}
# the variables of the C++ programs stay before the tool: cpp_split sets V (the words before the binary) and X (the binary)
cpp_split() { V=("${@:1:$#-1}"); X="${@: -1}"; }
traced() {   # traced <program>: the program's command at rotate 0 under nsys
  local c V X d=nsys/${DIRN[$1]} b=${DIRN[$1]}; mapfile -t c < <(cmd $1 0)
  case $1 in
    fkl|cudnn|cutlass|fp8) cpp_split "${c[@]}"; one_run $d $1 nsys $b "${V[@]}" $NSYS "${NSYSOPT[@]}" -o $OUT/$d/$b $X;;
    *) one_run $d $1 nsys $b $NSYS "${NSYSOPT[@]}" -o $OUT/$d/$b "${c[@]}";;
  esac
}
profiled() {   # profiled <program>: D 64, not causal, S 512 at rotate 0 with one untimed call per row, under ncu
  local c V X d=ncu/${DIRN[$1]} b=${DIRN[$1]}; mapfile -t c < <(cmd $1 0 one)
  case $1 in
    fkl|cutlass|fp8) cpp_split "${c[@]}"; one_run $d $1 ncu $b "${V[@]}" E16_PROFILE=1 $NCU "${NCUOPT[@]}" "${NCUCPP[@]}" --export $OUT/$d/$b $X;;
    cudnn) cpp_split "${c[@]}"; one_run $d $1 ncu $b "${V[@]}" E16_PROFILE=1 $NCU "${NCUOPT[@]}" "${NCUPY[@]}" --export $OUT/$d/$b $X;;
    fi) one_run $d $1 ncu $b $NCU "${NCUFI[@]}" "${NCUPY[@]}" --export $OUT/$d/$b "${c[@]}" --profile;;
    *) one_run $d $1 ncu $b $NCU "${NCUOPT[@]}" "${NCUPY[@]}" --export $OUT/$d/$b "${c[@]}" --profile;;
  esac
}
''')
r('PROGRAMS="fkl cudnn"\n', 'PROGRAMS="fkl cudnn cutlass fp8 fi py"\n'); r('order="cudnn fkl"', 'order="py fi fp8 cutlass cudnn fkl"')
r('for p in $PROGRAMS; do traced $p; done\n', 'for p in $PROGRAMS; do traced $p; done\necho "# $(date -Iseconds) the ncu runs (D 64, not causal, S 512)"\nfor p in $PROGRAMS; do profiled $p; done\nbytes_run\n')
import os
if os.path.exists(f'{S}/window{"-rehearsal" if ITERS else ""}.sh'): raise SystemExit(f'{S}: the script exists, nothing is overwritten')
open(f'{S}/window{"-rehearsal" if ITERS else ""}.sh', 'w').write(s if not ITERS else s.replace('$S/window.sh', '$S/window-rehearsal.sh').replace('$S/window-tmp', '$S/window-rehearsal-tmp').replace('LOG=$T/fkl-benchmarks/results/rtx4090/e0-run.log', 'LOG=$S/rehearsal-run.log'))
print('written')
