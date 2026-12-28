#!/bin/bash
# GPU window "rep100-rtx5050": every timed result of this revision as the mean of 100 repetitions, on the RTX 5050 (nvidia-smi index 0). Written by rep100/window/make_window.py; guards of the official attention windows.
# 100 repetitions = five starts of each program, 20 repetitions each, every one in <program>_repetitions.csv. The order of the programs changes from start to start. No nsys, no ncu.
# The official window: timed/<program>/run1 to run5. The rehearsal, a window folder of its own: timed/<program>/run1 (the official commands once), then both/<program>/both (E4, E19 and E20 with every row
# timed alone too, all points).
readonly T=/home/oscar/tfkl-bench S=/home/oscar/tfkl-bench/scratch/rep100/run5050-c1c90b9e MROOT=/home/oscar/tfkl-bench/scratch/rep100/run5050-c1c90b9e/mock
NAME=rep100-rtx5050; GPU=0; CARD=5050; STARTS="0 1 2 3 4"; BOTH=""; SELF=window.sh
HEAT="prims"   # heat-up/<program>: one run before start 1, so that start 1 does not begin on a cold card; its values are not used
MAIN=c1c90b9e56a0cd3d9724e46111a80782e3db0e6a; FKL=413df91ae3d67e7adf07848c7888f46b28bacb28; W=$S/main
A=$S/build-att/bin; C=$S/build-cv/bin   # the attention programs; the programs with OpenCV, NPP and Halide (RTX 4090 only)
CUDALIB=$T/toolchains/cuda-13.4.3/lib64; TK=$T/toolchains/cuda-13.4.3
O=$T/scratch/blackwell/official-4090; PY=$T/scratch/blackwell/venv-bw/bin/python; PYFI=$O/venv-flashinfer/bin/python; FITOOLS=$O/tools; FIWORK=$O/fi/workspace-prims-official; FIMODULES=$S/flashinfer-modules.sha256; FILIST=$O/fi/installed.txt
VT=$T/venv-torch/bin/python; VJ=$T/venv-xlib-jax/bin/python; VV=$T/venv-xlib-tvm/bin/python; VH=$T/venv-xlib-halide/bin/python
PA=$W/pytorch-attention; X=$W/cross-library; TRITON_ENV=$W/scripts/triton_env.sh; SCRIPTS=$W/scripts
TOKENS=65536; INPUTS=$T/e16-work/inputs-t65536; INPUTS_SHA=$S/inputs-sha256.txt; INPUTS8=$T/e16-work/inputs-fp8-t65536; INPUTS8_SHA=$S/inputs-fp8-sha256.txt
PLANS=$S/plan-choices-fp8.tsv   # RTX 5050: the plan choices of the official record, no new check
FRAME=$S/frame/frame.bin; FRAME_SHA=ccfcf63168c0ed8df0776f9004d7851e315dc7bcf70422cd0c948f8318a6ad82   # E21's frame, written by its own program
CUDNN_LIBS=$T/scratch/e16-compose/dev/cudnn929-libraries.sha256
AGENT_DIR=$TK/nsight-systems-2026.3.2/target-linux-x64
OUT=$S/window; MANIFEST=$S/window-files.sha256; MANIFEST_SHA256=c445277b4a126a8fabbc3d75c5f74e8cb53ad55b10adf673f34c9d52c4ebfd6a; LOG=$T/fkl-benchmarks/results/rtx4090/e0-run.log
NVSMI=/usr/bin/nvidia-smi; SS=/usr/bin/ss; CHECK=$S/check_run.py; SWEEP=$S/e19_sweep.sh
CORES=0-3,16-19; SAMPLER_CORE=14; LOGGER_CORE=12; IDLE_CORES=${IDLE_CORES:-0.5}; IDLE_MAX=${IDLE_MAX:-300}; IDLE_SECONDS=3
GENV="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU"; MOCK_MODE=""
declare -A DIRN=([fkl]=e16-attention [cudnn]=e16-cudnn [cutlass]=e16-cutlass [fp8]=e16-fp8 [fi]=e16-flashinfer [py]=e16-baselines [fp8cutlass]=e16-fp8-cutlass [fp8py]=e16-fp8-baselines [prims]=e16-flashinfer-prims
  [e4]=e4-preprocessing [npp]=npp-batchresize [e19]=e19-crop-sweep [e20]=e20-reductions [e9]=e9-cross-library [cpp]=e21-cpp [torch]=e21-torch [jax]=e21-jax [tvm]=e21-tvm [triton]=e21-triton [halide]=e21-halide)
# shell: this shell's environment (env-cuda13.4.sh); python: with scripts/triton_env.sh; envi: env -i; flashinfer and e21: env -i with the variables of their official windows
declare -A KIND=([fkl]=shell [fp8]=shell [cudnn]=envi [cutlass]=envi [fp8cutlass]=envi [fi]=flashinfer [prims]=flashinfer [py]=python [fp8py]=python [e4]=shell [npp]=shell [e19]=shell [e20]=shell [e9]=shell
  [cpp]=e21 [torch]=e21 [jax]=e21 [tvm]=e21 [triton]=e21 [halide]=e21)
declare -A TIMEOUT=([py]=3600 [fp8py]=3600 [e19]=1200)   # 1800 s for the others
die() { echo "$*: not starting"; exit 1; }
if [ -n "${MOCK:-}" ]; then
  [ "$(readlink -f "$0")" = "$S/$SELF" ] && die "MOCK is set, but this is the window's own script"
  { [ "$(dirname "$(readlink -f "$MOCK")")" = $MROOT ] && [[ $MOCK == *.def ]] && [ -f "$MOCK" ]; } || die "MOCK=$MOCK is not a definition file of $MROOT"
  # shellcheck disable=SC1090
  source "$MOCK" || die "the mock definition $MOCK does not load"
  for p in "$A" "$C" "$PY" "$PYFI" "$VT" "$VJ" "$VV" "$VH" "$NVSMI" "$SS" "$OUT" "$LOG" "$MANIFEST" "$FRAME" "$FIWORK" "$FIMODULES"; do case $(readlink -m "$p") in $MROOT/*) ;; *) die "MOCK: $p is not under $MROOT";; esac; done
  GENV="CUDA_VISIBLE_DEVICES="; export CUDA_VISIBLE_DEVICES=; MOCK_MODE=1; echo "MOCK RUN ($MOCK): stubs only, no GPU"
else
  [ "$(readlink -f "$0")" = "$S/$SELF" ] || die "this script is not $S/$SELF"
  [ "$(nice)" = 0 ] || die "this script runs at nice $(nice), not 0"
  vars=$(compgen -e | grep -E '^(E4_|E9_|E16_|E19_|E20_|E21_|TORCH|PYTORCH|TRITON_|PYTHON|CUDNN|FLASH_ATT|FA_|CUTE_|FROST_|FLASHINFER|JAX_|XLA_|TVM_|HL_|LD_PRELOAD|CUDA_LAUNCH)' | tr '\n' ' '); [ -z "$vars" ] || die "variables set in this shell: $vars"
  source $T/toolchains/env-cuda13.4.sh > /dev/null || die "env-cuda13.4.sh does not load"
fi
exec 9> $T/scratch/gpu-window.lock; flock -n 9 || die "another GPU window or mock test holds $T/scratch/gpu-window.lock"
source $T/scratch/blocked_programs.sh; refuse_blocked_binaries $A/* $([ $CARD = 4090 ] && echo $C/*) || exit 1   # no frozen program runs
[ -s $MANIFEST ] && echo "$MANIFEST_SHA256  $MANIFEST" | sha256sum -c --quiet > /dev/null 2>&1 || die "the manifest $MANIFEST is not the prepared one"
[ "$(grep -c . $MANIFEST)" = 16 ] || die "the manifest does not name 16 files"
sha256sum -c --quiet $MANIFEST || die "a file differs from the manifest"
fi_modules_ok() { [ -s $FIMODULES ] && ( cd $FIWORK && sha256sum -c --quiet $FIMODULES ) > /dev/null 2>&1 && [ "$(find $FIWORK -type f | grep -c -E '/build[.]ninja$|[.]so$|[.]o$')" = "$(grep -c -E '/build[.]ninja$|[.]so$|[.]o$' $FIMODULES)" ]; }
fi_modules_ok || die "FlashInfer's modules in $FIWORK are not the prepared ones ($FIMODULES)"
export TMPDIR=$S/window-tmp; mkdir -p $TMPDIR; [ -z "$(ls -A $TMPDIR)" ] || die "TMPDIR $TMPDIR is not empty"
if [ -z "$MOCK_MODE" ]; then
  [ "$(git -C $W rev-parse HEAD)" = $MAIN ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKL ] && [ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKL ] && [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] \
    || die "$W is not a clean $MAIN with FKL $FKL"
  for b in $A/* $([ $CARD = 4090 ] && echo $C/*); do
    strings $b | grep -q -x $MAIN || die "$b does not carry $MAIN"; strings $b | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && die "$b carries a -dirty or unknown commit"
  done
  for d in $(find $S/build-att $S/build-cv -name '*.cu.o.d' 2> /dev/null); do h=$(tr ' ' '\n' < $d | grep '/fused_kernel/'); [ -z "$h" ] || ! echo "$h" | grep -q -v "^$W/external/fkl/include/" || die "$d: a header of FKL is not from $W/external/fkl"; done
  sha256sum -c --quiet $CUDNN_LIBS || die "the cuDNN or NVRTC files differ from $CUDNN_LIBS"
  ( cd $INPUTS && sha256sum -c --quiet $INPUTS_SHA ) && ( cd $INPUTS8 && sha256sum -c --quiet $INPUTS8_SHA ) || die "an input file differs"
  gotpy=$(CUDA_VISIBLE_DEVICES= $PY -c 'import platform, importlib.metadata as m, torch, triton
print("Python", platform.python_version() + "; torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "triton", triton.__version__, *[y for x in ("flash-attn", "flash-attn-4", "nvidia-cutlass-dsl", "nvidia-cudnn-frontend", "nvidia-cudnn-cu13") for y in (x, m.version(x))])' 2>&1)
  [ "$gotpy" = "Python 3.12.13; torch 2.14.1+cu130 cuda 13.0 cudnn 92400 triton 3.8.0 flash-attn 2.8.3.post2 flash-attn-4 4.0.0b45 nvidia-cutlass-dsl 4.9.0 nvidia-cudnn-frontend 1.35.1 nvidia-cudnn-cu13 9.24.0.43" ] || die "the Python environment is '$gotpy'"
  ver() { env -i $1 -I -B -c 'import importlib.metadata as m, sys; print(*[m.version(x) for x in sys.argv[1:]])' "${@:2}" 2>&1; }
  [ "$(ver $PYFI flashinfer-python torch)" = "0.7.8 2.14.1+cu130" ] || die "FlashInfer's environment is '$(ver $PYFI flashinfer-python torch)'"
  if [ $CARD = 4090 ]; then
    [ "$(ver $VT torch triton)" = "2.14.1+cu130 3.8.0" ] && [ "$(ver $VJ jax jaxlib jax-cuda13-plugin)" = "0.12.1 0.12.1 0.12.1" ] && [ "$(ver $VV apache-tvm)" = 0.27.0.post1 ] && [ "$(ver $VH halide)" = 22.1.0 ] || die "a library of Table III has another version"
    ldd $C/e4_preprocessing_cu | grep -q "libopencv_cudawarping.so.* => $T/deps/opencv-4.14-cuda13.4/install/" || die "e4_preprocessing_cu does not load the prepared OpenCV"
    [ "$(sha256sum < $FRAME | cut -c1-64)" = $FRAME_SHA ] || die "E21's frame $FRAME is not the prepared one"
  fi
  for b in $A/e16_fp8_cu $([ $CARD = 4090 ] && echo $C/e19_crop_sweep_cu $C/e21_cross_library_cu); do ldd $b | grep -q "libcudart.so.* => $CUDALIB/" || die "$b does not load libcudart from $CUDALIB"; done
  [ -z "$(ls -A $TMPDIR)" ] || die "the version checks left files in $TMPDIR"
fi
source $SCRIPTS/quiet_check.sh && source $SCRIPTS/os_kernel_lines.sh && source $S/functions.sh || die "the functions do not load"
[ -f $SCRIPTS/load_logger.py ] || die "no load_logger.py"
busy=$(busy_processes); [ -z "$busy" ] || { echo "$busy" | cut -c1-200; die "a measurement, a build or a compile job is running"; }
[ -z "$(foreign_gpu)" ] || die "a program uses a GPU: $(foreign_gpu)"; [ -z "$(remote_desktop)" ] || die "a remote-desktop connection is open"
[ -e $OUT ] && die "$OUT exists (nothing is overwritten)"
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok at $(date +%T): 16 files match the manifest $MANIFEST_SHA256, commits $MAIN and $FKL, inputs, libraries and modules as prepared, nothing else runs; $OUT does not exist"; exit 0; }
mkdir -p $OUT; exec > >(tee -a $OUT/window-console.txt 9>&-) 2>&1; cp "$0" $OUT/window-script.sh; cp $S/functions.sh $CHECK $SWEEP $MANIFEST $OUT/
echo "# $(date -Iseconds) GPU window $NAME starts (IDLE_CORES=$IDLE_CORES IDLE_MAX=$IDLE_MAX); script sha256 $(sha256sum < "$0" | cut -c1-64); manifest $MANIFEST_SHA256; load before: $(cut -d' ' -f1-3 /proc/loadavg); starts: $STARTS; both ways: ${BOTH:-none}" | tee -a $LOG
os_kernel_lines | tee -a $LOG
{ date -Iseconds; cat /proc/loadavg; ps -eo pid,pcpu,psr,comm,args --sort=-pcpu | head -16 | cut -c1-150; echo "compute contexts on both GPUs: $($NVSMI --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';')"
  echo "manifest:"; sha256sum -c $MANIFEST; if [ -z "$MOCK_MODE" ]; then for r in $W $W/external/fkl $W/external/cvGPUSpeedup $W/external/FastNPP; do echo "$r $(git -C $r rev-parse HEAD)"; done; echo "python: $gotpy"
  echo "inputs:"; ( cd $INPUTS && sha256sum -c $INPUTS_SHA ); ( cd $INPUTS8 && sha256sum -c $INPUTS8_SHA ); sha256sum -c $CUDNN_LIBS; fi; } > $OUT/environment-before.txt 2>&1
$NVSMI -i $GPU --query-gpu=name,pci.bus_id,driver_version,pstate,clocks.sm,clocks.max.sm,power.limit,pcie.link.gen.current,pcie.link.width.current,utilization.gpu,temperature.gpu --format=csv > $OUT/gpu-info.csv
taskset -c $LOGGER_CORE nice -n 19 python3 $SCRIPTS/load_logger.py --log $OUT/load.log --interval 5 > /dev/null 2>&1 9>&- &
LOGGER_PID=$!
taskset -c $SAMPLER_CORE $NVSMI -i $GPU --query-gpu=timestamp,clocks.sm,clocks.mem,pstate,utilization.gpu,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader -lms 100 > $OUT/gpu_clocks.csv 2> $OUT/gpu_clocks.err 9>&- &
SAMPLER_PID=$!; MONITOR_PID=""
trap 'finish "STOPPED (interrupted)"; exit 1' INT TERM HUP
# cmd <program> <start r = 0..4> <pairs|both>: the command, one word per line (no word holds a blank). Every switch is written, also where it is the default
cmd() {
  local r=$2 only=1 dir=up att crops=10,20,30,40,50,60,70,80,90,100,110,120,130,140,150; [ $3 = both ] && only=0; [ $(( r % 2 )) = 1 ] && dir=down
  local e=(E16_ROTATE=$r E16_ITERS=20 E16_BLOCK_MS=20 E16_WARMUP=10 E16_WARMUP_MS=500 E16_TOKENS=$TOKENS E16_DIMS=64,128 E16_SEQS=512,1024,2048,4096,8192 E16_CAUSAL=0,1 E16_INPUT_DIR=$INPUTS E16_FP8_INPUT_DIR=$INPUTS8)
  local y=(--rotate $r --iters 20 --block-ms 20 --warmup 10 --warmup-ms 500 --tokens $TOKENS --dims 64,128 --seqs 512,1024,2048,4096,8192 --causal 0,1)
  case $1 in
    fkl) printf '%s\n' /usr/bin/env "${e[@]}" E16_VARIANTS=mma_raw,mma_int8kv,mma_fp8kv,mma_epilogue $A/e16_attention_cu;;
    fp8) printf '%s\n' /usr/bin/env "${e[@]}" $A/e16_fp8_cu;;
    cudnn) printf '%s\n' /usr/bin/env "${e[@]}" $A/e16_cudnn_cu;;
    cutlass) printf '%s\n' /usr/bin/env "${e[@]}" $A/e16_cutlass_cu;;
    fp8cutlass) printf '%s\n' /usr/bin/env "${e[@]}" $A/e16_fp8_cutlass_cu;;
    fi) printf '%s\n' $PYFI -W ignore $PA/e16_flashinfer.py --out e16_flashinfer.csv --rows flashinfer,flashinfer_epilogue_fused,flashinfer_fp8kv,flashinfer_fp16 --input-dir $INPUTS "${y[@]}";;
    prims) printf '%s\n' $PYFI -W ignore $PA/e16_flashinfer_prims.py --out e16_flashinfer_prims.csv --tiles all --input-dir $INPUTS8 "${y[@]}";;
    py) printf '%s\n' $PY $PA/e16_baselines.py --out e16_baselines.csv --backends flash,cudnn,flash_attn,triton --input-dir $INPUTS "${y[@]}";;
    fp8py) printf '%s\n' $PY $PA/e16_fp8_baselines.py --out e16_fp8_baselines.csv --rows cudnn_fp8_python,flashattn4_fp8in,flashattn4_fp8in_compiled --plan-choices $PLANS --input-dir $INPUTS8 "${y[@]}";;
    e4) printf '%s\n' /usr/bin/env E4_EXPERIMENTS=E4a E4_BATCHES_ONLY=$crops E4_PAIRS_ONLY=$only $C/e4_preprocessing_cu;;
    npp) printf '%s\n' $C/benchmark_npp_batchresize_x_split3D_cu;;
    e19) printf '%s\n' $SWEEP $C/e19_crop_sweep_cu $only $dir;;
    e20) [ $dir = up ] && crops=1,$crops || crops=150,140,130,120,110,100,90,80,70,60,50,40,30,20,10,1; printf '%s\n' /usr/bin/env E20_CROPS=$crops E20_PAIRS_ONLY=$only $C/e20_reductions_cu;;
    e9) printf '%s\n' /usr/bin/env E9_RUN=$r E9_SEEDS=3 E9_BLOCK_MS=20 E9_BLOCKS=15 $C/e9_cross_library_cu;;
    cpp) printf '%s\n' $C/e21_cross_library_cu;;
    halide) printf '%s\n' $C/e21_halide_cpp;;
    torch) printf '%s\n' $VT -u -I -B $X/e21_torch.py;;
    triton) printf '%s\n' $VT -u -I -B $X/e21_triton.py;;
    jax) printf '%s\n' $VJ -u -I -B $X/e21_jax.py;;
    tvm) printf '%s\n' $VV -u -I -B $X/e21_tvm.py;;
  esac
}
# run <run folder> <program> <command...>: one pinned run in its own folder, as in the official windows; caches in new folders of window/caches/<run>
run() {
  local name=$1 prog=$2; shift 2
  local dir=$OUT/$name c=$OUT/caches/$name k=${KIND[$prog]} limit=${TIMEOUT[$prog]:-1800} start=$(date +%s); mkdir -p $dir
  echo "load before: $(cut -d' ' -f1-3 /proc/loadavg); start $(date -Iseconds)${IDLE_NOTE:+; $IDLE_NOTE}; $*" > $dir/load.txt; echo "# $(date -Iseconds) $name $*${IDLE_NOTE:+ ($IDLE_NOTE)}"; IDLE_NOTE=""
  : > $dir/monitor.txt; : > $dir/run-pids.txt
  env NVSMI="$NVSMI" SS="$SS" AGENT_DIR="$AGENT_DIR" taskset -c $LOGGER_CORE nice -n 19 bash -c "$(declare -f others own_pids busy_processes foreign_gpu remote_desktop monitor); monitor $dir/monitor.txt $dir/run-pids.txt" 9>&- &
  MONITOR_PID=$!
  # the run's root (this subshell, which becomes env, then timeout, by exec) writes its PID first: own_pids finds the run's processes from it
  ( cd $dir || exit 1
    [ $k = shell ] || mkdir -p $c/tmp $c/cuda $c/xdg $c/home || exit 1
    if [ $k = python ]; then source $TRITON_ENV > /dev/null 2>&1 || exit 1; fi
    echo "$BASHPID root: timeout $limit taskset -c $CORES $*" >> run-pids.txt || exit 1
    base=(PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$c/tmp CUDA_CACHE_PATH=$c/cuda XDG_CACHE_HOME=$c/xdg)
    case $k in
      envi) exec env -i HOME=$HOME "${base[@]}" $GENV timeout $limit taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&-;;
      flashinfer) exec env -i HOME=$c/home "${base[@]}" PATH=$FITOOLS:$TK/bin:/usr/bin:/bin CUDA_HOME=$TK FLASHINFER_WORKSPACE_BASE=$FIWORK FLASHINFER_JIT_DEBUG=0 MAX_JOBS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 $GENV \
          timeout $limit taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&-;;
      e21) v=(E21_FRAME=$FRAME E21_FRAME_SHA256=$FRAME_SHA E21_CROPS=150); mkdir -p $c/inductor $c/triton $c/triton-home || exit 1
        case $prog in
          cpp) v+=(LD_LIBRARY_PATH=$CUDALIB);;
          tvm) v+=(LD_LIBRARY_PATH=$CUDALIB CUDA_PATH=$TK);;
          jax) v+=(XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda);;
          torch) v+=(TORCHINDUCTOR_CACHE_DIR=$c/inductor TRITON_CACHE_DIR=$c/triton TRITON_HOME=$c/triton-home);;
          triton) v+=(TRITON_CACHE_DIR=$c/triton TRITON_HOME=$c/triton-home);;
        esac; exec env -i HOME=$HOME "${base[@]}" "${v[@]}" $GENV timeout $limit taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&-;;
      *) exec env -u CUDA_LAUNCH_BLOCKING -u LD_PRELOAD $GENV TMPDIR=$TMPDIR timeout $limit taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&-;;
    esac ); echo $? > $dir/exit_code.txt
  kill $MONITOR_PID 2> /dev/null; wait $MONITOR_PID 2> /dev/null; MONITOR_PID=""
  echo "load after: $(cut -d' ' -f1-3 /proc/loadavg); end $(date -Iseconds)" >> $dir/load.txt
  $NVSMI -i $GPU --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current --format=csv > $dir/gpu-at-end.csv
  CHECKED=$(python3 -I -B $CHECK $prog $dir $CARD $WAYS $MAIN $FKL 2>&1 | tail -1)
  echo "# $(date -Iseconds) $name exit $(cat $dir/exit_code.txt) after $(( $(date +%s) - start )) s; $CHECKED; monitor lines $(grep -c . $dir/monitor.txt)"
}
# one_run <run folder> <program> <start r> <pairs|both>: the helpers alive, wait_idle, the run, the check of its files, still_quiet; a failure ends the window here
one_run() {
  local name=$1 prog=$2 c; WAYS=$4; mapfile -t c < <(cmd $2 $3 $4)
  [ "${#c[@]}" -gt 0 ] || { finish "STOPPED before $name (no command)"; exit 1; }
  helpers_alive || { finish "STOPPED before $name (the sampler or the logger died)"; exit 1; }
  wait_idle $name || { finish "STOPPED before $name (not idle)"; exit 1; }
  run $name $prog "${c[@]}"
  [ "$(cat $OUT/$name/exit_code.txt)" = 0 ] && [[ $CHECKED == "complete: "* ]] || { finish "STOPPED after $name (exit $(cat $OUT/$name/exit_code.txt); $CHECKED)"; exit 1; }
  case ${KIND[$prog]} in flashinfer) fi_modules_ok || { finish "STOPPED after $name (FlashInfer's modules changed)"; exit 1; };; esac
  still_quiet $name || { finish "STOPPED after $name (another job appeared during it; $name is affected)"; exit 1; }
}
# order <start r>: groups of programs that belong together stay together; the order of the groups and the order inside them change from start to start
declare -A GROUP=([a]="fp8 fp8cutlass fp8py prims"); GROUPORDER=(a a a a a)
order() {
  local r=$1 g p out="" l
  for g in ${GROUPORDER[$r]}; do l=(${GROUP[$g]}); local n=${#l[@]} i s=$(( r / 2 ))
    p=""; for (( i = 0; i < n; i++ )); do if [ $(( r % 2 )) = 0 ]; then p+=" ${l[$(( (i + s) % n ))]}"; else p+=" ${l[$(( (2 * n - 1 - i - s) % n ))]}"; fi; done; out+="$p"; done
  echo $out
}
for p in $HEAT; do echo "# $(date -Iseconds) heat-up, its values are not used: $p"; one_run heat-up/${DIRN[$p]} $p 0 pairs; done
for r in $STARTS; do
  echo "# $(date -Iseconds) start $(( r + 1 )): $(order $r)"
  for p in $(order $r); do one_run timed/${DIRN[$p]}/run$(( r + 1 )) $p $r pairs; done
done
[ -z "$BOTH" ] || echo "# $(date -Iseconds) every row alone and the pairs in turn: $BOTH"
for p in $BOTH; do one_run both/${DIRN[$p]}/both $p 0 both; done
helpers_alive || { finish "STOPPED after the last run (the sampler or the logger died during the window)"; exit 1; }
finish "ended (GPU steps)"
