#!/bin/bash
# A day on a rented H200 (compute capability 9.0), after fetch.sh. Independent steps: each writes its own folder with its log, the state of the GPU and checksums, so the day can be cut after any step, and
# a step can be repeated (it gets a new folder; nothing is overwritten).
#   bash run.sh <work folder>                 all steps, in this order
#   bash run.sh <work folder> smoke pack      only these
# Steps: machine    what the machine has (no private values)
#        build      the programs of the attention, with every log, the precision of their kernels from the machine code, and FlashInfer's kernels, which the library compiles itself
#        inputs     the input files, with their checksums
#        smoke      one small case of every program, with a check of its output, and once more with the GPU time
#        pipebuild  OpenCV and the programs of the paper's application pipelines, for this GPU. Nothing is timed. It may run in a second terminal beside steps that are not timed
#        pipelines  the runs of these programs. pipelines.sh has both steps and their options
#        hopper     the new programs with the tensor cores of this GPU (wgmma), CUTLASS's example 88, FlashAttention-3 and FlashInfer in FP8: fetched at their commit, built and tested. No time of it is a result. hopper.sh has it
#        attention  the cases of the paper's E16: attention alone, then o * a + b, and K and V stored in FP8, all products in bf16, and Q, K and V in FP8 with products in FP8. FKL, cuDNN, CUTLASS,
#                   flash-attention 4 and FlashInfer, and the new rows that passed hopper. First, is
#                   another plan of cuDNN and flash-attention 4 faster than their own choice? Then five starts of every program for the whole call, five for the GPU time, and once under Nsight Compute
#        clusters   do thread block clusters make FKL's attention with K and V in FP8 faster on this GPU, and its ReduceDPP? clusters.sh has its parts and options
#        pack       all records so far in one archive, and the files above 100 MB in a second one, each with its checksum. The first one goes home first and names what is in the second
# A program that fails costs only its own rows: the log names it, the step ends NOT COMPLETE, and the others go on. records/day.log has every line of all steps, and what each call was given. A step that fails does
# not stop the others, but the exit code is 1 then; a row that a library refuses says so in its CSV and is no failure. No root, nothing outside the work folder.
# Environment: GPU=0 (nvidia-smi index), TOKENS=262144 (65536 for a GPU with 8 GB), ROUNDS=5 (the starts of every program in pipelines, attention and clusters: the paper's numbers need 5)
#   HOSTCXX=g++-14        another C++ compiler than g++ (nvcc 13.4 accepts g++ 11 to 16), at every start: each compiler has build folders of its own, and a step runs only the programs of the named one
#   FLASHINFER=0          without the rows of FlashInfer
#   HOPPER_COMMIT=<40 digits>   the commit of fkl-benchmarks with the new programs, for hopper and attention, in place of the one in hopper.env
#   CASES="fp8"           attention: only these cases (plain epilogue fp8kv fp8), each with all its rows and libraries
#   ARCH=90a              for another GPU than the measured one (default: the measured one). The probes of clusters are compiled for sm_90a, everything else for sm_90
set -u; ulimit -c 0   # no core files: they are large and can hold anything
unset LIMIT SOFT ONCE GT   # only the steps set them
GIVEN=""; for v in GPU HOSTCXX FLASHINFER HOPPER_COMMIT CASES PIPELINES CLUSTERS ROUNDS TOKENS ARCH CAP PROBE_LIMIT COMPARE_LIMIT REDUCE_LIMIT; do [ -z "${!v+x}" ] || GIVEN="$GIVEN$v=\"${!v}\" "; done   # for day.log
W=$(cd "${1:?usage: bash run.sh <work folder> [step ...]}" && pwd) || exit 1; shift
GPU=${GPU:-0}; HERE=$(cd "$(dirname "$0")" && pwd); TOKENS=${TOKENS:-262144}; ROUNDS=${ROUNDS:-5}
[[ $W$HERE =~ [[:space:]] ]] && { echo "STOP: the path of the work folder or of this package has white space: '$W', '$HERE'. Use another path"; exit 1; }   # the scripts use it without quotes, also in rm -rf
[[ $ROUNDS =~ ^[1-9]$ ]] || { echo "ROUNDS is the number of starts, 1 to 9, not '$ROUNDS'"; exit 1; }
command -v nvidia-smi > /dev/null || nvidia-smi() { return 1; }   # a machine without a driver, for a build
SMI="nvidia-smi -i $GPU"
if [ -z "${ARCH:-}" ]; then ARCH=${CAP:-$($SMI --query-gpu=compute_cap --format=csv,noheader 2> /dev/null)}; ARCH=${ARCH/./}; case $ARCH in 90|10?) ARCH=${ARCH}a;; esac; fi   # a: the instructions that only the GPUs of this one version have
PLAIN=${ARCH%a}; [[ $PLAIN =~ ^[0-9]+$ ]] || { echo "the compute capability of GPU $GPU is not known: name it, for example ARCH=90a"; exit 1; }
# HUNDRED: every time that the paper could print is the mean of 100 repetitions: five starts of the program (run1 to run5) with 20 blocks each, after a heat-up whose times are not used. The settings are those of
# the official runs of the RTX 4090 and the RTX 5050 (fkl-benchmarks, results/*/repetitions-100). Every block is in <program>_repetitions.csv
E100="E16_ITERS=20 E16_BLOCK_MS=20 E16_WARMUP=10 E16_WARMUP_MS=500"; P100="--iters 20 --block-ms 20 --warmup 10 --warmup-ms 500"
SMALL="E16_DIMS=64 E16_SEQS=512 E16_CAUSAL=0 E16_ITERS=3"; PSMALL="--dims 64 --seqs 512 --causal 0 --iters 3"   # one small case
# GPU TIME: every row gets two times. The first five starts time the whole call, and nothing of CUPTI is in these processes. Five more start the same programs with the library e16_gpu_time (CUPTI): their time is the
# one in which at least one GPU operation of the call runs. The plans are compared by it, because the whole call of a short row can be the time of the CPU. A step sets GT with gpu_time, and go() puts it into the
# environment. How the library uses CUPTI is its own default, the same for all programs
ALL="machine build inputs smoke pipebuild pipelines hopper attention clusters pack"; STEPS=${*:-$ALL}
REC=$W/records; CUDA=$W/cuda-13.4.3; SRC=$W/fkl-benchmarks; PY=$W/venv/bin/python; CMAKE=$W/venv/bin/cmake; I16=$W/inputs-$TOKENS; I8=$W/inputs-fp8-$TOKENS
# The C++ compiler and its version are in the names of the build folders: in the folder of another compiler CMake drops its options, and a second start gives a build of both compilers
CXXP=$(command -v "${HOSTCXX:-g++}"); CXXV=$([ -n "$CXXP" ] && "$CXXP" -dumpfullversion 2> /dev/null); CXXID="$CXXP, $([ -n "$CXXP" ] && "$CXXP" --version 2> /dev/null | head -1)"; CXXTAG=$(basename "${CXXP:-none}" | tr + x)-$CXXV
BLDP=$W/build-$PLAIN-$CXXTAG; GTLIB=$BLDP/bin/libe16_gpu_time.so   # one library for all programs
# THE PROGRAMS OF THE ATTENTION: their files, their rows (nothing: all that the program has) and the seconds for one start, about four times what it needs and 20 minutes at most. After a stop by its limit a program does
# not start again in this step. After a stop in smoke or in the five starts for the whole call it does not start in a later step either: stopped/<program file> in the work folder says where it was, and rm of this
# file lets it start again. With the GPU time, in the passes over all plans and under Nsight Compute something else can be the reason, so a stop there says nothing about the next step
PROGRAMS="fkl cudnn cutlass python flashinfer"; CHECKLIMIT=1200   # CHECKLIMIT: one pass over all plans
declare -A FILE=([fkl]=$BLDP/bin/e16_attention_cu [cudnn]=$BLDP/bin/e16_cudnn_cu [cutlass]=$BLDP/bin/e16_cutlass_cu [python]=$SRC/pytorch-attention/e16_baselines.py [flashinfer]=$SRC/pytorch-attention/e16_flashinfer.py)
declare -A LIMITS=([fkl]=900 [cudnn]=900 [cutlass]=600 [python]=1200 [flashinfer]=900)
# THE CASES of the paper's E16 and the rows of every program in them. A program without a row in the cases of a call does not start. ROWSOF has the rows of a start, for start()
ALLCASES="plain epilogue fp8kv fp8"; CASES=${CASES:-$ALLCASES}; for c in $CASES; do [[ " $ALLCASES " == *" $c "* ]] || { echo "unknown case: $c (CASES: $ALLCASES)"; exit 1; }; done
declare -A ROWSAT=([fkl.plain]=mma_raw [fkl.epilogue]=mma_epilogue [fkl.fp8kv]=mma_fp8kv,mma_int8kv [cudnn.plain]=cudnn_sdpa [cudnn.epilogue]=cudnn_epilogue [cudnn.fp8kv]=cudnn_fp8dequant
  [cutlass.plain]=cutlass_fmha [cutlass.epilogue]=cutlass_epilogue [cutlass.fp8kv]=cutlass_fp8dequant [flashinfer.plain]=flashinfer [flashinfer.epilogue]=flashinfer_epilogue_fused [flashinfer.fp8kv]=flashinfer_fp8kv
  [python.plain]=flash_attn4,cudnn_python [python.epilogue]=epilogue_flashattn4 [python.fp8kv]=fp8dequant_flashattn4,fp8dequant_compiled_flashattn4,cudnn_fp8kv_python,cudnn_fp8kv_bi_python)
all_rows() { local c r=""; for c in $ALLCASES; do r=$r${ROWSAT[$1.$c]:+,${ROWSAT[$1.$c]}}; done; echo ${r#,}; }   # all_rows <program>
declare -A ROWSOF; for p in $PROGRAMS; do ROWSOF[$p]=$(all_rows $p); done
PLANROWS=flash_attn4,cudnn_python,cudnn_fp8kv_python,cudnn_fp8kv_bi_python   # those with plans to compare
# FLASHINFER 0.7.8, in the environment that fetch.sh made (venv-flashinfer). nvcc and ninja start only in the step build
FICMD="$W/venv-flashinfer/bin/python -W ignore -B ${FILE[flashinfer]}"; FIID="$CXXID, $(git -C $SRC rev-parse HEAD 2> /dev/null), sm_$PLAIN"
FIENV="CUDA_HOME=$CUDA FLASHINFER_WORKSPACE_BASE=$W/flashinfer MAX_JOBS=8 CC=$(dirname "$CXXP")/$(basename "$CXXP" | sed 's/g++/gcc/') CXX=$CXXP PATH=$W/venv-flashinfer/bin:$CUDA/bin:/usr/bin:/bin"
for s in $STEPS; do [[ " $ALL " == *" $s "* ]] || { echo "unknown step: $s (steps: $ALL)"; exit 1; }; done
[ -x $CUDA/bin/nvcc ] || { echo "no toolkit in $CUDA: run fetch.sh first"; exit 1; }
for p in $W/*; do [ ! -L "$p" ] || [ "$p" = $CUDA ] || { echo "STOP: $p is a link to $(readlink "$p"). The steps write into the work folder, and must not change files outside it"; exit 1; }; done
mkdir -p $REC $W/tmp $I16 $I8; unset XDG_CONFIG_HOME XDG_DATA_HOME XDG_CACHE_HOME XDG_STATE_HOME; mkdir -p $W/home; export HOME=$W/home TMPDIR=$W/tmp CUOBJDUMP=$CUDA/bin/cuobjdump   # CUOBJDUMP: for cuda_code_record.py
LOCK=$W/$([ "$STEPS" = pipebuild ] && echo pipebuild || echo run); exec 9> $LOCK.lock; flock -w 5 9 || { echo "run.sh already runs on $W"; exit 1; }   # -w 5: after pipelines and clusters a small process of the ended call keeps the lock for up to 2 s
echo $$ > $LOCK.pid   # run.pid or pipebuild.pid: the status and the stop lines of the README read it. A second call never gets here, so it always names the one that has the lock
call() { echo "$(date +%H:%M:%S) == $*"; }   # for day.log: what this call was given, and its end. If the end is missing and nothing runs, the machine was perhaps started again
call "call $$ on $(date +%F): ${GIVEN}run.sh $STEPS" | tee -a $REC/day.log; trap 'call "end of the call $$: exit code $?" >> $REC/day.log' EXIT
$SMI --query-gpu=name --format=csv,noheader > /dev/null 2>&1 || [ "$STEPS${CAP:+ named}" = "pipebuild named" ] || { echo "nvidia-smi finds no GPU $GPU"; exit 1; }
# the CPU cores next to this GPU (first 8), and build jobs
BUS=$($SMI --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-Z' 'a-z' | sed 's/^0000//'); CPUS=$(cat /sys/bus/pci/devices/$BUS/local_cpulist 2> /dev/null)
CORES=$(taskset -pc $$ | awk '{ print $NF }' | awk -v near="${CPUS:-}" 'function list(t, a,   n, p, i, j, r) { n = split(t, p, ","); for (i = 1; i <= n; i++) { split(p[i], r, "-"); for (j = r[1]; j <= (r[2] == "" ? r[1] : r[2]); j++) a[j] = 1 } }
  { list($0, mine); if (near != "") list(near, close_); k = 0; for (c = 0; c < 1024 && k < 8; c++) if ((c in mine) && (near == "" || (c in close_))) { printf "%s%d", (k++ ? "," : ""), c } }'); [ -n "$CORES" ] || CORES=0
SCORE=$(taskset -pc $$ | awk '{ print $NF }' | awk -v used=",$CORES," '{ n = split($0, p, ","); for (i = n; i >= 1; i--) { split(p[i], r, "-"); for (c = (r[2] == "" ? r[1] : r[2]); c >= r[1]; c--) if (index(used, "," c + 0 ",") == 0) { print c; exit } } }')
JOBS=$(( $(nproc) < 16 ? $(nproc) : 16 ))
say() { echo "$(date +%H:%M:%S) $*"; }
gpu_state() { $SMI --query-gpu=name,driver_version,pstate,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,memory.used,utilization.gpu,pcie.link.gen.current,pcie.link.width.current,mig.mode.current --format=csv; echo "other programs on this GPU: $($SMI --query-compute-apps=pid --format=csv,noheader | grep -c .)"; }
# go <folder> <timeout s> <command ...>: one program in its own folder and a clean environment, on the GPU's cores; stdout, stderr, exit code and time are kept.
# stopped.txt: why it does not start again in this step: it lasted as long as its limit, or it should give GPU times (GT) and gave none, although a row of it ran. Whatever else ends with 124 or 137 (KILL, for example by the system when no memory is left)
# is a crash
go() {
  local d=$1 t=$2 s0=$(date +%s) s1 rc why=""; shift 2; mkdir -p $d/cache/{home,cuda,xdg}; gpu_state > $d/gpu-before.csv 2>&1; s1=$(date +%s)
  ( cd $d && exec env -i HOME=$d/cache/home PATH=$CUDA/bin:/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$W/tmp CUDA_CACHE_PATH=$d/cache/cuda XDG_CACHE_HOME=$d/cache/xdg PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
    FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=$W/fa4-cache \
    CUDA_VISIBLE_DEVICES=$GPU E16_TOKENS=$TOKENS E16_INPUT_DIR=$I16 E16_FP8_INPUT_DIR=$I8 ${GT:-} timeout -k 30 $t taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&- ) & CHILD=$!; wait $CHILD; rc=$?; CHILD=""
  case $rc in 124|137) if [ $(( $(date +%s) - s1 )) -ge $t ]; then why=" (STOPPED BY ITS TIME LIMIT)"; echo "was stopped by its time limit" > $d/stopped.txt; elif [ $rc = 137 ]; then why=" (KILLED, not by its time limit: perhaps no memory was left)"; fi;;
    0) [ -z "${GT:-}" ] || grep -qs '^attention-gpu,' $d/*_gpu_repetitions.csv || $PY -I -B $HERE/outputs.py --refused $d || { why=" (NO GPU TIME)"; echo "gave no GPU time" > $d/stopped.txt; };; esac
  echo "${GT:+$GT }$*" > $d/command.txt; echo $rc > $d/exit_code.txt; gpu_state > $d/gpu-after.csv 2>&1; rm -rf "$d/cache"
  say "  ${d#$OUT/}: exit $rc$why, $(( $(date +%s) - s0 )) s$(for c in $d/*.csv; do case $c in *gpu-*) ;; *) [ -e $c ] && echo -n ", $(basename $c): $(grep -vc '^#' $c | awk '{ print ($1 ? $1 - 1 : 0) }') rows";; esac; done)"
  [ ! -e $d/stopped.txt ] || return 124; return $rc
}
GONE=""; OUTOF=0; LOST=0   # in this step: the programs that do not start (again), 1 if the step ends NOT COMPLETE for a program that never started, and 1 if the GPU is not usable any more
mark() { echo "${FILE[$1]##*/}$(is_new $1 && echo "-$HTAG")"; }   # the name of a program in stopped/ and no-gpu-time/. A new program has its commit in it: a repaired version starts again
gpu_works() {   # after a program that was stopped by its time limit: does the GPU still compute? One small known case, with the first of these programs that can do it. A lost GPU would cost every program its time limit
  local p d=$OUT/gpu-works k=""; while [ -e $d$k ]; do k=-$(( ${k#-} + 1 )); done; d=$d$k
  for p in fkl cutlass cudnn; do [ -x ${FILE[$p]} ] || continue
    GT="" go $d/$p/$p 60 env E16_VARIANTS=${ROWSAT[$p.plain]} $SMALL ${FILE[$p]} && outputs $d/$p && grep -q '^outputs right' $d/$p/summary.txt && return
  done; LOST=1
  say "  NOT COMPLETE: THE GPU IS NOT USABLE: no small known case ran right (${d#$OUT/}). This step starts nothing more on it. A PERSON HAS TO LOOK: nvidia-smi, dmesg, perhaps a restart of the machine"; return 1
}
there() {   # there <program>: can it start in this step? If not, the log says why, once, and the step ends NOT COMPLETE. Where the step has SOFT=1, it is only a line
  local p=$1 f=${FILE[$1]} m=$(mark $1) why=""; [ $LOST = 0 ] && [[ " $GONE " != *" $p "* ]] || return 1
  if [ $p = flashinfer ] && [ "${FLASHINFER:-1}" = 0 ]; then GONE="$GONE $p"; say "  FLASHINFER=0: without FlashInfer"; return 1; fi
  if [ ! -e $f ]; then why="is not there: it was not built, or not downloaded"
  elif [ $p = flashinfer ] && [ "$(cat $W/flashinfer/compiled-for 2> /dev/null)" != "$FIID" ]; then why="has no kernels: the step build did not compile them. FLASHINFER=0 leaves it out"
  elif [ $p = flashattn3 ] && [ ! -e $FA3LIB/flash_attn_3/_C.abi3.so ]; then why="has no library: FlashAttention-3 was not built"
  elif [ $p = flashinfer8 ] && [ ! -e $HBLD/flashinfer-fp8.ok ]; then why="has no kernels: the step hopper did not compile them"
  elif [ -e $W/stopped/$m ]; then why="was stopped by its time limit in $(cat $W/stopped/$m). rm $W/stopped/$m lets it start again"
  elif [ -n "${GT:-}" ] && [ -e $W/no-gpu-time/$m ]; then why="has no GPU time: it $(cat $W/no-gpu-time/$m) in the step smoke"; fi
  [ -n "$why" ] || return 0; GONE="$GONE $p"
  if [ "${SOFT:-0}" = 1 ]; then say "  without ${f##*/}: it $why"
  else say "  NOT COMPLETE: without ${f##*/}: it $why"; OUTOF=1; fi; return 1
}
run() {   # run <program> <folder> <command ...>: one start, with its time limit. Nothing happens if it is not there() in this step. ONCE=1 (the passes over all plans, ncu and all starts with the GPU time): a stop counts only for this step
  there $1 || return 0; local p=$1 d=$2 f=${FILE[$1]##*/} m=$(mark $1) rm=""; shift 2; go $d ${LIMIT:-${LIMITS[$p]}} "$@" && return
  [ ! -e $d/stopped.txt ] || { GONE="$GONE $p"; [ "${ONCE:-0}" = 1 ] || { mkdir -p $W/stopped; echo "${d#$W/}" > $W/stopped/$m; rm=", and not in a later one (rm $W/stopped/$m lets it)"; }
    say "  $([ "${SOFT:-0}" = 1 ] || echo "NOT COMPLETE: ")$f $(cat $d/stopped.txt) in ${d#$OUT/}. It does not start again in this step$rm"; ! grep -q "time limit" $d/stopped.txt || gpu_works; }; return 1
}
start() {   # start <program> <folder> <rotate> <settings of the C++ programs> <the same for Python> [a profiler with its options ...]: one start of a program of the attention, with all its rows
  local p=$1 d=$2 r=$3 e=$4 o=$5 v=${ROWSOF[$1]}; shift 5
  case $p in
    python) run $p $d "$@" $PYCMD --out e16_baselines.csv --backends $v ${CHOSEN:-} --rotate $r $o;;
    flashinfer) run $p $d env $FIENV "$@" $FICMD --rows $v --tokens $TOKENS --input-dir $I16 --out e16_flashinfer.csv --rotate $r $o;;
    flashattn3) run $p $d "$@" $PY -B ${FILE[$p]} --library $FA3LIB --tokens $TOKENS --input-dir $I16 --fp8-input-dir $I8 --out e16_flash_attn3.csv --rows $v --rotate $r $o;;
    flashinfer8) run $p $d env $FI8ENV "$@" $FI8CMD --rows $v --tokens $TOKENS --fp8-input-dir $I8 --out e16_flashinfer_fp8.csv --rotate $r $o;;
    *) run $p $d env ${SETS[$p]:-} E16_ROTATE=$r ${v:+E16_VARIANTS=$v} $e "$@" ${FILE[$p]};;
  esac
}
PYCMD="$PY -B ${FILE[python]} --tokens $TOKENS --input-dir $I16"
need() { local p; for p in "$@"; do [ -e "$p" ] || { say "  needs $p: run the earlier steps first"; return 1; }; done; }
gpu_time() {   # from here on the step wants the GPU time (GT, which the step has as a local variable)
  [ -e $GTLIB ] || { say "  NOT COMPLETE: NO GPU TIMES: ${GTLIB##*/} is not there (step build)"; return 1; }
  GT=E16_GPU_TIME=$GTLIB
}

do_machine() { bash $HERE/machine-check.sh > $OUT/machine.txt 2>&1; cp $W/versions.txt $OUT/ 2> /dev/null; tail -3 $OUT/machine.txt; }
CXX_OPT=(-DCMAKE_CXX_COMPILER=$CXXP -DCMAKE_CUDA_HOST_COMPILER=$CXXP)   # always: without them CMake takes the machine's c++, which can be another compiler than g++
own() {   # own <folder> <step>: a build folder that this step made for the named compiler. One of a compiler with the same name and version from another place is emptied
  [ ! -e $1 ] || [ -f $1/made-by-$2 ] || { say "  $1 is there, but the step $2 did not make it: move it away"; return 1; }
  [ "$(cat $1/made-by-$2 2> /dev/null)" = "$CXXID" ] && return
  [ ! -e $1 ] || say "  ${1##*/} is from another compiler ($(cut -d, -f1 $1/made-by-$2)): it is built again"
  rm -rf $1 && mkdir $1 && echo "$CXXID" > $1/made-by-$2
}
built() {   # built <step> <its build folder> <its build folders of all compilers ...>: before a step runs programs: are they of the named compiler? The log says which one it is
  local s=$1 d=$2 o; shift 2
  [ "$(cat $d/made-by-$s 2> /dev/null)" = "$CXXID" ] && { echo "$CXXID" > $OUT/compiler.txt; say "  ${d#$W/}: programs of $CXXID"; return; }
  say "  no programs from the step $s with ${CXXP:-g++} $CXXV"
  for o in "$@"; do [ -s $o/made-by-$s ] && say "  there are programs of another compiler: start again with HOSTCXX=$(cut -d, -f1 $o/made-by-$s)"; done; return 1
}
built_e16() { built build $BLDP $W/build-$PLAIN-*; }
compiler_ok() {   # before every build: is there a C++ compiler that nvcc 13.4 accepts?
  local c=${HOSTCXX:-g++} v o=""; v=$($c -dumpfullversion -dumpversion 2> /dev/null | head -1)
  [ -n "$v" ] && [ ${v%%.*} -ge 11 ] && [ ${v%%.*} -le 16 ] && return 0
  for x in g++-14 g++-13 g++-12 g++-11 g++-15 g++-16; do command -v $x > /dev/null && o="$o $x"; done
  if [ -z "$v" ]; then say "  THERE IS NO C++ COMPILER $c on this machine, and without one nothing can be built"; else say "  THE C++ COMPILER $c HAS THE VERSION $v, but nvcc 13.4 accepts g++ 11 to 16"; fi
  if [ -n "$o" ]; then say "  this machine has:$o. Start again with HOSTCXX=${o##* } bash run.sh ..."; else say "  an administrator has to install one, for example the package g++-14"; fi; return 1
}
configure() {   # configure <source> <build folder> <architecture>
  local N=$W/cudnn929/nvidia
  FKLB_CUDA_HOME=$CUDA $CMAKE -S $1 -B $2 -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DFKLB_REQUIRED_NVCC=13.4 -DFKLB_CUDA_ARCH=$3 -DFKLB_BUILD_OPENCV_CUDA=OFF -DFKLB_BUILD_NPP=OFF \
    -DFKLB_BUILD_ATTENTION_LIBRARIES=ON -DFKLB_CUDNN_ROOT=$N/cudnn -DFKLB_CUDNN_FRONTEND_DIR=$W/cudnn-frontend-v1.35.1 -DFKLB_NVRTC_LIB=$N/cu13/lib/libnvrtc.so.13 -DFKLB_CUTLASS_DIR=$W/cutlass-v4.9.0 "${CXX_OPT[@]}" > $OUT/configure.log 2>&1 \
    || { say "  configure failed: $(tail -2 $OUT/configure.log | head -1)"; return 1; }
}
precision() {   # precision <program> <type=instruction ...>: a program whose kernels compute in another precision than their rows say is removed, so its rows are in no table
  say "  $(basename $1): precision from the machine code"; $PY -I -B $HERE/precision.py $CUDA/bin/cuobjdump "$@" && return 0
  say "  $(basename $1) GOES OUT: its machine code does not fit the names of its rows"; mv $1 $1-wrong-precision; return 1
}
code_record() {   # code_record <program> <its build log>: the program with its machine code, its compiler and its options. After the day another build can be compared with it
  $PY -I -B $HERE/cuda_code_record.py record $1 $OUT/code-$(basename $1) $2 > $OUT/code-$(basename $1).log 2>&1 || { say "  no code record of $(basename $1) (code-$(basename $1).log)"; return 1; }
}
do_build() {
  need $CMAKE $SRC $W/cudnn929 $W/cutlass-v4.9.0 $W/cudnn-frontend-v1.35.1 || return 1
  rm -f $GTLIB   # programs of another commit cannot use an old one: whatever fails below, none stays
  compiler_ok || return 1; local bad=0 t; mkdir -p $OUT/bin; own $BLDP build && configure $SRC $BLDP $PLAIN || return 1
  for t in e16_attention_cu e16_cudnn_cu e16_cutlass_cu e16_fp8_cu; do   # each on its own: one that does not build does not take the others with it. e16_fp8_cu only writes the input files in FP8: no row of it runs
    if make -C $BLDP -j$JOBS $t VERBOSE=1 > $OUT/build-$t.log 2>&1; then cp $BLDP/bin/$t $OUT/bin/; say "  built $t, sha256 $(sha256sum < $BLDP/bin/$t | cut -c1-16)"
    else say "  NOT BUILT: $t (build-$t.log)"; rm -f $BLDP/bin/$t; bad=1; fi
  done
  if make -C $BLDP -j$JOBS e16_gpu_time VERBOSE=1 > $OUT/build-e16_gpu_time.log 2>&1 && [ -e $GTLIB ]; then cp $GTLIB $OUT/bin/; say "  built ${GTLIB##*/}, sha256 $(sha256sum < $GTLIB | cut -c1-16)"
  else say "  NOT BUILT: ${GTLIB##*/} (build-e16_gpu_time.log): THERE WILL BE NO GPU TIMES. Everything else goes on"; rm -f $GTLIB; bad=1; fi
  # K and V stored in FP8 are converted to bf16 in the kernel, or before it: every product of these programs is in bf16. cuDNN makes its kernels while it runs: for them Nsight Compute counts the instructions
  [ ! -x ${FILE[fkl]} ] || { precision ${FILE[fkl]} dequantised=HMMA.16816.F32.BF16 bf16=HMMA.16816.F32.BF16 && code_record ${FILE[fkl]} $OUT/build-e16_attention_cu.log || bad=1; }
  [ ! -x ${FILE[cutlass]} ] || { precision ${FILE[cutlass]} bf16=HMMA.1688.F32.BF16 && code_record ${FILE[cutlass]} $OUT/build-e16_cutlass_cu.log || bad=1; }
  fi_build || bad=1; return $bad
}
fi_build() {   # FlashInfer's kernels, one module for every row and D: the library compiles them itself, for the measured GPU. A run that is timed never compiles
  [ "${FLASHINFER:-1}" != 0 ] || return 0; rm -f $W/flashinfer/compiled-for
  [ -e $W/state/flashinfer.ok ] && go $OUT/flashinfer 1200 env $FIENV $FICMD --rows ${ROWSOF[flashinfer]} --compile-only && echo "$FIID" > $W/flashinfer/compiled-for && { say "  FlashInfer's kernels are compiled: $(grep -c 'GPU functions' $OUT/flashinfer/stdout.txt) modules"; return 0; }
  say "  NO KERNELS OF FLASHINFER: $([ -e $W/state/flashinfer.ok ] && echo "see flashinfer/stderr.txt" || echo "its environment is not there (fetch.sh, item flashinfer)"). Its rows go out, the others go on"; return 1
}
do_inputs() {   # by FKL's programs, which run no row here. The files in FP8 are Q, K and V of those in bf16, in e4m3 with one scale each
  built_e16 && need ${FILE[fkl]} || return 1
  go $OUT/bf16 1200 env E16_VARIANTS=none ${FILE[fkl]} || return 1
  local bad=0 k; go $OUT/fp8 1200 env E16_VARIANTS=none $BLDP/bin/e16_fp8_cu || { say "  NO INPUT FILES IN FP8: the rows with Q, K and V in FP8 go out"; bad=1; }
  for k in bf16 fp8; do ( cd $W/inputs$([ $k = bf16 ] || echo -fp8)-$TOKENS && sha256sum *.bin ) > $OUT/inputs-$k.sha256 2> /dev/null; done
  [ $TOKENS = 262144 ] || { say "  the input files for $TOKENS tokens have no known checksums"; return $bad; }
  for k in bf16 fp8; do diff $OUT/inputs-$k.sha256 $HERE/inputs-$k-262144.sha256 > $OUT/inputs-$k-diff.txt && say "  the input files in $k are the ones of the RTX 4090 record" || { say "  the input files in $k differ from the RTX 4090 record (inputs-$k-diff.txt)"; bad=1; }; done; return $bad
}
outputs() { $PY -I -B $HERE/outputs.py $1 > $1/summary.txt 2>&1; }   # outputs <folder>: are the outputs of the programs in <folder>/* right? One line per row in summary.txt, the last one says it
start_right() {   # start_right <folder>: after a start of all programs. The log names a wrong row and one without a GPU time, and counts the rows that were measured again
  outputs $1; grep '^  GPU TIMES' $1/summary.txt; grep -q '^outputs right' $1/summary.txt || { say "  ${1#$OUT/}: $(tail -1 $1/summary.txt) (${1#$OUT/}/summary.txt)"; return 1; }
}
ended_well() { [ "$(cat $1/exit_code.txt 2> /dev/null)" = 0 ] && [ ! -e $1/stopped.txt ]; }
do_smoke() {
  need $PY $I16/e16_input_d64_s512_bh$(( TOKENS / 512 )).bin && built_e16 || return 1; local bad=0 p f LIMIT=300 GT="" d=$OUT/gputime none=""
  for p in $PROGRAMS; do start $p $OUT/$p 0 "$SMALL" "$PSMALL" || bad=1; done; start_right $OUT || bad=1; cat $OUT/summary.txt
  # does CUPTI give the GPU times of all programs, on this GPU and with this driver? If not, only GPU times are lost, and the day goes on
  rm -rf $W/no-gpu-time; mkdir $W/no-gpu-time; gpu_time || return 1; local ONCE=1 SOFT=1
  say "  the same with the GPU time (CUPTI):"; for p in $PROGRAMS; do start $p $d/$p 0 "$SMALL" "$PSMALL" || bad=1; done; start_right $d || bad=1
  for p in $PROGRAMS; do   # a program that failed without CUPTI has been named already. One that fails only with it does not start with it in the step attention
    f=$(basename ${FILE[$p]}); ended_well $OUT/$p || continue; ended_well $d/$p && ! grep -qs '^[^#].*NO GPU TIME' $d/$p/e16_*.csv || none="$none $p"
    ended_well $d/$p || { cat $d/$p/stopped.txt 2> /dev/null || echo "ended with exit code $(cat $d/$p/exit_code.txt 2> /dev/null)"; } > $W/no-gpu-time/$f
  done
  [ -z "$none" ] || { bad=1; say "  NOT COMPLETE: THESE PROGRAMS LACK ALL OR SOME GPU TIMES:$none. ASK THE COORDINATOR. The day goes on: the whole calls need none of them, and the other programs have theirs"; }
  return $bad
}
choose() {   # choose <name of the CSV file> <folder of a pass ...>: plan-choices.tsv, from the complete passes and without the plans that had a wrong output. The log names what went out
  local rc; $PY -I -B $HERE/outputs.py --plans $OUT/plans "$@"; rc=$?
  $PY -I -B $SRC/scripts/e16_plan_choices.py -o $OUT/plan-choices.tsv $OUT/plans/*.csv > $OUT/plan-choices.txt 2>&1 || { rm -f $OUT/plan-choices.tsv; say "  NO CHOICE of the plans (plan-choices.txt): only the libraries' own choices are timed"; return 1; }
  sed -i "1i # the times are $([ -n "$GT" ] && echo "GPU times" || echo "those of the whole call")" $OUT/plan-choices.tsv; tail -1 $OUT/plan-choices.txt; return $rc
}
by_gpu_time() {   # before the passes over all plans
  gpu_time && [ ! -e $W/no-gpu-time/${FILE[python]##*/} ] && return; GT=""
  say "  NOT COMPLETE: THE PLANS ARE COMPARED BY THE WHOLE CALL, because there is no GPU time in PyTorch's programs. For a short call it can be the time of the CPU, and then the choice is a matter of chance"; return 1
}
sampler() { ${SCORE:+taskset -c $SCORE} $SMI --query-gpu=timestamp,clocks.sm,clocks.mem,pstate,utilization.gpu,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader -lms 100 > $OUT/gpu_clocks.csv 2> /dev/null 9>&- & SAMPLER=$!; }
tables() {   # tables <record> <fkl-benchmarks with scripts/repetitions_tables.py> [record of the whole calls or none, if this one has GPU times]: from the repetitions of run1 to run5
  CASES=$CASES $PY -I -B $HERE/tables.py $1 $ROUNDS "$($SMI --query-gpu=name --format=csv,noheader)" $2 ${3:-}
}
heat_up() {   # heat_up <folder>: a cold GPU is faster (on the RTX 5050 the first rows by up to 3 %), so before the first start one program runs whose times are not used: the first one of these that ends well
  local p d=$1/heat-up bad=0; local -A ROWSOF=([fkl]=$(all_rows fkl) [cudnn]=$(all_rows cudnn) [cutlass]=$(all_rows cutlass))   # always with all rows
  for p in fkl cudnn cutlass; do there $p || continue; [ ! -e $d ] || d=$1/heat-up-$p; start $p $d 0 "$E100" "" && return $bad; bad=1; done
  say "  NOT COMPLETE: NO HEAT-UP: none of its programs ended well. The GPU can be cold at the first start"; return 1
}
five_starts() {   # five_starts <folder>: five starts of all programs, in turn. Every second one goes from the last program to the first
  local r p order bad=0; heat_up $1 || bad=1
  for r in $(seq 0 $(( ROUNDS - 1 ))); do
    say "  start $(( r + 1 )) of $ROUNDS${GT:+ with the GPU time}"; order=$PROGRAMS; [ $(( r % 2 )) = 0 ] || order=$(echo $PROGRAMS | tr ' ' '\n' | tac | paste -sd' ')
    for p in $order; do start $p $1/run$(( r + 1 ))/$p $r "$E100" "$P100" || bad=1; done; start_right $1/run$(( r + 1 )) || bad=1
  done; return $bad
}
do_attention() {
  need $PY $I16/e16_input_d64_s512_bh$(( TOKENS / 512 )).bin && built_e16 || return 1; local bad=0 r p gone filter GT="" ONCE=0 CHOSEN="" all=$PROGRAMS PROGRAMS="" PLANS=""; cp $W/versions.txt $OUT/ 2> /dev/null
  echo "$CASES" > $OUT/cases.txt; [ "$CASES" = "$ALLCASES" ] || say "  only these cases: $CASES. They count from this run, with all their rows and libraries"
  for p in $all $NEW; do ROWSOF[$p]=$(rows_of_cases $p); [ -z "${ROWSOF[$p]}" ] || PROGRAMS="$PROGRAMS $p"; done; new_rows
  [ -n "$PROGRAMS" ] || { say "  no program has a row in these cases"; return 1; }; gpu_works || return 1
  for p in $(tr ',' ' ' <<< "$PLANROWS"); do [[ ",${ROWSOF[python]}," != *",$p,"* ]] || PLANS=$PLANS,$p; done; PLANS=${PLANS#,}   # those of these cases
  # another plan of a library is timed beside its own choice where it was faster in three passes (rows *_alt). cuDNN from C++ needs no pass: its program calls cuDNN's own autotune() (rows *_autotune)
  if [ -n "$PLANS" ] && there python; then by_gpu_time || bad=1; gone=$GONE   # after a stop in a pass there is no further one, but the program starts again after them
    for r in 0 1 2; do LIMIT=$CHECKLIMIT ONCE=1 run python $OUT/check-$r $PYCMD --out e16_check.csv --backends $PLANS --plans all --iters 7 --warmup-ms 100 --rotate $r || bad=1; done
    GONE=$gone; choose e16_check.csv $OUT/check-? || bad=1; GT=""; [ ! -e $OUT/plan-choices.tsv ] || CHOSEN="--plan-choices $OUT/plan-choices.tsv"
  fi
  copy_nothing; sampler; five_starts $OUT || bad=1; tables $OUT $SRC || bad=1; ONCE=1   # from here on a stop counts only in this step
  if gpu_time; then five_starts $OUT/gputime || bad=1; tables $OUT/gputime $SRC $OUT || bad=1; GT=""; else bad=1; fi; kill $SAMPLER
  for p in $PROGRAMS; do   # registers, occupancy and instruction types. application-only: every program launches its kernels itself, and ncu can hang when it follows child processes (5 of 14 calls, against 0 of 22)
    case $p in fkl|wgmma) filter=(--kernel-name-base demangled --kernel-name "regex:launchDPP_Kernel|affineBf16");; cutlass) filter=(--kernel-name-base demangled --kernel-name "regex:attention_kernel_batched_impl|affineBf16x8|dequantKVe4m3x16");;
      cutlass88) filter=(--kernel-name-base demangled --kernel-name "regex:device_kernel");;
      *) filter=(--nvtx --nvtx-include "regex:E16.*/");; esac
    start $p $OUT/ncu/$p 0 E16_PROFILE=1 --profile $CUDA/bin/ncu --section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --target-processes application-only \
      --export $OUT/ncu/$p/$p "${filter[@]}" || bad=1
  done; return $bad
}
do_pack() {   # two archives, which unpack into the same folder. Nothing is said while the first one is written: day.log is in it
  local h=records- bad=0 n l="" same=0; n=$h$(date +%Y%m%d-%H%M%S); while [ -n "$(ls $W/$n* 2> /dev/null)" ]; do sleep 1; n=$h$(date +%Y%m%d-%H%M%S); done   # no archive is overwritten
  ( cd $W && find records -path records/$(basename $OUT) -prune -o -printf '%y %s %p\n' ) | sort -k3 > $OUT/all.txt
  awk '$1 == "f" && $2 > 100000000' $OUT/all.txt | cut -d' ' -f3- > $OUT/large.txt; awk '!($1 == "f" && $2 > 100000000)' $OUT/all.txt | cut -d' ' -f3- > $OUT/small.txt
  # the files above 100 MB go into an archive of their own, large-<time>, and a later pack makes no new one if they are the same: state/large.txt has its name and their checksums
  if [ -s $OUT/large.txt ]; then ( cd $W && xargs -d '\n' sha256sum < $OUT/large.txt ) > $OUT/large-sums.txt || bad=1; l=$(sed -n '1s/^# //p' $W/state/large.txt 2> /dev/null)
    if [ -n "$l" ] && [ -e $W/$l.sha256 ] && [ -e $W/$l ] && tail -n +2 $W/state/large.txt | cmp -s - $OUT/large-sums.txt; then same=1; else l=${n/records-/large-}.tar.gz; fi
    { echo "# Files above 100 MB, in the archive $l: SHA-256, path"; cat $OUT/large-sums.txt; } > $OUT/large-files.txt
  else echo "# There is no file above 100 MB and no second archive" > $OUT/large-files.txt; fi
  if archive $n.tar.gz $OUT/small.txt -C $OUT large-files.txt; then say "  TAKE THIS ONE HOME FIRST, with its .sha256: everything except the files above 100 MB ($(wc -l < $OUT/large.txt)), which large-files.txt in it names"; else bad=1; fi
  if [ $same = 1 ]; then say "  the files above 100 MB have not changed since $l: no new archive"
  elif [ -n "$l" ]; then archive $l $OUT/large.txt && { echo "# $l"; cat $OUT/large-sums.txt; } > $W/state/large.txt && say "  then this one, with its .sha256: the files above 100 MB" || bad=1; fi
  say "  Not for publishing as they are: profiler reports hold the machine's name"; return $bad
}
archive() {   # archive <name> <file with the paths> <more for tar ...>
  local f=$1 l=$2 rc; shift 2; tar -czf $W/$f -C $W --no-recursion --verbatim-files-from -T $l "$@" 2> $OUT/$f.log; rc=$?
  [ $rc -lt 2 ] || { rm -f $W/$f; say "  $f: NOT WRITTEN: $(head -1 $OUT/$f.log)"; return 1; }
  ( cd $W && sha256sum $f | tee $f.sha256 ); say "  $f: $(du -m $W/$f | cut -f1) MB, $(wc -l < $l) entries"
  [ $rc = 0 ] || { say "  $f: a file changed while it was read ($(head -1 $OUT/$f.log)). Run pack again when nothing else runs"; return 1; }
}
log() { say "$@" | tee -a $REC/day.log; }
# May files be copied from the machine now? The newest line of day.log with the word COPY says it (README, 9 and 10a), so nobody has to look for a step or compare times
copy_nothing() { say "  COPY NOTHING from here on, until this step has ended: it is timed"; }
. $HERE/pipelines.sh   # the steps pipebuild and pipelines
. $HERE/clusters.sh    # the step clusters
. $HERE/hopper.sh      # the step hopper, and the new rows of attention
main() {
local RESULT=() failed=0 r; trap 'trap "" PIPE; kill ${CHILD:-} ${SAMPLER:-} 2> /dev/null; say "stopped" >> $REC/day.log; exit 1' INT TERM HUP   # PIPE: the second line of "Stop them on purpose" ends the tee of the step too
for s in $STEPS; do
  quiet $s   # pipelines.sh: a timed step and pipebuild wait for each other
  k=""; while [ -e $REC/$s$k ]; do k=-$(( ${k#-} + 1 )); done; OUT=$REC/$s$k; mkdir -p $OUT; t=$(date +%s); log "== $s (records/$s$k)"
  { gpu_state; echo "cores $CORES, tokens $TOKENS, arch $ARCH"; } > $OUT/start.txt 2>&1
  case $s in pipelines|clusters) log "$(copy_nothing | cut -c10-)";; esac
  GONE=""; OUTOF=0; LOST=0; do_$s > >(tee -a $OUT/console.txt $REC/day.log) 2>&1; rc=$?; [ $OUTOF = 0 ] || rc=1; sleep 0.2
  flock -u 7 2> /dev/null; [ $rc = 0 ] || failed=1
  ( cd $OUT && find . -type f ! -name SHA256SUMS | sort | xargs -d '\n' sha256sum > SHA256SUMS ); r="$([ $rc = 0 ] && echo ok || echo "NOT COMPLETE"), $(( ($(date +%s) - t + 30) / 60 )) min"; RESULT+=("$(printf '%-9s %s' $s "$r")"); log "== $s: $r"
  case $s in pipelines|clusters|attention) log "  COPY what you want: the timed step has ended";; esac
done
echo; printf '%s\n' "${RESULT[@]}"; return $failed
}
main; exit $?
