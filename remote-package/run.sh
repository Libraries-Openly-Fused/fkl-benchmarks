#!/bin/bash
# The attention part of a day on a GPU with tensor memory (B300, sm_103a), after fetch.sh. Independent steps: each writes its own folder with its log, the state of the GPU and checksums,
# so the day can be cut after any step, and a step can be repeated (it gets a new folder; nothing is overwritten).
#   bash run.sh <work folder>                 all steps, in this order
#   bash run.sh <work folder> check timed     only these
# Steps: machine  what the machine has (no private values)
#        build    the programs (example 77 for sm_103a, the others for sm_103), with every log, and the precision of their kernels from the machine code: if it does not fit the rows, the
#                 script stops before any timed run
#        inputs   the input files, with their checksums
#        smoke    one small case of every program, with a check of its output (a minute). Before FlashInfer's: its modules are compiled, and its kernels are compared with the known ones (another minute).
#                 A program that fails here costs only its own rows: the day goes on without them
#        b4test   FKL's attention on tensor memory: build, its machine code against the examined one, its two tests, on the measured GPU or on the one that B4_GPU names. Send both outputs
#                 to AMD at once. Then the smoke programs again (CUTLASS's allocates tensor memory, FKL's does not): if one that was right in the step smoke is not right now, the script stops before any timed run
#        b4       FKL's attention on tensor memory: which of its rows are right? The main rows in three rounds, then each other row alone (b4-day-tuning.md). No time of this step is printed. Then the
#                 smoke programs again, as after b4test
#        check    is another plan of the libraries faster than their own choice? The file of its choices (records/check*/plan-choices.tsv) adds rows *_alt to the later steps
#        timed    the comparison: FKL's attention on tensor memory and all rows of the libraries, in turn, five starts of every program with 20 repetitions each (HUNDRED below). It takes the
#                 rows of FKL that passed b4, names the others, and does not start if FP8 or bf16 has none; gputime and ncu too. Every start is checked for wrong outputs
#        gputime  the same starts once more, with the time that the GPU alone needs for a call (GPU TIME below). The paper takes its times from its table every-row.csv, and its
#                 speedups from speedups.csv of timed and gpu-speedups.csv of gputime: each one is the mean of 100 ratios, which is not the ratio of two means
#        ncu      once under Nsight Compute: registers, occupancy, instruction types
#        pack     all records so far in one archive, and the files above 100 MB in a second one, each with its checksum. The first one goes home first and names what is in the second
# More steps, which only run when they are named (README, "The calls of the day"):
#        printed  the three cases of the paper's E16 (attention alone, then o * a + b, K and V stored in FP8), products in bf16: e16_attention_cu, e16_cudnn_cu, example 77 of
#                 CUTLASS with its two compositions, rows4 of e16_baselines.py and cuDNN's own kernels for K and V in FP8. FKL also has o * a + b on tensor memory (e16_tmem_affine_cu), with the rows that follow b4.
#                 Its own check of the plans, five starts, five more with the GPU time, and ncu, about 157 minutes. Then the smoke programs again, as after b4
#        pipebuild  OpenCV and the programs of the paper's application pipelines, for this GPU. Nothing is timed. It may run in a second terminal beside steps that are not timed
#        pipelines  the runs of these programs, about 17 minutes. pipelines.sh has both steps and their options
#        clusters   do thread block clusters make FKL's attention with K and V in FP8 faster on this GPU, and its ReduceDPP? Needs no other step. clusters.sh has its parts and options
# records/day.log has every line of all steps, and what each call was given. A step that fails does not stop the others, but the exit code is 1 then; a row that a library refuses says so in its CSV and the run goes on. No root, nothing outside the work folder.
# Environment: GPU=0 (nvidia-smi index), TOKENS=262144, ARCH=103a, ROUNDS=5 (the starts of every program in timed, printed, pipelines and clusters: the paper's numbers need 5)
#   HOSTCXX=g++-14        another C++ compiler than g++ (nvcc 13.4 accepts g++ 11 to 16), at every start: each compiler has build folders of its own, and a step runs only the programs of the named one
#   B4_VERSION=fallback   the steps b4test, b4, timed, gputime, ncu and printed use the fallback version of B4, with its own tests and rows (default: final); printed has no affine rows on tensor memory then. We choose it, the script never does
#   B4_GPU=1              the GPU for the tests of b4test; name only a GPU that is ours (default: the measured one)
#   B4_ROWS="row,row|row,row"   other rows of FKL for the steps b4, timed, gputime and ncu: main rows|other rows, the second part is optional. B4_ROWS=none: the libraries without FKL's rows
#   REHEARSAL=1           a practice day on a GPU without tensor memory (rehearsal.sh): stand-ins for FKL's kernels, ARCH and TOKENS set by themselves, and REHEARSAL in every line. No number of it is a result
#   FLASHINFER=0          without the rows of FlashInfer. They need nothing else and nothing else needs them: if they fail, the step ends NOT COMPLETE and the other programs go on
#   B4_GO=1   run b4 although a test of b4test failed, on AMD's word
#   TMEM_GPU_TIME=0   gputime and printed never start FKL's kernels on tensor memory with CUPTI: for the calls after a STOP in gputime (README), or on the coordinator's word. Their whole calls stay. The step ends NOT COMPLETE, because these rows have no GPU time
set -u; ulimit -c 0   # no core files: they are large and can hold anything
unset LIMIT SOFT ONCE GT   # only the steps set them
GIVEN=""; for v in REHEARSAL GPU HOSTCXX B4_GO B4_ROWS B4_VERSION B4_GPU TMEM_GPU_TIME FLASHINFER FKL_ROWS PIPELINES CLUSTERS ROUNDS TOKENS ARCH CAP PROBE_LIMIT COMPARE_LIMIT REDUCE_LIMIT; do [ -z "${!v+x}" ] || GIVEN="$GIVEN$v=\"${!v}\" "; done   # for day.log
W=$(cd "${1:?usage: bash run.sh <work folder> [step ...]}" && pwd) || exit 1; shift
GPU=${GPU:-0}; HERE=$(cd "$(dirname "$0")" && pwd); R=""; case ${REHEARSAL:-0} in 0) ;; 1) . "$HERE/rehearsal.sh";; *) echo "REHEARSAL is 1 or 0, not '$REHEARSAL'"; exit 1;; esac
TOKENS=${TOKENS:-262144}; ARCH=${ARCH:-103a}; ROUNDS=${ROUNDS:-5}
[[ $W$HERE =~ [[:space:]] ]] && { echo "STOP: the path of the work folder or of this package has white space: '$W', '$HERE'. Use another path"; exit 1; }   # the scripts use it without quotes, also in rm -rf
[[ $ROUNDS =~ ^[1-9]$ ]] || { echo "ROUNDS is the number of starts, 1 to 9, not '$ROUNDS'"; exit 1; }
# HUNDRED: every time that the paper could print is the mean of 100 repetitions: five starts of the program (run1 to run5) with 20 blocks each, after a heat-up whose times are not used. The settings are those of
# the official runs of the RTX 4090 and the RTX 5050 (fkl-benchmarks, results/*/repetitions-100). Every block is in <program>_repetitions.csv. The other steps keep the defaults of the programs
E100="E16_ITERS=20 E16_BLOCK_MS=20 E16_WARMUP=10 E16_WARMUP_MS=500"; P100="--iters 20 --block-ms 20 --warmup 10 --warmup-ms 500"
E100GPU=$E100; P100GPU=$P100   # the same settings for the starts with the GPU time, the five of gputime and five of printed: with 100 and 5 ms the means were up to 4 % off (RTX 4090)
# GPU TIME: every row gets two times. timed and the first half of printed time the whole call, and nothing of CUPTI is in these processes. gputime and the second half of printed start the same programs again with the
# library e16_gpu_time (CUPTI): their time is the one in which at least one GPU operation of the call runs. check compares the plans by it, because the whole call of a short row can be the time of the CPU. A step sets GT with
# gpu_time, and go() puts it into the environment. How the library uses CUPTI is its own default, the same for all programs
# FLASHINFER 0.7.8, in the environment that fetch.sh made (venv-flashinfer): its own choice, and its kernels on tensor memory. FIEPI, with the affine step, runs in printed. fkl-benchmarks, pytorch-attention/e16_flashinfer_b300.md
FIROWS=flashinfer_bf16,flashinfer_fp8,flashinfer_tmem_bf16,flashinfer_tmem_fp8,flashinfer_tmem_bf16@fmha,flashinfer_tmem_bf16@modular; FIEPI=flashinfer_tmem_bf16_epilogue_fused
FI=0   # FI=1: it runs in this step
# LIMITS: seconds for one start of a program, about four times what it needs on a B300 (calculated), 20 minutes at most. After a stop by its limit it does not start again in this step. After a stop in smoke, timed or
# the first five starts of printed it does not start in a later step either: stopped/<program file> in the work folder says where it was, and rm of this file lets it start again. In check another plan can be the reason, and with
# the GPU time and in ncu the profiler, so a stop there says nothing about the next step. FKL's programs on tensor memory: see tmem and affine
declare -A LIMITS=([fkl]=300 [cudnn]=700 [cutlass77]=900 [python]=1200 [flashinfer]=1200 [printed/fkl]=900 [printed/cudnn]=900 [rows4]=1200); CHECKLIMIT=1200   # CHECKLIMIT: one pass over all plans
ALL="machine build inputs smoke b4test b4 check timed gputime ncu pack"; STEPS=${*:-$ALL}
REC=$W/records; CUDA=$W/cuda-13.4.3; SRC=$W/fkl-benchmarks; PLAIN=${ARCH%a}; PY=$W/venv/bin/python; CMAKE=$W/venv/bin/cmake; I16=$W/inputs-$TOKENS; I8=$W/inputs-fp8-$TOKENS
# The C++ compiler and its version are in the names of the build folders: in the folder of another compiler CMake drops its options, and a second start gives a build of both compilers
CXXP=$(command -v "${HOSTCXX:-g++}"); CXXV=$([ -n "$CXXP" ] && "$CXXP" -dumpfullversion 2> /dev/null); CXXID="$CXXP, $([ -n "$CXXP" ] && "$CXXP" --version 2> /dev/null | head -1)"; CXXTAG=$(basename "${CXXP:-none}" | tr + x)-$CXXV
BLD=$W/build-$ARCH-$CXXTAG; BLDP=$W/build-$PLAIN-$CXXTAG; GTLIB=$BLDP/bin/libe16_gpu_time.so   # one library for all programs, FKL's on tensor memory too
for s in $STEPS; do [[ " $ALL printed pipebuild pipelines clusters " == *" $s "* ]] || { echo "unknown step: $s (steps: $ALL, and printed, pipebuild, pipelines, clusters)"; exit 1; }; done
ROWSFKL=${FKL_ROWS:-fkl_bf16}   # the rows of e16_fp8_cu. It takes names as prefixes, and an empty one as every row: so the list is compared as a whole
case $PLAIN in 89|12*) ROWSOK="fkl_bf16|fkl_fp16|fkl_fp8"; WHY="";; *) ROWSOK="fkl_bf16|fkl_fp16"; WHY=". Not fkl_fp8: without tensor memory this GPU has no FP8 product, and that row would compute in fp16 under an FP8 name";; esac
FORM="^(,($ROWSOK))+\$"; [[ ,$ROWSFKL =~ $FORM ]] || { echo "FKL_ROWS=$ROWSFKL: the rows for sm_$PLAIN are ${ROWSOK//|/, }, with a comma between them$WHY"; exit 1; }
[ -x $CUDA/bin/nvcc ] || { echo "no toolkit in $CUDA: run fetch.sh first"; exit 1; }
for p in $W/*; do [ ! -L "$p" ] || [ "$p" = $CUDA ] || { echo "STOP: $p is a link to $(readlink "$p"). The steps write into the work folder, and must not change files outside it"; exit 1; }; done
mkdir -p $REC $W/tmp $I16 $I8; unset XDG_CONFIG_HOME XDG_DATA_HOME XDG_CACHE_HOME XDG_STATE_HOME; mkdir -p $W/home; export HOME=$W/home TMPDIR=$W/tmp CUOBJDUMP=$CUDA/bin/cuobjdump   # CUOBJDUMP: for cuda_code_record.py
LOCK=$W/$([ "$STEPS" = pipebuild ] && echo pipebuild || echo run); exec 9> $LOCK.lock; flock -w 5 9 || { echo "run.sh already runs on $W"; exit 1; }   # -w 5: after pipelines and clusters a small process of the ended call keeps the lock for up to 2 s
echo $$ > $LOCK.pid   # run.pid or pipebuild.pid: the status and the stop lines of the README read it. A second call never gets here, so it always names the one that has the lock
call() { echo "$(date +%H:%M:%S)$R == $*"; }   # for day.log: what this call was given, and its end. If the end is missing and nothing runs, the machine was perhaps started again
call "call $$ on $(date +%F): ${GIVEN}run.sh $STEPS" | tee -a $REC/day.log; trap 'call "end of the call $$: exit code $?" >> $REC/day.log' EXIT
command -v nvidia-smi > /dev/null || nvidia-smi() { return 1; }   # a machine without a driver, for a build
SMI="nvidia-smi -i $GPU"; $SMI --query-gpu=name --format=csv,noheader > /dev/null 2>&1 || [ "$STEPS${CAP:+ named}" = "pipebuild named" ] || { echo "nvidia-smi finds no GPU $GPU"; exit 1; }
# the CPU cores next to this GPU (first 8), and build jobs
BUS=$($SMI --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-Z' 'a-z' | sed 's/^0000//'); CPUS=$(cat /sys/bus/pci/devices/$BUS/local_cpulist 2> /dev/null)
CORES=$(taskset -pc $$ | awk '{ print $NF }' | awk -v near="${CPUS:-}" 'function list(t, a,   n, p, i, j, r) { n = split(t, p, ","); for (i = 1; i <= n; i++) { split(p[i], r, "-"); for (j = r[1]; j <= (r[2] == "" ? r[1] : r[2]); j++) a[j] = 1 } }
  { list($0, mine); if (near != "") list(near, close_); k = 0; for (c = 0; c < 1024 && k < 8; c++) if ((c in mine) && (near == "" || (c in close_))) { printf "%s%d", (k++ ? "," : ""), c } }'); [ -n "$CORES" ] || CORES=0
SCORE=$(taskset -pc $$ | awk '{ print $NF }' | awk -v used=",$CORES," '{ n = split($0, p, ","); for (i = n; i >= 1; i--) { split(p[i], r, "-"); for (c = (r[2] == "" ? r[1] : r[2]); c >= r[1]; c--) if (index(used, "," c + 0 ",") == 0) { print c; exit } } }')
JOBS=$(( $(nproc) < 16 ? $(nproc) : 16 ))
say() { echo "$(date +%H:%M:%S)$R $*"; }
gpu_state() { $SMI --query-gpu=name,driver_version,pstate,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,memory.used,utilization.gpu,pcie.link.gen.current,pcie.link.width.current,mig.mode.current --format=csv; echo "other programs on this GPU: $($SMI --query-compute-apps=pid --format=csv,noheader | grep -c .)"; }
# go <folder> <timeout s> <command ...>: one program in its own folder and a clean environment, on the GPU's cores; stdout, stderr, exit code and time are kept.
# stopped.txt: why it does not start again in this step: it lasted as long as its limit, or it should give GPU times (GT) and gave none. Whatever else ends with 124 or 137 (KILL, for example by the system when no memory is left)
# is a crash
go() {
  local d=$1 t=$2 s0=$(date +%s) s1 rc why=""; shift 2; mkdir -p $d/cache/{home,cuda,xdg}; gpu_state > $d/gpu-before.csv 2>&1; s1=$(date +%s)
  ( cd $d && exec env -i HOME=$d/cache/home PATH=$CUDA/bin:/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$W/tmp CUDA_CACHE_PATH=$d/cache/cuda XDG_CACHE_HOME=$d/cache/xdg PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
    FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=$W/fa4-cache \
    CUDA_VISIBLE_DEVICES=$GPU E16_TOKENS=$TOKENS E16_INPUT_DIR=$I16 E16_FP8_INPUT_DIR=$I8 ${GT:-} timeout -k 30 $t taskset -c $CORES "$@" > stdout.txt 2> stderr.txt 9>&- ) & CHILD=$!; wait $CHILD; rc=$?; CHILD=""
  case $rc in 124|137) if [ $(( $(date +%s) - s1 )) -ge $t ]; then why=" (STOPPED BY ITS TIME LIMIT)"; echo "was stopped by its time limit" > $d/stopped.txt; elif [ $rc = 137 ]; then why=" (KILLED, not by its time limit: perhaps no memory was left)"; fi;;
    0) [ -z "${GT:-}" ] || grep -qs '^attention-gpu,' $d/*_gpu_repetitions.csv || { why=" (NO GPU TIME)"; echo "gave no GPU time" > $d/stopped.txt; };; esac
  echo "${GT:+$GT }$*" > $d/command.txt; echo $rc > $d/exit_code.txt; gpu_state > $d/gpu-after.csv 2>&1; rm -rf "$d/cache"
  say "  ${d#$OUT/}: exit $rc$why, $(( $(date +%s) - s0 )) s$(for c in $d/*.csv; do case $c in *gpu-*) ;; *) [ -e $c ] && echo -n ", $(basename $c): $(grep -vc '^#' $c | awk '{ print $1 - 1 }') rows";; esac; done)"
  [ ! -e $d/stopped.txt ] || return 124; return $rc
}
declare -A FILE=([fkl]=$BLDP/bin/e16_fp8_cu [cudnn]=$BLDP/bin/e16_fp8_cudnn_cu [cutlass77]=$BLD/bin/e16_cutlass77_cu [python]=$SRC/pytorch-attention/e16_fp8_baselines.py [flashinfer]=$SRC/pytorch-attention/e16_flashinfer_b300.py
  [printed/fkl]=$BLDP/bin/e16_attention_cu [printed/cudnn]=$BLDP/bin/e16_cudnn_cu [rows4]=$SRC/pytorch-attention/e16_baselines.py)   # the programs that can fail without taking another one with them
GONE=""; OUTOF=0   # in this step: the programs that do not start (again), and 1 if the step ends NOT COMPLETE for a program that never started
there() {   # there <program>: can it start in this step? If not, the log says why, once, and the step ends NOT COMPLETE. Where the step has SOFT=1, it is only a line
  local p=$1 f=${FILE[$1]} why=""; [[ " $GONE " != *" $p "* ]] || return 1
  if [ ! -e $f ]; then why="is not there: it was not built, or not downloaded"
  elif [ -e $W/stopped/${f##*/} ]; then why="was stopped by its time limit in $(cat $W/stopped/${f##*/}). rm $W/stopped/${f##*/} lets it start again"
  elif [ -n "${GT:-}" ] && [ -e $W/no-gpu-time/${f##*/} ]; then why="has no GPU time: it $(cat $W/no-gpu-time/${f##*/}) in the step smoke"; fi
  [ -n "$why" ] || return 0; GONE="$GONE $p"
  if [ -n "$R" ] && [ $p = cutlass77 ] && [ ! -e $f ]; then say "  no e16_cutlass77_cu for $ARCH"
  elif [ "${SOFT:-0}" = 1 ]; then say "  without ${f##*/}: it $why"
  else say "  NOT COMPLETE: without ${f##*/}: it $why"; OUTOF=1; fi; return 1
}
run() {   # run <program> <folder> <command ...>: one start, with its time limit. Nothing happens if it is not there() in this step. ONCE=1 (inputs, check, ncu and all starts with the GPU time): a stop counts only for this step
  there $1 || return 0; local p=$1 d=$2 f=${FILE[$1]##*/} rm=""; shift 2; go $d ${LIMIT:-${LIMITS[$p]}} "$@" && return
  [ ! -e $d/stopped.txt ] || { GONE="$GONE $p"; [ "${ONCE:-0}" = 1 ] || { mkdir -p $W/stopped; echo "${d#$W/}" > $W/stopped/$f; rm=", and not in a later one (rm $W/stopped/$f lets it)"; }
    say "  $([ "${SOFT:-0}" = 1 ] || echo "NOT COMPLETE: ")$f $(cat $d/stopped.txt) in ${d#$OUT/}. It does not start again in this step$rm"; }; return 1
}
need() { local p; for p in "$@"; do [ -e "$p" ] || { say "  needs $p: run the earlier steps first"; return 1; }; done; }
CHOICES=$(ls -td $REC/check*/plan-choices.tsv 2> /dev/null | head -1)
ROWS77=cutlass77_fp8,cutlass77_bf16,cutlass77_fp8_persistent,cutlass77_bf16_persistent   # both schedulers of the example
native() { echo "$PY -B $SRC/pytorch-attention/e16_fp8_baselines.py --out e16_native.csv --rows native --tokens $TOKENS --input-dir $I8 --bf16-input-dir $I16"; }
chosen() { [ -n "$CHOICES" ] && echo "--plan-choices $CHOICES"; }
gpu_time() {   # from here on the step wants the GPU time (GT, which the step has as a local variable)
  [ -e $GTLIB ] || { say "  NOT COMPLETE: NO GPU TIMES: ${GTLIB##*/} is not there (step build)"; return 1; }
  GT=E16_GPU_TIME=$GTLIB
}
whole_calls() { local f; for f in $(ls -t $REC/timed/tables/times.csv $REC/timed-*/tables/times.csv 2> /dev/null); do f=${f%/tables/times.csv}; [ "$(cat $f/version.txt 2> /dev/null)" != $B4_VERSION ] || { echo $f; return; }; done; }   # the newest complete record of the step timed with this B4_VERSION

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
configure() {   # configure <architecture> <folder>
  local N=$W/cudnn929/nvidia
  FKLB_CUDA_HOME=$CUDA $CMAKE -S $SRC -B $2 -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DFKLB_REQUIRED_NVCC=13.4 -DFKLB_CUDA_ARCH=$1 -DFKLB_BUILD_OPENCV_CUDA=OFF -DFKLB_BUILD_NPP=OFF \
    -DFKLB_BUILD_ATTENTION_LIBRARIES=ON -DFKLB_CUDNN_ROOT=$N/cudnn -DFKLB_CUDNN_FRONTEND_DIR=$W/cudnn-frontend-v1.35.1 -DFKLB_NVRTC_LIB=$N/cu13/lib/libnvrtc.so.13 -DFKLB_CUTLASS_DIR=$W/cutlass-v4.9.0 "${CXX_OPT[@]}" > $OUT/configure-$1.log 2>&1 \
    || { say "  configure failed for $1: $(tail -2 $OUT/configure-$1.log | head -1)"; return 1; }
}
precision() {   # precision <program> <type=instruction ...>: a program whose kernels compute in another precision than their rows say stops the day before the timed runs
  say "  $(basename $1): precision from the machine code"; $PY -I -B $HERE/precision.py $CUDA/bin/cuobjdump "$@" && return 0
  say "STOP: the machine code of $(basename $1) does not fit the names of its rows"; ABORT=1; return 1
}
do_build() {   # FKL's mma attention and the programs without tensor memory for sm_103: their kernels must not depend on what the library does with tensor memory
  need $CMAKE $SRC $W/cudnn929 $W/cutlass-v4.9.0 $W/cudnn-frontend-v1.35.1 || return 1
  rm -f $GTLIB   # programs of another commit cannot use an old one: whatever fails below, none stays
  compiler_ok || return 1; local bad=0 t b; mkdir -p $OUT/bin; own $BLDP build && own $BLD build || return 1; configure $PLAIN $BLDP && { [ $ARCH = $PLAIN ] || configure $ARCH $BLD; } || return 1
  for t in e16_attention_cu e16_fp8_cu e16_fp8_cudnn_cu e16_cutlass77_cu; do   # each on its own: one that does not build does not take the others with it
    b=$BLDP; [ $t = e16_cutlass77_cu ] && b=$BLD
    if make -C $b -j$JOBS $t VERBOSE=1 > $OUT/build-$t.log 2>&1; then
      cp $b/bin/$t $OUT/bin/; say "  built $t in $(basename $b), sha256 $(sha256sum < $b/bin/$t | cut -c1-16)"
    else say "  NOT BUILT: $t (build-$t.log)"; bad=1; fi
  done
  if make -C $BLDP -j$JOBS e16_gpu_time VERBOSE=1 > $OUT/build-e16_gpu_time.log 2>&1 && [ -e $GTLIB ]; then cp $GTLIB $OUT/bin/; say "  built ${GTLIB##*/} in $(basename $BLDP), sha256 $(sha256sum < $GTLIB | cut -c1-16)"
  else say "  NOT BUILT: ${GTLIB##*/} (build-e16_gpu_time.log): THERE WILL BE NO GPU TIMES. Everything else goes on"; rm -f $GTLIB; bad=1; fi
  # the kernels of fkl_fp8 are in the program for every GPU. Without an FP8 product outside tensor memory they compute in fp16, and FKL_ROWS refuses that row
  [ -x $BLDP/bin/e16_fp8_cu ] && { precision $BLDP/bin/e16_fp8_cu $(case $PLAIN in 89|12*) echo fp8=QMMA.16832.F32.E4M3.E4M3;; *) echo fp8_in_fp16=HMMA.16816.F32;; esac) fp16=HMMA.16816.F32 bf16=HMMA.16816.F32.BF16 || bad=1; }
  # for the proof after a merge: the measured FKL program with its machine code, compiler and options
  [ -x $BLDP/bin/e16_fp8_cu ] && { $PY -I -B $W/fkl-benchmarks-b4/scripts/cuda_code_record.py record $BLDP/bin/e16_fp8_cu $OUT/code-e16_fp8 $OUT/build-e16_fp8_cu.log > $OUT/code-record.log 2>&1 || { say "  no code record of e16_fp8_cu (code-record.log)"; bad=1; }; }
  [ -x $BLD/bin/e16_cutlass77_cu ] && { precision $BLD/bin/e16_cutlass77_cu fp8=UTCQMMA bf16=UTCHMMA || bad=1; }
  return $bad
}
do_inputs() {   # the bf16 files by FKL's e16_attention_cu, which runs no row here. The FP8 files are made from them with the same code in three programs: by the first one of them that ends well
  built_e16 && need $BLDP/bin/e16_attention_cu || return 1; local p by="" SOFT=1 ONCE=1 LIMIT=300   # 13 s on our computers
  go $OUT/bf16 1200 env E16_VARIANTS=none $BLDP/bin/e16_attention_cu || return 1
  for p in fkl cudnn cutlass77; do there $p && run $p $OUT/fp8-$p env E16_VARIANTS=none ${FILE[$p]} && by=${FILE[$p]##*/} && break; [ ! -d $OUT/fp8-$p ] || rm -f $I8/*.bin; done
  [ -n "$by" ] || { say "  NO FP8 FILES: none of three programs could write them"; return 1; }; say "  the FP8 files: written or checked by $by"
  ( cd $I16 && sha256sum *.bin ) > $OUT/inputs-bf16.sha256; ( cd $I8 && sha256sum *.bin ) > $OUT/inputs-fp8.sha256
  if [ $TOKENS = 262144 ]; then diff $OUT/inputs-bf16.sha256 $HERE/inputs-bf16-262144.sha256 > $OUT/inputs-diff.txt && say "  the bf16 files are the ones of the RTX 4090 record" || { say "  the bf16 files differ from the RTX 4090 record (inputs-diff.txt)"; return 1; }; fi
}
FIENV="CUDA_HOME=$CUDA FLASHINFER_WORKSPACE_BASE=$W/flashinfer MAX_JOBS=8 CC=$(dirname "$CXXP")/$(basename "$CXXP" | sed 's/g++/gcc/') CXX=$CXXP PATH=$W/venv-flashinfer/bin:$CUDA/bin:/usr/bin:/bin"   # nvcc and ninja start in it only in fi_ready
FICMD="$W/venv-flashinfer/bin/python -W ignore -B $SRC/pytorch-attention/e16_flashinfer_b300.py --tokens $TOKENS"; FIFILES="--out e16_flashinfer_b300.csv --input-dir $I16 --fp8-input-dir $I8"
fi_go() { [ $FI = 0 ] || run flashinfer $1 env $FIENV "${@:2}"; }   # fi_go <folder> <command ...>: a run of FlashInfer's program
fi_ready() {   # does FlashInfer run in this step (FI=1)? The first time its modules are compiled, every row is called once, and its kernels on tensor memory are compared with those that AMD compiled before the day
  local GT="" d=$OUT/flashinfer-compile id="$CXXID, $(git -C $SRC rev-parse HEAD 2> /dev/null), $FIROWS,$FIEPI, GPU $ARCH"; FI=0
  [ "${FLASHINFER:-1}" != 0 ] || { say "  FLASHINFER=0: without FlashInfer"; return 0; }
  [ -n "$R" ] || [ $PLAIN = 103 ] || { say "  without FlashInfer: its program needs compute capability 10.3"; return 0; }
  [ -e $W/state/flashinfer.ok ] && [ -x ${FICMD%% *} ] || { say "  NOT COMPLETE: without FlashInfer: its environment is not there (fetch.sh, item flashinfer). FLASHINFER=0 leaves it out"; return 1; }
  there flashinfer || return 1
  FI=1; [ "$(cat $W/flashinfer/compiled-for 2> /dev/null)" != "$id" ] || return 0
  fi_go $d $FICMD --compile-only --rows $FIROWS${FIEPI:+,$FIEPI} --keep-kernels $d/kernels || { FI=0; say "  NOT COMPLETE: without FlashInfer: its first run failed (${d#$OUT/}/stderr.txt). FLASHINFER=0 leaves it out"; return 1; }
  grep -q ': REFUSED' $d/stdout.txt && say "  the library refuses: $(sed -n 's/^kernel \(.*\) causal=\([01]\): REFUSED.*/\1 causal=\2/p' $d/stdout.txt | paste -sd, | sed 's/,/, /g'). Its messages are in ${d#$OUT/}/stdout.txt (flashinfer_fp8 is always refused, for both D)"
  echo "$id" > $W/flashinfer/compiled-for; [ -z "$R" ] || return 0
  if ( cd $d/kernels && sha256sum -c $SRC/pytorch-attention/e16_flashinfer_b300_kernels.sha256 ) > $d/checksums.txt 2>&1; then say "  FlashInfer's kernels on tensor memory have the known machine code ($(grep -c ': OK$' $d/checksums.txt) kernels)"
  else say "  FLASHINFER's KERNELS ARE NOT THE KNOWN ONES: $(grep -c ': FAILED' $d/checksums.txt) of $(grep -c . $SRC/pytorch-attention/e16_flashinfer_b300_kernels.sha256) are not there or have another machine code. No error of the measurement, and nothing stops. Send ${d#$OUT/}/checksums.txt and ${d#$OUT/}/kernels to AMD"; fi
}
programs() {   # programs <folder> <rotate> <order: 0 or 1> <extra environment for the C++ programs> <extra options for Python> [prefix: a profiler with its options, %D = output path]
  local d=$1 r=$2 order=$3 e=$4 x=$5 pre=${6:-} bad=0 p; mkdir -p $d
  for p in $([ $order = 1 ] && echo "flashinfer python cutlass77 cudnn tmem fkl" || echo "fkl tmem cudnn cutlass77 python flashinfer"); do
    case $p in
      fkl) run fkl $d/fkl env E16_ROTATE=$r E16_VARIANTS=$ROWSFKL $e ${pre//%D/$d/fkl/fkl} ${FILE[fkl]} || bad=1;;
      tmem) [ $TMEM = 0 ] || tmem $d/tmem $r $TROWS "$e" "${pre//%D/$d/tmem/tmem}" || bad=1;;
      cudnn) run cudnn $d/cudnn env E16_ROTATE=$r $e ${pre//%D/$d/cudnn/cudnn} ${FILE[cudnn]} || bad=1;;
      cutlass77) run cutlass77 $d/cutlass77 env E16_ROTATE=$r E16_VARIANTS=$ROWS77 $e ${pre//%D/$d/cutlass77/cutlass77} ${FILE[cutlass77]} || bad=1;;
      python) run python $d/python ${pre//%D/$d/python/python} $(native) $(chosen) --rotate $r $x || bad=1;;
      flashinfer) fi_go $d/flashinfer ${pre//%D/$d/flashinfer/flashinfer} $FICMD --rows $FIROWS --rotate $r $x $FIFILES || bad=1;;
    esac
  done; return $bad
}
smoke() {   # smoke <folder>: one small case of every program that needs no step b4test; fails if a program fails, or if an output is wrong
  local TMEM=0 LIMIT=300 FI=0; mkdir -p $1; built_e16 || return 1; programs $1 0 0 "E16_DIMS=64 E16_SEQS=512 E16_CAUSAL=0 E16_ITERS=3" "--dims 64 --seqs 512 --causal 0 --iters 3"; local rc=$?
  outputs $1; cat $1/summary.txt; grep -q '^outputs right' $1/summary.txt || rc=1; return $rc
}
outputs() { $PY -I -B $HERE/outputs.py $1 > $1/summary.txt 2>&1; }   # outputs <folder>: are the outputs of the programs in <folder>/* right? One line per row in summary.txt, the last one says it
start_right() {   # start_right <folder>: after a start in timed, gputime and printed. The log names a wrong row and one without a GPU time, and counts the rows that were measured again
  outputs $1; grep '^  GPU TIMES' $1/summary.txt; grep -q '^outputs right' $1/summary.txt || { say "  ${1#$OUT/}: $(tail -1 $1/summary.txt) (${1#$OUT/}/summary.txt)"; return 1; }
}
do_smoke() { need $PY $I8/e16_fp8_d64_s512_bh$(( TOKENS / 512 )).bin || return 1; local rc=0; smoke $OUT || rc=1
  fi_ready || rc=1   # not in the smoke programs that run again after FKL's kernels: whether the GPU still works must not depend on FlashInfer
  if [ $FI = 1 ]; then fi_go $OUT/flashinfer $FICMD --rows $FIROWS --seqs 512 --causal 0 --iters 3 $FIFILES || rc=1; start_right $OUT || rc=1; grep '^  [WRONG ]*flashinfer' $OUT/summary.txt; fi
  smoke_gpu_time || rc=1; return $rc
}
ended_well() { [ "$(cat $1/exit_code.txt 2> /dev/null)" = 0 ] && [ ! -e $1/stopped.txt ]; }
smoke_gpu_time() {   # does CUPTI give the GPU times of all programs that smoke started, on this GPU and with this driver? If not, only GPU times are lost, and the day goes on
  local GT="" TMEM=0 LIMIT=120 ONCE=1 SOFT=1 p d=$OUT/gputime none="" bad=0; rm -rf $W/no-gpu-time; mkdir $W/no-gpu-time; gpu_time || return 1
  say "  the same with the GPU time (CUPTI):"; programs $d 0 0 "E16_DIMS=64 E16_SEQS=512 E16_CAUSAL=0 E16_ITERS=3" "--dims 64 --seqs 512 --causal 0 --iters 3"; start_right $d || bad=1
  for p in fkl cudnn cutlass77 python flashinfer; do   # a program that failed without CUPTI has been named already. One that fails only with it does not start with it in check, gputime and printed
    ended_well $OUT/$p || continue; ended_well $d/$p && ! grep -qs '^[^#].*NO GPU TIME' $d/$p/e16_*.csv || none="$none $p"
    ended_well $d/$p || { cat $d/$p/stopped.txt 2> /dev/null || echo "ended with exit code $(cat $d/$p/exit_code.txt)"; } > $W/no-gpu-time/$(basename ${FILE[$p]})
  done
  [ -z "$none" ] || { bad=1; say "  NOT COMPLETE: THESE PROGRAMS LACK ALL OR SOME GPU TIMES:$none. ASK THE COORDINATOR. The day goes on: timed needs none of them, and the other programs have theirs"; }
  return $bad
}
choose() {   # choose <name of the CSV file> <folder of a pass ...>: plan-choices.tsv, from the complete passes and without the plans that had a wrong output. The log names what went out
  local rc; $PY -I -B $HERE/outputs.py --plans $OUT/plans "$@"; rc=$?
  $PY -I -B $SRC/scripts/e16_plan_choices.py -o $OUT/plan-choices.tsv $OUT/plans/*.csv > $OUT/plan-choices.txt 2>&1 || { rm -f $OUT/plan-choices.tsv; say "  NO CHOICE of the plans (plan-choices.txt): only the libraries' own choices are timed"; return 1; }
  sed -i "1i # the times are $([ -n "$GT" ] && echo "GPU times" || echo "those of the whole call")" $OUT/plan-choices.tsv; tail -1 $OUT/plan-choices.txt; return $rc
}
by_gpu_time() {   # before the passes over all plans, in check and printed
  gpu_time && [ ! -e $W/no-gpu-time/${FILE[python]##*/} ] && return; GT=""
  say "  NOT COMPLETE: THE PLANS ARE COMPARED BY THE WHOLE CALL, because there is no GPU time in PyTorch's programs. For a short call it can be the time of the CPU, and then the choice is a matter of chance"; return 1
}
do_check() {   # no time of this step is a result. cuDNN from C++ needs no check: its program calls cuDNN's own autotune() (rows *_autotune)
  need $PY $I8/e16_fp8_d64_s512_bh$(( TOKENS / 512 )).bin || return 1; local bad=0 r GT=""
  by_gpu_time || bad=1; there python || return 1
  for r in 0 1 2; do LIMIT=$CHECKLIMIT ONCE=1 run python $OUT/python-$r $(native) --plans all --iters 7 --warmup-ms 100 --rotate $r || bad=1; done
  choose e16_native.csv $OUT/python-? || bad=1
  CHOICES=$OUT/plan-choices.tsv; [ -e $CHOICES ] || CHOICES=""; return $bad
}
sampler() { ${SCORE:+taskset -c $SCORE} $SMI --query-gpu=timestamp,clocks.sm,clocks.mem,pstate,utilization.gpu,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader -lms 100 > $OUT/gpu_clocks.csv 2> /dev/null 9>&- & SAMPLER=$!; }
tables() {   # tables <record> <fkl-benchmarks with scripts/repetitions_tables.py> [record of the whole calls or none, if this one has GPU times]: from the repetitions of run1 to run5
  $PY -I -B $HERE/tables.py $1 $ROUNDS "$($SMI --query-gpu=name --format=csv,noheader)" $2 ${3:-}
}
heat_up() {   # heat_up <folder> <program=its rows, or nothing> ...: a cold GPU is faster (on the RTX 5050 the first rows by up to 3 %), so before the first start one program runs whose times are not used: the first one of these that ends well
  local x p v to=$1 d=$1/heat-up bad=0; shift
  for x in "$@"; do p=${x%%=*}; v=${x#*=}; there $p || continue; [ ! -e $d ] || d=$to/heat-up-${p#*/}
    run $p $d env E16_ROTATE=0 ${v:+E16_VARIANTS=$v} E16_PROFILE=0 $E100 ${FILE[$p]} && return $bad; bad=1
  done; say "  NOT COMPLETE: NO HEAT-UP: none of its programs ended well. The GPU can be cold at the first start"; return 1
}
five_starts() {   # five_starts [record of the whole calls, or none]: timed, and gputime with GT
  local r e=$E100 p=$P100 bad=$LACK; [ -n "$CHOICES" ] && cp $CHOICES $OUT/ || say "  no check yet: only the libraries' own choices are timed"; fi_ready || bad=1; sampler
  heat_up $OUT fkl=$ROWSFKL cudnn= cutlass77=cutlass77_fp8,cutlass77_bf16 || bad=1
  [ -z "${GT:-}" ] || { e=$E100GPU; p=$P100GPU; }
  for r in $(seq 0 $(( ROUNDS - 1 ))); do say "  start $(( r + 1 )) of $ROUNDS"; programs $OUT/run$(( r + 1 )) $r $(( r % 2 )) "E16_PROFILE=0 $e" "$p" || bad=1; start_right $OUT/run$(( r + 1 )) || bad=1; done
  kill $SAMPLER; tables $OUT $SRC ${1:-} || bad=1; tmem_said; return $bad
}
do_timed() { echo $B4_VERSION > $OUT/version.txt; need $PY && built_e16 && tmem_rows && five_starts; }
first_with_cupti() {   # first_with_cupti <folder> <name> <its rows, as E16_VARIANTS=..., or nothing> <program>: before the day nobody could run FKL's kernels on tensor memory with CUPTI. So first one point, before the first start with the GPU time
  [ "${TMEM_GPU_TIME:-1}" != 0 ] || { say "  NOT COMPLETE, as wanted with TMEM_GPU_TIME=0: no GPU times of $2 (FKL on tensor memory) in this step"; return 1; }
  go $1/first-$2/$2 120 env E16_DIMS=64 E16_SEQS=512 E16_CAUSAL=0 E16_ITERS=3 $3 $4 && start_right $1/first-$2 && return
  say "  NOT COMPLETE: no GPU times of $2 (FKL on tensor memory) in this step: its first run with CUPTI did not end well, or was not right. Send first-$2 to AMD"
  after_tmem; return 1   # before the other programs go on: does the GPU still work?
}
do_gputime() {   # the starts of the newest timed of this B4_VERSION again, with the GPU time. FKL's kernels on tensor memory meet CUPTI only when their whole calls are measured
  local GT="" ONCE=1 CHOICES="$CHOICES" t; t=$(whole_calls); need $PY && built_e16 && gpu_time && tmem_rows || return 1
  if [ -n "$t" ]; then say "  the whole calls: ${t#$REC/}"; CHOICES=$(ls $t/plan-choices.tsv 2> /dev/null)
  else TMEM=0; LACK=1; NOTMEM="without FKL's rows on tensor memory: the step timed comes first ($B4_VERSION version)"; say "  $NOTMEM"; fi
  [ $TMEM = 0 ] || first_with_cupti $OUT tmem E16_VARIANTS=$TROWS $B4BIN || { [ $ABORT = 0 ] || return 1; TMEM=0; LACK=1; NOTMEM="without FKL's rows on tensor memory: $([ "${TMEM_GPU_TIME:-1}" = 0 ] && echo TMEM_GPU_TIME=0 || echo see first-tmem)"; }
  five_starts ${t:-none}
}
do_ncu() {   # application-only, here and in do_printed: every program launches its kernels itself, and ncu can hang when it follows child processes (5 of 14 calls, against 0 of 22)
  need $PY && built_e16 && tmem_rows || return 1; local m="$CUDA/bin/ncu --section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --target-processes application-only --export %D" n="--nvtx --nvtx-include regex:E16.*/" bad=$LACK ONCE=1; fi_ready || bad=1
  run cudnn $OUT/cudnn env E16_PROFILE=1 ${m//%D/$OUT/cudnn/cudnn} $n ${FILE[cudnn]} || bad=1
  run fkl $OUT/fkl env E16_PROFILE=1 E16_VARIANTS=$ROWSFKL ${m//%D/$OUT/fkl/fkl} --kernel-name-base demangled --kernel-name "regex:launchDPP_Kernel" ${FILE[fkl]} || bad=1
  [ $TMEM = 0 ] || tmem $OUT/tmem 0 $TROWS "E16_PROFILE=1" "${m//%D/$OUT/tmem/tmem} --kernel-name-base demangled --kernel-name regex:launchDPP_Kernel" || bad=1
  run cutlass77 $OUT/cutlass77 env E16_PROFILE=1 E16_VARIANTS=$ROWS77 ${m//%D/$OUT/cutlass77/cutlass77} --kernel-name-base demangled --kernel-name "regex:cutlass::device_kernel" ${FILE[cutlass77]} || bad=1
  fi_go $OUT/flashinfer ${m//%D/$OUT/flashinfer/flashinfer} $n $FICMD --rows $FIROWS $FIFILES --profile || bad=1
  run python $OUT/python ${m//%D/$OUT/python/python} $n $(native) $(chosen) --profile || bad=1; tmem_said; return $bad
}
B4_VERSION=${B4_VERSION:-final}
case $B4_VERSION in   # see b4-day-tuning.md: the sha256 of kernels.tsv (final: the machine code that AMD examined; fallback: of our own builds before the day), the lines of the two tests, the rows of the step b4: <main rows>|<other rows>
  final) SRC4=$W/fkl-benchmarks-b4; B4_KERNELS=0b806ce9a80d04e1cb0bc9e1752624a804c7322948f6ffcdf1644f341107da25; B4_LINES="54 lines of the GPU, then 22 of the CPU; 222 lines"; B4_COUNT="76 222"
         B4_FIRST='fkl_tmem_fp8,fkl_tmem_bf16,fkl_tmem_fp8_scalar,fkl_tmem_bf16_scalar|fkl_tmem_fp8_kv64,fkl_tmem_bf16_kv64,fkl_tmem_bf16_kv128,fkl_tmem_fp8_pack4,fkl_tmem_fp8_kv64_pack4';;
  fallback) SRC4=$W/fkl-benchmarks-b4-fallback; B4_KERNELS=3f052eb94595a3b1995ac1e06e149bd477d919e7ce7aa643678ca1854ba447de; B4_LINES="53 lines of the GPU, then 22 of the CPU; 92 lines"; B4_COUNT="75 92"; B4_FIRST=fkl_tmem_fp8,fkl_tmem_bf16,fkl_tmem_fp8_kv64,fkl_tmem_bf16_kv64;;
  *) echo "B4_VERSION is final or fallback, not $B4_VERSION"; exit 1;;
esac
T4=$SRC4/build/b300-tmem; AFFINE_KERNELS=5244569b3471e74ab78a5bb68ca029ce223dad173e1eaa2c3bce80bb573cfef5; B4TESTS=$SRC4/build/fkl-tests-103a/bin/Release
[ -z "$R" ] || rehearsal_paths; B4BIN=$T4/bin/e16_tmem_cu; AFFBIN=$T4/bin/e16_tmem_affine_cu
built_b4() { built b4test $T4 $T4; }
FORM='fkl_tmem_(fp8(_scalar)?(_sum|_kv64)?(_pack4)?|fp8_(kv128|s64|s32)|bf16(_scalar)?(_kv64|_kv128)?|bf16_(s64|s32))'; FORM="^($FORM(,$FORM)*([|]$FORM(,$FORM)*)?|none)\$"   # the 23 rows of e16_tmem.cu
[[ ${B4_ROWS:-none} =~ $FORM ]] || { echo "B4_ROWS=$B4_ROWS: the form is row,row or \"row,row|row,row\", with these quotation marks, or none. The rows are those of b4-day-tuning.md, sections 2 and 4"; exit 1; }
TROWS=""; TMEM=0; NOTMEM=""; LACK=0
tmem() {   # tmem <folder> <rotate> <row,row,...> <environment> <a profiler with its options, or nothing>: e16_tmem. Its time limit is about four times what it needs. After a stop it does not start again in this step
  go $1 $(( 180 + 120 * $(echo $3 | tr , '\n' | grep -c .) )) env E16_ROTATE=$2 E16_VARIANTS=$3 $4 $5 $B4BIN && return
  [ ! -e $1/stopped.txt ] || { TMEM=0; NOTMEM="e16_tmem $(cat $1/stopped.txt) in ${1#$OUT/}$([ -n "${GT:-}" ] || echo ", perhaps a kernel that never ends"). It does not start again in this step"; }; return 1
}
b4_ran() { local f; for f in $(ls -t $REC/b4/rows-$B4_VERSION $REC/b4-*/rows-$B4_VERSION 2> /dev/null); do grep -qxF $1 $f && { echo ${f%/*}; return; }; done; return 1; }   # the newest run of the step b4 with this row
b4_passed() { local d; d=$(b4_ran $1) && grep -qxF $1 $d/passed-$B4_VERSION; }
tmem_rows() {   # before timed, gputime and ncu: TROWS = the rows of FKL that passed the step b4 (its newest run with that row). LACK=1 if one is missing. The step does not start if FP8 or bf16 has none
  local x want have="" lack=""; TROWS=""; TMEM=0; NOTMEM=""; LACK=0
  [ "${B4_ROWS:-}" != none ] || { say "  B4_ROWS=none: without FKL's rows on tensor memory"; return 0; }
  need $B4BIN && built_b4 || { say "  NOT STARTED: FKL's program for tensor memory is not there (step b4test). B4_ROWS=none runs the libraries alone"; return 1; }
  want=${B4_ROWS:-$B4_FIRST,$(cat $(ls -t $REC/b4/added-$B4_VERSION $REC/b4-*/added-$B4_VERSION 2> /dev/null | head -1) /dev/null | paste -sd,)}
  for x in ${want//[,|]/ }; do
    if b4_passed $x; then have="$have $x"; else lack="$lack $x"; fi
  done
  for x in fp8 bf16; do
    [[ $want != *fkl_tmem_$x* ]] || [[ $have == *fkl_tmem_$x* ]] || { say "  NOT STARTED: no $x row of FKL on tensor memory ($B4_VERSION version) has passed the step b4. B4_ROWS=none runs the libraries alone"; return 1; }
  done
  TROWS=$(echo $have | tr ' ' ,); TMEM=1; say "  FKL on tensor memory: $B4_VERSION version, rows $TROWS"
  [ -z "$lack" ] || { LACK=1; NOTMEM="these rows of FKL have not passed the step b4 and are not in this step:$lack"; say "  $NOTMEM"; }
}
affine_rows() {   # before printed: AFFINE = the calls of e16_tmem_affine_cu that run there. They follow the bf16 rows of the step b4, so that nobody has to decide on the day
  local plain=0 one=0; AFFINE=""
  [ "${B4_ROWS:-}" != none ] || { say "  B4_ROWS=none: without FKL's affine rows on tensor memory"; return 0; }
  [ $B4_VERSION = final ] || { say "  the fallback version has no affine rows on tensor memory"; return 0; }
  [ "$(cat $T4/affine-right 2> /dev/null)" = "$CXXID" ] || { say "  NOT COMPLETE: without FKL's affine rows on tensor memory: their program is not there, or not right (step b4test)"; return 1; }
  b4_passed fkl_tmem_bf16 && plain=1 && AFFINE=tmem_affine
  # the rows with one value at a time: if only that form is there, or if b4 also ran its variants, because it was not clear which form is faster
  b4_passed fkl_tmem_bf16_scalar && { [ $plain = 0 ] || b4_ran fkl_tmem_bf16_scalar_kv64 > /dev/null; } && one=1 && AFFINE="$AFFINE tmem_affine_scalar"
  [ $plain$one != 00 ] || { say "  NOT COMPLETE: without FKL's affine rows on tensor memory: no bf16 row has passed the step b4. B4_ROWS=none leaves them out"; return 1; }
}
tmem_said() { [ -z "$NOTMEM" ] || say "  NOT COMPLETE: $NOTMEM"; }
b4_build() {   # b4_build <clone> <record folder>: as b4-day-tuning.md, section 0: the benchmark with its code record, then the two tests
  rm -rf $1/build/b300-tmem $1/build/fkl-tests-103a   # --fresh alone keeps objects of an earlier version of the same compiler
  ( cd $1 && export FKLB_CUDA_HOME=$CUDA CUDA_VISIBLE_DEVICES=$GPU PATH=$CUDA/bin:$PATH && $CMAKE --fresh --preset b300-tmem "${CXX_OPT[@]}" && $CMAKE --build --preset b300-tmem --target e16_tmem_cu -j $JOBS -- VERBOSE=1 ) > $2/build-tmem.log 2>&1 \
    && $PY -I -B $1/scripts/cuda_code_record.py record $1/build/b300-tmem/bin/e16_tmem_cu $2/code $2/build-tmem.log > $2/code-record.log 2>&1 \
    && ( cd $1 && $CMAKE --fresh -S external/fkl -B build/fkl-tests-103a -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=103a -DCMAKE_CUDA_FLAGS=-DFKL_TEST_TCGEN05 -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc -DENABLE_CPU=OFF -DENABLE_HIP=OFF "${CXX_OPT[@]}" \
      && $CMAKE --build build/fkl-tests-103a -j $JOBS --target utest_flash_attention_tmem_instructions_cu utest_flash_attention_tmem_gpu_cu ) > $2/build-tests.log 2>&1 \
    && echo "$CXXID" > $1/build/b300-tmem/made-by-b4test
}
affine_build() {   # affine_build <record folder>: the program with the affine step, in the build folder of e16_tmem_cu and after it. Whatever is wrong here, only the affine rows of printed go out
  local got b=$SRC4/build/b300-tmem; local p=$b/bin/e16_tmem_affine_cu; rm -f $b/affine-right
  ( cd $SRC4 && export FKLB_CUDA_HOME=$CUDA CUDA_VISIBLE_DEVICES=$GPU PATH=$CUDA/bin:$PATH && $CMAKE --build --preset b300-tmem --target e16_tmem_affine_cu -j $JOBS -- VERBOSE=1 ) > $1/build-affine.log 2>&1 \
    && $PY -I -B $SRC4/scripts/cuda_code_record.py record $p $1/code-affine $1/build-affine.log > $1/code-record-affine.log 2>&1 || { say "  NO AFFINE ROWS: e16_tmem_affine_cu was not built (build/build-affine.log)"; return 1; }
  got=$(sha256sum < $1/code-affine/kernels.tsv | cut -c1-64)
  [ "$got" = $AFFINE_KERNELS ] || { say "  NO AFFINE ROWS: e16_tmem_affine_cu has OTHER MACHINE CODE ($got): send build/code-affine/kernels.tsv to AMD"; return 1; }
  $PY -I -B $HERE/precision.py $CUDA/bin/cuobjdump $p bf16=UTCHMMA || { say "  NO AFFINE ROWS: the machine code of e16_tmem_affine_cu does not fit the names of its rows"; return 1; }
  say "  e16_tmem_affine_cu: the kernels have the known machine code ($(grep -vc '^#' $1/code-affine/kernels.tsv) kernels)"; echo "$CXXID" > $b/affine-right
}
do_b4test() {   # early in the day: AMD needs the output of the tests at once
  need $CMAKE $PY $SRC4 && compiler_ok && built_e16 || return 1; local got bad=0 t n c lines=""; mkdir -p $OUT/build; cp $HERE/b4-day-tuning.md $OUT/; echo $B4_VERSION > $OUT/version.txt; say "  B4, $B4_VERSION version: $(git -C $SRC4 rev-parse HEAD), FKL $(git -C $SRC4/external/fkl rev-parse HEAD)"
  b4_build $SRC4 $OUT/build || { say "  THE BUILD FAILED: see build/*.log"; return 1; }; [ -n "$R" ] || built_b4 || return 1
  got=$(sha256sum < $OUT/build/code/kernels.tsv | cut -c1-64)
  if [ "$got" = $B4_KERNELS ]; then say "  the kernels have the machine code that is known from before the day ($(grep -vc '^#' $OUT/build/code/kernels.tsv) kernels)"; else say "  OTHER MACHINE CODE ($got): send build/code/kernels.tsv to AMD"; bad=1; fi
  precision $SRC4/build/b300-tmem/bin/e16_tmem_cu fp8=UTCQMMA bf16=UTCHMMA || return 1; [ -z "$R" ] || rehearsal_build $OUT/build || return 1
  local measured=$GPU others; others=$(nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader | awk -F', *' -v g=$GPU '$1 != g { printf "%sGPU %s (%s, %s in use)", (n++ ? "; " : ""), $1, $2, $3 }')
  local GPU=${B4_GPU:-$measured}; local SMI="nvidia-smi -i $GPU"   # what go() and gpu_state() use while this step runs
  [ -n "$others" ] && say "  other GPUs of this machine: $others. If one of them is ours, B4_GPU=<number> runs the tests there"
  say "  B4's TESTS START on GPU $GPU, $([ $GPU = $measured ] && echo 'the measured one' || echo "not on the measured GPU $measured"). Expected: $B4_LINES"
  # timeout ends the whole process group: the instruction test runs its kernels in a child process
  for t in instructions gpu; do go $OUT/test-$t $([ $t = gpu ] && echo 300 || echo 900) $B4TESTS/utest_flash_attention_tmem_${t}_cu || { bad=1; lines=failed; }
    n=${B4_COUNT% *}; [ $t = instructions ] || n=${B4_COUNT#* }; c=$(grep -cE '^ok |Success!!' $OUT/test-$t/stdout.txt); say "  $t: $c of $n lines passed, $(grep -c '^FAIL' $OUT/test-$t/stdout.txt) failed"
    grep '^FAIL' $OUT/test-$t/stdout.txt | cut -c1-500   # the lines of the GPU have their number: ok 34, FAIL 35
    [ $c = $n ] || { bad=1; lines=failed; }   # a test that did not run all its checks has the exit code 0
  done
  [ -z "$R" ] || { bad=1; rehearsal_tests; }
  say "  B4's TESTS END: $([ $bad = 0 ] && echo 'everything passed' || echo 'NOT everything passed')"
  say "  SEND BOTH OUTPUTS TO AMD NOW, whatever they say: $OUT/test-instructions/stdout.txt and $OUT/test-gpu/stdout.txt"
  if [ $bad = 0 ]; then : > $OUT/passed-$B4_VERSION; elif [ -z "$R$lines" ]; then say "  all lines passed, but the machine code is another one: b4 waits for AMD's word (b4-day-tuning.md, section 1, the last paragraph)"
  else say "  a line failed or is missing: the table in b4-day-tuning.md, section 1, helps to tell the cases apart. Not decided here: B4_GO=1 (go on), or B4_VERSION=fallback for b4test and b4"; fi
  [ $B4_VERSION = fallback ] || affine_build $OUT/build || return 1   # after the tests, because AMD waits for their output
  return $bad
}
after_tmem() {   # after b4test, b4, FKL's affine rows in printed and a bad first run with CUPTI: the measured GPU after FKL's kernels on tensor memory: the smoke programs again. Example 77 allocates tensor memory itself, so it notices what a stopped test left behind
  local d=$OUT/smoke-again n="" rc SOFT=1 ONCE=1 GT="" GONE="$GONE"; while [ -e $d$n ]; do n=-$(( ${n#-} + 1 )); done; d=$d$n; smoke $d
  # a program that failed in the newest step smoke already says nothing about the GPU: only what is new stops the script. Without a step smoke every failure does
  $PY -I -B $HERE/outputs.py --since "$(ls -td $REC/smoke $REC/smoke-* 2> /dev/null | head -1)" $d 2> $d/new.txt; rc=$?
  case $rc in
    0) say "  THE CHECK AFTER FKL's KERNELS: GPU $GPU still works, with a program that allocates tensor memory (example 77) and with programs that do not"; return 0;;
    3) say "  THE CHECK AFTER FKL's KERNELS: GPU $GPU still works, but NO program that allocates tensor memory was in the check (example 77 did not run, or was not right in the step smoke either)"; return 0;;
  esac
  say "STOP: after FKL's kernels on tensor memory on GPU $GPU: $(tail -1 $d/new.txt) (${d#$OUT/}: summary.txt and the folder of each program). Nothing more is timed, and smoke is not repeated now. Send this line to the coordinator. README, 'If the script stops', says what comes next"; ABORT=1; return 1
}
do_b4() {   # b4-day-tuning.md, section 2. No time of this step is printed. It says which rows of FKL are right, and only these run in timed, gputime and ncu
  [ "${B4_ROWS:-}" != none ] || { say "  B4_ROWS=none: nothing to run"; return 0; }
  need $B4BIN && built_b4 || return 1; ls $REC/b4test*/passed-$B4_VERSION > /dev/null 2>&1 || [ "${B4_GO:-0}" = 1 ] || { say "  the tests of the $B4_VERSION version have not passed: ask AMD, then ${R:+REHEARSAL=1 }$([ $B4_VERSION = final ] || echo "B4_VERSION=$B4_VERSION ")B4_GO=1 bash run.sh $W b4"; return 1; }
  local r x bad=0 stops=0 rows=${B4_ROWS:-$B4_FIRST} main other=""; TMEM=1; main=${rows%%|*}; [[ $rows != *"|"* ]] || other=${rows#*|}; other=${other//,/ }
  cp $HERE/b4-day-tuning.md $OUT/; echo $B4_VERSION > $OUT/version.txt; say "  B4, $B4_VERSION version, the main rows $main, in three rounds"; sampler
  for r in 0 1 2; do tmem $OUT/round$r $r $main "" "" || { say "  the main rows run again, each one alone, and only these runs count"; other="${main//,/ } $other"; bad=1; break; }; done   # nobody knows which row it was. The step ends NOT COMPLETE, also if all of them are right alone
  main=${main//,/ }; [ $TMEM = 1 ] || stops=1
  if [ -z "${B4_ROWS:-}$R" ] && [ $B4_VERSION = final ]; then
    $PY -I -B $HERE/outputs.py --scalar $OUT 2> $OUT/added.txt > $OUT/added-$B4_VERSION; cat $OUT/added.txt; other="$other $(paste -sd' ' $OUT/added-$B4_VERSION)"
  fi
  [ -z "${other// /}" ] || say "  each one alone, one round:" $other
  for x in $other; do   # a kernel that never ends can block the GPU for the runs after it too: after three stopped runs there is no further one, and the smoke programs say how the GPU is
    [ $stops -lt 3 ] || { say "  three runs were stopped by their time limit: the other rows do not run"; break; }
    TMEM=1; tmem $OUT/alone-$x 0 $x "" ""; [ $TMEM = 1 ] || stops=$(( stops + 1 ))
  done
  kill $SAMPLER; outputs $OUT; echo $main $other | tr ' ' '\n' | awk '!n[$1]++' > $OUT/rows-$B4_VERSION
  $PY -I -B $HERE/outputs.py --passed $OUT $(cat $OUT/rows-$B4_VERSION) > $OUT/passed-$B4_VERSION 2> $OUT/not-passed.txt; cat $OUT/not-passed.txt
  say "  $(grep -c . $OUT/passed-$B4_VERSION) of $(grep -c . $OUT/rows-$B4_VERSION) rows passed. How to go on: b4-day-tuning.md (B4_ROWS=\"...\" bash run.sh $W b4 runs other rows)"
  cmp -s $OUT/rows-$B4_VERSION $OUT/passed-$B4_VERSION && return $bad
}
affine() {   # affine <tmem_affine or tmem_affine_scalar> <folder> <command ...>: a run of e16_tmem_affine_cu in printed. After a stop by its time limit it does not start again
  local p=$1 d=$2; [[ " $GONE " != *" $p "* ]] || return 1; shift 2; AFFRAN=1; go $d 900 "$@" && return
  [ ! -e $d/stopped.txt ] || { GONE="$GONE $p"; say "  NOT COMPLETE: $p $(cat $d/stopped.txt) in ${d#$OUT/}$([ -n "${GT:-}" ] || echo ", perhaps a kernel that never ends"). It does not start again in this step"; }; return 1
}
printed_run() { case $1 in tmem_affine*) affine "$@";; flashinfer) fi_go "${@:2}";; fkl|cudnn) run printed/$1 "${@:2}";; *) run "$@";; esac; }   # printed_run <program> <folder> <command ...>: a start in printed, whose fkl and cudnn are other programs than in timed
affine_heat_up() {   # affine_heat_up <tmem_affine or tmem_affine_scalar>: the first run of these rows on this GPU is also their check. A wrong row goes out; without a complete run all of them
  local p=$1 d=$OUT/heat-up-$1 right
  if affine $p $d env E16_ROTATE=0 $E100 ${ONLY[$p]:-} $AFFBIN; then
    right=$($PY -I -B $HERE/outputs.py --right $d 2> $d/wrong.txt | paste -sd,); [ -s $d/wrong.txt ] || return 0
    cat $d/wrong.txt; ONLY[$p]=E16_VARIANTS=$right; [ -n "$right" ] && say "  NOT COMPLETE: $p goes on with the right rows only: $right" && return 1
  fi
  GONE="$GONE $p"; say "  NOT COMPLETE: $p goes out: no right rows in its heat-up. Send heat-up-$p to AMD"
  after_tmem   # before the other programs go on: does the GPU still work?
  return 1
}
printed_starts() {   # printed_starts <folder>: five starts of all programs of printed, in turn
  local r p order e=$E100 o=$P100 bad=0; [ -z "$GT" ] || { e=$E100GPU; o=$P100GPU; }
  for r in $(seq 0 $(( ROUNDS - 1 ))); do
    say "  start $(( r + 1 )) of $ROUNDS${GT:+ with the GPU time}"; order=$all; [ $(( r % 2 )) = 1 ] && order=$back
    for p in $order; do printed_run $p $1/run$(( r + 1 ))/$p env E16_ROTATE=$r $e ${ONLY[$p]:-} ${CMD[$p]} $([[ $p = rows4 || $p = flashinfer ]] && echo --rotate $r $o) || bad=1; done; start_right $1/run$(( r + 1 )) || bad=1
  done; return $bad
}
do_printed() {   # the programs of E16's record, for sm_103, and FKL's rows with the affine step on tensor memory
  need $PY $I16/e16_input_d64_s512_bh$(( TOKENS / 512 )).bin $I8/e16_fp8_d64_s512_bh$(( TOKENS / 512 )).bin && built_e16 || return 1; local bad=0 r p m n t base gone GT="" ONCE=0
  if compiler_ok && make -C $BLDP -j$JOBS e16_cudnn_cu VERBOSE=1 > $OUT/build-e16_cudnn_cu.log 2>&1; then say "  built e16_cudnn_cu, sha256 $(sha256sum < $BLDP/bin/e16_cudnn_cu | cut -c1-16)"
  else say "  NOT BUILT: e16_cudnn_cu (build-e16_cudnn_cu.log). The step goes on without it"; rm -f $BLDP/bin/e16_cudnn_cu; bad=1; fi
  # K and V stored in e4m3 are converted to bf16 in the kernel: every product of this program is in bf16
  ! there printed/fkl || precision $BLDP/bin/e16_attention_cu dequantised=HMMA.16816.F32.BF16 bf16=HMMA.16816.F32.BF16 || return 1
  base="$PY -B $SRC/pytorch-attention/e16_baselines.py --tokens $TOKENS --input-dir $I16"
  if there rows4; then by_gpu_time || bad=1; gone=$GONE   # after a stop in a pass there is no further one, but the program starts again after them, as after the step check
    for r in 0 1 2; do LIMIT=$CHECKLIMIT ONCE=1 run rows4 $OUT/check-$r $base --out e16_check.csv --backends flash_attn4,cudnn_python,cudnn_fp8kv_python,cudnn_fp8kv_bi_python --plans all --iters 7 --warmup-ms 100 --rotate $r || bad=1; done
    GONE=$gone; choose e16_check.csv $OUT/check-? || bad=1; GT=""
  fi
  declare -A CMD=([fkl]="$BLDP/bin/e16_attention_cu" [cudnn]="$BLDP/bin/e16_cudnn_cu" [cutlass77]="$BLD/bin/e16_cutlass77_cu"
    [rows4]="$base --out e16_rows4.csv --backends flash_attn4,cudnn_python,epilogue_flashattn4,fp8dequant_flashattn4,fp8dequant_compiled_flashattn4,cudnn_fp8kv_python,cudnn_fp8kv_bi_python$([ -e $OUT/plan-choices.tsv ] && echo " --plan-choices $OUT/plan-choices.tsv")")
  local all="" back x=fkl_tmem_bf16_scalar v77=cutlass77_bf16,cutlass77_bf16_persistent,cutlass77_epilogue,cutlass77_epilogue_persistent,cutlass77_fp8dequant,cutlass77_fp8dequant_persistent
  for p in printed/cudnn cutlass77 rows4; do there $p && all="$all ${p#printed/}"; done
  # fkl: the rows of the official run. The program also has simt_raw, with 3 repetitions. tmem_affine: its own choice, four rows for each D
  local -A ONLY=([fkl]=E16_VARIANTS=mma_raw,mma_int8kv,mma_fp8kv,mma_epilogue [cutlass77]=E16_VARIANTS=$v77
    [tmem_affine_scalar]=E16_VARIANTS=${x}_epilogue_fused,${x}_epilogue_separate,${x}_kv64_epilogue_fused,${x}_kv64_epilogue_separate,${x}_kv128_epilogue_fused,${x}_kv128_epilogue_separate)
  FI=0; [ -z "$FIEPI" ] || fi_ready || bad=1; [ $FI = 0 ] || { all="$all flashinfer"; CMD[flashinfer]="$FICMD --rows $FIEPI $FIFILES"; }
  affine_rows || bad=1; CMD[tmem_affine]=$AFFBIN; CMD[tmem_affine_scalar]=$AFFBIN; all="$(there printed/fkl && echo fkl) $AFFINE $all"; back=$(echo $all | tr ' ' '\n' | tac | paste -sd' ')
  sampler; for p in $AFFINE; do affine_heat_up $p || bad=1; [ $ABORT = 0 ] || { kill $SAMPLER; return 1; }; done
  heat_up $OUT printed/fkl=${ONLY[fkl]#*=} printed/cudnn= cutlass77=cutlass77_bf16 || bad=1
  printed_starts $OUT || bad=1; tables $OUT $SRC || bad=1; ONCE=1; t=$(whole_calls)   # from here on a stop counts only in this step
  if gpu_time; then   # the same starts with the GPU time. For FKL's kernels on tensor memory see do_gputime
    [ -n "$t" ] || [ -z "$AFFINE" ] || { GONE="$GONE $AFFINE"; bad=1; say "  NOT COMPLETE: no GPU time of FKL's affine rows on tensor memory: the step timed comes first"; }
    for p in $AFFINE; do [[ " $GONE " = *" $p "* ]] || first_with_cupti $OUT/gputime $p "${ONLY[$p]:-}" $AFFBIN || { GONE="$GONE $p"; bad=1; [ $ABORT = 0 ] || { kill $SAMPLER; return 1; }; }; done
    heat_up $OUT/gputime printed/fkl=${ONLY[fkl]#*=} printed/cudnn= cutlass77=cutlass77_bf16 || bad=1   # the tables and the trial of the affine rows let the GPU cool down
    printed_starts $OUT/gputime || bad=1; tables $OUT/gputime $SRC $OUT || bad=1; GT=""
  else bad=1; fi
  kill $SAMPLER; m="$CUDA/bin/ncu --section LaunchStats --section Occupancy --metrics sass__inst_executed_per_opcode_with_modifier_all,smsp__inst_executed.sum --target-processes application-only"; n="--nvtx --nvtx-include regex:E16.*/"
  run printed/fkl $OUT/ncu/fkl env E16_PROFILE=1 $m --export $OUT/ncu/fkl/fkl --kernel-name-base demangled --kernel-name "regex:launchDPP_Kernel|affineBf16" ${CMD[fkl]} || bad=1
  for p in $AFFINE; do [[ " $GONE " != *" $p "* ]] || { bad=1; say "  NOT COMPLETE: no profile of $p: it is out of this step (see above)"; continue; }
    affine $p $OUT/ncu/$p env E16_PROFILE=1 ${ONLY[$p]:-} $m --export $OUT/ncu/$p/$p --kernel-name-base demangled --kernel-name "regex:launchDPP_Kernel|affineBf16" ${CMD[$p]} || bad=1; done
  run printed/cudnn $OUT/ncu/cudnn env E16_PROFILE=1 $m --export $OUT/ncu/cudnn/cudnn $n ${CMD[cudnn]} || bad=1
  run cutlass77 $OUT/ncu/cutlass77 env E16_PROFILE=1 E16_VARIANTS=$v77 $m --export $OUT/ncu/cutlass77/cutlass77 --kernel-name-base demangled --kernel-name "regex:cutlass::device_kernel|affineBf16x8|dequantKVe4m3x16" ${CMD[cutlass77]} || bad=1
  [ $FI = 0 ] || fi_go $OUT/ncu/flashinfer $m --export $OUT/ncu/flashinfer/flashinfer $n ${CMD[flashinfer]} --profile || bad=1
  run rows4 $OUT/ncu/rows4 $m --export $OUT/ncu/rows4/rows4 $n ${CMD[rows4]} --profile || bad=1; return $bad
}
do_pack() {   # two archives, which unpack into the same folder. Nothing is said while the first one is written: day.log is in it
  local h=records-${R:+REHEARSAL-} bad=0 n; n=$h$(date +%Y%m%d-%H%M%S); while [ -n "$(ls $W/$n* 2> /dev/null)" ]; do sleep 1; n=$h$(date +%Y%m%d-%H%M%S); done   # no archive is overwritten
  ( cd $W && find records -path records/$(basename $OUT) -prune -o -printf '%y %s %p\n' ) | sort -k3 > $OUT/all.txt
  awk '$1 == "f" && $2 > 100000000' $OUT/all.txt | cut -d' ' -f3- > $OUT/large.txt; awk '!($1 == "f" && $2 > 100000000)' $OUT/all.txt | cut -d' ' -f3- > $OUT/small.txt
  if [ -s $OUT/large.txt ]; then echo "# Files above 100 MB, in the second archive $n-large.tar.gz: SHA-256, path"; ( cd $W && xargs -d '\n' sha256sum < $OUT/large.txt ) || bad=1
  else echo "# There is no file above 100 MB and no second archive"; fi > $OUT/large-files.txt
  if archive $n.tar.gz $OUT/small.txt -C $OUT large-files.txt; then say "  TAKE THIS ONE HOME FIRST, with its .sha256: everything except the files above 100 MB ($(wc -l < $OUT/large.txt)), which large-files.txt in it names"; else bad=1; fi
  if [ -s $OUT/large.txt ]; then archive $n-large.tar.gz $OUT/large.txt && say "  then this one, with its .sha256: the files above 100 MB" || bad=1; fi
  say "  Not for publishing as they are: profiler reports hold the machine's name"; return $bad
}
archive() {   # archive <name> <file with the paths> <more for tar ...>
  local f=$1 l=$2 rc; shift 2; tar -czf $W/$f -C $W --no-recursion --verbatim-files-from -T $l "$@" 2> $OUT/$f.log; rc=$?
  [ $rc -lt 2 ] || { rm -f $W/$f; say "  $f: NOT WRITTEN: $(head -1 $OUT/$f.log)"; return 1; }
  ( cd $W && sha256sum $f | tee $f.sha256 ); say "  $f: $(du -m $W/$f | cut -f1) MB, $(wc -l < $l) entries"
  [ $rc = 0 ] || { say "  $f: a file changed while it was read ($(head -1 $OUT/$f.log)). Run pack again when nothing else runs"; return 1; }
}
log() { say "$@" | tee -a $REC/day.log; }
. $HERE/pipelines.sh   # the steps pipebuild and pipelines
. $HERE/clusters.sh    # the step clusters
main() {
local RESULT=() failed=0 r; trap 'kill ${CHILD:-} ${SAMPLER:-} 2> /dev/null; echo; log "stopped"; exit 1' INT TERM HUP
for s in $STEPS; do
  quiet $s   # pipelines.sh: a timed step and pipebuild wait for each other
  k=""; while [ -e $REC/$s$k ]; do k=-$(( ${k#-} + 1 )); done; OUT=$REC/$s$k; mkdir -p $OUT; t=$(date +%s); log "== $s (records/$s$k)"
  { gpu_state; echo "cores $CORES, tokens $TOKENS, arch $ARCH"; } > $OUT/start.txt 2>&1
  ABORT=0; AFFRAN=0; GONE=""; OUTOF=0; do_$s > >(tee -a $OUT/console.txt $REC/day.log) 2>&1; rc=$?; [ $OUTOF = 0 ] || rc=1; sleep 0.2
  [[ $s = b4test || $s = b4 || $s$AFFRAN = printed1 ]] && [ $ABORT = 0 ] && { after_tmem > >(tee -a $OUT/console.txt $REC/day.log) 2>&1 || rc=1; sleep 0.2; }
  flock -u 7 2> /dev/null; [ $rc = 0 ] || failed=1; [ -z "$R" ] || rehearsal_mark $OUT
  ( cd $OUT && find . -type f ! -name SHA256SUMS | sort | xargs -d '\n' sha256sum > SHA256SUMS ); r="$([ $rc = 0 ] && echo ok || echo "NOT COMPLETE"), $(( ($(date +%s) - t + 30) / 60 )) min"; RESULT+=("$(printf '%-9s %s' $s "$r")"); log "== $s: $r"; [ $ABORT = 0 ] || exit 1
done
echo; printf '%s\n' "${RESULT[@]}"; return $failed
}
main; exit $?
