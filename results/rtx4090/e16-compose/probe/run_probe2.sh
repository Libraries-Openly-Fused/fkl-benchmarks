#!/bin/bash
# E16-COMPOSE probe slot, RUN 2 (coordinator GO needed; about 1 min of GPU): the two cuDNN probe binaries of scratch/e16-compose/probe/build3 (BUILD_NAME=build3
# build.sh; probe_cudnn.cu with run 2's layouts, probe_common.h printing the full block x y z), probe_cudnn924 (cuDNN 9.24.0) then probe_cudnn929 (cuDNN 9.29.0), with PROBE_GRAPHS = the pointwise graphs in
# the layouts _cl and _tok and the info2 graphs (run 1 = run_probe.sh, 2026-12-21 15:44:01-15:44:16, results in run/). Each process: env -i, the RTX 4090
# only, fresh caches, cores 0-3,16-19, the frontend's log (CUDNN_FRONTEND_LOG_INFO=1) and cuDNN's own warning/error log (CUDNN_LOGLEVEL_DBG=2) to files, a
# timeout. Development values only: nothing goes to a record. Stops at the first failed step (a probe exit code other than 0, or a timeout); a graph that
# cuDNN refuses is a result, not a failure (the probe records it and goes on).
set -u
T=/home/oscar/tfkl-bench; P=$T/scratch/e16-compose/probe; B=$P/build3; S=$P/run2
GRAPHS=affine_cl,affine_tok,dequant_cl,dequant_tok,info2
NVSMI=/usr/bin/nvidia-smi; CORES=0-3,16-19; GENV="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"
say() { echo "# $(date -Iseconds) $*"; }
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window holds the lock: not starting"; exit 1; }
source $T/scratch/blocked_programs.sh; refuse_blocked_binaries $B/probe_cudnn924 $B/probe_cudnn929 || exit 1
[ -e $S ] && { echo "$S exists: not starting"; exit 1; }
( cd $B && grep -v probe_cutlass binaries.sha256 | sha256sum -c --quiet ) || { echo "the binaries are not the ones of build/binaries.sha256: not starting"; exit 1; }
sha256sum -c --quiet $B/cudnn-libraries.sha256 || { echo "a cuDNN or NVRTC library changed since the build: not starting"; exit 1; }
source $T/fkl-benchmarks/scripts/quiet_check.sh || exit 1
busy=$(busy_processes); [ -n "$busy" ] && { echo "busy: not starting"; echo "$busy" | cut -c1-200; exit 1; }
g=$($NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'); [ -n "$g" ] && { echo "GPU in use: $g: not starting"; exit 1; }
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok $(date +%H:%M:%S)"; exit 0; }
mkdir -p $S; exec > >(tee -a $S/console.txt 9>&-) 2>&1
say "probe slot (run 2, PROBE_GRAPHS=$GRAPHS) starts; binaries $(cut -c1-16 $B/binaries.sha256 | tr '\n' ' '); load $(cut -d' ' -f1-3 /proc/loadavg); script sha256 $(sha256sum < $0 | cut -c1-64)"
$NVSMI -i 1 --query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate --format=csv > $S/gpu-at-start.csv
proc() {   # proc <name> <binary> <timeout s>
  local name=$1 bin=$2 limit=$3 dir=$S/$1 c=$S/caches/$1 t0=$(date +%s)
  mkdir -p $dir $c/tmp $c/cuda $c/xdg
  say "$name starts"
  ( cd $dir && exec setsid env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$c/tmp CUDA_CACHE_PATH=$c/cuda XDG_CACHE_HOME=$c/xdg $GENV \
      PROBE_CSV=$dir/$name.csv PROBE_GRAPHS=$GRAPHS CUDNN_FRONTEND_LOG_INFO=1 CUDNN_FRONTEND_LOG_FILE=$dir/frontend.log CUDNN_LOGLEVEL_DBG=2 CUDNN_LOGDEST_DBG=$dir/cudnn-backend.log \
      timeout $limit taskset -c $CORES $bin > stdout.txt 2> stderr.txt 9>&- )
  local rc=$?; echo $rc > $dir/exit_code.txt
  $NVSMI -i 1 --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > $dir/gpu-at-end.csv
  say "$name exit $rc after $(( $(date +%s) - t0 )) s; final line: $(tail -n 1 $dir/stdout.txt)"
  if [ $rc != 0 ]; then tail -n 5 $dir/stderr.txt; say "STOPPED after $name"; exit 1; fi
}
proc cudnn924 $B/probe_cudnn924 120
proc cudnn929 $B/probe_cudnn929 120
say "probe slot ended; load $(cut -d' ' -f1-3 /proc/loadavg)"
