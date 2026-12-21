#!/bin/bash
# E16-COMPOSE probe slot, RUN 4 (coordinator 2026-12-21, after run 3: every SDPA of runs 1-3 used the frontend's default AttentionImplementation_t::AUTO, which
# selected UNIFIED (frontend.log of run 3: "Auto-selected SDPA implementation UNIFIED" 120 times, COMPOSITE never); dev slot on GO, about 2 min of GPU):
# probe_cudnn929 (cuDNN 9.29.0) of scratch/e16-compose/probe/build4 (probe_cudnn.cu with run 4's graphs), PROBE_GRAPHS=composite: in every one of the 20
# configurations, the SDPA graphs with set_implementation(COMPOSITE):
#   (a) sdpa_composite                      plain SDPA, the reference (does COMPOSITE run on sm_89, and with which kernels per call)
#   (b) sdpa_affine_fused_bf16o_composite   SDPA, then o*a+b in one graph, O declared bf16
#   (c) sdpa_affine_fused_composite         the same with O at the fp32 intermediate type
#   (d) sdpa_fp8kv_fused_composite          e4m3 K and V x per-token scale, then the SDPA, in one graph
# Each graph: validate, build_operation_graph, create_execution_plans (heuristics A), check_support, build_plans; a failed step is recorded with cuDNN's message
# verbatim and the graph is built again with A and FALLBACK; a built graph is executed, checked against E16's fp32 reference of two heads, and captured into a
# CUDA graph for its kernels (names, grid, block per kernel node). Same process rules as runs 2-3. Not a record by itself: the record PR's probe/ folder takes the
# source, the build line and the outputs of runs 1-4. Stops at the first failed step (exit code other than 0, or the timeout); a refused graph is a result.
set -u
T=/home/oscar/tfkl-bench; P=$T/scratch/e16-compose/probe; B=$P/build4; S=$P/run4
GRAPHS=composite
NVSMI=/usr/bin/nvidia-smi; CORES=0-3,16-19; GENV="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"
say() { echo "# $(date -Iseconds) $*"; }
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window holds the lock: not starting"; exit 1; }
source $T/scratch/blocked_programs.sh; refuse_blocked_binaries $B/probe_cudnn929 || exit 1
[ -e $S ] && { echo "$S exists: not starting"; exit 1; }
( cd $B && grep probe_cudnn929 binaries.sha256 | sha256sum -c --quiet ) || { echo "the binaries are not the ones of build/binaries.sha256: not starting"; exit 1; }
sha256sum -c --quiet $B/cudnn-libraries.sha256 || { echo "a cuDNN or NVRTC library changed since the build: not starting"; exit 1; }
source $T/fkl-benchmarks/scripts/quiet_check.sh || exit 1
busy=$(busy_processes); [ -n "$busy" ] && { echo "busy: not starting"; echo "$busy" | cut -c1-200; exit 1; }
g=$($NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'); [ -n "$g" ] && { echo "GPU in use: $g: not starting"; exit 1; }
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok $(date +%H:%M:%S)"; exit 0; }
mkdir -p $S; exec > >(tee -a $S/console.txt 9>&-) 2>&1
say "probe slot (run 4, PROBE_GRAPHS=$GRAPHS, all 20 configurations) starts; binaries $(grep probe_cudnn929 $B/binaries.sha256 | cut -c1-16); load $(cut -d' ' -f1-3 /proc/loadavg); script sha256 $(sha256sum < $0 | cut -c1-64)"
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
proc cudnn929 $B/probe_cudnn929 600
say "probe slot ended; load $(cut -d' ' -f1-3 /proc/loadavg)"
