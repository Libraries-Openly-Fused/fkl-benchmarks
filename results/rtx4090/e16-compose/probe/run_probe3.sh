#!/bin/bash
# E16-COMPOSE probe slot, RUN 3 (coordinator 2026-12-21: the fused cuDNN graphs at ALL 20 configurations; dev slot on GO, about 1-2 min of GPU): probe_cudnn929
# (cuDNN 9.29.0, the version of record) of scratch/e16-compose/probe/build3, the binary of run 2 (built 15:50:58 from the current probe_cudnn.cu and
# probe_common.h; no rebuild), with PROBE_GRAPHS=info,info2 and PROBE_INFO = all 20 configurations:
#   info:  sdpa_affine_fused (SDPA then o*a+b in one graph, O at the fp32 intermediate type), sdpa_fp8kv_fused (e4m3 K and V x per-token scale -> SDPA in one
#          graph), dequant_kv_one_graph (K and V in one pointwise graph, BHSD form)
#   info2: sdpa_affine_fused_bf16o (the same fused epilogue with the SDPA output declared bf16), dequant_kv_one_graph_cl and _tok (the _tok form = e16_cudnn's)
# The SDPA of a fused graph is the BHSD form (BH, 1, S, D) that e16_cudnn uses for its SDPA graph; the fused pointwise operations take the SDPA's own tensors.
# Each graph: validate, build_operation_graph, create_execution_plans (heuristics A), check_support, build_plans; a failed step is recorded with cuDNN's message
# verbatim and the graph is built again with A and FALLBACK; a built graph is executed and checked. Same process rules as run 2 (env -i, the RTX 4090 only,
# fresh caches, cores 0-3,16-19, frontend and backend logs, a timeout). Not a record by itself: the probe source, its build line and these outputs go into
# the record PR's probe/ folder. Stops at the first failed step (exit code other than 0, or the timeout); a refused graph is a result.
set -u
T=/home/oscar/tfkl-bench; P=$T/scratch/e16-compose/probe; B=$P/build3; S=$P/run3
GRAPHS=info,info2
INFO=64:512:0,64:512:1,64:1024:0,64:1024:1,64:2048:0,64:2048:1,64:4096:0,64:4096:1,64:8192:0,64:8192:1,128:512:0,128:512:1,128:1024:0,128:1024:1,128:2048:0,128:2048:1,128:4096:0,128:4096:1,128:8192:0,128:8192:1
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
say "probe slot (run 3, PROBE_GRAPHS=$GRAPHS, PROBE_INFO=all 20) starts; binaries $(grep probe_cudnn929 $B/binaries.sha256 | cut -c1-16); load $(cut -d' ' -f1-3 /proc/loadavg); script sha256 $(sha256sum < $0 | cut -c1-64)"
$NVSMI -i 1 --query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate --format=csv > $S/gpu-at-start.csv
proc() {   # proc <name> <binary> <timeout s>
  local name=$1 bin=$2 limit=$3 dir=$S/$1 c=$S/caches/$1 t0=$(date +%s)
  mkdir -p $dir $c/tmp $c/cuda $c/xdg
  say "$name starts"
  ( cd $dir && exec setsid env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$c/tmp CUDA_CACHE_PATH=$c/cuda XDG_CACHE_HOME=$c/xdg $GENV \
      PROBE_CSV=$dir/$name.csv PROBE_GRAPHS=$GRAPHS PROBE_INFO=$INFO CUDNN_FRONTEND_LOG_INFO=1 CUDNN_FRONTEND_LOG_FILE=$dir/frontend.log CUDNN_LOGLEVEL_DBG=2 CUDNN_LOGDEST_DBG=$dir/cudnn-backend.log \
      timeout $limit taskset -c $CORES $bin > stdout.txt 2> stderr.txt 9>&- )
  local rc=$?; echo $rc > $dir/exit_code.txt
  $NVSMI -i 1 --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > $dir/gpu-at-end.csv
  say "$name exit $rc after $(( $(date +%s) - t0 )) s; final line: $(tail -n 1 $dir/stdout.txt)"
  if [ $rc != 0 ]; then tail -n 5 $dir/stderr.txt; say "STOPPED after $name"; exit 1; fi
}
proc cudnn929 $B/probe_cudnn929 300
say "probe slot ended; load $(cut -d' ' -f1-3 /proc/loadavg)"
