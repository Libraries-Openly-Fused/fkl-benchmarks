#!/bin/bash
# E16-COMPOSE probe, DIAGNOSTIC slot after run 4 (coordinator 2026-12-21; dev slot on GO, about 3 min of GPU). Run 4: with set_implementation(COMPOSITE),
# cuDNN 9.29 accepted the SDPA + affine graphs (b) and (c) (heuristics, check_support) and every plan failed in its runtime kernel compilation
# ("compilationResult != NVRTC_SUCCESS", CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED). Four cases, each its own process, PROBE_GRAPHS=composite
# ((a) sdpa_composite as the reference of the same process, (b), (c), (d)) at PROBE_ONLY = D=64 S=1024 non-causal and D=128 S=4096 causal:
#   D1  cuDNN 9.29 + its NVRTC 13.5 (as run 4), CUDNN_LOGLEVEL_DBG=3 (in case cuDNN logs NVRTC's program log at that level)
#   D2  cuDNN 9.29 + venv-torch's NVRTC 13.0: LD_LIBRARY_PATH = a folder holding ONLY symlinks to venv-torch's libnvrtc.so.13 and libnvrtc-builtins.so.13.0
#       (the probe's RUNPATH is searched after LD_LIBRARY_PATH; the folder keeps venv-torch's other CUDA libraries out)
#   D3  cuDNN 9.24 + its own NVRTC 13.0: build4/probe_cudnn924 (built by build.sh from build4's source together with probe_cudnn929)
#   D4  cuDNN 9.29 + NVRTC 13.5 with CUDA_HOME = the CUDA 13.4 toolkit and CPATH = its include folder (the missing-header hypothesis)
# Every process: env -i, the RTX 4090 only, fresh caches, cores 0-3,16-19, the frontend log, cuDNN's backend log, LD_DEBUG=files (which files the loader
# loads, including the ones cuDNN loads at run time), a timeout. After each process the script checks the NVRTC version the probe reports (nvrtcVersion
# and dladdr) against the case and stops when it is not the case's one. Development values only; the outputs go into the record PR's probe/ folder.
# Stops at the first failed step (exit code other than 0, a timeout, or a wrong NVRTC); a refused or failed graph is a result.
set -u
T=/home/oscar/tfkl-bench; P=$T/scratch/e16-compose/probe; B=$P/build4; S=$P/run-diag
TORCH=$T/venv-torch/lib/python3.12/site-packages/nvidia; JAX=$T/venv-xlib-jax/lib/python3.12/site-packages/nvidia
NV130=$P/nvrtc130; CUDA=$T/toolchains/cuda-13.4.3
NVSMI=/usr/bin/nvidia-smi; CORES=0-3,16-19; GENV="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"; ONLY=64:1024:0,128:4096:1
say() { echo "# $(date -Iseconds) $*"; }
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window holds the lock: not starting"; exit 1; }
source $T/scratch/blocked_programs.sh; refuse_blocked_binaries $B/probe_cudnn924 $B/probe_cudnn929 || exit 1
[ -e $S ] && { echo "$S exists: not starting"; exit 1; }
( cd $B && grep -v probe_cutlass binaries.sha256 | sha256sum -c --quiet ) || { echo "the binaries are not the ones of build4/binaries.sha256: not starting"; exit 1; }
sha256sum -c --quiet $B/cudnn-libraries.sha256 || { echo "a cuDNN or NVRTC library changed since the build: not starting"; exit 1; }
[ "$(readlink $NV130/libnvrtc.so.13)" = $TORCH/cu13/lib/libnvrtc.so.13 ] && [ "$(readlink $NV130/libnvrtc-builtins.so.13.0)" = $TORCH/cu13/lib/libnvrtc-builtins.so.13.0 ] \
  && [ "$(ls $NV130 | wc -l)" = 2 ] || { echo "$NV130 does not hold exactly the two NVRTC 13.0 symlinks: not starting"; exit 1; }
[ -f $CUDA/include/cuda_bf16.h ] || { echo "no $CUDA/include/cuda_bf16.h: not starting"; exit 1; }
source $T/fkl-benchmarks/scripts/quiet_check.sh || exit 1
busy=$(busy_processes); [ -n "$busy" ] && { echo "busy: not starting"; echo "$busy" | cut -c1-200; exit 1; }
g=$($NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'); [ -n "$g" ] && { echo "GPU in use: $g: not starting"; exit 1; }
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok $(date +%H:%M:%S)"; exit 0; }
mkdir -p $S; exec > >(tee -a $S/console.txt 9>&-) 2>&1
say "probe diagnostic slot (D1-D4, PROBE_GRAPHS=composite, PROBE_ONLY=$ONLY) starts; binaries $(grep -v probe_cutlass $B/binaries.sha256 | cut -c1-16 | tr '\n' ' '); load $(cut -d' ' -f1-3 /proc/loadavg); script sha256 $(sha256sum < $0 | cut -c1-64)"
$NVSMI -i 1 --query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate --format=csv > $S/gpu-at-start.csv
proc() {   # proc <name> <binary> <expected NVRTC major.minor> <timeout s> [extra environment ...]
  local name=$1 bin=$2 want=$3 limit=$4; shift 4
  local dir=$S/$name c=$S/caches/$name t0=$(date +%s)
  mkdir -p $dir $c/tmp $c/cuda $c/xdg
  say "$name starts (extra environment: ${*:-none})"
  ( cd $dir && exec setsid env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$c/tmp CUDA_CACHE_PATH=$c/cuda XDG_CACHE_HOME=$c/xdg $GENV \
      PROBE_CSV=$dir/$name.csv PROBE_GRAPHS=composite PROBE_ONLY=$ONLY CUDNN_FRONTEND_LOG_INFO=1 CUDNN_FRONTEND_LOG_FILE=$dir/frontend.log \
      CUDNN_LOGLEVEL_DBG=2 CUDNN_LOGDEST_DBG=$dir/cudnn-backend.log LD_DEBUG=files LD_DEBUG_OUTPUT=$dir/ld-debug "$@" \
      timeout $limit taskset -c $CORES $bin > stdout.txt 2> stderr.txt 9>&- )
  local rc=$?; echo $rc > $dir/exit_code.txt
  $NVSMI -i 1 --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > $dir/gpu-at-end.csv
  say "$name exit $rc after $(( $(date +%s) - t0 )) s; final line: $(tail -n 1 $dir/stdout.txt)"
  if [ $rc != 0 ]; then tail -n 5 $dir/stderr.txt; say "STOPPED after $name"; exit 1; fi
  local nv=$(grep -m1 "probe_cudnn: NVRTC" $dir/stdout.txt)
  say "$name: $nv"
  case "$nv" in *"NVRTC $want from"*) ;; *) say "STOPPED: $name did not load NVRTC $want"; exit 1;; esac
}
# CUDNN_LOGLEVEL_DBG given twice in D1: env takes the last assignment (3)
proc D1-cudnn929-nvrtc135-log3 $B/probe_cudnn929 13.5 180 CUDNN_LOGLEVEL_DBG=3
proc D2-cudnn929-nvrtc130 $B/probe_cudnn929 13.0 180 LD_LIBRARY_PATH=$NV130
proc D3-cudnn924-nvrtc130 $B/probe_cudnn924 13.0 180
proc D4-cudnn929-nvrtc135-cudainclude $B/probe_cudnn929 13.5 180 CUDA_HOME=$CUDA CPATH=$CUDA/include
say "probe diagnostic slot ended; load $(cut -d' ' -f1-3 /proc/loadavg)"
