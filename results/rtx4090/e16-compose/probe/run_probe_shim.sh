#!/bin/bash
# E16-COMPOSE probe, NVRTC-SHIM slot (coordinator 2026-12-21, after D1-D4; S0/S1/S2 plan accepted, pre-approved: run when the guard passes, under the lock).
# Question: why every plan of the COMPOSITE SDPA + affine graphs (b) "sdpa_affine_fused_bf16o_composite" and (c) "sdpa_affine_fused_composite" fails in
# cuDNN 9.29's runtime kernel compilation ("compilationResult != NVRTC_SUCCESS", CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED), with no compiler message.
# cuDNN 9.29 carries its own NVRTC (libcudnn_graph.so.9: "release 13.5, V13.5.37, ... CL-39125733", marker cudnn_nvrtc_version_13_5_37) and has a
# runtime-linking path (CUDNN_NVRTC_RUNTIME_LINKING, dlopen of libnvrtc.so.<major>). The dynamic NVRTC of venv-xlib-jax is the same build (V13.5.37,
# CL-39125733). The forwarding shim (nvrtc-shim/: a libnvrtc.so.13 that forwards all 31 functions of the real 13.5.37 library and logs every compile's
# result, options, program name, program log and source/header SHA-256) sees cuDNN's compiles only if cuDNN calls the dynamic library.
#   S0  shim first in LD_LIBRARY_PATH, runtime linking NOT set        -> does cuDNN compile through the dynamic library at all? (expected: 0 compiles)
#   S1  real library, CUDNN_NVRTC_RUNTIME_LINKING=1, no shim          -> control for runtime linking: cuDNN must dlopen libnvrtc.so.13
#   S2  shim first in LD_LIBRARY_PATH + CUDNN_NVRTC_RUNTIME_LINKING=1 -> NVRTC's log for (b)/(c); transparency: (a) as in run 4, S2 rows = S1 rows
# The probe binary is build4/probe_cudnn929 (unchanged; PROBE_GRAPHS=composite runs (a) sdpa_composite, (b), (c) and (d) sdpa_fp8kv_fused_composite, which
# is refused before any compile), PROBE_ONLY = D=64 S=1024 non-causal and D=128 S=4096 causal. A graph that builds is executed once in the same process,
# checked against the reference and its kernels captured (the probe does this for every built graph).
# LD_LIBRARY_PATH: the probe finds cuDNN 9.29 and NVRTC through its RUNPATH (venv-xlib-jax cudnn/lib and cu13/lib), as in D1, which had no LD_LIBRARY_PATH;
# S0 and S2 put ONLY the shim folder in LD_LIBRARY_PATH, which the loader searches before a RUNPATH. LD_DEBUG=files shows which libnvrtc.so.13 is bound.
# Every process: env -i, the RTX 4090 only, fresh caches, cores 0-3,16-19, the frontend log, cuDNN's backend log (level 2), LD_DEBUG=files, a timeout.
# Stops at the first failed step: exit code other than 0 or a timeout; the probe's NVRTC line not naming the case's libnvrtc.so.13; no summary written;
# a fused graph (b, c or d) BUILT (the "stop and tell at once" case); in S1 or S2 no dlopen of libnvrtc.so.13 by cuDNN (CUDNN_NVRTC_RUNTIME_LINKING=1 did
# not switch it on: no other values are tried); in S0 or S2 no shim log (the shim's constructor did not run). A refused or failed graph is a result.
# Development values only; outputs (without the shim's sources/ folder: cuDNN's generated code stays in scratch) go into the record PR's probe/ folder.
set -u
T=/home/oscar/tfkl-bench; P=$T/scratch/e16-compose/probe; B=$P/build4; S=$P/run-shim
JAX=$T/venv-xlib-jax/lib/python3.12/site-packages/nvidia; REAL=$JAX/cu13/lib/libnvrtc.so.13; REAL_SHA=98a317ff5d2176dee5a04235c6663f8d553d5ed95b3104cbf7fb198cbf76a10d
SHIM=$P/nvrtc-shim/build/lib; SHIM_SHA=8ebb1d7fa5d7145eb8e1613458148865469d39ea769d55cabeaa09fd54d00fdf
RUNPATH_NVRTC=$JAX/cudnn/../cu13/lib/libnvrtc.so.13
NVSMI=/usr/bin/nvidia-smi; CORES=0-3,16-19; GENV="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"; ONLY=64:1024:0,128:4096:1
say() { echo "# $(date -Iseconds) $*"; }
exec 9> $T/scratch/gpu-window.lock
flock -n 9 || { echo "another GPU window holds the lock: not starting"; exit 1; }
source $T/scratch/blocked_programs.sh; refuse_blocked_binaries $B/probe_cudnn929 || exit 1
[ -e $S ] && { echo "$S exists: not starting"; exit 1; }
( cd $B && grep "/probe_cudnn929$" binaries.sha256 | sha256sum -c --quiet ) || { echo "probe_cudnn929 is not the one of build4/binaries.sha256: not starting"; exit 1; }
sha256sum -c --quiet $B/cudnn-libraries.sha256 || { echo "a cuDNN or NVRTC library changed since the build: not starting"; exit 1; }
[ "$(sha256sum < $REAL | cut -c1-64)" = $REAL_SHA ] || { echo "$REAL is not the 13.5.37 file the shim was built against: not starting"; exit 1; }
[ "$(sha256sum < $SHIM/libnvrtc.so.13 | cut -c1-64)" = $SHIM_SHA ] || { echo "the shim is not the tested v2 build: not starting"; exit 1; }
[ "$(ls -A $SHIM)" = libnvrtc.so.13 ] || { echo "$SHIM holds more than libnvrtc.so.13: not starting"; exit 1; }
[ -f $P/summarize_fused.py ] || { echo "no summarize_fused.py: not starting"; exit 1; }
source $T/fkl-benchmarks/scripts/quiet_check.sh || exit 1
busy=$(busy_processes); [ -n "$busy" ] && { echo "busy: not starting"; echo "$busy" | cut -c1-200; exit 1; }
g=$($NVSMI -i 1 --query-compute-apps=pid,process_name --format=csv,noheader | grep -v -E ', /usr/'); [ -n "$g" ] && { echo "GPU in use: $g: not starting"; exit 1; }
[ -n "${GUARD_ONLY:-}" ] && { echo "guard ok $(date +%H:%M:%S)"; exit 0; }
mkdir -p $S; exec > >(tee -a $S/console.txt 9>&-) 2>&1
say "probe NVRTC-shim slot (S0-S2, PROBE_GRAPHS=composite, PROBE_ONLY=$ONLY) starts; probe_cudnn929 $(grep '/probe_cudnn929$' $B/binaries.sha256 | cut -c1-16); shim $(echo $SHIM_SHA | cut -c1-16); load $(cut -d' ' -f1-3 /proc/loadavg); script sha256 $(sha256sum < $0 | cut -c1-64)"
$NVSMI -i 1 --query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate --format=csv > $S/gpu-at-start.csv
proc() {   # proc <name> <libnvrtc.so.13 the probe must report> <shim 0/1> <runtime linking 0/1> <timeout s> [extra environment ...]
  local name=$1 want=$2 shim=$3 rtl=$4 limit=$5; shift 5
  local dir=$S/$name c=$S/caches/$name t0=$(date +%s)
  mkdir -p $dir $c/tmp $c/cuda $c/xdg
  say "$name starts (extra environment: ${*:-none})"
  ( cd $dir && exec setsid env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$c/tmp CUDA_CACHE_PATH=$c/cuda XDG_CACHE_HOME=$c/xdg $GENV \
      PROBE_CSV=$dir/$name.csv PROBE_GRAPHS=composite PROBE_ONLY=$ONLY CUDNN_FRONTEND_LOG_INFO=1 CUDNN_FRONTEND_LOG_FILE=$dir/frontend.log \
      CUDNN_LOGLEVEL_DBG=2 CUDNN_LOGDEST_DBG=$dir/cudnn-backend.log LD_DEBUG=files LD_DEBUG_OUTPUT=$dir/ld-debug "$@" \
      timeout $limit taskset -c $CORES $B/probe_cudnn929 > stdout.txt 2> stderr.txt 9>&- )
  local rc=$?; echo $rc > $dir/exit_code.txt
  $NVSMI -i 1 --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > $dir/gpu-at-end.csv
  say "$name exit $rc after $(( $(date +%s) - t0 )) s; final line: $(tail -n 1 $dir/stdout.txt)"
  if [ $rc != 0 ]; then tail -n 5 $dir/stderr.txt; say "STOPPED after $name"; exit 1; fi
  local nv=$(grep -m1 "probe_cudnn: NVRTC" $dir/stdout.txt)
  say "$name: $nv"
  [ "$nv" = "probe_cudnn: NVRTC 13.5 from $want" ] || { say "STOPPED: $name did not bind $want as libnvrtc.so.13"; exit 1; }
  python3 -I $P/summarize_fused.py $dir/$name.csv $dir > /dev/null 2> $dir/summarize-stderr.txt; local sx=$?
  [ -s $dir/summary.txt ] || { say "STOPPED: summarize_fused.py wrote no summary for $name (exit $sx)"; exit 1; }
  say "$name: $(tail -n 1 $dir/summary.txt)"
  [ $sx = 2 ] && { grep "FUSED GRAPH BUILT" $dir/summary.txt; say "STOPPED: a fused graph BUILT in $name (executed, checked and its kernels captured in that process: see $name.csv)"; exit 1; }
  local opened_shim=$(cat $dir/ld-debug.* | grep -c "opening file=$SHIM/libnvrtc.so.13 ") opened_any=$(cat $dir/ld-debug.* | grep -c "opening file=.*libnvrtc\.so\.13 ")
  local builtins=$(cat $dir/ld-debug.* | grep -c "calling init: .*libnvrtc-builtins")
  say "$name: dlopen lines for libnvrtc.so.13: $opened_any (naming the shim: $opened_shim); libnvrtc-builtins initialised: $builtins"
  if [ $shim = 1 ]; then
    local log=$(ls $dir/shim/nvrtc-shim-*.log 2>/dev/null | head -1)
    [ -n "$log" ] || { say "STOPPED: no shim log in $name"; exit 1; }
    say "$name: shim log $(basename $log): $(grep -c '^=== nvrtcCompileProgram' $log) compiles logged, $(grep -c '^=== nvrtcDestroyProgram' $log) uncompiled programs; calls: $(grep -E '^#   ' $log | awk '$3 != 0 {printf "%s %s; ", $2, $3}')"
  fi
  if [ $rtl = 1 ]; then
    if [ $shim = 1 ]; then [ $opened_shim -ge 1 ] || { say "STOPPED: in $name cuDNN did not dlopen the shim as libnvrtc.so.13"; exit 1; }
    else [ $opened_any -ge 1 ] || { say "STOPPED: in $name cuDNN did not dlopen libnvrtc.so.13 (CUDNN_NVRTC_RUNTIME_LINKING=1 had no effect; no other value tried)"; exit 1; }; fi
  fi
}
proc S0-shim-builtin $SHIM/libnvrtc.so.13 1 0 180 LD_LIBRARY_PATH=$SHIM NVRTC_SHIM_REAL=$REAL NVRTC_SHIM_DIR=$S/S0-shim-builtin/shim
proc S1-real-runtimelinking $RUNPATH_NVRTC 0 1 180 CUDNN_NVRTC_RUNTIME_LINKING=1
proc S2-shim-runtimelinking $SHIM/libnvrtc.so.13 1 1 180 LD_LIBRARY_PATH=$SHIM NVRTC_SHIM_REAL=$REAL NVRTC_SHIM_DIR=$S/S2-shim-runtimelinking/shim CUDNN_NVRTC_RUNTIME_LINKING=1
say "probe NVRTC-shim slot ended; load $(cut -d' ' -f1-3 /proc/loadavg)"
