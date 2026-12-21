#!/bin/bash
# E16-COMPOSE probe build (scratch only, not a record): probe_cudnn against cuDNN 9.24.0 (venv-torch) and 9.29.0 (venv-xlib-jax), each with its own headers,
# linked to its own libcudnn.so.9 by full name with an RPATH to its folder (the cuDNN libraries find their NVRTC through their own RUNPATH, in the same venv);
# cudnn-frontend 1.35.1 calls NVRTC itself (its experimental Sm100RmsNormSiluEngine), so each probe also links the venv's own libnvrtc.so.13 (nvidia/cu13/lib,
# the file cuDNN's RUNPATH $ORIGIN/../../cu13/lib loads): one NVRTC in the process, the venv's;
# probe_cutlass from deps/cutlass-v4.9.0. COMPILE ONLY: no GPU visible. nice 19, cores 8-15,24-31, three compiles at a time (each one nvcc process).
# Writes build/ (binaries, commands, compile logs, sha256 of the binaries and of every cuDNN library used). Stops at the first failed step.
set -u
T=/home/oscar/tfkl-bench; P=$T/scratch/e16-compose/probe; B=$P/${BUILD_NAME:-build}   # run 2: BUILD_NAME=build2 (probe_cudnn.cu with the layouts of run 2)
FE=$T/deps/cudnn-frontend-v1.35.1; CUT=$T/deps/cutlass-v4.9.0
DNN924=$T/venv-torch/lib/python3.12/site-packages/nvidia/cudnn; DNN929=$T/venv-xlib-jax/lib/python3.12/site-packages/nvidia/cudnn
say() { echo "# $(date -Iseconds) $*"; }
fail() { say "STOP: $*"; exit 1; }
[ -e $B ] && { echo "$B exists: not starting"; exit 1; }
mkdir -p $B
exec > >(tee -a $B/console.txt) 2>&1
source $T/toolchains/env-cuda13.4.sh > /dev/null || fail "env-cuda13.4.sh does not load"
export CUDA_VISIBLE_DEVICES=
export TMPDIR=$T/scratch/e16-compose/tmp; mkdir -p $TMPDIR
say "probe build start (compile only; compiles at nice 19); script sha256 $(sha256sum "$0" | cut -d' ' -f1); $(nvcc --version | grep release | sed 's/^ *//'); $(g++ --version | head -1); load $(cut -d' ' -f1-3 /proc/loadavg)"
[ "$(git -C $FE rev-parse HEAD)" = 9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef ] && [ -z "$(git -C $FE status --porcelain)" ] || fail "cudnn-frontend is not a clean 9fcfa0e8"
[ "$(git -C $CUT rev-parse HEAD)" = 0383f97e16189dd5872503395e2f9be7dcf26c3f ] && [ -z "$(git -C $CUT status --porcelain)" ] || fail "CUTLASS is not a clean 0383f97e"
grep -q "define CUDNN_MINOR 24" $DNN924/include/cudnn_version.h || fail "venv-torch's cuDNN is not 9.24"
grep -q "define CUDNN_MINOR 29" $DNN929/include/cudnn_version.h || fail "venv-xlib-jax's cuDNN is not 9.29"
COMMON=(-std=c++17 -O3 -gencode arch=compute_89,code=sm_89 -Xcompiler -Wno-deprecated-declarations -lcuda)
cudnn_cmd() {   # cudnn_cmd <cudnn folder> <output>
  echo nvcc "${COMMON[@]}" -I$1/include -I$FE/include $P/probe_cudnn.cu -o $2 -L$1/lib -l:libcudnn.so.9 -L$1/../cu13/lib -l:libnvrtc.so.13 -Xlinker -rpath=$1/lib -Xlinker -rpath=$1/../cu13/lib
}
for d in $DNN924 $DNN929; do [ -f $d/../cu13/lib/libnvrtc.so.13 ] || fail "no libnvrtc.so.13 in $d/../cu13/lib"; done
CMD924=$(cudnn_cmd $DNN924 $B/probe_cudnn924); CMD929=$(cudnn_cmd $DNN929 $B/probe_cudnn929)
CMDCUT="nvcc ${COMMON[*]} --expt-relaxed-constexpr -I$CUT/include -I$CUT/examples/41_fused_multi_head_attention $P/probe_cutlass.cu -o $B/probe_cutlass"
printf '%s\n' "$CMD924" "$CMD929" "$CMDCUT" > $B/commands.txt
t0=$(date +%s)
taskset -c 8-15,24-31 nice -n 19 $CMD924 > $B/compile-cudnn924.log 2>&1 & p1=$!
taskset -c 8-15,24-31 nice -n 19 $CMD929 > $B/compile-cudnn929.log 2>&1 & p2=$!
taskset -c 8-15,24-31 nice -n 19 $CMDCUT > $B/compile-cutlass.log 2>&1 & p3=$!
rc=0
for p in $p1 $p2 $p3; do wait $p || rc=1; done
say "compiles ended after $(( $(date +%s) - t0 )) s"
for l in compile-cudnn924 compile-cudnn929 compile-cutlass; do echo "-- $l: $(grep -c -i 'error' $B/$l.log) lines with 'error', $(grep -c -i 'warning' $B/$l.log) with 'warning'"; done
[ $rc = 0 ] || { for l in $B/compile-*.log; do echo "== $l"; tail -n 30 $l; done; fail "a compile failed"; }
for x in probe_cudnn924 probe_cudnn929 probe_cutlass; do
  echo "$x: $(readelf -d $B/$x | grep -E 'RPATH|RUNPATH' | sed 's/.*\[//;s/\]//') ; NEEDED $(readelf -d $B/$x | grep NEEDED | sed 's/.*\[\(.*\)\]/\1/' | tr '\n' ' ')"
  cuobjdump -lelf $B/$x | sed 's/^/   /'
done | tee $B/binaries.txt
sha256sum $B/probe_cudnn924 $B/probe_cudnn929 $B/probe_cutlass > $B/binaries.sha256
sha256sum $DNN924/lib/*.so.9 $DNN929/lib/*.so.9 $DNN924/../cu13/lib/libnvrtc*.so* $DNN929/../cu13/lib/libnvrtc*.so* > $B/cudnn-libraries.sha256
cat $B/binaries.sha256
say "probe build end"
