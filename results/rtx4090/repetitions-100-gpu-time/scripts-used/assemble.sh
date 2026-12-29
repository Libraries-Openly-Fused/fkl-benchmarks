#!/bin/bash
# assemble.sh <4090|5050> <new folder S> <full commit of main>: S/main (a fresh clone from GitHub), the build, the prepared lists, the window script and its manifest. CPU only. From the assembly of the official windows, same options
set -u
T=/home/oscar/tfkl-bench; K=$T/scratch/rep100-gpu/window; CARD=$1; S=$2; C=$3; FKL=413df91ae3d67e7adf07848c7888f46b28bacb28; O=$T/scratch/blackwell/official-4090; OLD=$T/scratch/rep100/run$CARD-c1c90b9e; W=$S/main
say() { echo "# $(date -Iseconds) $*"; }; fail() { say "STOP: $*"; exit 1; }
[ ${#C} = 40 ] || fail "not a full commit"; [ -e $S ] && fail "$S exists"; mkdir $S || exit 1
if [ -z "${NOBUILD:-}" ] || [ ! -d $W ]; then
  nice -n 19 git clone -q --branch main --single-branch https://github.com/Libraries-Openly-Fused/fkl-benchmarks.git $W || fail clone
  git -C $W checkout -q --detach $C || fail "commit $C"
  git -C $W submodule update -q --init external/fkl > $S/submodules.log 2>&1 && git -C $W/external/fkl submodule update -q --init --recursive >> $S/submodules.log 2>&1 || fail submodules
fi
[ "$(git -C $W rev-parse HEAD)" = $C ] && [ "$(git -C $W rev-parse origin/main)" = $C ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKL ] && [ -z "$(git -C $W status --porcelain)" ] || fail "wrong commits"
source $T/toolchains/env-cuda13.4.sh > /dev/null; export CUDA_VISIBLE_DEVICES= TMPDIR=$S/build-tmp; mkdir $TMPDIR; X=$T/venv-xlib-jax/lib/python3.12/site-packages/nvidia
if [ $CARD = 4090 ]; then a=89; p="e16_attention_cu e16_fp8_cu e16_cudnn_cu e16_cutlass_cu"; else a=120; p="e16_fp8_cu e16_fp8_cutlass_cu"; fi; b=$S/build-att; s=$(date +%s)
taskset -c 8-15,24-31 nice -n 19 cmake -S $W -B $b -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$FKLB_CUDA_HOME/bin/nvcc -DFKLB_REQUIRED_NVCC=13.4 -DFKLB_CUDA_ARCH=$a -DFKLB_BUILD_OPENCV_CUDA=OFF -DFKLB_BUILD_NPP=OFF \
  -DFKLB_BUILD_ATTENTION_LIBRARIES=ON -DFKLB_CUDNN_ROOT=$X/cudnn -DFKLB_CUDNN_FRONTEND_DIR=$T/deps/cudnn-frontend-v1.35.1 -DFKLB_NVRTC_LIB=$X/cu13/lib/libnvrtc.so.13 -DFKLB_CUTLASS_DIR=$T/deps/cutlass-v4.9.0 > $b.configure.log 2>&1 || fail configure
taskset -c 8-15,24-31 nice -n 19 make -C $b -j8 --output-sync=target e16_gpu_time $p > $b.log 2>&1 || { grep -m5 -iE error $b.log; fail build; }
say "build in $(( $(date +%s) - s )) s; nvcc warnings $(grep -c 'warning #' $b.log)"
for q in $p; do say "$q $(sha256sum < $b/bin/$q | cut -c1-16) $(strings $b/bin/$q | grep -E '^[0-9a-f]{40}(-dirty)?$' | sort -u | cut -c1-12 | tr '\n' ' ')"
  python3 -I -B $T/scratch/b300-gate/cuda_code_record.py compare $OLD/build-att/bin/$q $b/bin/$q > $S/code-$q.txt 2>&1 && say "$q: machine code of the official window ($(tail -n 1 $S/code-$q.txt | cut -d';' -f1))" || fail "$q: its machine code is not the one of the official window"; done
cp $OLD/inputs-sha256.txt $OLD/inputs-fp8-sha256.txt $OLD/flashinfer-modules.sha256 $S/; [ $CARD = 5050 ] && cp $OLD/plan-choices-fp8.tsv $S/; cp $K/check_run.py $K/functions.sh $S/
python3 -B $K/make_window.py $CARD $S $C $FKL || fail make_window
rm -r "$S/build-tmp"; [ -z "$(git -C $W status --porcelain)" ] || fail "the clone is not clean"; say "ASSEMBLED $CARD in $S"
