#!/bin/bash
# assemble.sh <4090|5050> <new folder S> <full commit of main>: S/main (clean checkout), the two builds, the prepared lists, the two window scripts and their manifest. CPU only
set -u
T=/home/oscar/tfkl-bench; K=$T/scratch/rep100/window; CARD=$1; S=$2; C=$3; FKL=413df91ae3d67e7adf07848c7888f46b28bacb28; O=$T/scratch/blackwell/official-4090; W=$S/main
say() { echo "# $(date -Iseconds) $*"; }; fail() { say "STOP: $*"; exit 1; }
[ ${#C} = 40 ] || fail "not a full commit"; [ -e $S ] && fail "$S exists"; mkdir $S || exit 1
git -C $T/fkl-benchmarks fetch -q origin main && [ "$(git -C $T/fkl-benchmarks rev-parse origin/main)" = $C ] || fail "$C is not main"
git -C $T/fkl-benchmarks worktree add -q --detach $W $C || fail worktree
git -C $W submodule update -q --init external/fkl external/FastNPP external/cvGPUSpeedup > $S/submodules.log 2>&1 && git -C $W/external/fkl submodule update -q --init --recursive >> $S/submodules.log 2>&1 || fail submodules
[ "$(git -C $W rev-parse HEAD)" = $C ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKL ] && [ -z "$(git -C $W status --porcelain)" ] || fail "wrong commits"
source $T/toolchains/env-cuda13.4.sh > /dev/null; export CUDA_VISIBLE_DEVICES= TMPDIR=$S/build-tmp; mkdir $TMPDIR; X=$T/venv-xlib-jax/lib/python3.12/site-packages/nvidia
one() { # one <build folder> <sm> <targets> <cmake options...>
  local b=$S/$1 a=$2 p=$3 s=$(date +%s); shift 3
  taskset -c 8-15,24-31 nice -n 19 cmake -S $W -B $b -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$FKLB_CUDA_HOME/bin/nvcc -DFKLB_REQUIRED_NVCC=13.4 -DFKLB_CUDA_ARCH=$a "$@" > $b.configure.log 2>&1 || fail "configure $b"
  taskset -c 8-15,24-31 nice -n 19 make -C $b -j8 --output-sync=target $p > $b.log 2>&1 || { grep -m5 -iE error $b.log; fail "build $b"; }
  say "$b in $(( $(date +%s) - s )) s; nvcc warnings $(grep -c 'warning #' $b.log)"; for q in $p; do say "$q $(sha256sum < $b/bin/$q | cut -c1-16) $(strings $b/bin/$q | grep -E '^[0-9a-f]{40}(-dirty)?$' | sort -u | cut -c1-12 | tr '\n' ' ')"; done
}
ATT=(-DFKLB_BUILD_OPENCV_CUDA=OFF -DFKLB_BUILD_NPP=OFF -DFKLB_BUILD_ATTENTION_LIBRARIES=ON -DFKLB_CUDNN_ROOT=$X/cudnn -DFKLB_CUDNN_FRONTEND_DIR=$T/deps/cudnn-frontend-v1.35.1 -DFKLB_NVRTC_LIB=$X/cu13/lib/libnvrtc.so.13 -DFKLB_CUTLASS_DIR=$T/deps/cutlass-v4.9.0)
if [ $CARD = 4090 ]; then
  one build-att 89 "e16_attention_cu e16_fp8_cu e16_cudnn_cu e16_cutlass_cu" "${ATT[@]}"
  one build-cv 89 "e4_preprocessing_cu benchmark_npp_batchresize_x_split3D_cu e19_crop_sweep_cu e20_reductions_cu e9_cross_library_cu e21_cross_library_cu e21_halide_cpp" \
    -DOpenCV_DIR=$T/deps/opencv-4.14-cuda13.4/install/lib/cmake/opencv4 -DFKLB_HALIDE_DIR=$T/venv-xlib-halide/lib/python3.12/site-packages/halide
  R=run-cd1780de; cp $W/results/rtx4090/cleanup-window-d/inputs-sha256.txt $S/inputs-sha256.txt; cp $O/$R/inputs-fp8-262144-sha256.txt $S/inputs-fp8-sha256.txt
  mkdir $S/frame; env -i HOME=$HOME PATH=/usr/bin:/bin LD_LIBRARY_PATH=$FKLB_CUDA_HOME/lib64 CUDA_VISIBLE_DEVICES= E21_WRITE_FRAME=$S/frame/frame.bin $S/build-cv/bin/e21_cross_library_cu > $S/frame/write.txt 2>&1 || fail frame
else
  one build-att 120 "e16_fp8_cu e16_fp8_cutlass_cu" "${ATT[@]}"
  R=run5050fp8-d3eee6a9; cp $O/$R/inputs-sha256.txt $O/$R/inputs-fp8-sha256.txt $S/; cp $O/$R/window/plan-choices-fp8.tsv $S/plan-choices-fp8.tsv
fi
cp $O/$R/flashinfer-modules.sha256 $S/; cp $K/check_run.py $K/functions.sh $K/e19_sweep.sh $S/
for k in official rehearsal; do python3 -B $K/make_window.py $CARD $k $S $C $FKL || fail "make_window $k"; done
rm -r "$S/build-tmp"; [ -z "$(git -C $W status --porcelain)" ] || fail "the worktree is not clean"; say "ASSEMBLED $CARD in $S"
