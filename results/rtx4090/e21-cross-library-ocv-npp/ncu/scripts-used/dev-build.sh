#!/bin/bash
# E21-OCV-NPP (2026-12-21): the DEV build of e21_cross_library_cu from the branch e21-ocv-npp (worktrees/fkl-benchmarks-e21ocv), for the dev
# run of the program PR (not a record build). As E21-NCU's build.sh (scratch/e21ncu/build.sh), changed: the checkout is the branch commit
# given (clean, submodules at their gitlinks), only e21_cross_library_cu, no Halide, the record in scratch/e21ocv/dev-compile-<commit 7>.
# COMPILE ONLY: no GPU visible. nice 19, 8 jobs, cores 8-15,24-31. Stops at the first failed step.
set -u
COMMIT=${1:?usage: dev-build.sh <branch commit, 40 hex>}
T=/home/oscar/tfkl-bench; W=$T/worktrees/fkl-benchmarks-e21ocv; REF=$T/fkl-benchmarks/build/local-rtx4090
TP=27e733f50f7f40f171fd84655e05d5acf1fdfbee; B=$W/build/local-rtx4090; C=$T/scratch/e21ocv/dev-compile-${COMMIT:0:7}; TARGET=e21_cross_library_cu
say() { echo "# $(date -Iseconds) $*"; }
fail() { say "STOP: $*"; exit 1; }
[[ $COMMIT =~ ^[0-9a-f]{40}$ ]] || { echo "$COMMIT is not a 40-hex commit"; exit 1; }
[ -e $C ] && { echo "$C exists: not starting"; exit 1; }
mkdir -p $C
exec > >(tee -a $C/console.txt) 2>&1
source $T/toolchains/env-cuda13.4.sh || { echo "env-cuda13.4.sh does not load"; exit 1; }
export CUDA_VISIBLE_DEVICES=
export TMPDIR=$T/scratch/e21ocv/tmp; mkdir -p $TMPDIR
FKL=$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')
say "dev build start ($TARGET; compile only, nice $(nice)); script sha256 $(sha256sum "$0" | cut -d' ' -f1); load $(cut -d' ' -f1-3 /proc/loadavg)"
[ "$(git -C $W rev-parse HEAD)" = $COMMIT ] || fail "the checkout is not at $COMMIT"
for s in external/fkl external/cvGPUSpeedup external/FastNPP; do
  [ "$(git -C $W/$s rev-parse HEAD)" = "$(git -C $W ls-tree HEAD $s | awk '{print $3}')" ] || fail "$s is not at its gitlink"
  [ -z "$(git -C $W/$s status --porcelain --untracked-files=no)" ] || fail "$s has tracked changes"
done
[ "$(git -C $W/external/fkl/thread-pool rev-parse HEAD)" = $TP ] || fail "thread-pool is not at $TP"
[ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || fail "the checkout has tracked changes"
say "checkout $W at $COMMIT ($(git -C $W rev-parse --abbrev-ref HEAD)); FKL $(git -C $W/external/fkl rev-parse --short HEAD); $(nvcc --version | grep release | sed 's/^ *//')"
cache() { grep -E "^$1:" "$REF/CMakeCache.txt" | head -1 | sed -E 's/^[^=]*=//'; }
FKLB_ARGS=()
while IFS= read -r l; do n=${l%%:*}; v=${l#*=}; FKLB_ARGS+=("-D$n=$v"); done < <(grep -E '^FKLB_[A-Z0-9_]+:(BOOL|STRING)=' "$REF/CMakeCache.txt")
printf '%s\n' "${FKLB_ARGS[@]}" "-DOPENCV_DIR=$(cache OPENCV_DIR)" > $C/options.txt
if [ ! -e $B ]; then
  taskset -c 8-15,24-31 nice -n 19 cmake -S $W -B $B -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$FKLB_CUDA_HOME/bin/nvcc \
    "${FKLB_ARGS[@]}" "-DOPENCV_DIR=$(cache OPENCV_DIR)" > $C/configure.log 2>&1 || fail "configure (configure.log)"
else
  taskset -c 8-15,24-31 nice -n 19 cmake $B > $C/configure.log 2>&1 || fail "re-configure (configure.log)"
fi
grep -E "OpenCV 4|e21_cross_library" $C/configure.log
/usr/bin/time -f "%e s wall, largest resident set of one process %M KiB" -o $C/build-time.txt \
  taskset -c 8-15,24-31 nice -n 19 make -C $B -j8 --output-sync=target $TARGET > $C/build.log 2>&1 || { tail -40 $C/build.log; fail "the build failed (build.log)"; }
say "the make step ended ($(tail -1 $C/build-time.txt))"
grep -iE "warning" $C/build.log | grep -v "^nvcc warning : Support for offline compilation" | head -20
[ "$(git -C $W rev-parse HEAD)" = $COMMIT ] && [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || fail "the checkout moved or changed during the build"
bin=$B/bin/$TARGET; [ -x $bin ] || fail "no $bin"
echo "$TARGET: commits $(strings $bin | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u | tr '\n' ' ')"
strings $bin | grep -q -x $COMMIT || fail "$TARGET does not carry $COMMIT"
strings $bin | grep -q -x $FKL || fail "$TARGET does not carry FKL $FKL"
strings $bin | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && fail "$TARGET carries a -dirty or unknown commit"
ldd $bin > $C/ldd.txt; grep -E "opencv_core|libnpp|libcudart" $C/ldd.txt
grep -q "libopencv_core.so.* => $(cache OPENCV_DIR | sed 's#/lib/cmake/opencv4##')" $C/ldd.txt || grep -q "libopencv_core.so.* => /home/oscar/tfkl-bench/deps/opencv-4.14-cuda13.4/install/lib/" $C/ldd.txt || fail "OpenCV is not loaded from the pinned build"
grep -q "libnppc.so.* => $FKLB_CUDA_HOME/" $C/ldd.txt || fail "NPP is not loaded from the toolkit"
cuobjdump --dump-resource-usage $bin > $C/resource-usage.txt 2>&1 || fail "cuobjdump --dump-resource-usage"
cuobjdump -sass $bin > $C/sass.txt 2>&1 || fail "cuobjdump -sass"
sha256sum $bin > $C/binaries.sha256; cat $C/binaries.sha256
say "dev build ended; load $(cut -d' ' -f1-3 /proc/loadavg)"
