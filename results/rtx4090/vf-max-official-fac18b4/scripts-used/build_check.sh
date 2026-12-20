#!/bin/bash
# VF-MAX-OFFICIAL (coordinator, 2026-12-20): the fresh build of vf_max_speedup_cu for the official RTX 4090 window, from fkl-benchmarks main
# fac18b4 (the merge of #111; FKL ad1dbbb), and its code checks. CPU ONLY: CUDA_VISIBLE_DEVICES is empty; the binary is built and only read
# (strings, ldd, cuobjdump); NOTHING RUNS.
#   worktree scratch/vf-max-official/main-fac18b4 (detached, clean, submodules at the tree's commits) -> build/bin/vf_max_speedup_cu
# Configured as the official E16 build (scratch/attn-official/build_check.sh, B): the FKLB_* BOOL/STRING/PATH options and OPENCV_DIR of
# scratch/attn-official/build-B/CMakeCache.txt, nvcc of CUDA 13.4, Release, Unix Makefiles. The resulting options are checked equal to those,
# with one exception: FKLB_VFMAX_POINTS (new with #111) must be its default, the 11 points.
# nice 19, 8 jobs, cores 8-15,24-31. Stops at the first failure.
# Code checks, into check/:
#   1. commits: the binary carries fac18b4 and FKL ad1dbbb, and no -dirty or unknown commit; it loads libcudart of cuda-13.4.3 and the OpenCV
#      libraries of deps/opencv-4.14-cuda13.4/install/lib only;
#   2. the per-kernel table (ffma_table.py): each fused kernel has N/2 FFMA at the 11 points, N read from the kernel's name;
#   3. SASS: the `cuobjdump -sass` output is identical to that of the VF-MAX phase-2 build of d046f2c (scratch/vf-max/sass/vf_max_speedup_cu.sass,
#      sha256 e1f4878d...), whose vfmax sources are the same as fac18b4's, once the build folder in the `identifier = <path>` lines is replaced by
#      <BUILD> in both (the only lines with a path).
set -u
T=/home/oscar/tfkl-bench; S=$T/scratch/vf-max-official; O=$S/check; P=vf_max_speedup_cu
W=$S/main-fac18b4; BLD=$S/build
MAIN=fac18b4a7932ad17dc713f4f6b3de1de3069a0de; FKL=ad1dbbb481e5964d91ae60105d815eaeec0a3db3
REFC=$T/scratch/attn-official/build-B/CMakeCache.txt; CORES=8-15,24-31
POINTS_WANT="2;102;502;1002;2002;3002;5002;7002;9002;12002;15002"
PHASE2_SASS=$T/scratch/vf-max/sass/vf_max_speedup_cu.sass; PHASE2_SASS_SHA256=e1f4878def10291452f9e07f3dd262ec4e0a11208a367638f7378f11a089d484
OPENCV_LIB=$T/deps/opencv-4.14-cuda13.4/install/lib; CUDALIB=$T/toolchains/cuda-13.4.3/lib64
[ -e $O ] && { echo "$O exists: not starting"; exit 1; }
[ -e $BLD ] && { echo "$BLD exists: not starting"; exit 1; }
mkdir -p $O $S/tmp
exec > >(tee -a $S/build-console.txt) 2>&1
say() { echo "# $(date -Iseconds) $*"; }
fail() { say "STOP: $*"; exit 1; }
source $T/toolchains/env-cuda13.4.sh > /dev/null || fail "env"
export CUDA_VISIBLE_DEVICES= TMPDIR=$S/tmp
say "VF-MAX-OFFICIAL build and code checks start (CPU only); script sha256 $(sha256sum < "$0" | cut -c1-64)"
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] || fail "$W is not at $MAIN"
[ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKL ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKL ] || fail "FKL is not $FKL"
[ -z "$(git -C $W status --porcelain)" ] || fail "$W is not clean"
for m in external/fkl external/FastNPP external/cvGPUSpeedup; do
  [ "$(git -C $W ls-tree HEAD $m | awk '{print $3}')" = "$(git -C $W/$m rev-parse HEAD)" ] && [ -z "$(git -C $W/$m status --porcelain)" ] || fail "$m is not clean at the tree's commit"
done
say "worktree $W at $MAIN, FKL $FKL, clean"
FKLB_ARGS=(); while IFS= read -r l; do n=${l%%:*}; v=${l#*=}; FKLB_ARGS+=("-D$n=$v"); done < <(grep -E '^FKLB_[A-Z0-9_]+:(BOOL|STRING|PATH)=' "$REFC")
OPENCV=$(grep -E '^OPENCV_DIR:' $REFC | sed -E 's/^[^=]*=//')
taskset -c $CORES nice -n 19 cmake -S $W -B $BLD -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$FKLB_CUDA_HOME/bin/nvcc \
  "${FKLB_ARGS[@]}" "-DOPENCV_DIR=$OPENCV" > $S/configure.log 2>&1 || fail "configure ($S/configure.log)"
pick() { grep -E '^FKLB_[A-Z0-9_]+:(BOOL|STRING|PATH)=|^OPENCV_DIR:|^CMAKE_CUDA_COMPILER:|^CMAKE_BUILD_TYPE:' "$1" | grep -v '^FKLB_VFMAX_POINTS:'; }
diff <(pick $REFC) <(pick $BLD/CMakeCache.txt) > $S/cache-diff.txt || fail "the configuration differs from the official E16 build's ($S/cache-diff.txt)"
[ "$(grep -E '^FKLB_VFMAX_POINTS:' $BLD/CMakeCache.txt | sed -E 's/^[^=]*=//')" = "$POINTS_WANT" ] || fail "FKLB_VFMAX_POINTS is not $POINTS_WANT"
grep -q "fkl-benchmarks: vf_max_speedup_cu without its OpenCV side" $S/configure.log && fail "the configuration has no OpenCV side"
say "configuration options equal to the official E16 build's (FKLB_VFMAX_POINTS = $POINTS_WANT); build of $P"
/usr/bin/time -f "%e s wall, largest resident set %M KiB" -o $S/build-time.txt \
  taskset -c $CORES nice -n 19 make -C $BLD -j8 --output-sync=target $P > $S/build.log 2>&1 || fail "build ($S/build.log)"
say "built ($(tail -1 $S/build-time.txt))"
[ -z "$(git -C $W status --porcelain)" ] || fail "$W changed during the build"
B=$BLD/bin/$P
[ -x $B ] || fail "no $B"
# 1. commits and libraries
echo "commits $(strings $B | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u | tr '\n' ' ')" | tee $O/commits.txt
strings $B | grep -q -x $MAIN && strings $B | grep -q -x $FKL || fail "the binary does not carry $MAIN and FKL $FKL"
strings $B | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && fail "the binary carries a -dirty or unknown commit"
ldd $B > $O/ldd.txt
grep -q "libcudart.so.* => $CUDALIB/" $O/ldd.txt || fail "the binary does not load libcudart of cuda-13.4.3"
grep -E 'libopencv_' $O/ldd.txt | grep -v -q " => $OPENCV_LIB/" && fail "an OpenCV library does not come from $OPENCV_LIB"
grep -q "libopencv_cudaarithm.so.* => $OPENCV_LIB/" $O/ldd.txt || fail "the binary does not load libopencv_cudaarithm of $OPENCV_LIB"
grep -q 'not found' $O/ldd.txt && fail "ldd: a library is not found"
say "the binary carries $MAIN and FKL $FKL, no -dirty; libcudart of cuda-13.4.3; $(grep -c libopencv_ $O/ldd.txt) OpenCV libraries, all of $OPENCV_LIB"
# 2. the per-kernel table
cuobjdump -sass $B > $O/sass.txt || fail "cuobjdump -sass"
cuobjdump -res-usage $B > $O/res-usage.txt 2>&1 || fail "cuobjdump -res-usage"
python3 -I -B $S/ffma_table.py $O/sass.txt $O/res-usage.txt > $O/ffma-table.csv || fail "the per-kernel table ($O/ffma-table.csv)"
say "each fused kernel has N/2 FFMA at the 11 points ($O/ffma-table.csv)"
# 3. SASS identical to the phase-2 build's, the build folder of the identifier lines replaced
echo "$PHASE2_SASS_SHA256  $PHASE2_SASS" | sha256sum -c --quiet || fail "$PHASE2_SASS is not the phase-2 SASS ($PHASE2_SASS_SHA256)"
sed "s#$T/scratch/vf-max/build-cu/#<BUILD>/#" $PHASE2_SASS > $O/sass-phase2-normalised.txt
sed "s#$BLD/#<BUILD>/#" $O/sass.txt > $O/sass-normalised.txt
[ "$(grep -c '/home/' $O/sass-normalised.txt)" = 0 ] && [ "$(grep -c '/home/' $O/sass-phase2-normalised.txt)" = 0 ] || fail "a path is left in the normalised SASS"
diff $O/sass-phase2-normalised.txt $O/sass-normalised.txt > $O/sass-diff-vs-phase2.txt || fail "the SASS differs from the phase-2 build's ($O/sass-diff-vs-phase2.txt)"
say "the SASS is identical to the phase-2 build's ($(grep -c 'identifier = ' $O/sass.txt) identifier lines normalised; normalised sha256 $(sha256sum < $O/sass-normalised.txt | cut -c1-16))"
sha256sum $B | tee $S/binary.sha256
say "VF-MAX-OFFICIAL build and code checks done"
