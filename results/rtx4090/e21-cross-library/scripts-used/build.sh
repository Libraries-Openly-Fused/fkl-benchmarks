#!/bin/bash
# E21-XLIB: the build of the binary of the RTX 4090 E21 window (e21_cross_library_cu, the C++ rows of cross-library/) from ONE clean checkout
# of fkl-benchmarks main. COMPILE ONLY: nothing runs, no GPU is visible (CUDA_VISIBLE_DEVICES is empty). The E19 re-time's build.sh
# (results/rtx4090/e19-crop-sweep-retime-aa5a538/scripts-used/build.sh) for this target and this folder, without its SASS comparison:
#   build.sh <main commit, 40 hex>    e21_cross_library_cu: the record in results/rtx4090/e21-cross-library/compile/ and that folder's manifest
# The checkout is worktrees/fkl-benchmarks-e21-main (a worktree of its own: the E19 worktrees, fkl-benchmarks-win4090 among them, stay as they
# are until the tpds-r2 tag), detached at that commit, with external/fkl (and its thread-pool), external/cvGPUSpeedup and external/FastNPP
# checked out at their gitlinks. Checks before anything is built: HEAD is the commit given, it is a commit of origin/main, external/fkl is
# aa5a538 (gitlink and checkout), every submodule is at its gitlink and clean, and nothing tracked has changed.
# The build: build/local-rtx4090 of the checkout, configured with the FKLB_* options, OPENCV_DIR and nvcc of the reference build
# fkl-benchmarks/build/local-rtx4090 (only read), as the E19 and E20 records; the binary needs only FKL and the toolkit (Thrust is the CCCL of
# the toolkit). Its build information is the checkout's, so the binary carries the main commit and FKL aa5a538. Only the target, nice 19,
# 8 jobs, cores 8-15,24-31 (fkl-reduce has priority on this machine).
# Then: the commits the binary carries (the main commit and FKL aa5a538, no -dirty, no "unknown"); the FKLB_* options (every option of the
# reference build must be in this build with the same value; an option that only this tree has, such as FKLB_BUILD_CROSS_LIBRARY, keeps its
# default and is listed); the build's record in compile/ (configure and build logs, the options, the time, the sha256, and the registers and
# stack of every kernel, cuobjdump --dump-resource-usage); last, the manifest binaries.sha256 of the record (committed with the window's
# results).
set -u
MAIN=${1:?usage: build.sh <main commit, 40 hex>}
T=/home/oscar/tfkl-bench; W=$T/worktrees/fkl-benchmarks-e21-main; REF=$T/fkl-benchmarks/build/local-rtx4090
FKL=aa5a5384d86e78512ebfedec9a2e02ed0517cc68; TP=27e733f50f7f40f171fd84655e05d5acf1fdfbee
B=$W/build/local-rtx4090; R=$W/results/rtx4090/e21-cross-library
C=$R/compile; TARGET=e21_cross_library_cu
say() { echo "# $(date -Iseconds) $*"; }
fail() { say "STOP: $*"; exit 1; }
[[ $MAIN =~ ^[0-9a-f]{40}$ ]] || { echo "$MAIN is not a 40-hex commit"; exit 1; }
for d in $B $C $R/binaries.sha256; do [ -e $d ] && { echo "$d exists: not starting"; exit 1; }; done
mkdir -p $C
exec > >(tee -a $C/console.txt) 2>&1
source $T/toolchains/env-cuda13.4.sh || { echo "env-cuda13.4.sh does not load"; exit 1; }
export CUDA_VISIBLE_DEVICES=
export TMPDIR=$T/scratch/e21/tmp; mkdir -p $TMPDIR
say "build start ($TARGET; compile only, nice $(nice), CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES'); script sha256 $(sha256sum "$0" | cut -d' ' -f1); load $(cut -d' ' -f1-3 /proc/loadavg)"
# the checkout
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] || fail "the checkout is not at $MAIN"
git -C $W fetch -q origin main || fail "git fetch origin main"
git -C $W rev-list --first-parent origin/main | grep -q -x $MAIN || fail "$MAIN is not a commit of main's first-parent history"
[ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKL ] || fail "the gitlink external/fkl is not $FKL"
for s in external/fkl external/cvGPUSpeedup external/FastNPP; do
  [ "$(git -C $W/$s rev-parse HEAD)" = "$(git -C $W ls-tree HEAD $s | awk '{print $3}')" ] || fail "$s is not at its gitlink"
  [ -z "$(git -C $W/$s status --porcelain --untracked-files=no)" ] || fail "$s has tracked changes"
done
[ "$(git -C $W/external/fkl/thread-pool rev-parse HEAD)" = $TP ] || fail "thread-pool is not at $TP"
[ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || fail "the checkout has tracked changes"
[ -f $W/cross-library/e21_cross_library.cu ] || fail "cross-library/e21_cross_library.cu is missing at $MAIN"
say "checkout $W at $MAIN (origin/main $(git -C $W rev-parse --short origin/main)); FKL $(git -C $W/external/fkl rev-parse --short HEAD); $(nvcc --version | grep release | sed 's/^ *//')"
# the configure, as scripts/check_fkl_tree.sh does: the reference build's FKLB_* options, OPENCV_DIR and nvcc
cache() { grep -E "^$1:" "$REF/CMakeCache.txt" | head -1 | sed -E 's/^[^=]*=//'; }
FKLB_ARGS=()
while IFS= read -r l; do n=${l%%:*}; v=${l#*=}; FKLB_ARGS+=("-D$n=$v"); done < <(grep -E '^FKLB_[A-Z0-9_]+:(BOOL|STRING)=' "$REF/CMakeCache.txt")
printf '%s\n' "${FKLB_ARGS[@]}" "-DOPENCV_DIR=$(cache OPENCV_DIR)" > $C/options.txt
taskset -c 8-15,24-31 nice -n 19 cmake -S $W -B $B -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$FKLB_CUDA_HOME/bin/nvcc \
  "${FKLB_ARGS[@]}" "-DOPENCV_DIR=$(cache OPENCV_DIR)" > $C/configure.log 2>&1 || fail "configure (configure.log)"
nice -n 19 make -C $B help > $C/make-targets.txt 2>&1 || fail "make help"
grep -q -x "\.\.\. $TARGET" $C/make-targets.txt || fail "no target $TARGET"
say "build of $TARGET"
/usr/bin/time -f "%e s wall, largest resident set of one process %M KiB" -o $C/build-time.txt \
  taskset -c 8-15,24-31 nice -n 19 make -C $B -j8 --output-sync=target $TARGET > $C/build.log 2>&1 || fail "the build failed (build.log)"
say "the make step ended ($(tail -1 $C/build-time.txt))"
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] && [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || fail "the checkout moved or changed during the build"
# the commits the binary carries
bin=$B/bin/$TARGET; [ -x $bin ] || fail "no $bin"
echo "$TARGET: commits $(strings $bin | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u | tr '\n' ' ')"
strings $bin | grep -q -x $MAIN || fail "$TARGET does not carry $MAIN"
strings $bin | grep -q -x $FKL || fail "$TARGET does not carry FKL $FKL"
strings $bin | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && fail "$TARGET carries a -dirty or unknown commit"
ldd $bin | grep -q "libcudart.so.* => $FKLB_CUDA_HOME/lib64/" || ldd $bin | grep -q "libcudart.so.* => $FKLB_CUDA_HOME/targets/" || fail "$TARGET does not load libcudart from the toolkit"
# the build record: the options against the reference build's (every option of the reference, with its value)
cp $B/CMakeCache.txt $C/CMakeCache.txt
grep -h -E '^FKLB_[A-Z0-9_]+:' $B/CMakeCache.txt | LC_ALL=C sort > $C/fklb-options-build.txt
grep -h -E '^FKLB_[A-Z0-9_]+:' $REF/CMakeCache.txt | LC_ALL=C sort > $C/fklb-options-reference.txt
diff $C/fklb-options-reference.txt $C/fklb-options-build.txt > $C/fklb-options-diff.txt
LC_ALL=C comm -23 $C/fklb-options-reference.txt $C/fklb-options-build.txt > $C/fklb-options-reference-not-in-build.txt
[ -s $C/fklb-options-reference-not-in-build.txt ] && { cat $C/fklb-options-diff.txt; fail "an FKLB_* option of the reference build is missing or differs in this build"; }
LC_ALL=C comm -13 $C/fklb-options-reference.txt $C/fklb-options-build.txt > $C/fklb-options-only-in-build.txt
echo "FKLB_* options: every option of the reference build, with its value; only in this build (defaults of this tree's CMake files, not passed): "\
"$(sed 's/:.*//' $C/fklb-options-only-in-build.txt | tr '\n' ' ')"
# the registers and stack of every kernel (data: the thrust_batch kernel's stack frame is in the README)
cuobjdump --dump-resource-usage $bin > $C/resource-usage.txt 2>&1 || fail "cuobjdump --dump-resource-usage"
grep -A1 -E 'Function .*(BatchToTensor|TableToTensor|CropToTensor|handPreprocRoi)' $C/resource-usage.txt | grep -o -E 'BatchToTensorILi[0-9]+E|TableToTensor|CropToTensor|handPreprocRoiILi[0-9]+E|REG:[0-9]+ STACK:[0-9]+' | paste - - | sed 's/^/kernel /'
# the manifest, last: only a build that passed every step above has it
sha256sum $bin > $R/binaries.sha256
tee $C/binaries-sha256.txt < $R/binaries.sha256
say "build ended; load $(cut -d' ' -f1-3 /proc/loadavg)"
