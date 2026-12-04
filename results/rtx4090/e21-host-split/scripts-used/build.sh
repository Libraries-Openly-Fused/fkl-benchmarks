#!/bin/bash
# E21-DIAG: the build of the binary of the RTX 4090 e21-host-split window (e21_host_split_cu, cross-library/e21_host_split.cu) from ONE clean
# checkout of fkl-benchmarks main. COMPILE ONLY: nothing runs, no GPU is visible (CUDA_VISIBLE_DEVICES is empty). E21's build.sh
# (results/rtx4090/e21-cross-library/scripts-used/build.sh) for this target and this folder, with one more check:
#   build.sh <main commit, 40 hex>    e21_host_split_cu: the record in results/rtx4090/e21-host-split/compile/ and that folder's manifest
# The checkout is worktrees/fkl-benchmarks-e21diag-main (a worktree of its own: the E19 and E21 worktrees stay as they are until the tpds-r2
# tag), detached at that commit, with external/fkl (and its thread-pool), external/cvGPUSpeedup and external/FastNPP at their gitlinks.
# The checks, the configure (the reference build's FKLB_* options, OPENCV_DIR and nvcc), the build (only the target, nice 19, 8 jobs, cores
# 8-15,24-31), the commits the binary carries and the options are E21's build.sh's. Then the registers, stack and constant bank 0 of every
# kernel (cuobjdump --dump-resource-usage), and the sizes the diagnostic relies on, CONSTANT[0] at N = 150 / N = 10:
#   FKL's kernel 14,080 / 928; hand_cuda's (handPreprocRoi) 11,608 / 696; the empty kernels emptyKernel<7296> / <576> equal to FKL's and
#   <4824> / <344> equal to hand_cuda's; hand_padded's (handPreprocRoiPadded) within 48 B of FKL's.
# A size that differs stops the build before the manifest. Last, the manifest binaries.sha256 (committed with the window's results).
set -u
MAIN=${1:?usage: build.sh <main commit, 40 hex>}
T=/home/oscar/tfkl-bench; W=$T/worktrees/fkl-benchmarks-e21diag-main; REF=$T/fkl-benchmarks/build/local-rtx4090
FKL=aa5a5384d86e78512ebfedec9a2e02ed0517cc68; TP=27e733f50f7f40f171fd84655e05d5acf1fdfbee
B=$W/build/local-rtx4090; R=$W/results/rtx4090/e21-host-split
C=$R/compile; TARGET=e21_host_split_cu
say() { echo "# $(date -Iseconds) $*"; }
fail() { say "STOP: $*"; exit 1; }
[[ $MAIN =~ ^[0-9a-f]{40}$ ]] || { echo "$MAIN is not a 40-hex commit"; exit 1; }
for d in $B $C $R/binaries.sha256; do [ -e $d ] && { echo "$d exists: not starting"; exit 1; }; done
mkdir -p $C
exec > >(tee -a $C/console.txt) 2>&1
source $T/toolchains/env-cuda13.4.sh || { echo "env-cuda13.4.sh does not load"; exit 1; }
export CUDA_VISIBLE_DEVICES=
export TMPDIR=$T/scratch/e21diag/tmp; mkdir -p $TMPDIR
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
[ -f $W/cross-library/e21_host_split.cu ] || fail "cross-library/e21_host_split.cu is missing at $MAIN"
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
# the registers, stack and constant bank 0 of every kernel, and the sizes the diagnostic relies on
cuobjdump --dump-resource-usage $bin > $C/resource-usage.txt 2>&1 || fail "cuobjdump --dump-resource-usage"
c0() { grep -A1 -E "Function .*$1" $C/resource-usage.txt | grep -o -E 'CONSTANT\[0\]:[0-9]+' | cut -d: -f2 | sort -u | tr '\n' ' ' | sed 's/ $//'; }
fklc=$(c0 'launchDPP_Kernel.*BatchReadILNS_11PlanePolicyE0ELm150E'); fklc10=$(c0 'launchDPP_Kernel.*BatchReadILNS_11PlanePolicyE0ELm10E')
echo "CONSTANT[0]: fkl $fklc / $fklc10; hand_cuda $(c0 '14handPreprocRoiILi150E') / $(c0 '14handPreprocRoiILi10E'); hand_padded $(c0 '20handPreprocRoiPaddedILi150E') / $(c0 '20handPreprocRoiPaddedILi10E');"\
" emptyKernel<7296> $(c0 'emptyKernelILm7296E') <576> $(c0 'emptyKernelILm576E') <4824> $(c0 'emptyKernelILm4824E') <344> $(c0 'emptyKernelILm344E')"
[ "$fklc" = 14080 ] && [ "$fklc10" = 928 ] || fail "FKL's kernel's CONSTANT[0] is not 14,080 / 928"
[ "$(c0 '14handPreprocRoiILi150E')" = 11608 ] && [ "$(c0 '14handPreprocRoiILi10E')" = 696 ] || fail "hand_cuda's CONSTANT[0] is not 11,608 / 696"
[ "$(c0 'emptyKernelILm7296E')" = 14080 ] && [ "$(c0 'emptyKernelILm576E')" = 928 ] || fail "the FKL-sized empty kernels' CONSTANT[0] is not FKL's"
[ "$(c0 'emptyKernelILm4824E')" = 11608 ] && [ "$(c0 'emptyKernelILm344E')" = 696 ] || fail "the hand-sized empty kernels' CONSTANT[0] is not hand_cuda's"
for n in 150:14080 10:928; do
  p=$(c0 "20handPreprocRoiPaddedILi${n%%:*}E"); d=$(( p - ${n#*:} )); [ ${d#-} -le 48 ] || fail "hand_padded's CONSTANT[0] at N = ${n%%:*} is $p, not within 48 B of FKL's ${n#*:}"
done
# the manifest, last: only a build that passed every step above has it
sha256sum $bin > $R/binaries.sha256
tee $C/binaries-sha256.txt < $R/binaries.sha256
say "build ended; load $(cut -d' ' -f1-3 /proc/loadavg)"
