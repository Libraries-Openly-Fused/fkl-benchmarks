#!/bin/bash
# WIN-4090: the build of the two binaries of the RTX 4090 windows (e20_reductions_cu and e19_crop_sweep_cu) from ONE clean checkout of
# fkl-benchmarks main after the E20 pull request merged. COMPILE ONLY: nothing runs, no GPU is visible (CUDA_VISIBLE_DEVICES is empty).
#   build.sh <main commit, 40 hex>        both binaries; the record in results/rtx4090/e20-reductions/compile/ (the build of the E20 record)
#   build.sh <main commit, 40 hex> e19    e19_crop_sweep_cu only, for a window of the E19 re-time after the E20 record was committed: the
#                                         record in results/rtx4090/e19-crop-sweep-retime-9139ee0/compile/ and only that folder's manifest;
#                                         the E20 record is not touched
# The checkout is worktrees/fkl-benchmarks-win4090, detached at that commit, with external/fkl (and its thread-pool), external/cvGPUSpeedup
# and external/FastNPP checked out at their gitlinks. Checks before anything is built: HEAD is the commit given, it is a commit of origin/main,
# external/fkl is 9139ee0 (gitlink and checkout), every submodule is at its gitlink and clean, and nothing tracked has changed.
# The build: build/local-rtx4090 of the checkout, configured with the FKLB_* options, OPENCV_DIR and nvcc of the reference build
# fkl-benchmarks/build/local-rtx4090 (only read), the way scripts/check_fkl_tree.sh configures its builds (the preset local-rtx4090: rtx4090
# with this machine's OpenCV); its build information is the checkout's, so the binaries carry the main commit and FKL 9139ee0. Only the two
# targets, nice 19, 8 jobs, cores 8-15,24-31 (fkl-reduce has priority on this machine).
# Then: the commits the two binaries carry (the main commit and FKL 9139ee0, no -dirty, no "unknown"); the FKLB_* options (every option of the
# reference build must be in this build with the same value; an option that only this tree has, added to its CMake files after the
# reference build was configured, keeps its default and is listed in the record); last, the manifests binaries.sha256 of the two records (results/rtx4090/e20-reductions/ and results/rtx4090/e19-crop-sweep-retime-9139ee0/, not committed until the window's results
# are); the build's record in results/rtx4090/e20-reductions/compile/ (configure and build logs, the options, the time, the sha256); and the
# sm_89 SASS of e19_crop_sweep_cu against the binary that PIN-PRE-CUDA checked (scratch/pin-pre/head-bd8b6b0, #81's sources with FKL 9139ee0):
# its kernels are expected to be the same (data, reported whatever it finds).
set -u
MAIN=${1:?usage: build.sh <main commit, 40 hex> [e19]}; MODE=${2:-both}
case $MODE in both|e19) ;; *) echo "usage: build.sh <main commit, 40 hex> [e19]"; exit 1;; esac
T=/home/oscar/tfkl-bench; W=$T/worktrees/fkl-benchmarks-win4090; REF=$T/fkl-benchmarks/build/local-rtx4090
FKL=9139ee0cab55e67fd80c8eff8f50507f1fd5a0a3; TP=27e733f50f7f40f171fd84655e05d5acf1fdfbee
B=$W/build/local-rtx4090; R20=$W/results/rtx4090/e20-reductions; R19=$W/results/rtx4090/e19-crop-sweep-retime-9139ee0
if [ $MODE = e19 ]; then C=$R19/compile; TARGETS="e19_crop_sweep_cu"; OUTS="$C $R19/binaries.sha256"
else C=$R20/compile; TARGETS="e20_reductions_cu e19_crop_sweep_cu"; OUTS="$C $R20/binaries.sha256 $R19/binaries.sha256"; fi
say() { echo "# $(date -Iseconds) $*"; }
fail() { say "STOP: $*"; exit 1; }
[[ $MAIN =~ ^[0-9a-f]{40}$ ]] || fail "$MAIN is not a 40-hex commit"
X=$T/scratch/win4090/sass-e19-${MAIN:0:7}   # copies of the two e19 binaries for the SASS comparison (the script reads every *_cu of a folder); kept
for d in $B $OUTS $X; do [ -e $d ] && { echo "$d exists: not starting"; exit 1; }; done
mkdir -p $C
exec > >(tee -a $C/console.txt) 2>&1
source $T/toolchains/env-cuda13.4.sh || { echo "env-cuda13.4.sh does not load"; exit 1; }
export CUDA_VISIBLE_DEVICES=
export TMPDIR=$T/scratch/win4090/tmp; mkdir -p $TMPDIR
say "build start ($MODE: $TARGETS; compile only, nice $(nice), CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES'); script sha256 $(sha256sum "$0" | cut -d' ' -f1); load $(cut -d' ' -f1-3 /proc/loadavg)"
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
[ -f $W/opencv-cuda/reductions/e20_reductions.cu ] && [ -f $W/opencv-cuda/stencil/e19_crop_sweep.cu ] || fail "a source is missing at $MAIN"
say "checkout $W at $MAIN (origin/main $(git -C $W rev-parse --short origin/main)); FKL $(git -C $W/external/fkl rev-parse --short HEAD), cvGS $(git -C $W/external/cvGPUSpeedup rev-parse --short HEAD), FastNPP $(git -C $W/external/FastNPP rev-parse --short HEAD); nvcc $(nvcc --version | grep release | sed 's/^ *//'); $(c++ --version | head -1)"
# the configure, as scripts/check_fkl_tree.sh does: the reference build's FKLB_* options, OPENCV_DIR and nvcc
cache() { grep -E "^$1:" "$REF/CMakeCache.txt" | head -1 | sed -E 's/^[^=]*=//'; }
FKLB_ARGS=()
while IFS= read -r l; do n=${l%%:*}; v=${l#*=}; FKLB_ARGS+=("-D$n=$v"); done < <(grep -E '^FKLB_[A-Z0-9_]+:(BOOL|STRING)=' "$REF/CMakeCache.txt")
printf '%s\n' "${FKLB_ARGS[@]}" "-DOPENCV_DIR=$(cache OPENCV_DIR)" > $C/options.txt
taskset -c 8-15,24-31 nice -n 19 cmake -S $W -B $B -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$FKLB_CUDA_HOME/bin/nvcc \
  "${FKLB_ARGS[@]}" "-DOPENCV_DIR=$(cache OPENCV_DIR)" > $C/configure.log 2>&1 || fail "configure (configure.log)"
nice -n 19 make -C $B help > $C/make-targets.txt 2>&1 || fail "make help"
for t in $TARGETS; do grep -q -x "\.\.\. $t" $C/make-targets.txt || fail "no target $t"; done
say "build of $TARGETS"
/usr/bin/time -f "%e s wall, largest resident set of one process %M KiB" -o $C/build-time.txt \
  taskset -c 8-15,24-31 nice -n 19 make -C $B -j8 --output-sync=target $TARGETS > $C/build.log 2>&1 || fail "the build failed (build.log)"
say "the make step ended ($(tail -1 $C/build-time.txt))"
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] && [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] || fail "the checkout moved or changed during the build"
# the commits the binaries carry
for t in $TARGETS; do
  bin=$B/bin/$t; [ -x $bin ] || fail "no $bin"
  c=$(strings $bin | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u | tr '\n' ' ')
  echo "$t: commits $c"
  strings $bin | grep -q -x $MAIN || fail "$t does not carry $MAIN"
  strings $bin | grep -q -x $FKL || fail "$t does not carry FKL $FKL"
  strings $bin | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && fail "$t carries a -dirty or unknown commit"
done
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
# the SASS of e19_crop_sweep_cu against the binary that PIN-PRE-CUDA checked (data: reported whatever it finds)
P=$T/scratch/pin-pre; A=$P/scripts-used
if [ -x $P/head-bd8b6b0/bench-build/bin/e19_crop_sweep_cu ]; then
  mkdir -p $X/A $X/B
  cp -p $P/head-bd8b6b0/bench-build/bin/e19_crop_sweep_cu $X/A/ && cp -p $B/bin/e19_crop_sweep_cu $X/B/ || fail "copy of the binaries"
  taskset -c 8-15,24-31 nice -n 19 python3 -I -B $A/sass_identity_norename.py $A/pr435_sass_identity.py --tools $W/scripts \
    --a pin-pre-bd8b6b0=$X/A --b main-${MAIN:0:7}=$X/B --out $C/sass-e19-pin-pre-vs-main.txt --csv $C/sass-e19-pin-pre-vs-main.csv > /dev/null
  say "SASS e19_crop_sweep_cu, PIN-PRE's build against this one: exit $? ($(sed -n 6p $C/sass-e19-pin-pre-vs-main.txt))"
else
  say "no PIN-PRE build of e19_crop_sweep_cu to compare with (scratch/pin-pre/head-bd8b6b0): the SASS comparison is not made"
fi
# the manifests, last: only a build that passed every step above has them
mkdir -p $R19
if [ $MODE = both ]; then
  sha256sum $B/bin/e20_reductions_cu > $R20/binaries.sha256
  sha256sum $B/bin/e19_crop_sweep_cu > $R19/binaries.sha256
  cat $R20/binaries.sha256 $R19/binaries.sha256 | tee $C/binaries-sha256.txt
else
  sha256sum $B/bin/e19_crop_sweep_cu > $R19/binaries.sha256
  tee $C/binaries-sha256.txt < $R19/binaries.sha256
fi
say "build ended; load $(cut -d' ' -f1-3 /proc/loadavg)"
