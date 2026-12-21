#!/bin/bash
# PART E item 1, before the compile window (CPU ONLY, outside the GPU-window lock, nice 19, 8 jobs, cores 8-15,24-31; nothing runs):
#   1. a fresh worktree of fkl-benchmarks main 803d42cc (the merge of #123, which added fkl-self/kernel-tus/), detached and clean, at
#      scratch/part-e/compile/fkl-bench-803d42c, submodules fkl (+ thread-pool), FastNPP and cvGPUSpeedup at their gitlinks;
#   2. a fresh build there (progs-build): the three programs e16_attention_cu, e19_crop_sweep_cu, e20_reductions_cu, configured as the SASS gate
#      (attn-official build-B's FKLB options and OPENCV_DIR); they are the reference of the SASS check of the timed objects;
#   3. checks: every binary carries 803d42cc and FKL ad1dbbb (no -dirty or unknown); the three programs' sources and the TUs' sources are unchanged
#      against the gate's f0551c4d / the TU PR head 9d4df6a8 (git diff --quiet); every kernel of each fresh program is SASS-identical to the gate
#      build's (scratch/part-e/gate/build, the build the SASS gate compared with the printed binaries), and its res-usage equal after masking.
# Exit 1 = a step failed; exit 2 = a program is not identical to the gate build's (data: reported, the window waits for the coordinator).
set -u
T=/home/oscar/tfkl-bench; P=$T/scratch/part-e; C=$P/compile; W=$C/fkl-bench-803d42c; BLD=$C/progs-build; O=$C/prepare; R=$T/fkl-benchmarks
MAIN=803d42ccef70d081dbe82ec5eec9cafc97ffc5f1; GATEMAIN=f0551c4d6450cd0e2ef72edb304cb85955a94bbe; TUHEAD=9d4df6a83ba876c58aab0bf88390ec8c79a2d2e6
FKL=ad1dbbb481e5964d91ae60105d815eaeec0a3db3; TP=27e733f50f7f40f171fd84655e05d5acf1fdfbee
REFB=$T/scratch/attn-official/build-B; GATEB=$P/gate/build/bin; SU=$T/scratch/e19-diag/scripts-used; CORES=8-15,24-31
TARGETS="e16_attention_cu e19_crop_sweep_cu e20_reductions_cu"
[ -e $W ] && { echo "$W exists: not starting"; exit 1; }
[ -e $BLD ] && { echo "$BLD exists: not starting"; exit 1; }
[ -e $O ] && { echo "$O exists: not starting"; exit 1; }
mkdir -p $O $C/tmp-prepare
exec > >(tee -a $O/console.txt) 2>&1
say() { echo "# $(date -Iseconds) $*"; }
fail() { say "STOP: $*"; exit 1; }
source $T/toolchains/env-cuda13.4.sh > /dev/null || fail "env-cuda13.4.sh"
export CUDA_VISIBLE_DEVICES= TMPDIR=$C/tmp-prepare
say "PART E prepare start (CPU only); script sha256 $(sha256sum < "$0" | cut -c1-64); load $(cut -d' ' -f1-3 /proc/loadavg)"
git -C $R fetch -q origin main || fail "git fetch"
[ "$(git -C $R rev-parse origin/main)" = $MAIN ] || say "note: origin/main is $(git -C $R rev-parse origin/main), not $MAIN"
git -C $R rev-list --first-parent origin/main | grep -q -x $MAIN || fail "$MAIN is not on main's first-parent history"
git -C $R worktree add --detach $W $MAIN > /dev/null 2>&1 || fail "worktree add"
nice -n 19 git -C $W submodule update --init external/fkl external/FastNPP external/cvGPUSpeedup > $O/submodules.log 2>&1 || fail "submodules"
nice -n 19 git -C $W/external/fkl submodule update --init --recursive >> $O/submodules.log 2>&1 || fail "fkl submodules"
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] && [ -z "$(git -C $W status --porcelain)" ] || fail "$W is not clean at $MAIN"
[ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKL ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKL ] || fail "FKL is not $FKL"
for m in external/fkl external/FastNPP external/cvGPUSpeedup; do
  [ "$(git -C $W ls-tree HEAD $m | awk '{print $3}')" = "$(git -C $W/$m rev-parse HEAD)" ] && [ -z "$(git -C $W/$m status --porcelain)" ] || fail "$m is not clean at its gitlink"
done
[ "$(git -C $W/external/fkl/thread-pool rev-parse HEAD)" = $TP ] || fail "thread-pool is not $TP"
# the sources: the programs' as at the gate's f0551c4d, the TUs' as at the TU PR head; the only paths that differ from f0551c4d: results/ and kernel-tus
git -C $W diff --quiet $GATEMAIN $MAIN -- fkl-self/attention opencv-cuda common cmake CMakeLists.txt external || fail "program sources differ from $GATEMAIN"
git -C $W diff --quiet $TUHEAD $MAIN -- fkl-self || fail "fkl-self differs from the TU PR head $TUHEAD"
say "worktree $W at $MAIN, clean; FKL $FKL; paths changed $GATEMAIN..$MAIN: $(git -C $W diff --name-only $GATEMAIN $MAIN | sed -E 's#^(results/[^/]+/[^/]+)/.*#\1/#' | sort -u | tr '\n' ' ')"
ARGS=(); while IFS= read -r l; do n=${l%%:*}; v=${l#*=}; ARGS+=("-D$n=$v"); done < <(grep -E '^FKLB_[A-Z0-9_]+:(BOOL|STRING)=' $REFB/CMakeCache.txt)
OPENCV=$(grep -E '^OPENCV_DIR:' $REFB/CMakeCache.txt | sed -E 's/^[^=]*=//')
printf '%s\n' "${ARGS[@]}" "-DOPENCV_DIR=$OPENCV" > $O/configure-args.txt
cmp -s $O/configure-args.txt $P/gate/configure-args.txt || fail "the configure arguments differ from the gate build's"
taskset -c $CORES nice -n 19 cmake -S $W -B $BLD -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$FKLB_CUDA_HOME/bin/nvcc \
  "${ARGS[@]}" "-DOPENCV_DIR=$OPENCV" > $O/configure.log 2>&1 || fail "configure"
say "build of $TARGETS"
/usr/bin/time -f "%e s wall, largest resident set %M KiB" -o $O/build-time.txt \
  taskset -c $CORES nice -n 19 make -C $BLD -j8 --output-sync=target $TARGETS > $O/build.log 2>&1 || fail "build ($O/build.log)"
say "built ($(tail -1 $O/build-time.txt)); nvcc 'warning #' lines: $(grep -c 'warning #' $O/build.log); g++ warning lines: $(grep -c ': warning: ' $O/build.log)"
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] && [ -z "$(git -C $W status --porcelain)" ] || fail "$W changed during the build"
for p in $TARGETS; do
  b=$BLD/bin/$p; [ -x $b ] || fail "no $b"
  strings $b | grep -q -x $MAIN || fail "$p does not carry $MAIN"
  strings $b | grep -q -x $FKL || fail "$p does not carry FKL $FKL"
  strings $b | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && fail "$p carries a -dirty or unknown commit"
done
say "all three carry $MAIN and FKL $FKL; no -dirty or unknown"
( cd $BLD/bin && sha256sum $TARGETS ) | sed "s#  #  $BLD/bin/#" | tee $O/binaries.sha256
for f in $SU/sass_identity_norename.py $SU/pr435_sass_identity.py $W/scripts/sass_tools.py; do echo "tool sha256 $(sha256sum $f)"; done
mask() { sed -E 's/_GLOBAL__N__[0-9a-f]{8}_/_GLOBAL__N__X_/g; s/_INTERNAL_[0-9a-f]{8}_/_INTERNAL_X_/g; s#^identifier = .*#identifier = X#' $1; }
RC=0
for p in $TARGETS; do
  D=$O/check/$p; mkdir -p $D/gate $D/fresh && cp -p $GATEB/$p $D/gate/ && cp -p $BLD/bin/$p $D/fresh/ || fail "copy $p"
  taskset -c $CORES nice -n 19 python3 -I -B $SU/sass_identity_norename.py $SU/pr435_sass_identity.py --tools $W/scripts --a gate-f0551c4d=$D/gate \
    --b main-803d42cc=$D/fresh --out $D/sass-gate-vs-fresh.txt --csv $D/sass-gate-vs-fresh.csv > /dev/null
  [ -s $D/sass-gate-vs-fresh.txt ] || fail "SASS tool on $p wrote no report"
  v=$(sed -n 6p $D/sass-gate-vs-fresh.txt); say "SASS $p, gate build vs fresh build: $v"
  echo "$v" | grep -q -E "kernels: A ([0-9]+), B \1; pairs \1 .*identical \1, different 0, only in A 0, only in B 0" || { RC=2; say "NOT IDENTICAL: $p"; }
  for d in gate fresh; do cuobjdump -arch sm_89 -res-usage $D/$d/$p > $D/res-usage-$d.txt 2>&1 || fail "res-usage $p $d"; done
  n=$(diff <(mask $D/res-usage-gate.txt) <(mask $D/res-usage-fresh.txt) | grep -c '^<'); say "res-usage $p gate vs fresh, masked: $n lines differ"
  [ "$n" = 0 ] || RC=2
done
[ $RC = 0 ] && say "PART E prepare: done; the fresh programs are identical to the gate build's" || say "PART E prepare: a fresh program is NOT identical to the gate build's"
exit $RC
