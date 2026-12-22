#!/bin/bash
# PART E, SASS gate (coordinator 2026-12-21: "E19's and E20's fkl kernels built at main's pin must be SASS-identical to the PRINTED builds (E19 at
# 94fd215, E20 at 9139ee0); if not, stop and tell the coordinator. E16 MmaDPP compares against 089338f3."). CPU ONLY: CUDA_VISIBLE_DEVICES is empty;
# the binaries are built and only read (strings, cuobjdump); NOTHING RUNS. Outside the GPU-window lock, nice 19, 8 jobs, cores 8-15,24-31.
#   worktree scratch/part-e/main-f0551c4: clean, detached at fkl-benchmarks main f0551c4d (FKL ad1dbbb); submodules fkl (+ thread-pool), FastNPP,
#            cvGPUSpeedup at their gitlinks. main f0551c4d differs from #119's merge d4e5f624 only in results/rx9060/ (#120).
#   build    scratch/part-e/gate/build: e16_attention_cu, e19_crop_sweep_cu, e20_reductions_cu.
# Configuration: the FKLB_* BOOL/STRING options and OPENCV_DIR of attn-official's build-B (the build of the printed E16 binary 089338f3), the way the
# E16-COMPOSE official build configured, without its attention-libraries lines. The printed E19 build's options (committed in
# results/rtx4090/e19-crop-sweep-retime-94fd215/compile/CMakeCache.txt) and the printed E20 build's (results/rtx4090/e20-reductions/compile/
# CMakeCache.txt) must all be in this build with the same values too; an option that only this tree has keeps its default and is listed.
# Checks, into gate/check/:
#   1. every binary carries f0551c4d and FKL ad1dbbb, and no -dirty or unknown commit;
#   2. per program, the sm_89 SASS of every kernel against the printed binary (the tools of the E16-COMPOSE build: sass_identity_norename.py
#      through pr435_sass_identity.py, scripts/sass_tools.py), and cuobjdump -res-usage after masking the anonymous-namespace ids:
#        e16_attention_cu   against scratch/attn-official/build-B (089338f3, the printed E16 record e16-retime-ad1dbbb, FKL ad1dbbb)
#        e19_crop_sweep_cu  against worktrees/fkl-benchmarks-win4090/build/local-rtx4090 (0eb99858, the printed E19 record
#                           e19-crop-sweep-retime-94fd215, FKL 94fd215)
#        e20_reductions_cu  against worktrees/fkl-benchmarks-win4090/build/local-rtx4090-61f8978 (3c5e0878, the printed E20 record e20-reductions,
#                           FKL 9139ee0)
#      A difference is DATA: the script reports every comparison, then exits 2 if any program is not identical (the gate decision is the
#      coordinator's). Exit 1 = a step failed.
set -u
T=/home/oscar/tfkl-bench; P=$T/scratch/part-e; W=$P/main-f0551c4; O=$P/gate; BLD=$O/build; C=$O/check; R=$T/fkl-benchmarks
MAIN=f0551c4d6450cd0e2ef72edb304cb85955a94bbe; FKL=ad1dbbb481e5964d91ae60105d815eaeec0a3db3; TP=27e733f50f7f40f171fd84655e05d5acf1fdfbee
REFB=$T/scratch/attn-official/build-B
SU=$T/scratch/e19-diag/scripts-used; TOOLS=$W/scripts; CORES=8-15,24-31
TARGETS="e16_attention_cu e19_crop_sweep_cu e20_reductions_cu"
declare -A PRINTED=( [e16_attention_cu]=$REFB/bin/e16_attention_cu
                     [e19_crop_sweep_cu]=$T/worktrees/fkl-benchmarks-win4090/build/local-rtx4090/bin/e19_crop_sweep_cu
                     [e20_reductions_cu]=$T/worktrees/fkl-benchmarks-win4090/build/local-rtx4090-61f8978/bin/e20_reductions_cu )
declare -A PSHA=( [e16_attention_cu]=089338f3c6b7728a6936cfa3851f9fd25d659c6671b3582b2f5f921bc222b372
                  [e19_crop_sweep_cu]=0eb99858cafb401e35a24451feba253a3a4aa7777a48bde6ed219b1d96eabeff
                  [e20_reductions_cu]=3c5e08782f2d01d720696b1eb62682fb02886f0effd8fc802d9e23173b9aad0c )
declare -A PREC=( [e16_attention_cu]=e16-retime-ad1dbbb/code-check/binaries.sha256
                  [e19_crop_sweep_cu]=e19-crop-sweep-retime-94fd215/binaries.sha256
                  [e20_reductions_cu]=e20-reductions/binaries.sha256 )
[ -e $BLD ] && { echo "$BLD exists: not starting"; exit 1; }
[ -e $C ] && { echo "$C exists: not starting"; exit 1; }
mkdir -p $C $P/tmp
exec > >(tee -a $O/build-console.txt) 2>&1
say() { echo "# $(date -Iseconds) $*"; }
fail() { say "STOP: $*"; exit 1; }
source $T/toolchains/env-cuda13.4.sh > /dev/null || fail "env-cuda13.4.sh"
export CUDA_VISIBLE_DEVICES= TMPDIR=$P/tmp
say "PART E SASS gate build start (CPU only, CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES'); script sha256 $(sha256sum < "$0" | cut -c1-64); load $(cut -d' ' -f1-3 /proc/loadavg)"
# the printed binaries: each one's SHA-256 is the one its record on main names
for p in $TARGETS; do
  echo "${PSHA[$p]}  ${PRINTED[$p]}" | sha256sum -c --quiet || fail "${PRINTED[$p]} is not ${PSHA[$p]}"
  git -C $W show HEAD:results/rtx4090/${PREC[$p]} | grep -q "^${PSHA[$p]} " || fail "results/rtx4090/${PREC[$p]} at $MAIN does not name ${PSHA[$p]}"
done
say "printed binaries: $(for p in $TARGETS; do printf '%s %s; ' $p ${PSHA[$p]:0:8}; done)each named by its record at main"
# the worktree
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] || fail "$W is not at $MAIN"
git -C $R fetch -q origin main || fail "git fetch"
git -C $R rev-list --first-parent origin/main | grep -q -x $MAIN || fail "$MAIN is not on main's first-parent history"
[ -z "$(git -C $W status --porcelain)" ] || fail "$W is not clean"
[ "$(git -C $W ls-tree HEAD external/fkl | awk '{print $3}')" = $FKL ] && [ "$(git -C $W/external/fkl rev-parse HEAD)" = $FKL ] || fail "FKL is not $FKL"
for m in external/fkl external/FastNPP external/cvGPUSpeedup; do
  [ "$(git -C $W ls-tree HEAD $m | awk '{print $3}')" = "$(git -C $W/$m rev-parse HEAD)" ] && [ -z "$(git -C $W/$m status --porcelain)" ] || fail "$m is not clean at its gitlink"
done
[ "$(git -C $W/external/fkl/thread-pool rev-parse HEAD)" = $TP ] || fail "thread-pool is not $TP"
say "worktree $W at $MAIN (origin/main $(git -C $R rev-parse --short origin/main)), FKL $FKL, clean; nvcc $(nvcc --version | grep release | sed 's/^ *//'); $(c++ --version | head -1)"
# the configure
ARGS=(); while IFS= read -r l; do n=${l%%:*}; v=${l#*=}; ARGS+=("-D$n=$v"); done < <(grep -E '^FKLB_[A-Z0-9_]+:(BOOL|STRING)=' $REFB/CMakeCache.txt)
OPENCV=$(grep -E '^OPENCV_DIR:' $REFB/CMakeCache.txt | sed -E 's/^[^=]*=//')
printf '%s\n' "${ARGS[@]}" "-DOPENCV_DIR=$OPENCV" > $O/configure-args.txt
taskset -c $CORES nice -n 19 cmake -S $W -B $BLD -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$FKLB_CUDA_HOME/bin/nvcc \
  "${ARGS[@]}" "-DOPENCV_DIR=$OPENCV" > $O/configure.log 2>&1 || fail "configure ($O/configure.log)"
KEYS='^FKLB_[A-Z0-9_]+:(BOOL|STRING|PATH|FILEPATH)=|^OPENCV_DIR:|^CMAKE_CUDA_COMPILER:|^CMAKE_BUILD_TYPE:|^CMAKE_CUDA_FLAGS:|^CMAKE_CXX_COMPILER:'
grep -E "$KEYS" $BLD/CMakeCache.txt | LC_ALL=C sort > $O/cache-build.txt
for ref in build-B e19-printed e20-printed; do
  case $ref in
    build-B) grep -E "$KEYS" $REFB/CMakeCache.txt ;;
    e19-printed) git -C $W show HEAD:results/rtx4090/e19-crop-sweep-retime-94fd215/compile/CMakeCache.txt | grep -E "$KEYS" ;;
    e20-printed) git -C $W show HEAD:results/rtx4090/e20-reductions/compile/CMakeCache.txt | grep -E "$KEYS" ;;
  esac | LC_ALL=C sort > $O/cache-$ref.txt
  LC_ALL=C comm -23 $O/cache-$ref.txt $O/cache-build.txt > $O/cache-$ref-not-in-build.txt
  LC_ALL=C comm -13 $O/cache-$ref.txt $O/cache-build.txt > $O/cache-only-in-build-vs-$ref.txt
  [ -s $O/cache-$ref-not-in-build.txt ] && { cat $O/cache-$ref-not-in-build.txt; fail "a setting of $ref is missing or differs in this build"; }
  say "configuration: every setting of $ref is in this build with its value; only in this build: $(sed 's/:.*//' $O/cache-only-in-build-vs-$ref.txt | tr '\n' ' ')"
done
say "build of $TARGETS"
/usr/bin/time -f "%e s wall, largest resident set %M KiB" -o $O/build-time.txt \
  taskset -c $CORES nice -n 19 make -C $BLD -j8 --output-sync=target $TARGETS > $O/build.log 2>&1 || fail "build ($O/build.log)"
say "built ($(tail -1 $O/build-time.txt)); warnings: $(grep -c 'warning #' $O/build.log)"
[ "$(git -C $W rev-parse HEAD)" = $MAIN ] && [ -z "$(git -C $W status --porcelain)" ] || fail "$W changed during the build"
# 1. the commits
for p in $TARGETS; do
  b=$BLD/bin/$p; [ -x $b ] || fail "no $b"
  echo "$p commits $(strings $b | grep -E '^[0-9a-f]{40}(-dirty)?$|^unknown$' | sort -u | tr '\n' ' ')"
  strings $b | grep -q -x $MAIN || fail "$p does not carry $MAIN"
  strings $b | grep -q -x $FKL || fail "$p does not carry FKL $FKL"
  strings $b | grep -q -E '^[0-9a-f]{40}-dirty$|^unknown$' && fail "$p carries a -dirty or unknown commit"
done
say "all three carry $MAIN and FKL $FKL; no -dirty or unknown"
( cd $BLD/bin && sha256sum $TARGETS ) | sed "s#  #  $BLD/bin/#" | tee $O/binaries.sha256
# 2. SASS and res-usage per program
for f in $SU/sass_identity_norename.py $SU/pr435_sass_identity.py $TOOLS/sass_tools.py; do echo "tool sha256 $(sha256sum $f)"; done
mask() { sed -E 's/_GLOBAL__N__[0-9a-f]{8}_/_GLOBAL__N__X_/g; s/_INTERNAL_[0-9a-f]{8}_/_INTERNAL_X_/g; s#^identifier = .*#identifier = X#' $1; }
GATE=0
for p in $TARGETS; do
  D=$C/$p; mkdir -p $D/printed $D/main && cp -p ${PRINTED[$p]} $D/printed/ && cp -p $BLD/bin/$p $D/main/ || fail "copy $p"
  taskset -c $CORES nice -n 19 python3 -I -B $SU/sass_identity_norename.py $SU/pr435_sass_identity.py --tools $TOOLS --a printed-${PSHA[$p]:0:8}=$D/printed \
    --b main-${MAIN:0:8}=$D/main --out $D/sass-printed-vs-main.txt --csv $D/sass-printed-vs-main.csv > /dev/null || fail "SASS tool on $p"
  v=$(sed -n 6p $D/sass-printed-vs-main.txt); say "SASS $p, printed ${PSHA[$p]:0:8} vs main: $v"
  echo "$v" | grep -q -E "kernels: A ([0-9]+), B \1; pairs \1 .*identical \1, different 0, only in A 0, only in B 0" || { GATE=2; say "NOT IDENTICAL: $p"; }
  for d in printed main; do cuobjdump -arch sm_89 -res-usage $D/$d/$p > $D/res-usage-$d.txt 2>&1 || fail "res-usage $p $d"; done
  n=$(diff <(mask $D/res-usage-printed.txt) <(mask $D/res-usage-main.txt) | grep -c '^<'); say "res-usage $p printed vs main, masked: $n lines differ"
  [ "$n" = 0 ] || GATE=2
done
[ $GATE = 0 ] && say "PART E SASS gate: all three programs identical to their printed builds" || say "PART E SASS gate: a program is NOT identical to its printed build (see above)"
exit $GATE
